// MarinFold's network and pairwise readout on WebGPU.
//
// The same arithmetic as cpu/marinfold/model.js (held to `cf-mfold --exact` by tools/check-marinfold-reference.js),
// laid out for a device. Per forward, one command buffer of 24 blocks:
//
//   rmsNorm(x) -> qkv linear -> prepare (per-head q/k RMSNorm, llama3 RoPE, k and v into this layer's cache slots)
//   -> attention (a row sees slots < limit and its own) -> attnOut linear + residual
//   -> rmsNorm -> SwiGLU (mlpUp, gate half first) -> mlpDown linear + residual
//
// then, for the rows whose next token is read, the final RMSNorm, lmHead and a FULL log-softmax over the 2845-token
// vocabulary gathered at the L position tokens - read back as lp (rows x L) and accumulated on the host by
// MarinfoldScore, which is the one place the score is defined.
//
// The linears, the fused SwiGLU and their K-split reduces are ESM-C's (webgpu/esmc/block.js): its weights are
// [inner, outer] row-major, which is exactly MarinFold's export. Everything else is here.
//
// 🔴 THE STEP'S ROWS ARE ALL AT ROTARY POSITION P; their cache SLOTS are P + r. The rotation table is built on the
// host per row from the position, never from the slot (qwen3.cuh's ropeTableK - rotating by slot ranks at chance).
// 🔴 AND THE TABLE IS BUILT ON THE HOST because WGSL's cos/sin are specified only on [-pi, pi]: a prefix position
// times the lowest-wavelength frequency is ~600 radians.
// 🔴 A STEP CHUNK'S ROWS NEVER SEE EACH OTHER: row r attends to the P prefix slots and to slot P + r only. Chunked
// over a cache of P + rowChunk slots it is the unchunked step exactly; the map fills in chunk by chunk.
// 🔴 THE VOCABULARY IS 2845 = 4 * 711 + 1, and the vectorised linear needs a multiple of four columns, so lmHead is
// uploaded padded with zero columns to 2848 and the log-softmax reads the first 2845 only.
//
// Weights are resident between calls (1.47 B parameters: 2.9 GB at f16, 5.5 at f32 - streaming them per forward would
// re-decode the model ~20 times a realisation). `releaseMarinfoldWeights(device)` frees them.
import {
  MARINFOLD_DEFAULT_ENSEMBLE, MarinfoldScore, Mt19937_64, buildMarinfoldPrompt, checkMarinfoldLength,
  marinfoldContactsJson, marinfoldResidues,
} from "../../shared/marinfold/prompt.js";
import { float32ToFloat16Array } from "../../shared/weights/float16.js";
import { deviceTuning, halfPrecisionAvailable } from "../runtime/device-profile.js";
import { pipelineCacheForDevice } from "../runtime/pipeline-cache.js";
import { planBlockUpload, runBlockUpload } from "../weights/quantised-upload.js";
import {
  GRID_WIDTH, LANES, ROW_TILE, createLinearShader, createSplitReduceShader, createSplitSwigluReduceShader,
  createSwigluShader, linearGrid, linearKSplits, swigluGrid,
} from "../esmc/block.js";

const NORM_LANES = 256;
const LOGSOFTMAX_LANES = 256;

/** a block tensor's name in the bundle (two-digit layer, as tools/export_marinfold_model.py writes it) */
const blockTensor = (layer, name) => `mfold/blocks/${String(layer).padStart(2, "0")}/${name}`;

/** lmHead's padded width: the next multiple of four */
export const paddedVocab = (vocab) => Math.ceil(vocab / 4) * 4;

/** float32 rotary frequencies, as qwen3.cuh's invFreq (the CPU reference has the same function) */
function inverseFrequencies(config) {
  const f = Math.fround, D = config.headDim, half = D / 2, rope = config.rope;
  const inv = new Float32Array(half);
  for (let i = 0; i < half; i += 1) inv[i] = f(1 / f(Math.pow(rope.theta, f(f(2 * i) / D))));
  if (rope.factor <= 1) return inv;
  const lowWave = f(rope.originalMax / rope.lowFreq), highWave = f(rope.originalMax / rope.highFreq);
  for (let i = 0; i < half; i += 1) {
    const wave = f(f(2 * Math.PI) / inv[i]);
    if (wave > lowWave) inv[i] = f(inv[i] / rope.factor);
    else if (wave >= highWave) {
      const s = f(f(f(rope.originalMax / wave) - rope.lowFreq) / f(rope.highFreq - rope.lowFreq));
      inv[i] = f(f(f(1 - s) * inv[i]) / rope.factor) + f(s * inv[i]);
    }
  }
  return inv;
}

/** (cos, sin) a row and frequency, interleaved: rows x half x 2. Row r is at position pos0 + r * posStride. */
export function marinfoldRopeTable(config, rows, pos0, posStride) {
  const inv = inverseFrequencies(config), half = inv.length, out = new Float32Array(rows * half * 2);
  for (let r = 0; r < rows; r += 1) {
    for (let i = 0; i < half; i += 1) {
      const angle = Math.fround(Math.fround(pos0 + r * posStride) * inv[i]);
      out[(r * half + i) * 2] = Math.cos(angle);
      out[(r * half + i) * 2 + 1] = Math.sin(angle);
    }
  }
  return out;
}

// ------------------------------------------------------------------------------------------------------- shaders

/** y = x / rms(x) * scale over rows [firstRow, firstRow + rows) of x, written to rows [0, rows) of y */
export function createRmsNormShader({ rows, channels, firstRow = 0 }, epsilon) {
  return `
@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read_write> destination: array<f32>;

var<workgroup> squares: array<f32, ${NORM_LANES}>;

@compute @workgroup_size(${NORM_LANES})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
  let row = group.x + group.y * ${GRID_WIDTH}u;
  if (row >= ${rows}u) { return; }
  let from_base = (row + ${firstRow}u) * ${channels}u;
  let to_base = row * ${channels}u;
  var square = 0.0;
  for (var c = local.x; c < ${channels}u; c += ${NORM_LANES}u) {
    let v = source[from_base + c];
    square += v * v;
  }
  squares[local.x] = square;
  workgroupBarrier();
  for (var stride = ${NORM_LANES / 2}u; stride > 0u; stride >>= 1u) {
    if (local.x < stride) { squares[local.x] += squares[local.x + stride]; }
    workgroupBarrier();
  }
  let inverse = inverseSqrt(squares[0] / ${channels}.0 + ${epsilon});
  for (var c = local.x; c < ${channels}u; c += ${NORM_LANES}u) {
    destination[to_base + c] = source[from_base + c] * inverse * scale[c];
  }
}`;
}

/**
 * qkNormRopeK and stashKvK in one: one workgroup a (row, head) over the H query heads then the KV key heads, one lane
 * a dimension. A query head is normalised over its 64, scaled by qNorm, rotated (rotate_half: d pairs with d + D/2)
 * and written to `query` (rows x H x D). A key head the same with kNorm, written with its raw value head into slot
 * slot0 + row of this layer's caches (slots x KV x D).
 */
export function createPrepareShader({ rows, heads, kvHeads, headDim, slot0 }, epsilon) {
  const D = headDim, HALF = D / 2, QKV = (heads + 2 * kvHeads) * D;
  if ((D & (D - 1)) !== 0) throw new RangeError(`head ${D} is not a power of two`);
  return `
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> qScale: array<f32>;
@group(0) @binding(2) var<storage, read> kScale: array<f32>;
@group(0) @binding(3) var<storage, read> rope: array<f32>;
@group(0) @binding(4) var<storage, read_write> query: array<f32>;
@group(0) @binding(5) var<storage, read_write> keyCache: array<f32>;
@group(0) @binding(6) var<storage, read_write> valueCache: array<f32>;

var<workgroup> squares: array<f32, ${D}>;
var<workgroup> normed: array<f32, ${D}>;

@compute @workgroup_size(${D})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
  let row = group.x;
  let head = group.y;
  let d = local.x;
  if (row >= ${rows}u) { return; }
  let isQuery = head < ${heads}u;
  let v = qkv[row * ${QKV}u + head * ${D}u + d];
  squares[d] = v * v;
  workgroupBarrier();
  for (var stride = ${D / 2}u; stride > 0u; stride >>= 1u) {
    if (d < stride) { squares[d] += squares[d + stride]; }
    workgroupBarrier();
  }
  let inverse = inverseSqrt(squares[0] / ${D}.0 + ${epsilon});
  let s = v * inverse * select(kScale[d], qScale[d], isQuery);
  normed[d] = s;
  workgroupBarrier();
  let i = d % ${HALF}u;
  let c = rope[(row * ${HALF}u + i) * 2u];
  let sn = rope[(row * ${HALF}u + i) * 2u + 1u];
  let isFirst = d < ${HALF}u;
  let partner = normed[select(d - ${HALF}u, d + ${HALF}u, isFirst)];
  let rotated = select(s * c + partner * sn, s * c - partner * sn, isFirst);
  if (isQuery) {
    query[(row * ${heads}u + head) * ${D}u + d] = rotated;
  } else {
    let kh = head - ${heads}u;
    let slot = (${slot0}u + row) * ${kvHeads * D}u + kh * ${D}u + d;
    keyCache[slot] = rotated;
    valueCache[slot] = qkv[row * ${QKV}u + ${(heads + kvHeads) * D}u + kh * ${D}u + d];
  }
}`;
}

/**
 * attnK: one workgroup a (row, query head), one lane an output dimension, an online softmax over tiles of D keys
 * (lane d scores key k0 + d). Causal (the prefill): row r sees slots [0, slot0 + r]. A step: slots [0, prefix) and
 * then its own, slot0 + r. GQA: query head h reads key/value head h / (heads / kvHeads).
 */
export function createMarinfoldAttentionShader({ rows, heads, kvHeads, headDim, slot0, prefix, causal }) {
  const D = headDim, TILE = D, GROUP = heads / kvHeads;
  return `
@group(0) @binding(0) var<storage, read> query: array<f32>;
@group(0) @binding(1) var<storage, read> keyCache: array<f32>;
@group(0) @binding(2) var<storage, read> valueCache: array<f32>;
@group(0) @binding(3) var<storage, read_write> context: array<f32>;

var<workgroup> qs: array<f32, ${D}>;
var<workgroup> scores: array<f32, ${TILE}>;

@compute @workgroup_size(${D})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
  let row = group.x;
  let head = group.y;
  let d = local.x;
  if (row >= ${rows}u) { return; }
  let kh = head / ${GROUP}u;
  qs[d] = query[(row * ${heads}u + head) * ${D}u + d];
  workgroupBarrier();
  let limit = ${causal ? `${slot0}u + row + 1u` : `${prefix}u`};
  var acc = 0.0;
  var m = -3.0e38;
  var l = 0.0;
  for (var k0 = 0u; k0 < limit; k0 += ${TILE}u) {
    let n = min(${TILE}u, limit - k0);
    if (d < n) {
      let kp = ((k0 + d) * ${kvHeads}u + kh) * ${D}u;
      var qk = 0.0;
      for (var t = 0u; t < ${D}u; t += 1u) { qk += qs[t] * keyCache[kp + t]; }
      scores[d] = qk * ${1 / Math.sqrt(D)};
    }
    workgroupBarrier();
    var tm = -3.0e38;
    for (var i = 0u; i < n; i += 1u) { tm = max(tm, scores[i]); }
    let mNew = max(m, tm);
    workgroupBarrier();
    if (d < n) { scores[d] = exp(scores[d] - mNew); }
    workgroupBarrier();
    let corr = exp(m - mNew);
    acc *= corr;
    l *= corr;
    m = mNew;
    for (var i = 0u; i < n; i += 1u) {
      l += scores[i];
      acc += scores[i] * valueCache[((k0 + i) * ${kvHeads}u + kh) * ${D}u + d];
    }
    workgroupBarrier();
  }
${causal ? "" : `  {
    let mine = ${slot0}u + row;
    let kp = (mine * ${kvHeads}u + kh) * ${D}u;
    var qk = 0.0;
    for (var t = 0u; t < ${D}u; t += 1u) { qk += qs[t] * keyCache[kp + t]; }
    let s2 = qk * ${1 / Math.sqrt(D)};
    let mNew = max(m, s2);
    let corr = exp(m - mNew);
    acc *= corr;
    l *= corr;
    m = mNew;
    let w = exp(s2 - m);
    l += w;
    acc += w * valueCache[kp + d];
  }
`}  context[(row * ${heads}u + head) * ${D}u + d] = acc / l;
}`;
}

/** gatherLogSoftmaxK: per row, a full log-softmax over the first `vocab` of `stride` logits, gathered at `cols` */
export function createGatherLogSoftmaxShader({ rows, vocab, stride, columns }) {
  return `
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> cols: array<u32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;

var<workgroup> partial: array<f32, ${LOGSOFTMAX_LANES}>;

@compute @workgroup_size(${LOGSOFTMAX_LANES})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
  let row = group.x;
  if (row >= ${rows}u) { return; }
  let base = row * ${stride}u;
  var mx = -3.0e38;
  for (var v = local.x; v < ${vocab}u; v += ${LOGSOFTMAX_LANES}u) { mx = max(mx, logits[base + v]); }
  partial[local.x] = mx;
  workgroupBarrier();
  for (var s = ${LOGSOFTMAX_LANES / 2}u; s > 0u; s >>= 1u) {
    if (local.x < s) { partial[local.x] = max(partial[local.x], partial[local.x + s]); }
    workgroupBarrier();
  }
  let m = partial[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var v = local.x; v < ${vocab}u; v += ${LOGSOFTMAX_LANES}u) { sum += exp(logits[base + v] - m); }
  partial[local.x] = sum;
  workgroupBarrier();
  for (var s = ${LOGSOFTMAX_LANES / 2}u; s > 0u; s >>= 1u) {
    if (local.x < s) { partial[local.x] += partial[local.x + s]; }
    workgroupBarrier();
  }
  let lse = log(partial[0]) + m;
  for (var i = local.x; i < ${columns}u; i += ${LOGSOFTMAX_LANES}u) {
    result[row * ${columns}u + i] = logits[base + cols[i]] - lse;
  }
}`;
}

// ------------------------------------------------------------------------------------------------------- weights

const RESIDENT = new WeakMap();      // device -> WeakMap(store -> Promise<weights>)

/** Free the resident MarinFold weights a device holds (all stores, or one). */
export function releaseMarinfoldWeights(device, store) {
  const forDevice = RESIDENT.get(device);
  if (forDevice === undefined) return;
  const drop = (pending) => pending.then((w) => w.destroy(), () => {});
  if (store !== undefined) {
    const pending = forDevice.get(store);
    if (pending) drop(pending);
    forDevice.delete(store);
    return;
  }
  RESIDENT.delete(device);
  for (const pending of forDevice.__all ?? []) drop(pending);
}

const isHalfBits = (v) => v instanceof Uint16Array;
const isFloat16 = (v) => typeof globalThis.Float16Array === "function" && v instanceof globalThis.Float16Array;

/**
 * Upload every weight once. The four big matrices of a block go in `precision` ("f16" packed two to a word, or
 * "f32"); quantised codes are decoded ON THE DEVICE when the store offers them (HttpTensorStore's open/tensorSource,
 * as webgpu/esmc/tower.js does), else decoded on the host. The embedding stays on the host (one row a token),
 * lmHead is f32 padded to a multiple of four columns, the norm scales f32.
 */
async function uploadWeights(device, store, config, precision, onProgress) {
  const buffers = [];
  const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const make = (label, bytes) => {
    const buffer = device.createBuffer({ label, size: Math.max(16, Math.ceil(bytes / 4) * 4), usage: storage });
    buffers.push(buffer);
    return buffer;
  };
  const names = ["mfold/embed/weights", "mfold/finalNorm/scale", "mfold/lmHead/weights"];
  for (let l = 0; l < config.layers; l += 1) {
    for (const n of ["attnNorm/scale", "ffnNorm/scale", "qNorm/scale", "kNorm/scale", "qkv/weights",
      "attnOut/weights", "mlpUp/weights", "mlpDown/weights"]) names.push(blockTensor(l, n));
  }
  let loaded = 0;
  const done = () => { loaded += 1; onProgress?.(loaded, names.length); };

  const float32 = async (name) => {
    const v = await store.tensor(name);
    done();
    return v instanceof Float32Array ? v : Float32Array.from(v);
  };
  const smallBuffer = async (name) => {
    const v = await float32(name);
    const buffer = make(name, v.byteLength);
    device.queue.writeBuffer(buffer, 0, v);
    return buffer;
  };
  const matrix = async (name) => {
    const record = store.manifest?.tensors?.[name];
    const elements = (record?.shape ?? []).reduce((a, b) => a * b, 1);
    const bytes = precision === "f16" ? Math.ceil(elements / 2) * 4 : elements * 4;
    // the device decoder, for a quantised tensor whose codes the store can hand over
    if (record !== undefined && record.dtype !== "float32" && typeof store.tensorSource === "function") {
      try {
        if (typeof store.open === "function") await store.open(name);
        const source = store.tensorSource(name);
        const thunk = () => { throw new Error("the device decoder does not call the thunk"); };
        thunk.store = { tensorSource: () => source };
        thunk.tensorName = name;
        thunk.first = 0;
        thunk.count = elements;
        const planned = planBlockUpload([{ name, thunk, offset: 0, length: elements }], precision);
        if (planned !== undefined && planned.gpu.params.length > 0) {
          const buffer = make(name, bytes);
          const release = await runBlockUpload(device, planned.gpu, buffer);
          void device.queue.onSubmittedWorkDone().then(release, release);
          done();
          return buffer;
        }
      } catch (error) {
        if (!/not open yet|tensorSource/.test(String(error?.message))) throw error;
      }
    }
    let values;
    if (precision === "f16") {
      // (tensorAsFloat16 builds a Float16Array, which an older runtime does not have)
      const v = typeof store.tensorAsFloat16 === "function" && typeof globalThis.Float16Array === "function"
        ? await store.tensorAsFloat16(name) : await store.tensor(name);
      values = isHalfBits(v) ? v
        : isFloat16(v) ? new Uint16Array(v.buffer, v.byteOffset, v.length)
        : float32ToFloat16Array(v);
    } else {
      const v = await store.tensor(name);
      values = v instanceof Float32Array ? v : Float32Array.from(v);
    }
    done();
    const buffer = make(name, bytes);
    device.queue.writeBuffer(buffer, 0, values.buffer, values.byteOffset, Math.floor(values.byteLength / 4) * 4);
    return buffer;
  };

  const embed = await float32("mfold/embed/weights");
  const finalNorm = await smallBuffer("mfold/finalNorm/scale");
  const vocab = config.vocab, VP = paddedVocab(vocab), C = config.hidden;
  const head = await float32("mfold/lmHead/weights");
  const padded = new Float32Array(C * VP);
  for (let k = 0; k < C; k += 1) padded.set(head.subarray(k * vocab, (k + 1) * vocab), k * VP);
  const lmHead = make("mfold/lmHead/weights.padded", padded.byteLength);
  device.queue.writeBuffer(lmHead, 0, padded);

  const blocks = [];
  for (let l = 0; l < config.layers; l += 1) {
    const b = (n) => blockTensor(l, n);
    blocks.push({
      attnNorm: await smallBuffer(b("attnNorm/scale")),
      ffnNorm: await smallBuffer(b("ffnNorm/scale")),
      qNorm: await smallBuffer(b("qNorm/scale")),
      kNorm: await smallBuffer(b("kNorm/scale")),
      qkv: await matrix(b("qkv/weights")),
      attnOut: await matrix(b("attnOut/weights")),
      mlpUp: await matrix(b("mlpUp/weights")),
      mlpDown: await matrix(b("mlpDown/weights")),
    });
    // 🔴 A STORE KEEPS WHAT IT DECODED; a 1.47 B model would hold its whole host copy beside the device's.
    store.releaseDecoded?.();
  }
  return { precision, embed, finalNorm, lmHead, blocks, destroy: () => { for (const x of buffers) x.destroy(); } };
}

function residentWeights(device, store, config, precision, onProgress) {
  let forDevice = RESIDENT.get(device);
  if (forDevice === undefined) {
    forDevice = new WeakMap();
    forDevice.__all = [];
    RESIDENT.set(device, forDevice);
  }
  let pending = forDevice.get(store);
  if (pending !== undefined) {
    return pending.then((w) => {
      if (w.precision === precision) return w;
      releaseMarinfoldWeights(device, store);
      return residentWeights(device, store, config, precision, onProgress);
    });
  }
  pending = uploadWeights(device, store, config, precision, onProgress);
  pending.catch(() => { if (forDevice.get(store) === pending) forDevice.delete(store); });
  forDevice.set(store, pending);
  forDevice.__all.push(pending);
  return pending;
}

// ------------------------------------------------------------------------------------------------------ the model

/**
 * One device-resident MarinFold: `forward` is mfold::forward with logits only for the rows asked for, read back as
 * the gathered log-softmax. Built by `createMarinfoldGpu`; one KV cache of `slots` slots a layer.
 */
export class MarinfoldGpu {
  constructor(device, config, weights, options = {}) {
    this.device = device;
    this.config = config;
    this.weights = weights;
    this.pipelines = options.pipelines ?? pipelineCacheForDevice(device);
    this.rowTile = options.rowTile ?? deviceTuning(device)?.esmcRowTile ?? ROW_TILE;
    this.kSplitCap = options.kSplitCap ?? 8;
    this.epsilon = Number(config.rmsEps).toExponential();
    this.owned = [];
    this.scratch = new Map();
    this.cache = null;
  }

  #buffer(label, bytes, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) {
    const buffer = this.device.createBuffer({ label, size: Math.max(16, Math.ceil(bytes / 4) * 4), usage });
    this.owned.push(buffer);
    return buffer;
  }

  /** a fresh key/value cache of `slots` slots, one K and one V buffer a layer */
  resetCache(slots) {
    if (this.cache?.slots === slots) return;
    const { layers, kvHeads, headDim } = this.config, bytes = slots * kvHeads * headDim * 4;
    this.cache = { slots, K: [], V: [] };
    for (let l = 0; l < layers; l += 1) {
      this.cache.K.push(this.#buffer(`mfold.K.${l}`, bytes));
      this.cache.V.push(this.#buffer(`mfold.V.${l}`, bytes));
    }
  }

  #scratchFor(rows, logitRows, columns, splits) {
    const key = `${rows}:${logitRows}:${columns}:${splits.qkv}:${splits.out}:${splits.up}`;
    let s = this.scratch.get(key);
    if (s !== undefined) return s;
    const { hidden: C, heads: H, kvHeads: KV, headDim: D, inter, vocab } = this.config;
    const VP = paddedVocab(vocab), qkvCols = (H + 2 * KV) * D;
    s = {
      xa: this.#buffer("mfold.xa", rows * C * 4),
      xb: this.#buffer("mfold.xb", rows * C * 4),
      xn: this.#buffer("mfold.xn", rows * C * 4),
      qkv: this.#buffer("mfold.qkv", rows * qkvCols * 4),
      query: this.#buffer("mfold.query", rows * H * D * 4),
      context: this.#buffer("mfold.context", rows * H * D * 4),
      gated: this.#buffer("mfold.gated", rows * inter * 4),
      rope: this.#buffer("mfold.rope", rows * D * 4),
      // (only as large as this shape's splits need: unsplit, a 609-row mlpUp's partials would be 319 MB)
      partials: this.#buffer("mfold.partials", rows * 4 * Math.max(splits.qkv > 1 ? splits.qkv * qkvCols : 0,
        splits.out > 1 ? splits.out * C : 0, splits.up > 1 ? splits.up * 2 * inter : 0, 4)),
      final: this.#buffer("mfold.final", logitRows * C * 4),
      logits: this.#buffer("mfold.logits", logitRows * VP * 4),
      cols: this.#buffer("mfold.cols", columns * 4),
      lp: this.#buffer("mfold.lp", logitRows * columns * 4),
      read: this.#buffer("mfold.lp.read", logitRows * columns * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST),
    };
    this.scratch.set(key, s);
    return s;
  }

  /** every pipeline one forward shape needs, compiled (or found) once */
  async #pipelinesFor(shape) {
    const { rows, slot0, prefix, causal, logitRows, firstLogitRow, columns } = shape;
    const { hidden: C, heads: H, kvHeads: KV, headDim: D, inter, vocab } = this.config;
    const VP = paddedVocab(vocab), qkvCols = (H + 2 * KV) * D, w = this.weights.precision, rt = this.rowTile;
    const get = (key, code) => this.pipelines.get(`mfold:${key}`, code);
    const splits = (r, outer) => linearKSplits(r, outer, rt, this.kSplitCap);
    const sQkv = splits(rows, qkvCols), sOut = splits(rows, C), sUp = splits(rows, 2 * inter);
    const linear = (r, inner, outer, residual, prec, s) => (s === 1
      ? get(`linear:${r}:${inner}:${outer}:${residual ? 1 : 0}:${prec}:rt${rt}`,
        createLinearShader({ rows: r, inner, outer }, residual, prec, false, rt))
      : get(`linear:${r}:${inner}:${outer}:0:${prec}:rt${rt}:ks${s}`,
        createLinearShader({ rows: r, inner, outer }, false, prec, false, rt, 4, s)));
    const reduce = (outer, s, residual) => (s === 1 ? null
      : get(`reduce:${rows}:${outer}:${s}:${residual}`, createSplitReduceShader({ rows, outer, splits: s }, residual)));
    const entries = {
      attnNorm: get(`rms:${rows}:${C}:0:${this.epsilon}`, createRmsNormShader({ rows, channels: C }, this.epsilon)),
      qkv: linear(rows, C, qkvCols, false, w, sQkv),
      qkvReduce: reduce(qkvCols, sQkv, false),
      prepare: get(`prepare:${rows}:${H}:${KV}:${D}:${slot0}:${this.epsilon}`,
        createPrepareShader({ rows, heads: H, kvHeads: KV, headDim: D, slot0 }, this.epsilon)),
      attention: get(`attend:${rows}:${H}:${KV}:${D}:${slot0}:${prefix}:${causal}`,
        createMarinfoldAttentionShader({ rows, heads: H, kvHeads: KV, headDim: D, slot0, prefix, causal })),
      attnOut: linear(rows, H * D, C, sOut === 1, w, sOut),
      outReduce: reduce(C, sOut, true),
      up: sUp === 1
        ? get(`swiglu:${rows}:${C}:${inter}:${w}`, createSwigluShader({ rows, model: C, ffn: inter }, w))
        : linear(rows, C, 2 * inter, false, w, sUp),
      upReduce: sUp === 1 ? null : get(`swiglu-reduce:${rows}:${inter}:${sUp}`,
        createSplitSwigluReduceShader({ rows, ffn: inter, splits: sUp })),
      down: linear(rows, inter, C, sOut === 1, w, sOut),
      final: get(`rms:${logitRows}:${C}:${firstLogitRow}:${this.epsilon}`,
        createRmsNormShader({ rows: logitRows, channels: C, firstRow: firstLogitRow }, this.epsilon)),
      lmHead: get(`linear:${logitRows}:${C}:${VP}:0:f32:rt${rt}`,
        createLinearShader({ rows: logitRows, inner: C, outer: VP }, false, "f32", false, rt)),
      gather: get(`logsoftmax:${logitRows}:${vocab}:${VP}:${columns}`,
        createGatherLogSoftmaxShader({ rows: logitRows, vocab, stride: VP, columns })),
    };
    const keys = Object.keys(entries);
    const built = await Promise.all(keys.map((k) => entries[k]));
    const out = Object.fromEntries(keys.map((k, i) => [k, built[i]]));
    out.splits = { qkv: sQkv, out: sOut, up: sUp };
    return out;
  }

  /**
   * One forward over `ids`: written at cache slots [slot0, slot0 + rows), row r at rotary position
   * pos0 + r * posStride; causal (the prefill: row r sees [0, slot0 + r]) or a step (prefix slots, then its own).
   * Returns the gathered log-softmax (logitRows x columns.length) of rows [firstLogitRow, firstLogitRow + logitRows).
   */
  async forward({ ids, slot0, prefix, causal, pos0, posStride, firstLogitRow, logitRows, columns }) {
    const device = this.device, rows = ids.length, cfg = this.config;
    const { hidden: C, heads: H, kvHeads: KV, headDim: D, inter } = cfg;
    if (this.cache === null || slot0 + rows > this.cache.slots) throw new Error("the cache is too small for this forward");
    const shape = { rows, slot0, prefix, causal, logitRows, firstLogitRow, columns: columns.length };
    const p = await this.#pipelinesFor(shape);
    const s = this.#scratchFor(rows, logitRows, columns.length, p.splits);

    const x = new Float32Array(rows * C), table = this.weights.embed;
    for (let r = 0; r < rows; r += 1) x.set(table.subarray(ids[r] * C, (ids[r] + 1) * C), r * C);
    device.queue.writeBuffer(s.xa, 0, x);
    device.queue.writeBuffer(s.rope, 0, marinfoldRopeTable(cfg, rows, pos0, posStride));
    device.queue.writeBuffer(s.cols, 0, Uint32Array.from(columns));

    const encoder = device.createCommandEncoder({ label: `mfold.forward.${rows}` });
    const pass = encoder.beginComputePass({ label: `mfold.forward.${rows}` });
    const bind = (pipeline, buffers) => device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const run = (pipeline, buffers, x0, y0 = 1, z0 = 1) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind(pipeline, buffers));
      pass.dispatchWorkgroups(x0, y0, z0);
    };
    const rowsGrid = (n) => [Math.min(n, GRID_WIDTH), Math.ceil(n / GRID_WIDTH)];
    const elementwise = (n) => { const g = Math.ceil(n / LANES); return [Math.min(g, GRID_WIDTH), Math.ceil(g / GRID_WIDTH)]; };
    // [input, weights, output] or, with a residual, [input, weights, residual, output]
    const project = (unsplit, reduce, splits, buffers, outer) => {
      const [gx, gy] = linearGrid(rows, outer, this.rowTile);
      if (splits === 1) { run(unsplit, buffers, gx, gy); return; }
      run(unsplit, [buffers[0], buffers[1], s.partials], gx, gy, splits);
      run(reduce, [s.partials, ...buffers.slice(2)], ...elementwise(rows * outer / 4));
    };
    const qkvCols = (H + 2 * KV) * D;
    for (let l = 0; l < cfg.layers; l += 1) {
      const b = this.weights.blocks[l];
      run(p.attnNorm, [s.xa, b.attnNorm, s.xn], ...rowsGrid(rows));
      project(p.qkv, p.qkvReduce, p.splits.qkv, [s.xn, b.qkv, s.qkv], qkvCols);
      run(p.prepare, [s.qkv, b.qNorm, b.kNorm, s.rope, s.query, this.cache.K[l], this.cache.V[l]], rows, H + KV);
      run(p.attention, [s.query, this.cache.K[l], this.cache.V[l], s.context], rows, H);
      project(p.attnOut, p.outReduce, p.splits.out, [s.context, b.attnOut, s.xa, s.xb], C);
      run(p.attnNorm, [s.xb, b.ffnNorm, s.xn], ...rowsGrid(rows));
      if (p.splits.up === 1) {
        run(p.up, [s.xn, b.mlpUp, s.gated], ...swigluGrid(rows, inter));
      } else {
        const [gx, gy] = linearGrid(rows, 2 * inter, this.rowTile);
        run(p.up, [s.xn, b.mlpUp, s.partials], gx, gy, p.splits.up);
        run(p.upReduce, [s.partials, s.gated], ...elementwise(rows * inter / 4));
      }
      project(p.down, p.outReduce, p.splits.out, [s.gated, b.mlpDown, s.xb, s.xa], C);
    }
    run(p.final, [s.xa, this.weights.finalNorm, s.final], ...rowsGrid(logitRows));
    const [hx, hy] = linearGrid(logitRows, paddedVocab(cfg.vocab), this.rowTile);
    run(p.lmHead, [s.final, this.weights.lmHead, s.logits], hx, hy);
    run(p.gather, [s.logits, s.cols, s.lp], logitRows);
    pass.end();
    const bytes = logitRows * columns.length * 4;
    encoder.copyBufferToBuffer(s.lp, 0, s.read, 0, bytes);
    device.queue.submit([encoder.finish()]);
    await s.read.mapAsync(GPUMapMode.READ, 0, bytes);
    const lp = new Float32Array(s.read.getMappedRange(0, bytes).slice(0));
    s.read.unmap();
    return lp;
  }

  /** frees the cache and the scratch (the weights stay resident: releaseMarinfoldWeights) */
  destroy() {
    for (const buffer of this.owned) buffer.destroy();
    this.owned = [];
    this.scratch.clear();
    this.cache = null;
  }
}

/** a MarinfoldGpu on resident weights; `weightPrecision` defaults to f16 where the device has shader-f16 */
export async function createMarinfoldGpu(device, store, config, options = {}) {
  const precision = options.weightPrecision ?? (halfPrecisionAvailable(device) ? "f16" : "f32");
  const weights = await residentWeights(device, store, config, precision, options.onWeights);
  return new MarinfoldGpu(device, config, weights, options);
}

/**
 * The pairwise readout of one explicit prompt on the device: lp1 (L) and lp2 (L x L), the step run `rowChunk` rows
 * at a time; `onChunk(lp1, lp2Chunk | null, row0, rows)` after the prefill and after every chunk.
 */
export async function marinfoldReadoutGpu(model, ids, positionTokens, { rowChunk = 16, onChunk, signal } = {}) {
  const P = ids.length, L = positionTokens.length, chunk = Math.max(1, Math.min(rowChunk, L));
  model.resetCache(P + chunk);
  signal?.throwIfAborted?.();
  const lp1 = await model.forward({ ids, slot0: 0, prefix: 0, causal: true, pos0: 0, posStride: 1,
    firstLogitRow: P - 1, logitRows: 1, columns: positionTokens });
  await onChunk?.(lp1, null, 0, 0);
  const lp2 = new Float32Array(L * L);
  for (let row0 = 0; row0 < L; row0 += chunk) {
    signal?.throwIfAborted?.();
    const n = Math.min(chunk, L - row0);
    const part = await model.forward({ ids: positionTokens.subarray(row0, row0 + n), slot0: P, prefix: P,
      causal: false, pos0: P, posStride: 0, firstLogitRow: 0, logitRows: n, columns: positionTokens });
    lp2.set(part, row0 * L);
    await onChunk?.(lp1, part, row0, n);
  }
  return { lp1, lp2 };
}

/** The backend API (see cpu/marinfold/model.js): `device` is the GPUDevice. */
export async function predictMarinfoldContacts({ store, config, sequence, ensemble = MARINFOLD_DEFAULT_ENSEMBLE,
                                                 seed = 0, rowChunk = 16, onProgress, signal, device,
                                                 name = "sequence", weightPrecision }) {
  if (!device) throw new Error("the WebGPU MarinFold backend needs `device`");
  config = config ?? store.manifest?.marinfold;
  if (!config) throw new Error("no MarinFold config: pass `config` (manifest.marinfold)");
  const residues = marinfoldResidues(sequence);
  checkMarinfoldLength(residues, config);
  const L = residues.length, score = new MarinfoldScore(L), rng = new Mt19937_64(seed);
  const model = await createMarinfoldGpu(device, store, config, {
    weightPrecision,
    onWeights: (loaded, total) => onProgress?.({ phase: "weights", realisation: 0, ensemble, rowsDone: 0, L,
      map: score.average(true), loaded, total }),
  });
  try {
    for (let e = 0; e < ensemble; e += 1) {
      const { ids, positionTokens } = buildMarinfoldPrompt(config, residues, rng);
      let rowsDone = 0;
      await marinfoldReadoutGpu(model, ids, positionTokens, {
        rowChunk, signal,
        onChunk: (lp1, part, row0, n) => {
          if (part !== null) { score.addRows(lp1, part, row0, n); rowsDone = row0 + n; }
          onProgress?.({ phase: part === null ? "prefill" : "rows", realisation: e, ensemble, rowsDone, L,
            map: score.average(true) });
        },
      });
      score.endRealisation();
    }
  } finally {
    model.destroy();
  }
  const final = score.average();
  onProgress?.({ phase: "done", realisation: ensemble - 1, ensemble, rowsDone: L, L, map: final });
  return { L, score: final, json: marinfoldContactsJson(final, L, { name, ensemble }) };
}
