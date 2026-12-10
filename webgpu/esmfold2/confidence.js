/**
 * Synthyra's ESMFold2 confidence head, on the device.
 *
 * 🔴 ITS FOUR BLOCKS ARE THE TRUNK'S BLOCK, SO THEY ARE NOT HERE. They go
 * through `Esmfold2TrunkGpu` - the same class that runs the trunk's 24, at the
 * same widths, with the same tensors under the same names. What this file owns
 * is what surrounds them: the pair the blocks are handed, the single the
 * pooling makes out of their answer, and the two readouts.
 *
 * 🔴 AND THE PAIR-SIZED WORK IS THE ONLY WORK THAT HAD TO COME HERE. A head
 * runs ONCE a fold, not once a sampler step, so the per-token and per-atom
 * arithmetic stays on the host where it is readable: the four small
 * projections of `s_inputs` (tokens x 451), the pLDDT einsum, and both
 * categorical means. What cannot is anything shaped `tokens^2 x 256` - at 300
 * tokens the rank-1 projection alone is 5.9 GFLOP, which is minutes of
 * JavaScript and milliseconds of this.
 *
 * Three kernels, and two of them are general:
 *   pairInit      LayerNorm a pair row, add the two broadcast terms and the
 *                 rank-1 projection, then GATHER the distance embedding.
 *   projectRows   one `[in, out]` matrix over `rows` pair rows. Used for the
 *                 rank-1 projection (256 -> 256), the PAE logits (256 -> 64)
 *                 and the pooling's scalar (256 -> 1).
 *   poolRows      a masked softmax along j and the weighted sum of the row.
 */
import { pipelineCacheForDevice } from "../runtime/pipeline-cache.js";
import { GpuBufferAllocator, settleReleasedMemory } from "../runtime/allocator.js";
import { spillToHost } from "../runtime/host-spill.js";
import { allocatePairSized, rangeOf, segmentBuffers, segmentedRead } from "../runtime/segmented.js";
import { Esmfold2TrunkGpu } from "./trunk.js";
import { createAddShader } from "../runtime/execution.js";
import { categoricalMean, paeAndTmScores } from "../../cpu/esmfold2/confidence.js";
import { chainPairTmScores, chainTmInfo, interfaceTmTerm, perChainTmScores, tokenFrameMask }
  from "../../shared/heads/tm-score.js";
import { layerNorm, linear } from "../../cpu/af3/trunk/pairformer.js";

const GRID_WIDTH = 32_768;
const LANES = 64;

/**
 * LayerNorm the pair, add `rows[i]`, `cols[j]` and `extra[slot]`, then the
 * distance embedding's row.
 *
 * 🔴 THE BUCKET IS A COUNT AGAINST EXPLICIT EDGES AND NOT A DIVISION. Their
 * `(d.unsqueeze(-1) > boundaries).sum(-1)` is arithmetically a uniform bin only
 * because `linspace(2, 52, 127)` happens to be evenly spaced, and deriving a
 * `floor((d - 2) / step)` from that is one off-by-one away from reading the
 * neighbouring row of a 128-row table - which is a confidence that moves a few
 * percent and looks fine. The edges are in the bundle; this compares against
 * them.
 */
export function createPairInitShader({ tokens, channels, edges }) {
  // 🔴 THE SMALL VECTORS TRAVEL IN ONE BUFFER BECAUSE WebGPU PROMISES EIGHT.
  // `maxStorageBuffersPerShaderStage` is 8 at the guaranteed minimum - this
  // A100 offers 16 and would have hidden it - and the first version of this
  // kernel bound ten, so it could not create its pipeline on a conforming
  // device. `npm run test:spec-floor` exists for exactly that class. The scale,
  // the offset, the 127 edges and the rep-atom coordinates are one `constants`
  // array with the offsets baked in below.
  const scaleAt = 0;
  const offsetAt = channels;
  const edgesAt = channels * 2;
  const coordsAt = channels * 2 + edges;
  return `
const TOKENS: u32 = ${tokens}u;
const CHANNELS: u32 = ${channels}u;
const EDGES: u32 = ${edges}u;
const SCALE_AT: u32 = ${scaleAt}u;
const OFFSET_AT: u32 = ${offsetAt}u;
const EDGES_AT: u32 = ${edgesAt}u;
const COORDS_AT: u32 = ${coordsAt}u;
const LANES: u32 = ${LANES}u;
const GRID_WIDTH: u32 = ${GRID_WIDTH}u;
const EPSILON: f32 = 1.0e-5;

@group(0) @binding(0) var<storage, read> pair: array<f32>;
@group(0) @binding(1) var<storage, read> constants: array<f32>;
@group(0) @binding(2) var<storage, read> rows: array<f32>;
@group(0) @binding(3) var<storage, read> cols: array<f32>;
@group(0) @binding(4) var<storage, read> extra: array<f32>;
@group(0) @binding(5) var<storage, read> embedding: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
// 🔴 THE RELATIVE-POSITION ENCODING, WHICH THEIR HEAD TAKES AND THIS ONE DID
// NOT. Their forward norms z and then adds this only when it is not None - an
// optional argument defaulting to None, so omitting it is silent. See
// docs/EF2FAST.md: 13.8 pLDDT and a PAE 2.4x rougher than theirs on one fold.
@group(0) @binding(7) var<storage, read> pairbias: array<f32>;
// (first pair row, pair rows). pair, extra, pairbias and out are bound over just those rows.
@group(0) @binding(8) var<uniform> chunk: vec4<u32>;

var<workgroup> reduce: array<f32, LANES>;
var<workgroup> rowBuf: array<f32, CHANNELS>;

fn total_of(lane: u32, value: f32) -> f32 {
  reduce[lane] = value;
  workgroupBarrier();
  if (lane < 32u) { reduce[lane] += reduce[lane + 32u]; } workgroupBarrier();
  if (lane < 16u) { reduce[lane] += reduce[lane + 16u]; } workgroupBarrier();
  if (lane < 8u) { reduce[lane] += reduce[lane + 8u]; } workgroupBarrier();
  if (lane < 4u) { reduce[lane] += reduce[lane + 4u]; } workgroupBarrier();
  if (lane < 2u) { reduce[lane] += reduce[lane + 2u]; } workgroupBarrier();
  if (lane == 0u) { reduce[lane] += reduce[1]; } workgroupBarrier();
  return reduce[0];
}

@compute @workgroup_size(LANES)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local: vec3<u32>) {
  let chunkRow = group.x + group.y * GRID_WIDTH;
  if (chunkRow >= chunk.y) { return; }
  let row = chunk.x + chunkRow;
  let lane = local.x;
  let i = row / TOKENS;
  let j = row % TOKENS;
  let rowBase = chunkRow * CHANNELS;

  var partial = 0.0;
  for (var c = lane; c < CHANNELS; c += LANES) {
    let pv = pair[rowBase + c];
    rowBuf[c] = pv;
    partial += pv;
  }
  let mean = total_of(lane, partial) / f32(CHANNELS);
  workgroupBarrier();
  var squares = 0.0;
  for (var c = lane; c < CHANNELS; c += LANES) {
    let d = rowBuf[c] - mean;
    squares += d * d;
  }
  let inverse = inverseSqrt(total_of(lane, squares) / f32(CHANNELS) + EPSILON);

  var squared = 0.0;
  for (var axis = 0u; axis < 3u; axis += 1u) {
    let delta = constants[COORDS_AT + i * 3u + axis] - constants[COORDS_AT + j * 3u + axis];
    squared += delta * delta;
  }
  let length = sqrt(squared);
  var bucket = 0u;
  for (var edge = 0u; edge < EDGES; edge += 1u) {
    if (length > constants[EDGES_AT + edge]) { bucket += 1u; }
  }
  let iBase = i * CHANNELS;
  let jBase = j * CHANNELS;
  let bBase = bucket * CHANNELS;

  for (var c = lane; c < CHANNELS; c += LANES) {
    let normed = (rowBuf[c] - mean) * inverse
      * constants[SCALE_AT + c] + constants[OFFSET_AT + c];
    out[rowBase + c] = normed + pairbias[rowBase + c]
      + rows[iBase + c] + cols[jBase + c]
      + extra[rowBase + c] + embedding[bBase + c];
  }
}`;
}

/**
 * `out[i, j, o] = sum_c left[i, c] * right[j, c] * weight[c, o]`.
 *
 * 🔴 THE RANK-1 PRODUCT IS NEVER MATERIALISED. Their line reads
 * `s_to_z_prod_out(in1[:, :, None, :] * in2[:, None, :, :])`, which as written
 * is a `tokens^2 x 256` intermediate - 92 MiB at 300 tokens, on the host, for
 * a tensor every element of which is read exactly once. Contracting it inside
 * the projection costs nothing extra: the two operands are `tokens x 256`.
 */
export function createRankOneProjectShader({ tokens, channels, outChannels }) {
  const stageProd = outChannels % 64 === 0;
  return `
const TOKENS: u32 = ${tokens}u;
const CHANNELS: u32 = ${channels}u;
const OUT: u32 = ${outChannels}u;
const GRID_WIDTH: u32 = ${GRID_WIDTH}u;

@group(0) @binding(0) var<storage, read> left: array<f32>;
@group(0) @binding(1) var<storage, read> right: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
// (first pair row, pair rows); out holds just those rows.
@group(0) @binding(4) var<uniform> chunk: vec4<u32>;
${stageProd ? "var<workgroup> prod: array<f32, CHANNELS>;" : ""}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local: vec3<u32>) {
  let wg = group.x + group.y * GRID_WIDTH;
  let slot = wg * 64u + local.x;
  if (wg * 64u >= chunk.y * OUT) { return; }
  let row = chunk.x + slot / OUT;
  let o = slot % OUT;
  let i = row / TOKENS;
  let j = row % TOKENS;
  let iBase = i * CHANNELS;
  let jBase = j * CHANNELS;
  ${stageProd ? `for (var c = local.x; c < CHANNELS; c += 64u) {
    prod[c] = left[iBase + c] * right[jBase + c];
  }
  workgroupBarrier();` : "if (slot >= chunk.y * OUT) { return; }"}
  var sum = 0.0;
  for (var c = 0u; c < CHANNELS; c += ${channels % 8 === 0 ? 8 : 1}u) {
${Array.from({ length: channels % 8 === 0 ? 8 : 1 }, (_, u) =>
  stageProd
    ? `    sum += prod[c + ${u}u] * weight[(c + ${u}u) * OUT + o];`
    : `    sum += left[iBase + c + ${u}u] * right[jBase + c + ${u}u] * weight[(c + ${u}u) * OUT + o];`).join("\n")}
  }
  out[slot] = sum;
}`;
}

/** `out[row, o] = sum_i in[row, i] * weight[i, o]`, the weight already transposed. */
export function createProjectRowsShader({ rows, inChannels, outChannels, segmentRows = rows }) {
  const segments = Math.ceil(rows / segmentRows);
  const sourceAt = (element) => (segments === 1 ? `source[${element}]` : `source_at(${element})`);
  const stageRow = outChannels % 64 === 0 && inChannels <= 1024;
  const stageWeight = outChannels === 1 && inChannels <= 1024;
  return `
const ROWS: u32 = ${rows}u;
const IN: u32 = ${inChannels}u;
const OUT: u32 = ${outChannels}u;
const GRID_WIDTH: u32 = ${GRID_WIDTH}u;

${segments === 1 ? "@group(0) @binding(0) var<storage, read> source: array<f32>;"
    : segmentedRead("source", { firstBinding: 0, moreBindingsFrom: 3, segments, elementsPerSegment: segmentRows * inChannels })}
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
${stageRow ? "var<workgroup> rowBuf: array<f32, IN>;" : ""}${stageWeight ? "var<workgroup> wBuf: array<f32, IN>;" : ""}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local: vec3<u32>) {
  let wg = group.x + group.y * GRID_WIDTH;
  let slot = wg * 64u + local.x;
  if (wg * 64u >= ROWS * OUT) { return; }
  let row = min(slot / OUT, ROWS - 1u);
  let o = slot % OUT;
  let rBase = row * IN;
  ${stageRow ? `for (var c = local.x; c < IN; c += 64u) {
    rowBuf[c] = ${sourceAt("rBase + c")};
  }
  workgroupBarrier();` : ""}${stageWeight ? `for (var c = local.x; c < IN; c += 64u) {
    wBuf[c] = weight[c];
  }
  workgroupBarrier();` : ""}
  if (slot >= ROWS * OUT) { return; }
  var sum = 0.0;
  for (var c = 0u; c < IN; c += ${inChannels % 8 === 0 ? 8 : 1}u) {
${Array.from({ length: inChannels % 8 === 0 ? 8 : 1 }, (_, u) =>
  stageRow
    ? `    sum += rowBuf[c + ${u}u] * weight[(c + ${u}u) * OUT + o];`
    : stageWeight
      ? `    sum += ${sourceAt(`rBase + c + ${u}u`)} * wBuf[c + ${u}u];`
      : `    sum += ${sourceAt(`rBase + c + ${u}u`)} * weight[(c + ${u}u) * OUT + o];`).join("\n")}
  }
  out[slot] = sum;
}`;
}

/**
 * The per-atom pLDDT logits: each atom reads the weight table of its slot
 * within its token. `table[atom]` is that slot, already clamped to the last
 * table, so this is a plain dot product a thread.
 */
export function createPlddtLogitsShader({ atoms, channels, bins }) {
  return `
const ATOMS: u32 = ${atoms}u;
const CHANNELS: u32 = ${channels}u;
const BINS: u32 = ${bins}u;
const GRID_WIDTH: u32 = ${GRID_WIDTH}u;

@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> table: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let slot = id.x + id.y * GRID_WIDTH * 64u;
  if (slot >= ATOMS * BINS) { return; }
  let atom = slot / BINS;
  let bin = slot % BINS;
  let aBase = atom * CHANNELS;
  let base = table[atom] * CHANNELS * BINS + bin;
  var sum = 0.0;
  for (var c = 0u; c < CHANNELS; c += ${channels % 8 === 0 ? 8 : 1}u) {
${Array.from({ length: channels % 8 === 0 ? 8 : 1 }, (_, u) =>
  `    sum += source[aBase + c + ${u}u] * weight[base + (c + ${u}u) * BINS];`).join("\n")}
  }
  out[slot] = sum;
}`;
}

/**
 * Row-attention pooling: a masked softmax over j, then the weighted sum.
 *
 * 🔴 THE MASK IS A BIAS AND NOT A ZEROED WEIGHT, which is their line: a padded
 * column enters the softmax at -1e9 and leaves at zero, where dropping it from
 * the sum instead would renormalise the row over a different denominator.
 */
export function createPoolShader({ tokens, channels, segmentRows = tokens * tokens }) {
  const segments = Math.ceil(tokens * tokens / segmentRows);
  const pairAt = (element) => (segments === 1 ? `pair[${element}]` : `pair_at(${element})`);
  const stageWeights = tokens <= 2048;
  return `
const TOKENS: u32 = ${tokens}u;
const CHANNELS: u32 = ${channels}u;
const LANES: u32 = ${LANES}u;
const GRID_WIDTH: u32 = ${GRID_WIDTH}u;

${segments === 1 ? "@group(0) @binding(0) var<storage, read> pair: array<f32>;"
    : segmentedRead("pair", { firstBinding: 0, moreBindingsFrom: 4, segments, elementsPerSegment: segmentRows * channels })}
@group(0) @binding(1) var<storage, read> scores: array<f32>;
@group(0) @binding(2) var<storage, read> mask: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> reduce: array<f32, LANES>;
${stageWeights ? `var<workgroup> weights: array<f32, TOKENS>;` : ""}

fn largest_of(lane: u32, value: f32) -> f32 {
  reduce[lane] = value;
  workgroupBarrier();
  if (lane < 32u) { reduce[lane] = max(reduce[lane], reduce[lane + 32u]); } workgroupBarrier();
  if (lane < 16u) { reduce[lane] = max(reduce[lane], reduce[lane + 16u]); } workgroupBarrier();
  if (lane < 8u) { reduce[lane] = max(reduce[lane], reduce[lane + 8u]); } workgroupBarrier();
  if (lane == 0u) {
    let m0 = max(max(reduce[0], reduce[4]), max(reduce[2], reduce[6]));
    let m1 = max(max(reduce[1], reduce[5]), max(reduce[3], reduce[7]));
    reduce[lane] = max(m0, m1);
  }
  workgroupBarrier();
  return reduce[0];
}

fn total_of(lane: u32, value: f32) -> f32 {
  reduce[lane] = value;
  workgroupBarrier();
  if (lane < 32u) { reduce[lane] += reduce[lane + 32u]; } workgroupBarrier();
  if (lane < 16u) { reduce[lane] += reduce[lane + 16u]; } workgroupBarrier();
  if (lane < 8u) { reduce[lane] += reduce[lane + 8u]; } workgroupBarrier();
  if (lane < 4u) { reduce[lane] += reduce[lane + 4u]; } workgroupBarrier();
  if (lane < 2u) { reduce[lane] += reduce[lane + 2u]; } workgroupBarrier();
  if (lane == 0u) { reduce[lane] += reduce[1]; } workgroupBarrier();
  return reduce[0];
}

fn biased(i: u32, j: u32) -> f32 {
  if (mask[j] > 0.5) { return scores[i * TOKENS + j]; }
  return -1.0e9;
}

@compute @workgroup_size(LANES)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local: vec3<u32>) {
  let i = group.x + group.y * GRID_WIDTH;
  if (i >= TOKENS) { return; }
  let lane = local.x;

  var top = -3.4e38;
  for (var j = lane; j < TOKENS; j += LANES) { top = max(top, biased(i, j)); }
  let peak = largest_of(lane, top);
  workgroupBarrier();
  var partial = 0.0;
  for (var j = lane; j < TOKENS; j += LANES) {
    let w = exp(biased(i, j) - peak);
    ${stageWeights ? "weights[j] = w;" : ""}
    partial += w;
  }
  let denominator = total_of(lane, partial);
  workgroupBarrier();
  let pairRow = i * TOKENS * CHANNELS;

${channels === 4 * LANES ? `  var sum0 = 0.0;
  var sum1 = 0.0;
  var sum2 = 0.0;
  var sum3 = 0.0;
  for (var j = 0u; j < TOKENS; j += 1u) {
    let w = ${stageWeights ? "weights[j]" : "exp(biased(i, j) - peak)"};
    let base = pairRow + j * CHANNELS + lane;
    sum0 += w * ${pairAt("base")};
    sum1 += w * ${pairAt(`base + ${LANES}u`)};
    sum2 += w * ${pairAt(`base + ${LANES * 2}u`)};
    sum3 += w * ${pairAt(`base + ${LANES * 3}u`)};
  }
  let outBase = i * CHANNELS + lane;
  out[outBase] = sum0 / denominator;
  out[outBase + ${LANES}u] = sum1 / denominator;
  out[outBase + ${LANES * 2}u] = sum2 / denominator;
  out[outBase + ${LANES * 3}u] = sum3 / denominator;` : `  for (var c = lane; c < CHANNELS; c += LANES) {
    var sum = 0.0;
    for (var j = 0u; j < TOKENS; j += 1u) {
      sum += ${stageWeights ? "weights[j]" : "exp(biased(i, j) - peak)"} * ${pairAt("pairRow + j * CHANNELS + c")};
    }
    out[i * CHANNELS + c] = sum / denominator;
  }`}
}`;
}

const storage = () => GPUBufferUsage.STORAGE;

/** Pair rows of the head's init at a time: 8 MiB at its 256 channels. */
const CONFIDENCE_CHUNK = 8192;

/**
 * The pair the confidence blocks are handed, and the single their answer makes.
 *
 * Returns the finished pair (after the blocks, which the caller runs) is NOT
 * this function's job: it returns the INITIAL pair, so the caller can hand it
 * to `Esmfold2TrunkGpu` and hand the result back for the readouts.
 */
export async function esmfold2ConfidencePairInit(device, input, weights, options = {}) {
  const { tokens } = input;
  const channels = weights.pairChannels;
  const pairs = tokens * tokens;
  const pipelines = pipelineCacheForDevice(device);
  const allocator = options.allocator ?? new GpuBufferAllocator(device);
  const allocations = [];
  const keep = (a) => { allocations.push(a); return a; };
  try {
    // Asked for together, so they compile in parallel; see settleAll.
    const [project, init, sToZShader] = await Promise.all([
      pipelines.get(`ef2-conf-rank1:${tokens}:${channels}:${channels}`,
        createRankOneProjectShader({ tokens, channels, outChannels: channels })),
      pipelines.get(`ef2-conf-pair-init:${tokens}:${channels}:${weights.boundaries.length}`,
        createPairInitShader({ tokens, channels, edges: weights.boundaries.length })),
      input.normed === undefined ? undefined : pipelines.get(
        `ef2-conf-project:${tokens}:${weights.singleInputs}:${channels}`,
        createProjectRowsShader({ rows: tokens, inChannels: weights.singleInputs, outChannels: channels })),
    ]);

    // 🔴 THE FOUR s -> z PROJECTIONS ON THE DEVICE when the fold hands over the
    // normalised single inputs. They were four JavaScript matmuls - `tokens x
    // 451 -> 256` each, ~180 ms at 255 tokens with the GPU idle - uploaded
    // here straight after. Same weights, same k order, accumulated in f32
    // where JavaScript accumulated in f64.
    const projected4 = input.normed === undefined ? undefined : (() => {
      const source = keep(allocator.upload("ef2-conf.s-inputs-normed", input.normed, storage()));
      const outputs = { source, dispatches: [] };
      for (const [name, matrix] of [["rows", weights.sToZ], ["cols", weights.sToZTranspose],
                                    ["left", weights.sToZProdIn1], ["right", weights.sToZProdIn2]]) {
        outputs[name] = keep(allocator.allocate(`ef2-conf.${name}`, tokens * channels * 4, storage()));
        outputs.dispatches.push(device.createBindGroup({
          layout: sToZShader.getBindGroupLayout(0),
          entries: [source, keep(allocator.upload(`ef2-conf.w-${name}`, matrix, storage())),
                    outputs[name]].map((allocation, binding) => ({
            binding, resource: { buffer: allocation.buffer } })),
        }));
      }
      return outputs;
    })();
    const left = projected4?.left ?? keep(allocator.upload("ef2-conf.left", input.left, storage()));
    const right = projected4?.right ?? keep(allocator.upload("ef2-conf.right", input.right, storage()));
    // A chunk of pair rows at a time: `projected`, the pair and the bias are read once each, a row at a time, so the only
    // pair-sized tensor this holds of its own is `out`. Their rows go past in small buffers where the caller can make
    // them that way: `pairSpill` for a pair held on the host, `fillPairBias` for a bias built on demand.
    const chunkRows = Math.min(CONFIDENCE_CHUNK, pairs);
    const projected = keep(allocator.allocate("ef2-conf.projected", chunkRows * channels * 4, storage()));
    const chunk = keep(allocator.allocate("ef2-conf.chunk", 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST));
    // 🔴 THE CALLER'S BUFFER WHEN IT HAS ONE. In a real fold the trunk's pair
    // never leaves the device - `fold.js` holds it as an allocation - so
    // uploading a host copy would be a readback and an upload of
    // `tokens^2 x 256` for a tensor already sitting where it is needed. The
    // checker passes a Float32Array because its pair comes out of a dump.
    const pairWhole = input.pairBuffer !== undefined ? { buffer: input.pairBuffer }
      : input.pairSpill !== undefined ? undefined
        : keep(allocator.upload("ef2-conf.pair", input.pair, storage()));
    const pairChunk = pairWhole !== undefined ? undefined
      : keep(allocator.allocate("ef2-conf.pair", chunkRows * channels * 4, storage() | GPUBufferUsage.COPY_DST));
    const out = keep(allocatePairSized(allocator, "ef2-conf.init", pairs, channels * 4,
                                       storage() | GPUBufferUsage.COPY_SRC, input.segmentRows ?? pairs));
    const up = (name, values) => keep(allocator.upload(`ef2-conf.${name}`, values, storage()));
    const bind = (pipeline, buffers) => device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: buffers.map((allocation, binding) => ({
        binding,
        resource: allocation.byteOffset === undefined ? { buffer: allocation.buffer }
          : { buffer: allocation.buffer, offset: allocation.byteOffset, size: allocation.byteSize },
      })),
    });

    const constants = new Float32Array(channels * 2 + weights.boundaries.length + tokens * 3);
    constants.set(weights.zNormScale, 0);
    constants.set(weights.zNormOffset, channels);
    constants.set(weights.boundaries, channels * 2);
    constants.set(input.repCoordinates, channels * 2 + weights.boundaries.length);
    // 🔴 `pairBias` IS REQUIRED, NOT OPTIONAL. Their head takes it as a keyword
    // that defaults to None and adds it only when it is not None, so a caller
    // that forgets it gets a quietly worse answer and no error - which is
    // exactly what happened here. A zero buffer would reproduce that silence,
    // so this refuses instead.
    if (input.pairBias === undefined && input.pairBiasBuffer === undefined && input.fillPairBias === undefined) {
      throw new Error("ef2 confidence: pairBias is required (see docs/EF2FAST.md)");
    }
    const biasWhole = input.pairBiasBuffer !== undefined ? { buffer: input.pairBiasBuffer }
      : input.fillPairBias !== undefined ? undefined : up("pairbias", input.pairBias);
    const biasChunk = biasWhole !== undefined ? undefined
      : keep(allocator.allocate("ef2-conf.pairbias", chunkRows * channels * 4, storage()));
    const prodOut = up("prodOut", weights.sToZProdOut);
    const constantsBuffer = up("constants", constants);
    const rowsBuffer = projected4?.rows ?? up("rows", input.rows);
    const colsBuffer = projected4?.cols ?? up("cols", input.cols);
    const embedding = up("embedding", weights.distanceEmbedding);
    const rowsOf = (allocation, start, rows) => rangeOf(allocation, start * channels * 4, rows * channels * 4);

    device.pushErrorScope("validation");
    if (projected4 !== undefined) {
      const encoder = device.createCommandEncoder({ label: "ef2-confidence-s-to-z" });
      const sPass = encoder.beginComputePass({ label: "ef2-conf.s-to-z" });
      sPass.setPipeline(sToZShader);
      const groups = Math.ceil(tokens * channels / 64);
      for (const bindGroup of projected4.dispatches) {
        sPass.setBindGroup(0, bindGroup);
        sPass.dispatchWorkgroups(Math.min(groups, GRID_WIDTH), Math.ceil(groups / GRID_WIDTH));
      }
      sPass.end();
      device.queue.submit([encoder.finish()]);
    }
    for (let start = 0; start < pairs; start += chunkRows) {
      const rows = Math.min(chunkRows, pairs - start);
      device.queue.writeBuffer(chunk.buffer, 0, Uint32Array.of(start, rows, 0, 0));
      if (input.pairSpill !== undefined) {
        input.pairSpill.writeTo(device, pairChunk.buffer, 0, start * channels * 4, rows * channels * 4);
      }
      // eslint-disable-next-line no-await-in-loop
      if (biasChunk !== undefined) await input.fillPairBias(start, rows, biasChunk);
      const encoder = device.createCommandEncoder({ label: "ef2-confidence-pair-init" });
      let pass = encoder.beginComputePass({ label: "ef2-conf.project" });
      pass.setPipeline(project);
      pass.setBindGroup(0, bind(project, [left, right, prodOut, projected, chunk]));
      const cells = rows * channels;
      pass.dispatchWorkgroups(Math.min(Math.ceil(cells / 64), GRID_WIDTH),
                              Math.ceil(Math.ceil(cells / 64) / GRID_WIDTH));
      pass.end();
      pass = encoder.beginComputePass({ label: "ef2-conf.init" });
      pass.setPipeline(init);
      pass.setBindGroup(0, bind(init, [
        pairWhole !== undefined ? rowsOf(pairWhole, start, rows) : pairChunk,
        constantsBuffer, rowsBuffer, colsBuffer, projected, embedding,
        rowsOf(out, start, rows),
        biasWhole !== undefined ? rowsOf(biasWhole, start, rows) : biasChunk,
        chunk]));
      pass.dispatchWorkgroups(Math.min(rows, GRID_WIDTH), Math.ceil(rows / GRID_WIDTH));
      pass.end();
      device.queue.submit([encoder.finish()]);
      // Bounded, so the host's writes above do not pile up as staging memory.
      // eslint-disable-next-line no-await-in-loop
      if ((start / chunkRows) % 16 === 15) await device.queue.onSubmittedWorkDone();
    }
    // 🔴 ON THE DEVICE WHEN THE FOLD ASKS, because its only reader is the
    // block stack - which took it back as a host array to upload again.
    if (options.keepOnDevice === true) {
      const error = await device.popErrorScope();
      if (error !== null) throw new Error(`WebGPU validation failed: ${error.message}`);
      allocations.splice(allocations.indexOf(out), 1);
      return out;
    }
    const readback = keep(allocator.allocate("ef2-conf.rb-init", pairs * channels * 4,
                                             GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST));
    const encoder = device.createCommandEncoder({ label: "ef2-confidence-init-readback" });
    encoder.copyBufferToBuffer(out.buffer, 0, readback.buffer, 0, pairs * channels * 4);
    device.queue.submit([encoder.finish()]);
    const error = await device.popErrorScope();
    if (error !== null) throw new Error(`WebGPU validation failed: ${error.message}`);
    await readback.buffer.mapAsync(GPUMapMode.READ);
    const copy = new Float32Array(readback.buffer.getMappedRange().slice(0));
    readback.buffer.unmap();
    return copy;
  } finally {
    for (let index = allocations.length - 1; index >= 0; index -= 1) allocations[index].release();
  }
}

/** The pooled single and the PAE logits, off the blocks' finished pair. */
export async function esmfold2ConfidenceReadouts(device, input, weights, options = {}) {
  const { tokens } = input;
  const channels = weights.pairChannels;
  const single = weights.singleChannels;
  const paeBins = weights.paeBins;
  const pairs = tokens * tokens;
  const pipelines = pipelineCacheForDevice(device);
  const allocator = options.allocator ?? new GpuBufferAllocator(device);
  const allocations = [];
  const keep = (a) => { allocations.push(a); return a; };
  try {
    // These read the pair across rows, so they take every segment of one that is several buffers.
    const segmentRows = input.pairAllocation?.segmentRows ?? pairs;
    const [scoreProject, paeProject, outProject, pool] = await Promise.all([
      pipelines.get(`ef2-conf-project:${pairs}:${channels}:1:${segmentRows}`,
        createProjectRowsShader({ rows: pairs, inChannels: channels, outChannels: 1, segmentRows })),
      pipelines.get(`ef2-conf-project:${pairs}:${channels}:${paeBins}:${segmentRows}`,
        createProjectRowsShader({ rows: pairs, inChannels: channels, outChannels: paeBins, segmentRows })),
      pipelines.get(`ef2-conf-project:${tokens}:${channels}:${single}`,
        createProjectRowsShader({ rows: tokens, inChannels: channels, outChannels: single })),
      pipelines.get(`ef2-conf-pool:${tokens}:${channels}:${segmentRows}`,
        createPoolShader({ tokens, channels, segmentRows })),
    ]);

    const up = (name, values) => keep(allocator.upload(`ef2-conf.${name}`, values, storage()));
    const pair = input.pairAllocation ?? (input.pairBuffer !== undefined ? { buffer: input.pairBuffer }
      : up("finished", input.pair));
    const pairRest = pair.segments === undefined ? [] : segmentBuffers(pair).slice(1);
    const pairFirst = pair.segments === undefined ? pair : { buffer: pair.segments[0].buffer };
    const scores = keep(allocator.allocate("ef2-conf.scores", pairs * 4, storage()));
    const pooled = keep(allocator.allocate("ef2-conf.pooled", tokens * channels * 4, storage()));
    const singleOut = keep(allocator.allocate("ef2-conf.single", tokens * single * 4,
                                              storage() | GPUBufferUsage.COPY_SRC));
    const paeOut = keep(allocator.allocate("ef2-conf.pae", pairs * paeBins * 4,
                                           storage() | GPUBufferUsage.COPY_SRC));
    const bind = (pipeline, buffers) => device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: buffers.map((allocation, binding) => ({
        binding, resource: { buffer: allocation.buffer },
      })),
    });
    const rowsOf = (cells) => {
      const groups = Math.ceil(cells / 64);
      return [Math.min(groups, GRID_WIDTH), Math.ceil(groups / GRID_WIDTH)];
    };

    device.pushErrorScope("validation");
    const encoder = device.createCommandEncoder({ label: "ef2-confidence-readouts" });
    const pass = encoder.beginComputePass({ label: "ef2-confidence-readouts" });
    pass.setPipeline(scoreProject);
    pass.setBindGroup(0, bind(scoreProject,
      [pairFirst, up("poolAttn", weights.poolingAttention), scores, ...pairRest]));
    pass.dispatchWorkgroups(...rowsOf(pairs));
    pass.setPipeline(pool);
    pass.setBindGroup(0, bind(pool, [pairFirst, scores, up("mask", input.tokenMask), pooled, ...pairRest]));
    pass.dispatchWorkgroups(Math.min(tokens, GRID_WIDTH), Math.ceil(tokens / GRID_WIDTH));
    pass.setPipeline(outProject);
    pass.setBindGroup(0, bind(outProject,
      [pooled, up("poolOut", weights.poolingOutput), singleOut]));
    pass.dispatchWorkgroups(...rowsOf(tokens * single));
    pass.setPipeline(paeProject);
    pass.setBindGroup(0, bind(paeProject, [pairFirst, up("paeWeight", weights.pae), paeOut, ...pairRest]));
    pass.dispatchWorkgroups(...rowsOf(pairs * paeBins));
    pass.end();

    const readSingle = keep(allocator.allocate("ef2-conf.rb-single", tokens * single * 4,
      GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST));
    const readPae = keep(allocator.allocate("ef2-conf.rb-pae", pairs * paeBins * 4,
      GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST));
    encoder.copyBufferToBuffer(singleOut.buffer, 0, readSingle.buffer, 0, tokens * single * 4);
    encoder.copyBufferToBuffer(paeOut.buffer, 0, readPae.buffer, 0, pairs * paeBins * 4);
    device.queue.submit([encoder.finish()]);
    const error = await device.popErrorScope();
    if (error !== null) throw new Error(`WebGPU validation failed: ${error.message}`);
    const read = async (allocation) => {
      await allocation.buffer.mapAsync(GPUMapMode.READ);
      const copy = new Float32Array(allocation.buffer.getMappedRange().slice(0));
      allocation.buffer.unmap();
      return copy;
    };
    return { single: await read(readSingle), paeLogits: await read(readPae) };
  } finally {
    for (let index = allocations.length - 1; index >= 0; index -= 1) allocations[index].release();
  }
}

/**
 * The whole head for a fold: pair in, confidence out.
 *
 * 🔴 THE PER-TOKEN AND PER-ATOM HALVES STAY ON THE HOST ON PURPOSE. A head
 * runs once a fold, not once a sampler step, and the four projections of
 * `s_inputs` are `tokens x 451`, the pLDDT einsum `atoms x 384 x 50` and both
 * categorical means are elementwise - tens of milliseconds where the pair-shaped
 * work is seconds. What had to move is everything shaped `tokens^2 x 256`.
 */
export async function esmfold2ConfidenceFold(device, input, weights, options = {}) {
  const { tokens, atoms } = input;
  const dPair = weights.pairChannels;
  const dSingle = weights.singleChannels;
  const dInputs = weights.singleInputs;
  const allocator = options.allocator ?? new GpuBufferAllocator(device);

  const normed = layerNorm(input.sInputs, tokens, dInputs,
                           weights.sInputsNormScale, weights.sInputsNormOffset);
  // The four s -> z projections run on the device, inside the pair init.
  const repCoordinates = new Float32Array(tokens * 3);
  for (let token = 0; token < tokens; token += 1) {
    for (let axis = 0; axis < 3; axis += 1) {
      repCoordinates[token * 3 + axis] = input.coordinates[input.repAtom[token] * 3 + axis];
    }
  }

  const initial = await esmfold2ConfidencePairInit(device, {
    tokens, pair: input.pair, pairBuffer: input.pairBuffer, pairSpill: input.pairSpill, segmentRows: input.segmentRows,
    normed, repCoordinates, pairBias: input.pairBias, pairBiasBuffer: input.pairBiasBuffer,
    fillPairBias: input.fillPairBias,
  }, weights, { allocator, keepOnDevice: true });
  // 🔴 THE HEAD'S TWO PAIR-SIZED INPUTS ARE DEAD ONCE THE PAIR INIT HAS BEEN
  // SUBMITTED: the blocks run on its output. Handing them back here rather than
  // after the head takes 2 x tokens^2 x 256 floats off the fold's peak, which is
  // this head's block stack - 492 MiB at 502 tokens. Submitted work keeps what
  // it binds.
  input.releaseInputs?.();

  // 🔴 PAIR INIT -> BLOCKS -> READOUTS ON THE DEVICE. Each stage handed the
  // next a host array: the initial pair read back, copied and uploaded to the
  // blocks, their output read back and copied, the residual added on the host,
  // and the sum uploaded to the readouts - ~0.9 s of a ~1.5 s head at 255
  // tokens, around ~0.1 s of block arithmetic. The same kernels and the same
  // f32 add, now on the device.
  const pairMask = new Float32Array(tokens * tokens);
  for (let i = 0; i < tokens; i += 1) {
    for (let j = 0; j < tokens; j += 1) {
      pairMask[i * tokens + j] = input.tokenMask[i] * input.tokenMask[j];
    }
  }
  const elements = tokens * tokens * dPair;
  // See confidence.js: their line adds the stack's input a second
  // time - `pair = pair + folding_trunk(pair)` - so the blocks run on a COPY
  // of the initial pair and the initial pair is added back. Where the card is
  // tight the copy is the one on the host, read back once and added back a chunk
  // of rows at a time, and the blocks run in place.
  const initialSpill = input.spillInitial !== true ? undefined
    : await spillToHost(device, allocator, initial, elements * 4, "ef2-conf.init");
  if (initialSpill !== undefined) await settleReleasedMemory(device);
  const stackPair = initialSpill !== undefined ? initial
    : allocator.allocate("ef2-conf.stack-pair", elements * 4,
                         GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
  let readouts;
  try {
    if (initialSpill === undefined) {
      const copy = device.createCommandEncoder({ label: "ef2-conf.stack-copy" });
      copy.copyBufferToBuffer(initial.buffer, 0, stackPair.buffer, 0, elements * 4);
      device.queue.submit([copy.finish()]);
    }
    await new Esmfold2TrunkGpu(device, { allocator, sequentialTriangle: true }).run(
      { buffer: stackPair, pairMask }, weights.blocks,
      { n: tokens, channels: dPair, readback: false, ...input.trunk });
    device.pushErrorScope("validation");
    if (initialSpill === undefined) {
      const add = await pipelineCacheForDevice(device).get(`ef2-conf-add:${elements}`,
                                                           createAddShader(elements));
      const encoder = device.createCommandEncoder({ label: "ef2-conf.residual" });
      const pass = encoder.beginComputePass({ label: "ef2-conf.residual" });
      pass.setPipeline(add);
      pass.setBindGroup(0, device.createBindGroup({
        layout: add.getBindGroupLayout(0),
        entries: [stackPair, initial].map((allocation, binding) => ({
          binding, resource: { buffer: allocation.buffer } })),
      }));
      const groups = Math.ceil(elements / 64);
      pass.dispatchWorkgroups(Math.min(groups, GRID_WIDTH), Math.ceil(groups / GRID_WIDTH));
      pass.end();
      device.queue.submit([encoder.finish()]);
    } else {
      const chunkRows = Math.min(CONFIDENCE_CHUNK, tokens * tokens);
      const held = allocator.allocate("ef2-conf.initial-chunk", chunkRows * dPair * 4,
                                      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      try {
        for (let start = 0; start < tokens * tokens; start += chunkRows) {
          const rows = Math.min(chunkRows, tokens * tokens - start);
          // eslint-disable-next-line no-await-in-loop
          const add = await pipelineCacheForDevice(device).get(`ef2-conf-add:${rows * dPair}`,
                                                               createAddShader(rows * dPair));
          initialSpill.writeTo(device, held.buffer, 0, start * dPair * 4, rows * dPair * 4);
          const encoder = device.createCommandEncoder({ label: "ef2-conf.residual" });
          const pass = encoder.beginComputePass({ label: "ef2-conf.residual" });
          pass.setPipeline(add);
          pass.setBindGroup(0, device.createBindGroup({
            layout: add.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: (({ buffer, byteOffset, byteSize }) => ({ buffer, offset: byteOffset, size: byteSize }))(
                rangeOf(stackPair, start * dPair * 4, rows * dPair * 4)) },
              { binding: 1, resource: { buffer: held.buffer, offset: 0, size: rows * dPair * 4 } },
            ],
          }));
          const groups = Math.ceil(rows * dPair / 64);
          pass.dispatchWorkgroups(Math.min(groups, GRID_WIDTH), Math.ceil(groups / GRID_WIDTH));
          pass.end();
          device.queue.submit([encoder.finish()]);
          // eslint-disable-next-line no-await-in-loop
          if ((start / chunkRows) % 16 === 15) await device.queue.onSubmittedWorkDone();
        }
        await device.queue.onSubmittedWorkDone();
      } finally {
        held.release();
      }
    }
    const error = await device.popErrorScope();
    if (error !== null) throw new Error(`WebGPU validation failed: ${error.message}`);
    readouts = await esmfold2ConfidenceReadouts(device, {
      tokens, pairAllocation: stackPair, tokenMask: input.tokenMask,
    }, weights, { allocator });
  } finally {
    if (stackPair !== initial) stackPair.release();
    initial.release();
  }

  const slots = weights.maxAtomsPerToken;
  const bins = weights.plddtBins;
  const normedSingle = layerNorm(readouts.single, tokens, dSingle,
                                 weights.plddtNormScale, weights.plddtNormOffset);
  const normedAtoms = new Float32Array(atoms * dSingle);
  for (let atom = 0; atom < atoms; atom += 1) {
    const from = input.atomToToken[atom] * dSingle;
    normedAtoms.set(normedSingle.subarray(from, from + dSingle), atom * dSingle);
  }
  // 🔴 ON THE DEVICE: `atoms x 384 x 50` multiply-adds were a JavaScript
  // triple loop, ~88 ms at 255 tokens. The slot each atom reads its table from
  // is decided here exactly as that loop decided it.
  const table = new Uint32Array(atoms);
  let slot = 0;
  for (let atom = 0; atom < atoms; atom += 1) {
    if (atom > 0 && input.atomToToken[atom] !== input.atomToToken[atom - 1]) slot = 0;
    table[atom] = Math.min(slot, slots - 1);
    slot += 1;
  }
  const plddtLogits = await (async () => {
    const shader = await pipelineCacheForDevice(device).get(
      `ef2-conf-plddt:${atoms}:${dSingle}:${bins}`,
      createPlddtLogitsShader({ atoms, channels: dSingle, bins }));
    const held = [
      allocator.upload("ef2-conf.plddt-source", normedAtoms, storage()),
      allocator.upload("ef2-conf.plddt-weight", weights.plddtWeight, storage()),
      allocator.upload("ef2-conf.plddt-table", table, storage()),
      allocator.allocate("ef2-conf.plddt-logits", atoms * bins * 4,
                         storage() | GPUBufferUsage.COPY_SRC),
      allocator.allocate("ef2-conf.plddt-readback", atoms * bins * 4,
                         GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST),
    ];
    try {
      const [source, weight, tableBuffer, out, readback] = held;
      device.pushErrorScope("validation");
      const encoder = device.createCommandEncoder({ label: "ef2-conf.plddt" });
      const pass = encoder.beginComputePass({ label: "ef2-conf.plddt" });
      pass.setPipeline(shader);
      pass.setBindGroup(0, device.createBindGroup({
        layout: shader.getBindGroupLayout(0),
        entries: [source, weight, tableBuffer, out].map((allocation, binding) => ({
          binding, resource: { buffer: allocation.buffer } })),
      }));
      const groups = Math.ceil(atoms * bins / 64);
      pass.dispatchWorkgroups(Math.min(groups, GRID_WIDTH), Math.ceil(groups / GRID_WIDTH));
      pass.end();
      encoder.copyBufferToBuffer(out.buffer, 0, readback.buffer, 0, atoms * bins * 4);
      device.queue.submit([encoder.finish()]);
      const error = await device.popErrorScope();
      if (error !== null) throw new Error(`WebGPU validation failed: ${error.message}`);
      await readback.buffer.mapAsync(GPUMapMode.READ);
      const copy = new Float32Array(readback.buffer.getMappedRange().slice(0));
      readback.buffer.unmap();
      return copy;
    } finally {
      for (const allocation of held) allocation.release();
    }
  })();
  const plddtPerAtom = categoricalMean(plddtLogits, atoms, bins, 0, 1);
  const sum = new Float32Array(tokens);
  const count = new Float32Array(tokens);
  for (let atom = 0; atom < atoms; atom += 1) {
    const token = input.atomToToken[atom];
    sum[token] += plddtPerAtom[atom] * input.atomMask[atom];
    count[token] += input.atomMask[atom];
  }
  const plddt = new Float32Array(tokens);
  for (let token = 0; token < tokens; token += 1) plddt[token] = sum[token] / Math.max(count[token], 1e-6);
  const plddtCa = new Float32Array(tokens);
  for (let token = 0; token < tokens; token += 1) plddtCa[token] = plddtPerAtom[input.repAtom[token]];
  let weighted = 0;
  let total = 0;
  for (let atom = 0; atom < atoms; atom += 1) {
    weighted += plddtPerAtom[atom] * input.atomMask[atom];
    total += input.atomMask[atom];
  }
  const asymId = input.asymId ?? new Int32Array(tokens);
  // One softmax a pair, for both - see paeAndTmScores.
  const tm = paeAndTmScores(readouts.paeLogits, input.tokenMask, asymId, tokens, weights.paeBins);
  const pae = tm.pae;
  return { plddt, plddtPerAtom, plddtCa, complexPlddt: weighted / (total + 1e-8),
           pae, paeLogits: readouts.paeLogits, single: readouts.single,
           ptm: tm.ptm, iptm: tm.iptm,
           ...esmfold2ChainScores(readouts.paeLogits, tokens, weights.paeBins, asymId, input, tm.ptm) };
}

/**
 * The chain-level scores as AlphaFold 3 defines them - the names the archive writes are AF3's, so the
 * meaning is (shared/heads/tm-score.js; cuda/cpp/featurise/ptm.h is every native port's, cuda/ef2's
 * included): chain_pair_iptm off AF3's INTERFACE term, d0 from the pair's own chains, anchored on the
 * tokens with frames; chain_ptm its diagonal; chain_iptm the mean of a chain's pairs. ESM's own
 * reference has none of these (its pair_chains_iptm is directional, on the global term), and pTM /
 * ipTM above stay ESMFold2's. Reported by Yeqing Lin: on the global term a short binder read ~0.10 high.
 *
 * One chain needs none of it: its interface d0 is every token's and its tokens are all polymer, so its
 * chain pTM IS the pTM - which also spares a host pass over every pair's logits.
 */
export function esmfold2ChainScores(paeLogits, tokens, bins, asymId, input, ptm) {
  const live = input.tokenMask;
  const ids = [...new Set(Array.from(asymId).filter((id, token) => live[token] > 0.5))].sort((a, b) => a - b);
  if (ids.length === 1) {
    return { chainPtm: { [ids[0]]: ptm }, chainIptm: {}, chainPairIptm: {} };
  }
  for (const field of ["molType", "residueIndex", "refPos", "atomToToken", "atomMask"]) {
    if (input[field] === undefined) throw new Error(`ESMFold2's chain-level scores need input.${field} (the frames' rule)`);
  }
  const width = 32 / bins;
  const centres = Float32Array.from({ length: bins }, (unused, bin) => width * (bin + 0.5));
  const tmInterface = interfaceTmTerm(paeLogits, tokens, chainTmInfo(asymId, live, centres));
  // a NONPOLYMER token (ESM's mol_type 3) is one atom: its reference position is the frame rule's
  const isLigand = Int32Array.from(input.molType, (kind) => (kind === 3 ? 1 : 0));
  const refPos = new Float32Array(tokens * 3);
  const refMask = new Float32Array(tokens);
  for (let atom = 0; atom < input.atomToToken.length; atom += 1) {
    const token = input.atomToToken[atom];
    if (refMask[token] > 0 || !(input.atomMask[atom] > 0)) continue;
    refPos.set(input.refPos.subarray(atom * 3, atom * 3 + 3), token * 3);
    refMask[token] = 1;
  }
  const frame = tokenFrameMask({ tokens, dense: 1, isLigand, asymId,
    residueIndex: input.residueIndex, refPos, refMask });
  const perChain = perChainTmScores(tmInterface, tokens, asymId, live, frame);
  return {
    chainPairIptm: Object.fromEntries(chainPairTmScores(tmInterface, tokens, asymId, live, frame).scores),
    chainPtm: Object.fromEntries(perChain.chainPtm),
    chainIptm: Object.fromEntries(perChain.chainIptm),
    tokenFrame: frame,
  };
}
