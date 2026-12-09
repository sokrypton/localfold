/**
 * AF3's atom decoder: token features back down to a position update per atom.
 *
 *     act = broadcast(project(tokenAct)) + encoder's skip connection, masked
 *     3 x cross-attention block, the same module the encoder runs
 *     -> LayerNorm -> project to 3 -> back to the token-atom layout
 *
 * 🔴 IT READS THE ENCODER'S PAIR CONDITIONING BUT HAS ITS OWN PAIR LAYERNORM
 * AND PROJECTION. The atom geometry did not change between encoder and decoder,
 * so the expensive part - the reference-conformer offsets, the trunk pair, the
 * three-layer MLP - is not recomputed; only the head biases are. Recomputing
 * the pair here would agree numerically and cost the most expensive pass in the
 * atom stack twice.
 *
 * 🔴 THE TOKEN FEATURES ARE BROADCAST TO EVERY ATOM SLOT OF A TOKEN, including
 * padded ones, and the mask is applied after the skip connection is added
 * rather than before the broadcast.
 *
 * The blocks are webgpu/af3/diffusion/atom-encoder.js's, with the decoder's weights.
 */
import { GpuBufferAllocator } from "../../runtime/allocator.js";
import { deviceTuning, shapedKnob } from "../../runtime/device-profile.js";
import { pipelineCacheForDevice } from "../../runtime/pipeline-cache.js";
import { residentWeightBuffer } from "../../runtime/resident.js";
import { noteAllocation, noteDestroy } from "../../runtime/device-memory.js";
import {
  derivedWorkgroupTarget, createAtomBlockShaders, createAtomCommon, packAtomBlockWeights, packCached,
  blockHasUpGate, blockHasKqNorm, blockHasShift,
} from "./atom-encoder.js";

/** Which labels in a caller's `staticCache` already hold their contents. */
const STATIC_UPLOADS = new WeakMap();

const GRID_WIDTH = 32_768;

const PAIR_ORDER = [
  "pairInputLayerNormScale", "pairLogitsProjection",
  "projectTokenFeaturesForBroadcast",
  // ...and its offset, zeros where the bundle carries none; see PAIR_ORDER in
  // atom-encoder.js.
  "atomFeaturesLayerNormScale", "atomFeaturesLayerNormOffset",
  "atomFeaturesToPositionUpdate",
];

export function packDecoderPairWeights(weights) {
  const offsets = {};
  let total = 0;
  let source = weights;
  for (const name of PAIR_ORDER) {
    if (source[name] == null && name === "atomFeaturesLayerNormOffset") {
      source = { ...source,
                 [name]: new Float32Array(source.atomFeaturesLayerNormScale.length) };
    }
    if (source[name] === undefined) throw new Error(`atom decoder missing ${name}`);
    offsets[name] = total;
    total += source[name].length;
  }
  const data = new Float32Array(total);
  for (const name of PAIR_ORDER) data.set(source[name], offsets[name]);
  return { data, offsets };
}

export function createAtomDecoderShaders(shape, pairOffsets, blockOffsets) {
  const { channels, perTokenChannels } = shape;
  const common = createAtomCommon(shape, pairOffsets, blockOffsets);

  // The decoder's own head biases, from the encoder's pair representation.
  const pairLogits = `${common}
@group(0) @binding(0) var<storage, read> pair: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> logits: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = id.x + id.y * GRID_WIDTH * 64u;
  if (row >= PAIR_ROWS) { return; }
  let base = row * C_PAIR;
  var norm_pair: array<f32, C_PAIR>;
  var total = 0.0;
  for (var c = 0u; c < C_PAIR; c += 1u) {
    let v = pair[base + c];
    norm_pair[c] = v;
    total += v;
  }
  let mean = total / f32(C_PAIR);
  var variance = 0.0;
  for (var c = 0u; c < C_PAIR; c += 1u) {
    let d = norm_pair[c] - mean;
    variance += d * d;
  }
  let inverse = inverseSqrt(variance / f32(C_PAIR) + EPSILON);
  for (var c = 0u; c < C_PAIR; c += 1u) {
    norm_pair[c] = (norm_pair[c] - mean) * inverse
      * weights[P_pairInputLayerNormScale + c];
  }

  let key = row % KEYS;
  let query_index = row / KEYS;
  let subset = query_index / QUERIES;
  let query = query_index % QUERIES;
  for (var block = 0u; block < BLOCKS; block += 1u) {
    for (var head = 0u; head < HEADS; head += 1u) {
      var value = 0.0;
      for (var c = 0u; c < C_PAIR; c += 1u) {
        value += norm_pair[c]
          * weights[P_pairLogitsProjection + c * BLOCKS * HEADS + block * HEADS + head];
      }
      logits[((block * SUBSETS + subset) * HEADS + head) * QUERIES * KEYS
        + query * KEYS + key] = value;
    }
  }
}`;

  // The starting activation: token features broadcast to atoms, gathered into
  // queries layout, plus the encoder's skip connection, then masked.
  const start = channels <= 256 && channels % 64 === 0 ? `${common}
@group(0) @binding(0) var<storage, read> token_act: array<f32>;
@group(0) @binding(1) var<storage, read> skip: array<f32>;
@group(0) @binding(2) var<storage, read> queries_mask: array<f32>;
@group(0) @binding(3) var<storage, read> gathers: array<i32>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> act: array<f32>;

var<workgroup> staged_tok: array<f32, ${perTokenChannels}>;

@compute @workgroup_size(${channels})
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let row = group.x + group.y * GRID_WIDTH;
  let c = local_id.x;
  let valid = row < QUERY_ROWS;
  var live = false;
  var token = 0u;
  if (valid) {
    live = gathers[G_TA_MASK + row] != 0;
    let slot = u32(max(gathers[G_TA_IDX + row], 0));
    token = slot / DENSE;
  }
  if (live) {
    let tBase = token * C_TOKEN;
    for (var d = c; d < C_TOKEN; d += C) {
      staged_tok[d] = token_act[tBase + d];
    }
  }
  workgroupBarrier();
  if (!valid) { return; }

  var value = 0.0;
  if (live) {
    for (var d = 0u; d < C_TOKEN; d += 1u) {
      value += staged_tok[d]
        * weights[P_projectTokenFeaturesForBroadcast + d * C + c];
    }
  }
  act[row * C + c] = (value + skip[row * C + c]) * queries_mask[row];
}` : `${common}
@group(0) @binding(0) var<storage, read> token_act: array<f32>;
@group(0) @binding(1) var<storage, read> skip: array<f32>;
@group(0) @binding(2) var<storage, read> queries_mask: array<f32>;
@group(0) @binding(3) var<storage, read> gathers: array<i32>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> act: array<f32>;

// 🔴 ONE INVOCATION PER (ROW, CHANNEL), NOT PER ROW. This used to give a
// thread a whole row and loop C x C_TOKEN inside it - 128 x 768, about 98,000
// multiply-adds serially - so a 1632-atom structure ran on 1632 threads in 26
// workgroups. On a device with 108 multiprocessors that is under 1% occupancy,
// and it measured 0.17 TFLOP/s: the single slowest kernel in the model by a
// wide margin, and the largest single pass in a denoiser step at 1.89 ms.
//
// Splitting the channel out gives QUERY_ROWS x C invocations - 208,896 here,
// which is about what this device has slots for - and costs nothing: the
// token activation a row reads is now shared by the C threads of that row
// rather than reloaded per channel, and consecutive threads take consecutive
// channels, which is the coalesced direction in the weight matrix.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x + id.y * GRID_WIDTH * 64u;
  if (index >= QUERY_ROWS * C) { return; }
  let row = index / C;
  let c = index % C;
  let live = gathers[G_TA_MASK + row] != 0;
  // The gather is into token-atom layout; the token is that slot / DENSE.
  let slot = u32(max(gathers[G_TA_IDX + row], 0));
  let token = slot / DENSE;

  var value = 0.0;
  if (live) {
    for (var d = 0u; d < C_TOKEN; d += 1u) {
      value += token_act[token * C_TOKEN + d]
        * weights[P_projectTokenFeaturesForBroadcast + d * C + c];
    }
  }
  act[row * C + c] = (value + skip[row * C + c]) * queries_mask[row];
}`;

  // Mask, LayerNorm, project to three, and scatter back to token-atom layout.
  const finish = `${common}
@group(0) @binding(0) var<storage, read> act: array<f32>;
@group(0) @binding(1) var<storage, read> queries_mask: array<f32>;
@group(0) @binding(2) var<storage, read> gathers: array<i32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> update: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let slot = id.x + id.y * GRID_WIDTH * 64u;
  if (slot >= TOKENS * DENSE) { return; }
  // 🔴 THE OUTPUT IS IN TOKEN-ATOM LAYOUT, gathered THROUGH
  // queries_to_token_atoms - a slot with no query is left at zero.
  if (gathers[G_QTA_MASK + slot] == 0) {
    for (var axis = 0u; axis < 3u; axis += 1u) { update[slot * 3u + axis] = 0.0; }
    return;
  }
  let row = u32(max(gathers[G_QTA_IDX + slot], 0));
  let rBase = row * C;
  let qm = queries_mask[row];

  var norm_act: array<f32, C>;
  var total = 0.0;
  for (var c = 0u; c < C; c += 1u) {
    let v = act[rBase + c] * qm;
    norm_act[c] = v;
    total += v;
  }
  let mean = total / f32(C);
  var variance = 0.0;
  for (var c = 0u; c < C; c += 1u) {
    let d = norm_act[c] - mean;
    variance += d * d;
  }
  let inverse = inverseSqrt(variance / f32(C) + EPSILON);
  var v0 = 0.0;
  var v1 = 0.0;
  var v2 = 0.0;
  for (var c = 0u; c < C; c += 1u) {
    let n_c = (norm_act[c] - mean) * inverse
      * weights[P_atomFeaturesLayerNormScale + c]
      + weights[P_atomFeaturesLayerNormOffset + c];
    let wBase = P_atomFeaturesToPositionUpdate + c * 3u;
    v0 += n_c * weights[wBase];
    v1 += n_c * weights[wBase + 1u];
    v2 += n_c * weights[wBase + 2u];
  }
  update[slot * 3u] = v0;
  update[slot * 3u + 1u] = v1;
  update[slot * 3u + 2u] = v2;
}`;

  // 🔴 THE PADDING, RE-ZEROED BETWEEN BLOCKS - intellifold2 and chai1 only.
  // `start` already masks once, and under every other dialect that is the only
  // masking this stack needs, because a padded row's own output is discarded.
  // It is not discarded here: the NEXT block gathers it as a key.
  const maskAct = `${common}
@group(0) @binding(0) var<storage, read> queries_mask: array<f32>;
@group(0) @binding(1) var<storage, read_write> act: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x + id.y * GRID_WIDTH * 64u;
  if (index >= QUERY_ROWS * C) { return; }
  act[index] = act[index] * queries_mask[index / C];
}`;

  // Only the four block passes; the encoder's aggregation is its own, and
  // `aggregate` reads a weight this bundle does not carry.
  const { project, projectKeys, projectKeysAtoms, normaliseQueries, expandKeys,
          attendFor, output, kqNorm, outputRowTile } = createAtomBlockShaders(common, shape);
  return { pairLogits, start, finish, maskAct, project, projectKeys, projectKeysAtoms,
           normaliseQueries, expandKeys, attendFor, output, kqNorm, outputRowTile };
}

export class Af3AtomDecoderGpu {
  constructor(device, options = {}) {
    this.device = device;
    this.allocator = new GpuBufferAllocator(device, Boolean(options.pool));
    this.pipelines = pipelineCacheForDevice(device);
  }

  /**
   * @param {Float32Array} tokenAct tokens * perTokenChannels
   * @param {{skipConnection, queriesMask, keysMask, queriesCond, keysCond,
   *          pairCond}} encoded the encoder's outputs
   * @param {object} input shape and the gathers
   * @param {object} weights the decoder's own, plus `blocks`
   */
  async run(tokenAct, encoded, input, weights, options = {}) {
    const { tokens, dense, subsets, queries, keys } = input.shape;
    const channels = weights.channels;
    const pairChannels = weights.pairChannels;
    const heads = weights.heads;
    const dimension = weights.dimension;
    const width = heads * dimension;
    const queryRows = subsets * queries;
    const keyRows = subsets * keys;
    const pairRows = subsets * queries * keys;

    const pairPacked = packCached(weights, "dec.pair", () => packDecoderPairWeights(weights));
    const blockPacked = weights.blocks.map(
      (block) => packCached(block, "dec.block", () => packAtomBlockWeights(block)));
    // 🔴 THE DECODER'S BLOCKS TOOK AlphaFold 3's CONVENTIONS WHATEVER THE MODEL.
    // `createAtomBlockShaders` is shared with the encoder, which passes
    // `perBlockPair` and `keyMaskedAtomAttention` into it; this shape passed
    // NEITHER, so every per-block or key-masked model compiled its decoder
    // blocks as stock AF3. It runs, it produces a plausible structure, and it
    // is a different model - measured on protenix2 as 1.21e-2 against this
    // port's own CPU decoder where AlphaFold 3 reads 4.66e-7, compounding to
    // 4.5e-1 over a denoise step and to a fold with 0.73x bonds.
    //
    // 🔴 AND OpenDDE SETS BOTH FLAGS TOO, so its decoder has had this since it
    // was ported. Nothing measured a denoiser against a reference until
    // check-af3-denoise.js existed.
    if (weights.pairNormPerBlock === undefined) {
      throw new Error("weights.pairNormPerBlock has no default: AF3 normalises "
        + "the atom-pair conditioning once for the stack, OpenDDE once per block");
    }
    const keyMasked = weights.blocks[0]?.keyMaskedAtomAttention;
    if (keyMasked === undefined) {
      throw new Error("atom decoder blocks carry no keyMaskedAtomAttention");
    }
    // 🔴 THE DECODER NEVER CHAINED ITS ADAPTIVE LayerNormS, AND ITS BLOCKS ARE
    // THE ENCODER'S. Under protenix2, OpenDDE and boltz2's parents the keys
    // normalise the ALREADY NORMALISED queries rather than the raw activation -
    // a norm applied twice, which does not commute away. The encoder runs an
    // extra `normalise-queries` pass for it; this stack ran none, so every one
    // of its three blocks used the stock-AF3 form. Measured: the decoder's
    // error GREW with block count - 3.81e-3, 4.73e-3, 1.21e-2 for one, two and
    // three blocks - which is what a per-block convention looks like.
    const chainedNorm = weights.blocks[0]?.chainedAtomLayerNorm;
    if (chainedNorm === undefined) {
      throw new Error("atom decoder blocks carry no chainedAtomLayerNorm: AF3 "
        + "normalises the raw activation on both sides, OpenDDE chains them");
    }
    if (weights.blocks.some((b) => b.chainedAtomLayerNorm !== chainedNorm)) {
      throw new Error("this atom decoder's blocks disagree about chainedAtomLayerNorm");
    }
    const kqNorm = blockHasKqNorm(weights.blocks[0]);
    if (weights.blocks.some((b) => blockHasKqNorm(b) !== kqNorm)) {
      throw new Error("this atom decoder's blocks disagree about kq_norm");
    }
    const maskPerBlock = weights.blocks[0]?.maskAtomActPerBlock;
    if (maskPerBlock === undefined) {
      throw new Error("atom decoder blocks carry no maskAtomActPerBlock: AF3 "
        + "pads the flat atom axis once, intellifold2 and chai1 per block");
    }
    if (weights.blocks.some((b) => b.maskAtomActPerBlock !== maskPerBlock)) {
      throw new Error("this atom decoder's blocks disagree about maskAtomActPerBlock");
    }
    // boltz2's transition up-gate; see `blockOrderFor` in the encoder.
    const upGate = blockHasUpGate(weights.blocks[0]);
    if (weights.blocks.some((b) => blockHasUpGate(b) !== upGate)) {
      throw new Error("this atom decoder's blocks disagree about ffwAToB");
    }
    // helico's AdaLN shift bias; see `ATOM_SHIFT` in the encoder.
    const shift = blockHasShift(weights.blocks[0]);
    if (weights.blocks.some((b) => blockHasShift(b) !== shift)) {
      throw new Error("this atom decoder's blocks disagree about the AdaLN shift bias");
    }
    const shape = {
      tokens, dense, subsets, queries, keys, channels, pairChannels, heads, dimension,
      // rosettafold3's q/k LayerNorm; see the kernel in atom-encoder.js.
      kqNorm,
      // ...and its block wiring, off the weights because this stack sees no
      // dialect object. See `atomBlockWith`.
      noResidual: weights.blocks[0]?.diffusionNoResidual === true,
      perTokenChannels: weights.perTokenChannels,
      trunkSingleChannels: weights.trunkSingleChannels ?? 384,
      trunkPairChannels: weights.trunkPairChannels ?? 128,
      blocks: weights.blocks.length,
      perBlockPair: weights.pairNormPerBlock, keyMaskedAtomAttention: keyMasked, upGate, shift,
      atomRowTile: shapedKnob(deviceTuning(this.device).atomRowTile),
      workgroupTarget: derivedWorkgroupTarget(this.device),
      workgroupStorageBytes: this.device.limits.maxComputeWorkgroupStorageSize,
    };
    const sources = createAtomDecoderShaders(shape, pairPacked.offsets, blockPacked[0].offsets);
    const base = `af3-atom-dec:${tokens}:${dense}:${subsets}:${queries}:${keys}`
      + `:rt${shape.outputRowTile ?? "d"}`
      + `:${channels}:${pairChannels}:${heads}:${dimension}:${weights.perTokenChannels}`
      // 🔴 AND THE TRUNK PAIR'S WIDTH IS IN THE KEY. It is baked into the
      // generated WGSL and every other dimension here can match while it
      // differs, so two models would have shared one compiled kernel - the
      // collision this repository has paid for five times now.
      + `:tp${shape.trunkPairChannels}:ts${shape.trunkSingleChannels}:b${shape.blocks}`
      // ...and the two conventions, for the reason the encoder's key names
      // them: the arms index one buffer differently and produce one shape.
      + `:${shape.perBlockPair ? "pb" : ""}${shape.keyMaskedAtomAttention ? "km" : ""}`
      + `${chainedNorm ? "cn" : ""}${upGate ? "ug" : ""}`
      + `:kq${kqNorm}:mp${maskPerBlock}:nr${shape.noResidual}`
      + (shift ? ":ss" : "");
    const compiled = {};
    // 🔴 COMPILED CONCURRENTLY - see the note in pair-track.js.
    const compiling = [];
    for (const [name, source] of Object.entries(sources)) {
      // ...the factory also returns the row tile the dispatch needs, which is a
      // number rather than a shader.
      if (name === "attendFor" || typeof source !== "string") continue;
      compiling.push(this.pipelines.get(`${base}:${name}`, source)
        .then((pipeline) => { compiled[name] = pipeline; }));
    }
    // One attend for every block, each binding its slice of the logits; see
    // the same note in atom-encoder.js.
    compiling.push(this.pipelines.get(`${base}:attend`, sources.attendFor(0))
      .then((pipeline) => { compiled.attend = pipeline; }));
    await Promise.all(compiling);

    const storage = GPUBufferUsage.STORAGE;
    const allocations = [];
    const keep = (a) => { allocations.push(a); return a; };
    const up = (label, data) => keep(this.allocator.upload(label, data, storage));
    const alloc = (label, bytes, extra = 0) =>
      keep(this.allocator.allocate(label, bytes, storage | extra));
    const ints = (source) => Int32Array.from(source, (v) => Number(v));

    // 🔴 A SAMPLER STEP CHANGES TWO OF THIS MODULE'S INPUTS AND RE-UPLOADED
    // ALL SEVEN. `tokenAct` and the encoder's skip connection move with the
    // noise; the ten gathers, the query and key conditioning and masks, and
    // the encoder's pair conditioning are the MOLECULE, and the head already
    // holds them on the host across the whole schedule. They were rebuilt and
    // written across the bus once per step anyway.
    //
    // 🔴 AND `pair-logits` IS A FUNCTION OF THEM, so it is not dispatched
    // either. It reads the pair conditioning and this module's own weights and
    // nothing else, and at 45 subsets it writes 2.2 million floats - the
    // single most expensive pass in the decoder, run two hundred times for one
    // answer.
    const staticCache = options.staticCache;
    let buildStatic = staticCache === undefined;
    const uploaded = staticCache === undefined ? undefined
      : (STATIC_UPLOADS.get(staticCache) ?? new Set());
    if (staticCache !== undefined) STATIC_UPLOADS.set(staticCache, uploaded);
    const cached = (label, size, extra) => {
      const found = staticCache[label];
      if (found !== undefined && found.size === size) return found;
      if (found !== undefined) { found.destroy(); noteDestroy(this.device, found.size, label); }
      buildStatic = true;
      uploaded.delete(label);
      noteAllocation(this.device, label, size);
      const buffer = this.device.createBuffer({
        label, size, usage: storage | extra | GPUBufferUsage.COPY_DST,
      });
      staticCache[label] = buffer;
      return buffer;
    };
    const persistent = (label, bytes, extra = 0) => {
      if (staticCache === undefined) return alloc(label, bytes, extra);
      return { buffer: cached(label, Math.ceil(bytes / 4) * 4, extra) };
    };
    const persistentUpload = (label, build, extra = 0) => {
      if (staticCache === undefined) return up(label, build());
      if (staticCache[label] !== undefined && uploaded.has(label)) {
        return { buffer: staticCache[label] };
      }
      const data = build();
      const buffer = cached(label, Math.ceil(data.byteLength / 4) * 4, extra);
      this.device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
      uploaded.add(label);
      return { buffer };
    };

    try {
      const shared = encoded.deviceStatics;
      const fromEncoder = (label, buffer, build) =>
        (buffer === undefined ? persistentUpload(label, build) : { buffer });
      const gatherBuffer = fromEncoder("dec.gathers", shared?.gathers, () => {
        const gathers = new Int32Array(5 * queryRows + 5 * keyRows + 2 * tokens * dense);
        let at = 0;
        const place = (source) => { gathers.set(ints(source), at); at += source.length; };
        place(input.tokenAtomsToQueries.indices);
        place(input.tokenAtomsToQueries.mask);
        place(input.tokensToQueries.indices);
        place(input.tokensToQueries.mask);
        place(input.queriesToKeys.indices);
        place(input.queriesToKeys.mask);
        place(input.tokensToKeys.indices);
        place(input.tokensToKeys.mask);
        place(input.queriesToTokenAtoms.indices);
        place(input.queriesToTokenAtoms.mask);
        return gathers;
      });

      // 🔴 THE TWO THAT MOVE WITH THE NOISE LEVEL, AND THE ONLY TWO A DEVICE
      // CHAIN HAS TO HAND OVER. `options.deviceInputs` is the head saying it
      // kept them there: the transformer's normalised output and the encoder's
      // skip connection are both produced on the GPU one stage earlier, and a
      // sampler was draining the pipeline to copy them to the host and write
      // them straight back.
      // ...each independently: the head chains the skip connection before it
      // chains the token activations, so one may be a buffer while the other
      // is still an array.
      const moving = options.deviceInputs ?? {};
      const tokenActBuffer = moving.tokenAct === undefined
        ? up("dec.token-act", tokenAct) : { buffer: moving.tokenAct };
      const skip = moving.skipConnection === undefined
        ? up("dec.skip", encoded.skipConnection) : { buffer: moving.skipConnection };
      // 🔴 THE ENCODER'S OWN BUFFERS WHEN IT KEPT THEM, A COPY WHEN IT DID
      // NOT. These five are the molecule seen through the atom encoder, and
      // where the head holds both modules' static caches they are the SAME
      // TENSORS - so the decoder binds them rather than uploading a second
      // 17 MiB of them at 59 residues. `encoded.deviceStatics` is offered only
      // by an encoder run that was given a cache to keep them in.
      const queriesMask = fromEncoder("dec.q-mask", shared?.queriesMask,
                                      () => encoded.queriesMask);
      const keysMask = fromEncoder("dec.k-mask", shared?.keysMask, () => encoded.keysMask);
      const queriesCond = fromEncoder("dec.q-cond", shared?.queriesCond,
                                      () => encoded.queriesCond);
      const keysCond = fromEncoder("dec.k-cond", shared?.keysCond, () => encoded.keysCond);
      const pairCond = fromEncoder("dec.pair", shared?.pairCond, () => encoded.pairCond);
      const pairWeights = { buffer: residentWeightBuffer(this.device, weights,
        "dec.pair-weights", () => pairPacked.data) };
      const blockBuffers = weights.blocks.map((block, index) => ({
        buffer: residentWeightBuffer(this.device, block, "dec.block",
                                     () => blockPacked[index].data),
      }));

      const act = alloc("dec.act", queryRows * channels * 4);
      const logits = persistent("dec.logits",
        weights.blocks.length * subsets * heads * queries * keys * 4);
      const q = alloc("dec.q", queryRows * width * 4);
      const k = alloc("dec.k", keyRows * width * 4);
      const v = alloc("dec.v", keyRows * width * 4);
      // Only where the dialect chains; see the note at the dispatch.
      const normalisedQueries = chainedNorm
        ? alloc("dec.normalised-queries", queryRows * channels * 4) : null;
      const kAtoms = alloc("dec.k-atoms", queryRows * width * 4);
      const vAtoms = alloc("dec.v-atoms", queryRows * width * 4);
      const gate = alloc("dec.gate", queryRows * width * 4);
      // `kAtoms` is written by `project-keys` and read only by `expand-keys`;
      // `attend` writes `gathered` (identical byte size `queryRows * width * 4`)
      // afterwards and `output` consumes it before the next block's `project-keys`.
      const gathered = kAtoms;
      const update = alloc("dec.update", tokens * dense * 3 * 4, GPUBufferUsage.COPY_SRC);
      const readback = keep(this.allocator.allocate("dec.rb", tokens * dense * 3 * 4,
        GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST));

      const deferred = options.validation;
      if (deferred === undefined) this.device.pushErrorScope("validation");
      else deferred.begin();
      const encoder = this.device.createCommandEncoder({ label: "af3-atom-decoder" });
      const batchPasses = deviceTuning(this.device).batchComputePasses !== false;
      let openPass = null;
      const passFor = (label) => {
        if (!batchPasses) return encoder.beginComputePass({ label });
        if (openPass === null) openPass = encoder.beginComputePass({ label: "af3-atom-decoder" });
        return openPass;
      };
      const endPass = () => {
        if (openPass !== null) { openPass.end(); openPass = null; }
      };
      const run = (label, pipeline, buffers, x, y = 1) => {
        const pass = passFor(label);
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, this.device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: buffers.map((a, binding) => ({ binding, resource: a.byteSize === undefined
            ? { buffer: a.buffer }
            : { buffer: a.buffer, offset: a.byteOffset, size: a.byteSize } })),
        }));
        pass.dispatchWorkgroups(x, y);
        if (!batchPasses) pass.end();
      };
      const spread = (groups) => [Math.min(groups, GRID_WIDTH), Math.ceil(groups / GRID_WIDTH)];
      const lin = (count) => spread(Math.ceil(count / 64));

      if (buildStatic) {
        const pr = lin(pairRows);
        run("pair-logits", compiled.pairLogits, [pairCond, pairWeights, logits], pr[0], pr[1]);
      }
      const qr = lin(queryRows * channels);
      const startGroups = channels <= 256 && channels % 64 === 0 ? spread(queryRows) : qr;
      run("start", compiled.start,
          [tokenActBuffer, skip, queriesMask, gatherBuffer, pairWeights, act],
          startGroups[0], startGroups[1]);

      for (let index = 0; index < weights.blocks.length; index += 1) {
        const w = blockBuffers[index];
        // See maskPerBlock above. `start` has already masked, so block 0's
        // dispatch is a no-op and runs anyway - the alternative is a branch
        // that makes block 0 a different kernel sequence from block 1.
        if (maskPerBlock) {
          run(`mask-act-${index}`, compiled.maskAct, [queriesMask, act], qr[0], qr[1]);
        }
        // ...one workgroup per TILE of query rows; see the note on `output`.
        const perOutput = spread(Math.ceil(queryRows / sources.outputRowTile));
        run(`project-${index}`, compiled.project, [act, queriesCond, w, q, gate],
            perOutput[0], perOutput[1]);
        // 🔴 CHAINED, SO THE KEYS NORMALISE THE NORMALISED QUERIES. Under stock
        // AF3 both sides read `act`, this pass does not run, and that path is
        // unchanged - which is why AlphaFold 3 stays at 4.66e-7 through this.
        let keySource = act;
        if (chainedNorm) {
          const perQueryRow = spread(queryRows);
          run(`normalise-queries-${index}`, compiled.normaliseQueries,
              [act, queriesCond, w, normalisedQueries],
              perQueryRow[0], perQueryRow[1]);
          keySource = normalisedQueries;
        }
        run(`project-keys-${index}`, compiled.projectKeysAtoms,
            [keySource, queriesCond, w, kAtoms, vAtoms], perOutput[0], perOutput[1]);
        const expand = lin(keyRows * width);
        run(`expand-keys-${index}`, compiled.expandKeys,
            [kAtoms, vAtoms, gatherBuffer, k, v], expand[0], expand[1]);
        if (kqNorm) {
          const kqRows = spread(queryRows + keyRows);
          run(`kq-norm-${index}`, compiled.kqNorm, [q, k, w], kqRows[0], kqRows[1]);
        }
        const slots = spread(queryRows * heads);
        const sliceBytes = subsets * heads * queries * keys * 4;
        if (sliceBytes % this.device.limits.minStorageBufferOffsetAlignment !== 0) {
          throw new Error(`atom pair-logit slice of ${sliceBytes} B is not bindable at an offset`);
        }
        run(`attend-${index}`, compiled.attend,
            [q, k, v, { buffer: logits.buffer, byteOffset: (logits.byteOffset ?? 0) + index * sliceBytes,
                        byteSize: sliceBytes },
             queriesMask, keysMask, gathered], slots[0], slots[1]);
        run(`output-${index}`, compiled.output, [gathered, gate, queriesCond, w, act],
            perOutput[0], perOutput[1]);
      }

      const slotGroups = lin(tokens * dense);
      run("finish", compiled.finish, [act, queriesMask, gatherBuffer, pairWeights, update],
          slotGroups[0], slotGroups[1]);
      endPass();
      encoder.copyBufferToBuffer(update.buffer, 0, readback.buffer, 0, tokens * dense * 3 * 4);

      const start = performance.now();
      this.device.queue.submit([encoder.finish()]);
      if (deferred !== undefined) {
        deferred.end("atom decoder");
      } else {
        const error = await this.device.popErrorScope();
        if (error !== null) throw new Error(`WebGPU validation failed: ${error.message}`);
      }
      await readback.buffer.mapAsync(GPUMapMode.READ);
      const result = new Float32Array(readback.buffer.getMappedRange().slice(0));
      readback.buffer.unmap();
      return {
        update: result,
        elapsedMilliseconds: performance.now() - start,
        memory: this.allocator.snapshot(),
      };
    } finally {
      for (let index = allocations.length - 1; index >= 0; index -= 1) allocations[index].release();
    }
  }
}
