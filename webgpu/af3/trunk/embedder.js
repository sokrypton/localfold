/**
 * AF3's embedder: target features, the relative encoding, and the recycled
 * representations, assembled into the pair, MSA and single tracks the trunk
 * starts from.
 *
 * 🔴 THE RELATIVE ENCODING IS NEVER MATERIALISED. Its 139 columns hold exactly
 * three one-hot bins and one binary flag, so projecting them is a sum of at
 * most four rows of position_activations rather than a 139x128 product, and the
 * tokens^2 x 139 tensor (50 MB at 300 tokens, 200 MB at 600) never exists. The
 * MSA features are the same shape of thing: a one-hot residue code plus two
 * scalars, so 34 columns become one row plus two scaled rows.
 *
 * THE ARITHMETIC SAVING IS 139x AND THE MEASURED SAVING IS NOT - it is 1.14x at
 * 96 tokens, 1.28x at 192 and 1.36x at 384, on the whole embedder
 * (tools/gpu/bench-relative-encoding.js, interleaved). Two reasons, and both
 * are the general lesson rather than a fact about this kernel. The 139 MACs
 * this removes share a pass with the recycled projection's 128, which stays -
 * so the pass loses half its work, not all of it. And the embedder is a small
 * slice of a trunk whose cost is triangle multiplication. Operation count is a
 * bad proxy for time; the reason to keep the gather is mostly the 50 MB.
 *
 * 🔴 THE RECYCLED TERM IS NOT ZERO ON THE FIRST PASS. AF3 starts from a zero
 * pair, but the LayerNorm ahead of the projection turns a zero input into its
 * OFFSET, and projecting that offset gives a constant this graph adds every
 * time. Skipping the branch "because there is nothing to recycle yet" silently
 * drops a term that is present on pass one. Both recycled branches are always
 * encoded here for that reason; there is no first-pass fast path.
 *
 * 🔴 THE TEMPLATE EMBEDDING IS NOT ADDED HERE. It reads the pair as it is after
 * the relative encoding and the bonds, so it is a separate step the caller
 * sequences - and it contributes even with no templates at all (std 13.1 with
 * four empty slots), so leaving it out is not the same as adding zeros.
 */
import { GpuBufferAllocator } from "../../runtime/allocator.js";
import { deviceTuning } from "../../runtime/device-profile.js";
import { pipelineCacheForDevice } from "../../runtime/pipeline-cache.js";
import { SOURCES, carriesTensor } from "../../../shared/weights/weight-sources.js";
import { boltz2ContactTable } from "../../../shared/af3/featurise/constraints.js";
import { rowPieces } from "./sequential-groups.js";
import { boltzBondTypes } from "../../../shared/af3/boltz-bond-type.js";
import { PAIRED_CODE_OFFSET, markPairedCodes } from "../../../shared/af3/msa-draw.js";

const GRID_WIDTH = 32_768;
/** channels^2 x pairs a dispatch of the pair kernel, each its own submission: about 2 ms on an A10 and 6 ms on a T4. */
const EMBED_PAIR_STEP_WORK = 2e9;
const MAX_RELATIVE_IDX = 32;
const MAX_RELATIVE_CHAIN = 2;
const POSITION_BINS = 2 * MAX_RELATIVE_IDX + 2;   // 66
const RELATIVE_WIDTH = POSITION_BINS * 2 + 1 + (2 * MAX_RELATIVE_CHAIN + 2);  // 139
// 🔴 34 FOR EVERY MODEL BUT boltz2, WHOSE MSA FEATURE APPENDS `is_paired`.
// Its `msa_activations` is [35, 64]; reading 34 columns off it is a silent
// prefix, and on a single-sequence batch the column it drops is the whole of
// what the MSA stack was given. The width comes off the WEIGHT now.
const MSA_FEATURE_WIDTH = 34;

const ORDER = [
  "leftSingle", "rightSingle", "prevEmbeddingNormScale", "prevEmbeddingNormOffset",
  "prevEmbedding", "positionActivations", "msaActivations", "extraMsaTargetFeat",
  "singleActivations", "prevSingleEmbeddingNormScale", "prevSingleEmbeddingNormOffset",
  "prevSingleEmbedding",
  // 🔴 THE BOND EMBEDDING, WHICH WAS DOWNLOADED AND NEVER USED. featurise.js
  // builds the contact matrix, embedder.js applies it, and this file
  // - the one a browser fold actually runs - had neither the weight nor the
  // term, while two comments in here and in trunk.js said the template
  // embedding goes in "after the relative encoding and the bonds". So a ligand
  // reached the diffusion with its elements, its charges and its reference
  // conformer, and nothing anywhere saying which of its atoms are bonded.
  // Its shape is [1, 128]: one input feature, so the linear is a scale.
  "bondEmbedding",
];

/**
 * 🔴 boltz2's TWO EXTRA z-INIT TERMS, AND THEY ARE A SHADER VARIANT. An
 * nn.Embedding over bond ORDER whose row 0 is a learned nonzero vector, plus
 * the UNSPECIFIED constant of boltz's distance-restraint encoder. Neither is a
 * zero a stock bundle could carry harmlessly, because both add on EVERY pair -
 * so the weight's presence chooses the order, the source and the key together.
 * See embedder.js, which this mirrors.
 */
const embedderOrder = (bondTypes, dn = false) =>
  [...(bondTypes ? [...ORDER, "tokenBondsTypeEmbed", "contactEncodingUnspecified"] : ORDER),
   ...(dn ? ["boltz2DnMsa"] : [])];
/**
 * 🔴 THE THUNK, NOT THE VALUE - see `txHasUpGate` in
 * diffusion-transformer.js. Reading a bound field decodes it.
 */
export const hasBondTypes = (weights) => carriesTensor(weights, "tokenBondsTypeEmbed");
/**
 * 🔴 boltz2's DN ROW, A SHADER VARIANT TOO: Boltz's DNA unknown, which our single nucleic unknown (class 30, Boltz's RNA
 * N) cannot tell apart - af3-any-model's converter keeps its msa_proj column less N's. The host marks a DNA column's 30
 * with DN_CODE in the codes it uploads, and the variant adds the row there. Absent from a bundle made before it.
 */
export const hasDnRow = (weights) => carriesTensor(weights, "boltz2DnMsa");
const DN_CODE = 64;

export function packEmbedderWeights(weights) {
  const order = embedderOrder(hasBondTypes(weights), hasDnRow(weights));
  const offsets = {};
  let total = 0;
  for (const name of order) {
    if (weights[name] === undefined) throw new Error(`embedder weights missing ${name}`);
    offsets[name] = total;
    total += weights[name].length;
  }
  const data = new Float32Array(total);
  for (const name of order) data.set(weights[name], offsets[name]);
  return { data, offsets };
}

export function createEmbedderShaders(shape, offsets, epsilon, variance,
                                      relative = "gather") {
  const { tokens, sequences, featureWidth, pairChannels, singleChannels, msaChannels } = shape;
  // See MSA_FEATURE_WIDTH: the weight states this, not a constant.
  const msaFeatureWidth = shape.msaFeatureWidth ?? MSA_FEATURE_WIDTH;
  // ...and whether the QUERY ROW carries the paired flag where the column
  // exists. boltz2 says yes, rosettafold3 no; see msaPairedQueryRow in
  // dialect.js. Required rather than defaulted: a wrong answer here is a
  // constant bias on every MSA embedding and nothing raises.
  const pairedQueryRow = shape.msaPairedQueryRow;
  if (msaFeatureWidth > 34 && typeof pairedQueryRow !== "boolean") {
    throw new Error("shape.msaPairedQueryRow has no default: this bundle "
      + "carries an is_paired column and only the dialect says whose it is");
  }
  // Stock AF3 builds the pair from target_feat; OpenDDE from the single
  // embedding. See `projectTokens`.
  const pairSourceWidth = shape.pairInitFromSingle ? singleChannels : featureWidth;

  const common = `
const TOKENS: u32 = ${tokens}u;
const SEQUENCES: u32 = ${sequences}u;
const PAIRS: u32 = ${tokens * tokens}u;
const FEATURE_WIDTH: u32 = ${featureWidth}u;
const C_Z: u32 = ${pairChannels}u;
const C_S: u32 = ${singleChannels}u;
const C_M: u32 = ${msaChannels}u;
const GRID_WIDTH: u32 = ${GRID_WIDTH}u;
const EPSILON: f32 = ${epsilon};
const MAX_RELATIVE_IDX: i32 = ${MAX_RELATIVE_IDX};
const MAX_RELATIVE_CHAIN: i32 = ${MAX_RELATIVE_CHAIN};
const POSITION_BINS: u32 = ${POSITION_BINS}u;
const RELATIVE_WIDTH: u32 = ${RELATIVE_WIDTH}u;
const W_LEFT: u32 = ${offsets.leftSingle}u;
const W_RIGHT: u32 = ${offsets.rightSingle}u;
const W_PREV_SCALE: u32 = ${offsets.prevEmbeddingNormScale}u;
const W_PREV_OFFSET: u32 = ${offsets.prevEmbeddingNormOffset}u;
const W_PREV: u32 = ${offsets.prevEmbedding}u;
const W_POSITION: u32 = ${offsets.positionActivations}u;
const W_MSA: u32 = ${offsets.msaActivations}u;
const W_MSA_TARGET: u32 = ${offsets.extraMsaTargetFeat}u;
const W_SINGLE: u32 = ${offsets.singleActivations}u;
const W_PREV_SINGLE_SCALE: u32 = ${offsets.prevSingleEmbeddingNormScale}u;
const W_PREV_SINGLE_OFFSET: u32 = ${offsets.prevSingleEmbeddingNormOffset}u;
const W_PREV_SINGLE: u32 = ${offsets.prevSingleEmbedding}u;
const W_BOND: u32 = ${offsets.bondEmbedding}u;
${offsets.tokenBondsTypeEmbed === undefined ? "" : `const W_BOND_TYPE: u32 = ${offsets.tokenBondsTypeEmbed}u;
const W_CONTACT_UNSPECIFIED: u32 = ${offsets.contactEncodingUnspecified}u;`}
${shape.contactTable === true ? `const CONTACT_INDEX: u32 = ${2 * tokens * tokens}u;
const CONTACT_TABLE: u32 = ${3 * tokens * tokens}u;` : ""}${shape.helicoContacts === true ? `
const HELICO_STATE: u32 = ${tokens * tokens}u;
const HELICO_TABLE: u32 = ${2 * tokens * tokens}u;` : ""}
${offsets.boltz2DnMsa === undefined ? "" : `const W_DN_MSA: u32 = ${offsets.boltz2DnMsa}u;`}

fn clamp_bin(value: i32, high: i32) -> i32 { return min(max(value, 0), high); }
`;

  // 🔴 THE PAIR'S SOURCE IS A BINDING, NOT target_feat. OpenDDE initialises the
  // pair from the single embedding `s_init` rather than from target_feat, so
  // `left_single` is [384, 384] where AlphaFold 3's is [447, 128]. The MSA
  // projection beside it reads target_feat under BOTH dialects, which is why
  // this kernel takes two source buffers rather than one: binding 0 is always
  // target_feat and binding 5 is whatever the pair is built from. Under stock
  // AF3 the caller binds target_feat to both and PAIR_SOURCE_WIDTH is
  // FEATURE_WIDTH, so the generated code is unchanged.
  const projectTokens = `${common}
const PAIR_SOURCE_WIDTH: u32 = ${pairSourceWidth}u;

@group(0) @binding(0) var<storage, read> target_feat: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> left: array<f32>;
@group(0) @binding(3) var<storage, read_write> right: array<f32>;
@group(0) @binding(4) var<storage, read_write> msa_from_target: array<f32>;
@group(0) @binding(5) var<storage, read> pair_source: array<f32>;

// 🔴 ONE THREAD AN OUTPUT CHANNEL, NOT ONE A TOKEN. A thread a token walked
// every channel in turn - 255 threads at 255 tokens, 4 workgroups on a card
// that holds thousands - and at OpenDDE's 384 x 384 that was 12 ms a trunk pass.
// Each output still sums over f in ascending order, so it is bit-identical.
const OUTPUTS: u32 = ${Math.max(pairChannels, msaChannels)}u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let slot = id.x + id.y * GRID_WIDTH * 64u;
  if (slot >= TOKENS * OUTPUTS) { return; }
  let token = slot / OUTPUTS;
  let c = slot % OUTPUTS;
  let base = token * FEATURE_WIDTH;
  let pair_base = token * PAIR_SOURCE_WIDTH;
  if (c < C_Z) {
    var left_total = 0.0;
    var right_total = 0.0;
    for (var f = 0u; f < PAIR_SOURCE_WIDTH; f += 1u) {
      let value = pair_source[pair_base + f];
      left_total += value * weights[W_LEFT + f * C_Z + c];
      right_total += value * weights[W_RIGHT + f * C_Z + c];
    }
    left[token * C_Z + c] = left_total;
    right[token * C_Z + c] = right_total;
  }
  if (c < C_M) {
    var total = 0.0;
    for (var f = 0u; f < FEATURE_WIDTH; f += 1u) {
      total += target_feat[base + f] * weights[W_MSA_TARGET + f * C_M + c];
    }
    msa_from_target[token * C_M + c] = total;
  }
}`;

  // 🔴 s_init WITHOUT THE RECYCLED TERM, which is why this is not
  // `assembleSingle`. Upstream hoists ONE `single_activations` projection above
  // the pair init and adds `s_prev` to it only afterwards, so the pair is built
  // from the un-recycled embedding. Feeding it the recycled single would be a
  // different model on every pass after the first, and identical on the first -
  // which is exactly the kind of difference a single-pass check cannot see.
  const projectSingleInit = `${common}
@group(0) @binding(0) var<storage, read> target_feat: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> single_init: array<f32>;

// One thread an output, as projectTokens.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let slot = id.x + id.y * GRID_WIDTH * 64u;
  if (slot >= TOKENS * C_S) { return; }
  let token = slot / C_S;
  let c = slot % C_S;
  var value = 0.0;
  for (var f = 0u; f < FEATURE_WIDTH; f += 1u) {
    value += target_feat[token * FEATURE_WIDTH + f] * weights[W_SINGLE + f * C_S + c];
  }
  single_init[token * C_S + c] = value;
}`;

  // One workgroup per token pair: left_i + right_j + the relative encoding's
  // gathered rows + the recycled pair. No pairs x 139 tensor anywhere.
  const pairPerThread = pairChannels % 64 === 0 && pairChannels <= 512 && relative === "gather" ? pairChannels / 64 : 0;
  const overPairThread = (body) => Array.from({ length: pairPerThread }, (_, b) => body(b)).join("\n");
  const singlePerThread = singleChannels % 64 === 0 && singleChannels <= 512 ? singleChannels / 64 : 0;
  const overSingleThread = (body) => Array.from({ length: singlePerThread }, (_, b) => body(b)).join("\n");
  const assemblePair = `${common}
@group(0) @binding(0) var<storage, read> left: array<f32>;
@group(0) @binding(1) var<storage, read> right: array<f32>;
@group(0) @binding(2) var<storage, read> previous: array<f32>;
@group(0) @binding(3) var<storage, read> features: array<i32>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read> bonds: array<f32>;
@group(0) @binding(6) var<storage, read_write> pair: array<f32>;
@group(0) @binding(7) var<uniform> row_range: vec4<u32>;
${shape.recycleDropout === true ? `// protenix's MC dropout on the recycled term (shared/af3/msa-draw.js mcDropoutKeep): this pass's key, the keep
// threshold, and 1 / (1 - rate) as bits - a buffer, not a constant, or every pass would compile its own kernel
@group(0) @binding(8) var<storage, read> drop: array<u32>;
fn mix32(v: u32) -> u32 {
  var x = v;
  x = x ^ (x >> 16u); x = x * 0x7feb352du; x = x ^ (x >> 15u); x = x * 0x846ca68bu; x = x ^ (x >> 16u);
  return x;
}
fn drop_factor(row: u32, c: u32) -> f32 {
  if (mix32(mix32(drop[0] ^ row) + c) >= drop[1]) { return bitcast<f32>(drop[2]); }
  return 0.0;
}
` : ""}
// features is five rows of TOKENS: residueIndex, tokenIndex, asymId, entityId, symId.
fn residue_index(t: u32) -> i32 { return features[t]; }
fn token_index(t: u32) -> i32 { return features[TOKENS + t]; }
fn asym_id(t: u32) -> i32 { return features[2u * TOKENS + t]; }
fn entity_id(t: u32) -> i32 { return features[3u * TOKENS + t]; }
fn sym_id(t: u32) -> i32 { return features[4u * TOKENS + t]; }

var<workgroup> normalized: array<f32, ${pairChannels}>;
var<workgroup> reduce_a: array<f32, 64>;
${variance === "fast" ? "var<workgroup> reduce_b: array<f32, 64>;\n" : ""}\

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let row = row_range.x + group.x + group.y * GRID_WIDTH;
  if (row >= row_range.y) { return; }
  let local = local_id.x;
  let i = row / TOKENS;
  let j = row % TOKENS;
  let base = row * C_Z;

  // The recycled pair, whose LayerNorm makes it nonzero even on pass one.
  var total = 0.0;
  ${variance === "fast" ? "var squares = 0.0;" : ""}
  for (var c = local; c < C_Z; c += 64u) {
    let value = previous[base + c];
    total += value;
    ${variance === "fast" ? "squares += value * value;" : ""}
  }
  reduce_a[local] = total;
  ${variance === "fast" ? "reduce_b[local] = squares;" : ""}
  workgroupBarrier();
  if (local < 32u) { reduce_a[local] += reduce_a[local + 32u]; ${variance === "fast" ? "reduce_b[local] += reduce_b[local + 32u];" : ""} }
  workgroupBarrier();
  if (local < 16u) { reduce_a[local] += reduce_a[local + 16u]; ${variance === "fast" ? "reduce_b[local] += reduce_b[local + 16u];" : ""} }
  workgroupBarrier();
  if (local < 8u) { reduce_a[local] += reduce_a[local + 8u]; ${variance === "fast" ? "reduce_b[local] += reduce_b[local + 8u];" : ""} }
  workgroupBarrier();
  if (local < 4u) { reduce_a[local] += reduce_a[local + 4u]; ${variance === "fast" ? "reduce_b[local] += reduce_b[local + 4u];" : ""} }
  workgroupBarrier();
  if (local < 2u) { reduce_a[local] += reduce_a[local + 2u]; ${variance === "fast" ? "reduce_b[local] += reduce_b[local + 2u];" : ""} }
  workgroupBarrier();
  if (local < 1u) { reduce_a[local] += reduce_a[local + 1u]; ${variance === "fast" ? "reduce_b[local] += reduce_b[local + 1u];" : ""} }
  workgroupBarrier();
  let mean = reduce_a[0] / f32(C_Z);
  ${variance === "fast"
    ? "let variance = reduce_b[0] / f32(C_Z) - mean * mean;"
    : `var centered = 0.0;
  for (var c = local; c < C_Z; c += 64u) {
    let d = previous[base + c] - mean;
    centered += d * d;
  }
  // 🔴 A BARRIER BEFORE REUSING THE REDUCTION BUFFER. Every invocation has
  // just read reduce_a[0] for the mean; writing reduce_a[local] without a
  // barrier lets a fast lane clobber slot 0 while a slow one is still reading
  // it. The result is a WRONG MEAN in some rows, some of the time - which
  // reads as a numerical problem, not a race.
  workgroupBarrier();
  reduce_a[local] = centered;
  workgroupBarrier();
  if (local < 32u) { reduce_a[local] += reduce_a[local + 32u]; }
  workgroupBarrier();
  if (local < 16u) { reduce_a[local] += reduce_a[local + 16u]; }
  workgroupBarrier();
  if (local < 8u) { reduce_a[local] += reduce_a[local + 8u]; }
  workgroupBarrier();
  if (local < 4u) { reduce_a[local] += reduce_a[local + 4u]; }
  workgroupBarrier();
  if (local < 2u) { reduce_a[local] += reduce_a[local + 2u]; }
  workgroupBarrier();
  if (local < 1u) { reduce_a[local] += reduce_a[local + 1u]; }
  workgroupBarrier();
  let variance = reduce_a[0] / f32(C_Z);`}
  let inverse_std = inverseSqrt(variance + EPSILON);
  workgroupBarrier();
  for (var c = local; c < C_Z; c += 64u) {
    normalized[c] = (previous[base + c] - mean) * inverse_std * weights[W_PREV_SCALE + c]
      + weights[W_PREV_OFFSET + c];
  }
  workgroupBarrier();

  // The relative encoding's four active columns, resolved once per pair.
  let same_chain = asym_id(i) == asym_id(j);
  let same_entity = entity_id(i) == entity_id(j);
  var bin_a = u32(2 * MAX_RELATIVE_IDX + 1);
  if (same_chain) {
    bin_a = u32(clamp_bin(residue_index(i) - residue_index(j) + MAX_RELATIVE_IDX,
                          2 * MAX_RELATIVE_IDX));
  }
  var bin_b = u32(2 * MAX_RELATIVE_IDX + 1);
  if (same_chain && residue_index(i) == residue_index(j)) {
    bin_b = u32(clamp_bin(token_index(i) - token_index(j) + MAX_RELATIVE_IDX,
                          2 * MAX_RELATIVE_IDX));
  }
  var bin_c = u32(2 * MAX_RELATIVE_CHAIN + 1);
  if (same_entity) {
    bin_c = u32(clamp_bin(sym_id(i) - sym_id(j) + MAX_RELATIVE_CHAIN,
                          2 * MAX_RELATIVE_CHAIN));
  }
  let row_a = W_POSITION + bin_a * C_Z;
  let row_b = W_POSITION + (POSITION_BINS + bin_b) * C_Z;
  let row_entity = W_POSITION + POSITION_BINS * 2u * C_Z;
  let row_c = W_POSITION + (POSITION_BINS * 2u + 1u + bin_c) * C_Z;
  var entity_flag = 0.0;
  if (same_entity) { entity_flag = 1.0; }

${pairPerThread > 0 ? `${overPairThread((b) => `  var recycled_${b} = 0.0;`)}
  for (var k = 0u; k < C_Z; k += 1u) {
    let nk = normalized[k];
    let w_row = W_PREV + k * C_Z + local;
${overPairThread((b) => `    recycled_${b} += nk * weights[w_row + ${b * 64}u];`)}
  }
  let bond_val = bonds[row];
  ${offsets.tokenBondsTypeEmbed === undefined ? "" : "let bond_type_row = W_BOND_TYPE + u32(clamp(i32(bonds[PAIRS + row]), 0, 6)) * C_Z;"}
${overPairThread((b) => `  {
    let c = local + ${b * 64}u;
    let relative_total = weights[row_a + c] + weights[row_b + c]
      + entity_flag * weights[row_entity + c] + weights[row_c + c];
    pair[base + c] = left[i * C_Z + c] + right[j * C_Z + c] + recycled_${b}${shape.recycleDropout === true ? " * drop_factor(row, c)" : ""} + relative_total
      + bond_val * weights[W_BOND + c]
${offsets.tokenBondsTypeEmbed === undefined ? "" : `      + weights[bond_type_row + c]
      + ${shape.contactTable === true ? "bonds[CONTACT_TABLE + u32(bonds[CONTACT_INDEX + row]) * C_Z + c]" : "weights[W_CONTACT_UNSPECIFIED + c]"}`}${shape.helicoContacts === true ? `
      + bonds[HELICO_TABLE + u32(bonds[HELICO_STATE + row]) * C_Z + c]` : ""};
  }`)}` : `  for (var c = local; c < C_Z; c += 64u) {
    var recycled = 0.0;
    for (var k = 0u; k < C_Z; k += 1u) {
      recycled += normalized[k] * weights[W_PREV + k * C_Z + c];
    }
    ${relative === "gather"
      ? `// The four active rows, summed directly.
    let relative_total = weights[row_a + c] + weights[row_b + c]
      + entity_flag * weights[row_entity + c] + weights[row_c + c];`
      : `// The same thing as a dense 139-wide projection, for the A/B in
    // tools/gpu/bench-relative-encoding.js. The one-hot is still built in
    // registers rather than materialised, so this is the BEST case for dense.
    var relative_total = 0.0;
    for (var f = 0u; f < RELATIVE_WIDTH; f += 1u) {
      var onehot = 0.0;
      if (f == bin_a) { onehot = 1.0; }
      if (f == POSITION_BINS + bin_b) { onehot = 1.0; }
      if (f == POSITION_BINS * 2u && same_entity) { onehot = 1.0; }
      if (f == POSITION_BINS * 2u + 1u + bin_c) { onehot = 1.0; }
      relative_total += onehot * weights[W_POSITION + f * C_Z + c];
    }`}
    // ...AND THE BOND TERM. One input feature and a bias-free Linear, so it is
    // this pair's contact flag times one weight per channel - which is zero
    // for every pair of a fold with no ligand bonds, and is why the buffer is
    // ALWAYS bound rather than branched on. Same reasoning as the recycled
    // term above: a "nothing to add yet" fast path is how a real term goes
    // missing, and here it went missing for every ligand ever folded.
    pair[base + c] = left[i * C_Z + c] + right[j * C_Z + c] + recycled${shape.recycleDropout === true ? " * drop_factor(row, c)" : ""} + relative_total
      + bonds[row] * weights[W_BOND + c]
${offsets.tokenBondsTypeEmbed === undefined ? "" : `      + weights[W_BOND_TYPE
          + u32(clamp(i32(bonds[PAIRS + row]), 0, 6)) * C_Z + c]
      + ${shape.contactTable === true ? "bonds[CONTACT_TABLE + u32(bonds[CONTACT_INDEX + row]) * C_Z + c]" : "weights[W_CONTACT_UNSPECIFIED + c]"}`}${shape.helicoContacts === true ? `
      + bonds[HELICO_TABLE + u32(bonds[HELICO_STATE + row]) * C_Z + c]` : ""};
  }`}
}`;

  // The MSA track: a one-hot residue code plus two deletion scalars.
  const assembleMsa = `${common}
@group(0) @binding(0) var<storage, read> codes: array<i32>;
@group(0) @binding(1) var<storage, read> deletions: array<f32>;
@group(0) @binding(2) var<storage, read> msa_from_target: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> msa: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = id.x + id.y * GRID_WIDTH * 64u;
  if (row >= SEQUENCES * TOKENS) { return; }
  let token = row % TOKENS;
  ${shape.msaPairedCells === true ? `// (a cell's species-pairing flag rides in the code: PAIRED_CODE_OFFSET, shared/af3/msa-draw.js)
  let paired = codes[row] >= ${PAIRED_CODE_OFFSET / 2};
  let code = select(codes[row], codes[row] - ${PAIRED_CODE_OFFSET}, paired);` : "let code = codes[row];"}
  let raw = deletions[row];
  let clamped = min(max(raw, 0.0), 1.0);
  // ...arctan-squashed, not clipped, so a deep deletion column stays distinct.
  let squashed = atan(raw / 3.0) * (2.0 / ${Math.PI});
  for (var c = 0u; c < C_M; c += 1u) {
    var total = clamped * weights[W_MSA + 32u * C_M + c]
      + squashed * weights[W_MSA + 33u * C_M + c];
    if (code >= 0 && code < 32) {
      total += weights[W_MSA + u32(code) * C_M + c];
    }${offsets.boltz2DnMsa === undefined ? "" : `
    // boltz2's DN: a DNA column's class 30, marked on the host (hasDnRow)
    if (code == ${DN_CODE}) {
      total += weights[W_MSA + 30u * C_M + c] + weights[W_DN_MSA + c];
    }`}
${msaFeatureWidth > 34 && shape.msaPairedCells === true ? `    // Boltz-2's and RoseTTAFold3's species-pairing flag, a cell at a time (family-msa.js)
    if (paired) { total += weights[W_MSA + 34u * C_M + c]; }` : ""}\
${msaFeatureWidth > 34 && shape.msaPairedCells !== true && pairedQueryRow ? `    // boltz2's paired flag: column 34, 1 on the query row and 0 elsewhere.
    // rosettafold3 has the column and leaves it ZERO, so this term is absent
    // there and the kernel is byte-identical to a 34-column one.
    // See msaFeatures in embedder.js.
    if (row < TOKENS) { total += weights[W_MSA + 34u * C_M + c]; }` : ""}
    msa[row * C_M + c] = total + msa_from_target[token * C_M + c];
  }
}`;

  const assembleSingle = `${common}
@group(0) @binding(0) var<storage, read> target_feat: array<f32>;
@group(0) @binding(1) var<storage, read> previous: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> single: array<f32>;

var<workgroup> normalized: array<f32, ${singleChannels}>;
var<workgroup> reduce_a: array<f32, 64>;
${variance === "fast" ? "var<workgroup> reduce_b: array<f32, 64>;\n" : ""}\

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {
  let token = group.x;
  if (token >= TOKENS) { return; }
  let local = local_id.x;
  let base = token * C_S;

  var total = 0.0;
  ${variance === "fast" ? "var squares = 0.0;" : ""}
  for (var c = local; c < C_S; c += 64u) {
    let value = previous[base + c];
    total += value;
    ${variance === "fast" ? "squares += value * value;" : ""}
  }
  reduce_a[local] = total;
  ${variance === "fast" ? "reduce_b[local] = squares;" : ""}
  workgroupBarrier();
  if (local < 32u) { reduce_a[local] += reduce_a[local + 32u]; ${variance === "fast" ? "reduce_b[local] += reduce_b[local + 32u];" : ""} }
  workgroupBarrier();
  if (local < 16u) { reduce_a[local] += reduce_a[local + 16u]; ${variance === "fast" ? "reduce_b[local] += reduce_b[local + 16u];" : ""} }
  workgroupBarrier();
  if (local < 8u) { reduce_a[local] += reduce_a[local + 8u]; ${variance === "fast" ? "reduce_b[local] += reduce_b[local + 8u];" : ""} }
  workgroupBarrier();
  if (local < 4u) { reduce_a[local] += reduce_a[local + 4u]; ${variance === "fast" ? "reduce_b[local] += reduce_b[local + 4u];" : ""} }
  workgroupBarrier();
  if (local < 2u) { reduce_a[local] += reduce_a[local + 2u]; ${variance === "fast" ? "reduce_b[local] += reduce_b[local + 2u];" : ""} }
  workgroupBarrier();
  if (local < 1u) { reduce_a[local] += reduce_a[local + 1u]; ${variance === "fast" ? "reduce_b[local] += reduce_b[local + 1u];" : ""} }
  workgroupBarrier();
  let mean = reduce_a[0] / f32(C_S);
  ${variance === "fast"
    ? "let variance = reduce_b[0] / f32(C_S) - mean * mean;"
    : `var centered = 0.0;
  for (var c = local; c < C_S; c += 64u) {
    let d = previous[base + c] - mean;
    centered += d * d;
  }
  // 🔴 A BARRIER BEFORE REUSING THE REDUCTION BUFFER. Every invocation has
  // just read reduce_a[0] for the mean; writing reduce_a[local] without a
  // barrier lets a fast lane clobber slot 0 while a slow one is still reading
  // it. The result is a WRONG MEAN in some rows, some of the time - which
  // reads as a numerical problem, not a race.
  workgroupBarrier();
  reduce_a[local] = centered;
  workgroupBarrier();
  if (local < 32u) { reduce_a[local] += reduce_a[local + 32u]; }
  workgroupBarrier();
  if (local < 16u) { reduce_a[local] += reduce_a[local + 16u]; }
  workgroupBarrier();
  if (local < 8u) { reduce_a[local] += reduce_a[local + 8u]; }
  workgroupBarrier();
  if (local < 4u) { reduce_a[local] += reduce_a[local + 4u]; }
  workgroupBarrier();
  if (local < 2u) { reduce_a[local] += reduce_a[local + 2u]; }
  workgroupBarrier();
  if (local < 1u) { reduce_a[local] += reduce_a[local + 1u]; }
  workgroupBarrier();
  let variance = reduce_a[0] / f32(C_S);`}
  let inverse_std = inverseSqrt(variance + EPSILON);
  workgroupBarrier();
  for (var c = local; c < C_S; c += 64u) {
    normalized[c] = (previous[base + c] - mean) * inverse_std
      * weights[W_PREV_SINGLE_SCALE + c] + weights[W_PREV_SINGLE_OFFSET + c];
  }
  workgroupBarrier();

${singlePerThread > 0 ? `${overSingleThread((b) => `  var value_${b} = 0.0;`)}
  let tf_base = token * FEATURE_WIDTH;
  for (var f = 0u; f < FEATURE_WIDTH; f += 1u) {
    let tf = target_feat[tf_base + f];
    let w_row = W_SINGLE + f * C_S + local;
${overSingleThread((b) => `    value_${b} += tf * weights[w_row + ${b * 64}u];`)}
  }
  for (var k = 0u; k < C_S; k += 1u) {
    let nk = normalized[k];
    let w_row = W_PREV_SINGLE + k * C_S + local;
${overSingleThread((b) => `    value_${b} += nk * weights[w_row + ${b * 64}u];`)}
  }
${overSingleThread((b) => `  single[base + local + ${b * 64}u] = value_${b};`)}` : `  for (var c = local; c < C_S; c += 64u) {
    var value = 0.0;
    for (var f = 0u; f < FEATURE_WIDTH; f += 1u) {
      value += target_feat[token * FEATURE_WIDTH + f] * weights[W_SINGLE + f * C_S + c];
    }
    for (var k = 0u; k < C_S; k += 1u) {
      value += normalized[k] * weights[W_PREV_SINGLE + k * C_S + c];
    }
    single[base + c] = value;
  }`}
}`;

  return { projectTokens, projectSingleInit, assemblePair, assembleMsa, assembleSingle };
}

export class Af3EmbedderGpu {
  constructor(device) {
    this.device = device;
    this.allocator = new GpuBufferAllocator(device);
    this.pipelines = pipelineCacheForDevice(device);
  }

  /**
   * @param {{tokens: number, sequences: number, targetFeat: Float32Array,
   *          features: {residueIndex, tokenIndex, asymId, entityId, symId},
   *          msaRows: ArrayLike<number>, deletionMatrix: ArrayLike<number>,
   *          previousPair?: Float32Array, previousSingle?: Float32Array}} input
   * @param {object} weights the twelve tensors in ORDER, plus the channel counts
   */
  async run(input, weights, options = {}) {
    const { tokens, sequences } = input;
    const pairChannels = weights.pairChannels;
    const singleChannels = weights.singleChannels;
    const msaChannels = weights.msaChannels;
    const featureWidth = weights.targetFeatWidth;
    const pairs = tokens * tokens;
    const rows = sequences * tokens;
    const epsilon = options.epsilon ?? 1e-5;
    const variance = options.variance ?? "fast";
    // 🔴 `compileOnly` BUILDS THE PIPELINES AND RETURNS, for Af3TrunkGpu.warm:
    // no input is read, nothing is allocated.
    const compileOnly = options.compileOnly === true;
    if (!compileOnly && input.targetFeat.length !== tokens * featureWidth) {
      throw new Error(`targetFeat has ${input.targetFeat.length} elements; `
        + `expected ${tokens * featureWidth}`);
    }
    if (!compileOnly && input.bondMatrix !== undefined && input.bondMatrix.length !== pairs) {
      throw new Error(`bondMatrix has ${input.bondMatrix.length} elements; `
        + `expected ${pairs}`);
    }

    // 🔴 THE PAIR'S SOURCE IS A DIALECT QUESTION AND GOES IN THE CACHE KEY.
    // Two bundles at the same shape generate DIFFERENT kernels here - the pair
    // projection reads 384 channels of s_init under OpenDDE and 447 of
    // target_feat under stock AF3 - and a key that could not tell them apart
    // would hand the second bundle the first one's shader.
    if (weights.dialect?.pairInitFromSingle === undefined) {
      throw new Error("weights.dialect.pairInitFromSingle has no default: stock "
        + "AF3 builds the pair from target_feat and OpenDDE from s_init");
    }
    const pairInitFromSingle = weights.dialect.pairInitFromSingle;
    const packed = packEmbedderWeights(weights);
    const shape = { tokens, sequences, featureWidth, pairChannels, singleChannels,
                    msaChannels, pairInitFromSingle,
                    msaFeatureWidth: weights.msaActivations.length / msaChannels,
                    // (rf3: the query row is paired once an alignment adds a row - msaPairedQueryRowAligned)
                    // ...and only on a pass whose MSA draw kept the query as its row 0 (shared/af3/msa-draw.js:
                    // af3-any-model's flag is on the row whose ORIGIN is the query, and a draw can leave it out)
                    msaPairedQueryRow: (weights.dialect.msaPairedQueryRow
                      || (weights.dialect.msaPairedQueryRowAligned === true && sequences > 1))
                      && input.msaQueryDrawn !== false,
                    // ...or, where the family built its own MSA (family-msa.js), the flag a cell
                    msaPairedCells: input.msaPaired !== undefined
                      && weights.msaActivations.length / msaChannels > 34,
                    // (protenix's MC dropout on the recycled term, this pass: {key, threshold, scale} - fold.js)
                    recycleDropout: input.recycleDropout !== undefined,
                    // (boltz2's pocket and contact constraints: the per-pair term read from a table - see below)
                    contactTable: hasBondTypes(weights) && input.contactConditioning !== undefined,
                    // (helico's contact map: pair[i][j] += helicoContact[state[i][j]] - see the bonds buffer below)
                    helicoContacts: input.contactState !== undefined };
    // 🔴 helico's contact table goes with its map, both ways (colabfold-cuda trunk.cuh helicoContacts refuses the same):
    // a map without a 3 x C_z table would fold as though no map were given, and boltz2's bond-type planes would collide
    // with its two (the bonds buffer below holds one model's extra planes, never both)
    if (shape.helicoContacts) {
      if (weights.helicoContact == null || weights.helicoContact.length !== 3 * pairChannels) {
        throw new Error(`the input carries a contact map and these weights have no 3 x ${pairChannels} contact table (Helico's)`);
      }
      if (hasBondTypes(weights)) throw new Error("a contact map and boltz2's bond-type embedding in one fold: no model has both");
    }
    const sources = createEmbedderShaders(shape, packed.offsets, epsilon, variance,
                                          options.relative ?? "gather");
    const key = `af3-embed:${tokens}:${sequences}:${featureWidth}:${pairChannels}`
      + `:${singleChannels}:${msaChannels}:${epsilon}:${variance}`
      + `:${options.relative ?? "gather"}:${pairInitFromSingle}`
      // boltz2's two extra z-init terms change the generated source and no
      // dimension above can see it; see `embedderOrder`.
      + `:bt${hasBondTypes(weights)}:mw${shape.msaFeatureWidth}`
      // ...and the paired column's VALUE, which is a term in the source.
      + `:pq${shape.msaPairedQueryRow}:pc${shape.msaPairedCells}`
      // ...and boltz2's DN row, a term in the source likewise
      + `:dn${hasDnRow(weights)}`
      // ...and protenix's MC dropout, which binds an eighth buffer and multiplies the recycled term
      + `:md${shape.recycleDropout}`
      // ...and boltz2's constraint table, which replaces the unspecified constant's read in the source
      + `:ct${shape.contactTable}`
      // ...and helico's contact table, a term in the source (appended only where present: every other key unchanged)
      + (shape.helicoContacts ? ":hc" : "");
    // Compiled together, not one after another: the browser builds them in
    // parallel, and a serial loop put every one of them on a cold fold's path.
    const compiled = Object.fromEntries(await Promise.all(Object.entries(sources).map(
      async ([name, source]) => [name, await this.pipelines.get(`${key}:${name}`, source)])));
    if (compileOnly) return undefined;

    // The five integer feature rows, packed in the order the shader indexes.
    const featureData = new Int32Array(5 * tokens);
    const names = ["residueIndex", "tokenIndex", "asymId", "entityId", "symId"];
    names.forEach((name, index) => {
      const source = input.features[name];
      if (source === undefined) throw new Error(`features.${name} is required`);
      for (let t = 0; t < tokens; t += 1) featureData[index * tokens + t] = source[t];
    });

    const storage = GPUBufferUsage.STORAGE;
    const allocations = [];
    const keep = (allocation) => { allocations.push(allocation); return allocation; };
    try {
      const targetFeat = keep(this.allocator.upload("af3-embed.target", input.targetFeat, storage));
      const weightBuffer = keep(this.allocator.upload("af3-embed.weights", packed.data, storage));
      const features = keep(this.allocator.upload("af3-embed.features", featureData, storage));
      const codeRows = Int32Array.from(input.msaRows);
      // (boltz2's DN: a DNA column's class 30 marked, so the variant adds Boltz's DNA-unknown row - hasDnRow)
      if (hasDnRow(weights)) {
        if (input.isDna === undefined) throw new Error("boltz2's DN row needs the batch's isDna");
        for (let at = 0; at < codeRows.length; at += 1) {
          if (codeRows[at] === 30 && input.isDna[at % tokens]) codeRows[at] = DN_CODE;
        }
      }
      // (after the DN mark, which reads the plain code)
      const codes = keep(this.allocator.upload("af3-embed.codes",
        shape.msaPairedCells ? markPairedCodes(codeRows, input.msaPaired) : codeRows, storage));
      const deletions = keep(this.allocator.upload("af3-embed.deletions",
        Float32Array.from(input.deletionMatrix), storage));
      // 🔴 ALWAYS PRESENT, even on pass one - see the note at the top. And in
      // one of three forms: the previous pass's buffer, still on the device
      // (the fold's recycle loop); a host array (a resumed trunk, or a caller
      // that has one); or nothing, meaning pass one's zeros - cleared on the
      // device rather than allocated on the host and uploaded, which at 255
      // tokens was a 33 MiB array and 30 ms. The same zeros, so bit-identical.
      const pendingClears = [];
      const zeroed = (label, bytes) => {
        const allocation = keep(this.allocator.allocate(label, bytes,
          storage | GPUBufferUsage.COPY_DST));
        pendingClears.push(allocation.buffer);
        return allocation;
      };
      const recycled = (buffer, array, label, bytes) => (buffer !== undefined ? { buffer }
        : array !== undefined ? keep(this.allocator.upload(label, array, storage))
          : zeroed(label, bytes));
      const previousPair = recycled(input.previousPairBuffer, input.previousPair,
        "af3-embed.previous-pair", pairs * pairChannels * 4);
      // 🔴 ALWAYS BOUND, LIKE THE RECYCLED PAIR ABOVE. A fold with no ligand
      // has an all-zero contact matrix, and against a bias-free Linear that
      // adds exactly zero - so there is nothing to gain from a branch and one
      // more place for the term to go missing. featurise.js only allocates the
      // matrix when some ligand has bonds, hence the fallback here.
      // 🔴 TWO PLANES IN ONE BINDING WHERE THE MODEL HAS BOND TYPES: the
      // contact flag first, then the bond ORDER. boltz2's z-init reads both
      // and every other model reads only the first, so a seventh binding would
      // exist for one dialect - and the second plane is PAIRS floats, which is
      // the same upload the first already is.
      const bondTypes = hasBondTypes(weights);
      // 🔴 AND, WITH A POCKET OR CONTACT CONSTRAINT, TWO MORE: each pair's row of the constraint table, then the
      // table - boltz2's contact conditioning, whose term depends on a pair's (class, distance) alone, so the few
      // distinct ones are computed on the host from this site's weights (constraints.js boltz2ContactTable). The
      // table's rows are WHOLE terms: they replace the unspecified constant, which is row 0 of an unconstrained one.
      const bondMatrix = keep(this.allocator.upload("af3-embed.bonds", (() => {
        const contact = input.bondMatrix ?? new Float32Array(pairs);
        // 🔴 helico: the bond plane, then each pair's contact STATE (0 unknown, 1 no contact, 2 contact), then the
        // 3 x C_z table - the twin of colabfold-cuda's addConstraintTable over batch.contactState. Every pass, as
        // z_init is rebuilt every pass; with no map nothing is added (Helico's fold(contacts=None))
        if (shape.helicoContacts) {
          if (input.contactState.length !== pairs) {
            throw new Error(`contactState has ${input.contactState.length} entries; expected ${pairs}`);
          }
          const packed = new Float32Array(2 * pairs + weights.helicoContact.length);
          packed.set(contact, 0);
          packed.set(input.contactState, pairs);
          packed.set(weights.helicoContact, 2 * pairs);
          return packed;
        }
        if (!bondTypes) return contact;
        const table = shape.contactTable ? boltz2ContactTable(input.contactConditioning, input.contactThreshold, {
          fourierWeights: weights.contactFourierWeights, fourierBias: weights.contactFourierBias,
          encoderWeights: weights.contactEncoderWeights, encoderBias: weights.contactEncoderBias,
          unspecified: weights.contactEncodingUnspecified, unselected: weights.contactEncodingUnselected,
        }) : null;
        const packed = new Float32Array(pairs * (table === null ? 2 : 3) + (table?.table.length ?? 0));
        packed.set(contact, 0);
        if (input.bondOrderMatrix !== undefined) packed.set(boltzBondTypes(input.bondOrderMatrix), pairs);
        if (table !== null) {
          packed.set(table.index, 2 * pairs);
          packed.set(table.table, 3 * pairs);
        }
        return packed;
      })(), storage));
      const previousSingle = recycled(input.previousSingleBuffer, input.previousSingle,
        "af3-embed.previous-single", tokens * singleChannels * 4);

      const left = keep(this.allocator.allocate("af3-embed.left", tokens * pairChannels * 4, storage));
      const right = keep(this.allocator.allocate("af3-embed.right", tokens * pairChannels * 4, storage));
      const msaFromTarget = keep(this.allocator.allocate(
        "af3-embed.msa-from-target", tokens * msaChannels * 4, storage));
      const pair = keep(this.allocator.allocate(
        "af3-embed.pair", pairs * pairChannels * 4, storage | GPUBufferUsage.COPY_SRC));
      const msa = keep(this.allocator.allocate(
        "af3-embed.msa", rows * msaChannels * 4, storage | GPUBufferUsage.COPY_SRC));
      const single = keep(this.allocator.allocate(
        "af3-embed.single", tokens * singleChannels * 4, storage | GPUBufferUsage.COPY_SRC));
      // 🔴 ON THE DEVICE WHEN THE TRUNK ASKS, because every reader of these
      // three is a GPU stage. Read back, each was a drain and a bus crossing
      // between stages whose own GPU work is a few milliseconds - see the note
      // on `keepOnDevice` in trunk.js for what that cost a pass.
      const keepOnDevice = options.keepOnDevice === true;
      if (keepOnDevice && options.validation === undefined) {
        throw new Error("keepOnDevice needs options.validation: nothing here awaits the scope");
      }
      const readback = keepOnDevice ? undefined : {
        pair: keep(this.allocator.allocate("af3-embed.rb-pair", pairs * pairChannels * 4,
          GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)),
        msa: keep(this.allocator.allocate("af3-embed.rb-msa", rows * msaChannels * 4,
          GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)),
        single: keep(this.allocator.allocate("af3-embed.rb-single", tokens * singleChannels * 4,
          GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)),
      };

      if (options.validation !== undefined) options.validation.begin();
      else this.device.pushErrorScope("validation");
      let encoder = this.device.createCommandEncoder({ label: "af3-embedder" });
      for (const buffer of pendingClears) encoder.clearBuffer(buffer);
      const batchPasses = deviceTuning(this.device).batchComputePasses !== false;
      let openPass = null;
      const passFor = (label) => {
        if (!batchPasses) return encoder.beginComputePass({ label });
        if (openPass === null) openPass = encoder.beginComputePass({ label: "af3-embedder" });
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
          entries: buffers.map((allocation, binding) => ({
            binding, resource: { buffer: allocation.buffer },
          })),
        }));
        pass.dispatchWorkgroups(x, y);
        if (!batchPasses) pass.end();
      };
      const spread = (groups) => [Math.min(groups, GRID_WIDTH), Math.ceil(groups / GRID_WIDTH)];

      // 🔴 UNDER OpenDDE THE PAIR IS BUILT FROM s_init, SO s_init HAS TO EXIST
      // FIRST. Under stock AF3 target_feat is bound to both slots and this
      // extra pass does not run at all, which is what keeps that path
      // bit-identical.
      let pairSource = targetFeat;
      if (pairInitFromSingle) {
        const singleInit = keep(this.allocator.allocate(
          "af3-embed.single-init", tokens * singleChannels * 4, storage));
        run("embed.project-single-init", compiled.projectSingleInit,
            [targetFeat, weightBuffer, singleInit],
            ...spread(Math.ceil(tokens * singleChannels / 64)));
        pairSource = singleInit;
      }
      run("embed.project-tokens", compiled.projectTokens,
          [targetFeat, weightBuffer, left, right, msaFromTarget, pairSource],
          ...spread(Math.ceil(tokens * Math.max(pairChannels, msaChannels) / 64)));
      const dropBuffers = [];
      if (input.recycleDropout !== undefined) {
        const { key, threshold, scale } = input.recycleDropout;
        const words = Uint32Array.of(key, threshold, new Uint32Array(Float32Array.of(scale).buffer)[0], 0);
        dropBuffers.push(keep(this.allocator.upload("af3-embed.drop", words, storage)));
      }
      // A pair is its own in this kernel, and the whole of them is one dispatch of 175 to 330 ms on an A10 at 600 tokens.
      for (const { first, count } of rowPieces(pairs, pairChannels * pairChannels, EMBED_PAIR_STEP_WORK)) {
        const rowRange = keep(this.allocator.upload("af3-embed.row-range", new Uint32Array([first, first + count, 0, 0]),
                                                    GPUBufferUsage.UNIFORM));
        const perPair = spread(count);
        run("embed.assemble-pair", compiled.assemblePair,
            [left, right, previousPair, features, weightBuffer, bondMatrix, pair, rowRange, ...dropBuffers],
            perPair[0], perPair[1]);
        endPass();
        this.device.queue.submit([encoder.finish()]);
        encoder = this.device.createCommandEncoder({ label: "af3-embedder" });
      }
      const perRow = spread(Math.ceil(rows / 64));
      run("embed.assemble-msa", compiled.assembleMsa,
          [codes, deletions, msaFromTarget, weightBuffer, msa], perRow[0], perRow[1]);
      run("embed.assemble-single", compiled.assembleSingle,
          [targetFeat, previousSingle, weightBuffer, single], tokens);
      endPass();

      if (keepOnDevice) {
        const start = performance.now();
        this.device.queue.submit([encoder.finish()]);
        options.validation.end("embedder");
        // Handed to the caller, who releases them; taken out of this list so
        // the `finally` below does not destroy what it just gave away.
        for (const owned of [pair, msa, single]) allocations.splice(allocations.indexOf(owned), 1);
        return {
          pairAllocation: pair, msaAllocation: msa, singleAllocation: single,
          elapsedMilliseconds: performance.now() - start,
          memory: this.allocator.snapshot(),
        };
      }
      encoder.copyBufferToBuffer(pair.buffer, 0, readback.pair.buffer, 0, pairs * pairChannels * 4);
      encoder.copyBufferToBuffer(msa.buffer, 0, readback.msa.buffer, 0, rows * msaChannels * 4);
      encoder.copyBufferToBuffer(single.buffer, 0, readback.single.buffer, 0,
                                 tokens * singleChannels * 4);

      const start = performance.now();
      this.device.queue.submit([encoder.finish()]);
      const error = await this.device.popErrorScope();
      if (error !== null) throw new Error(`WebGPU validation failed: ${error.message}`);
      const read = async (allocation) => {
        await allocation.buffer.mapAsync(GPUMapMode.READ);
        const copy = new Float32Array(allocation.buffer.getMappedRange().slice(0));
        allocation.buffer.unmap();
        return copy;
      };
      return {
        pair: await read(readback.pair),
        msa: await read(readback.msa),
        single: await read(readback.single),
        elapsedMilliseconds: performance.now() - start,
        memory: this.allocator.snapshot(),
      };
    } finally {
      for (let index = allocations.length - 1; index >= 0; index -= 1) allocations[index].release();
    }
  }
}
