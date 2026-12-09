/**
 * Loading AF3's weights, over http - for the checkers and for the page.
 *
 * The per-kernel checkers each build the one bundle they need inline, which
 * keeps them readable on their own. Anything that needs a WHOLE STAGE - the
 * trunk, and the diffusion and confidence heads after it - wants this instead:
 * the bundles are long, and a typo in one leaf name of one of them surfaces as
 * a numerical disagreement rather than a missing key.
 */
import { HttpTensorStore } from "../../bundles/http-tensor-store.js";
import { dialectFor } from "../dialect.js";

export const MANIFEST = "/model-af3-full-f32/manifest.json";
const EVO = "diffuser/evoformer";
const MSA_STACK = `${EVO}/__layer_stack_no_per_layer/msa_stack`;
const PAIRFORMER = `${EVO}/__layer_stack_no_per_layer_1/trunk_pairformer`;
// Mol-1's split trunk: eight PairMixer blocks (pairformer blocks with no triangle attention, at the full pair width)
// take haiku's second layer stack, and the narrower pairformer the third
const PAIRMIXER = `${EVO}/__layer_stack_no_per_layer_1/trunk_pairmixer`;
const PAIRFORMER_AFTER_MIXER = `${EVO}/__layer_stack_no_per_layer_2/trunk_pairformer`;
const TEMPLATE = `${EVO}/template_embedding`;
const TEMPLATE_SINGLE = `${TEMPLATE}/single_template_embedding`;
const CONFIDENCE = "diffuser/confidence_head";
const CONFIDENCE_STACK = `${CONFIDENCE}/__layer_stack_no_per_layer/confidence_pairformer`;
const TEMPLATE_STACK =
  `${TEMPLATE_SINGLE}/__layer_stack_no_per_layer/template_embedding_iteration`;
// 🔴 THE FUSED TEMPLATE EMBEDDER LIVES UNDER DIFFERENT SCOPES ENTIRELY.
// protenix2 and boltz2 run the same module, and the tensors sit one level up
// with names of their own - `template_embedding/__layer_stack_no_per_layer/
// tmpl_pairformer` rather than `.../single_template_embedding/...
// template_embedding_iteration`. There is no `single_template_embedding` node
// at all, which is why the AF3 loader's first read raised "missing tensor
// .../single_template_embedding/query_embedding".
const TEMPLATE_FUSED_STACK =
  `${TEMPLATE}/__layer_stack_no_per_layer/tmpl_pairformer`;

/**
 * Quantise-dequantise a tensor in place, so the model runs at a storage
 * precision without needing a packed format or new kernels yet.
 *
 * 🔴 THIS MEASURES ACCURACY, NOT SIZE. The values come back as float32, so
 * nothing gets smaller here - what it answers is whether a scheme is USABLE,
 * which is the question that has to be settled before packing anything.
 *
 * @param {"sym"|"asym"} mode asymmetric carries a zero point per group
 * @param {number} bits
 * @param {number} group weights sharing one scale
 * @param {boolean} search pick each group's range to minimise its error rather
 *   than taking it from the extremes
 */
export function quantiseInPlace(values, { bits, group, mode = "asym", search = false }) {
  // 🔴 SYMMETRIC CODES ARE SIGNED AND ASYMMETRIC ONES ARE NOT. Clamping a
  // symmetric code to [0, levels] zeroes every negative weight - half of them -
  // which does not crash, does not NaN, and folds a protein into a hairball.
  // It showed up as the trunk disagreeing with AF3 by relRMS 20.
  const levels = mode === "sym" ? (1 << (bits - 1)) - 1 : (1 << bits) - 1;
  const lowest = mode === "sym" ? -levels - 1 : 0;
  const clips = search ? [0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0] : [1.0];
  for (let start = 0; start < values.length; start += group) {
    const end = Math.min(start + group, values.length);
    let low = Infinity;
    let high = -Infinity;
    for (let i = start; i < end; i += 1) {
      if (values[i] < low) low = values[i];
      if (values[i] > high) high = values[i];
    }
    let bestError = Infinity;
    let bestScale = 0;
    let bestZero = 0;
    for (const clip of clips) {
      let scale;
      let zero;
      if (mode === "sym") {
        const extent = Math.max(Math.abs(low), Math.abs(high)) * clip;
        scale = extent / levels;
        zero = 0;
      } else {
        const mid = (high + low) / 2;
        const half = ((high - low) / 2) * clip;
        scale = (2 * half) / levels;
        zero = mid - half;
      }
      if (scale === 0) { scale = 1; }
      let error = 0;
      for (let i = start; i < end; i += 1) {
        const q = Math.max(lowest, Math.min(levels, Math.round((values[i] - zero) / scale)));
        const d = q * scale + zero - values[i];
        error += d * d;
      }
      if (error < bestError) { bestError = error; bestScale = scale; bestZero = zero; }
    }
    for (let i = start; i < end; i += 1) {
      const q = Math.max(lowest, Math.min(levels, Math.round((values[i] - bestZero) / bestScale)));
      values[i] = q * bestScale + bestZero;
    }
  }
  return values;
}

/**
 * 🔴 NORMS, OFFSETS AND BIASES STAY FLOAT32. They are a fraction of a percent
 * of the parameters and the worst possible thing to group-quantise: a 128-wide
 * LayerNorm scale is two groups, so two scales carry the whole tensor, and that
 * tensor's whole job is to set the scale of what follows.
 */
const KEEP_FLOAT32 = /\/(scale|offset|bias)$|_bias$|_weight$|\/output_b$/;

export async function openAf3Store(manifest = MANIFEST, quant = null, onProgress = undefined) {
  const store = await HttpTensorStore.open(manifest, onProgress);
  if (quant === null || quant === undefined) return store;
  // 🔴 SEVEN TOOLS PASSED `{ fetchImplementation: fetch }` HERE. It is not a
  // quantisation spec, so quantiseInPlace ran with an undefined group, walked
  // no groups, and changed nothing - while Float32Array.from copied every
  // tensor in the model. The measured cost on the full manifest was heap 760
  // MiB -> 1340 MiB and a pass over 1.4 GiB of floats, for no effect at all.
  // Naming the mistake is cheaper than measuring it again.
  if (typeof quant !== "object" || !Number.isInteger(quant.bits) || !Number.isInteger(quant.group)) {
    throw new TypeError("openAf3Store's second argument is a quantisation spec"
      + " needing integer bits and group; pass null for the model as exported");
  }
  const cache = new Map();
  const original = store.tensor.bind(store);
  store.tensor = async (name) => {
    if (cache.has(name)) return cache.get(name);
    const values = await original(name);
    const output = KEEP_FLOAT32.test(name)
      ? values
      : quantiseInPlace(Float32Array.from(values), quant);
    cache.set(name, output);
    return output;
  };
  return store;
}

/** One tensor, whole. */
export function tensor(store, name) {
  return store.tensor(name);
}

/**
 * A block's slice of a stacked tensor, as a THUNK that decodes when it is read.
 *
 * 🔴 THE TRUNK'S WEIGHTS ARE 562 MiB OF FLOAT32 AND THE DEVICE ALREADY HAS THEM.
 * The 48 pairformer blocks are stored as one tensor each with the block as the
 * leading axis, and every block took its slice by decoding the whole tensor -
 * so loading a model put 562 MiB on the heap and left it there, beside the same
 * numbers resident on the GPU. Reading a range instead means one block's
 * weights exist while it is being packed for upload and not after.
 *
 * The thunk carries its tensor name so openFields can bring the shard in before
 * anything reads it; tensorRangeSync is synchronous so this can sit behind a
 * property getter.
 */
export function stacked(store, name, index, dims = 1) {
  const shape = store.shape(name);
  // ...`dims` is how many LEADING axes the stack occupies: the diffusion
  // transformer nests a stack of six inside a stack of four, so its blocks are
  // indexed over both.
  const count = dims === 2 ? shape[0] * shape[1] : shape[0];
  if (index >= count) throw new Error(`${name} has ${count} blocks; asked for ${index}`);
  const stride = shape.slice(dims).reduce((product, value) => product * value, 1);
  const thunk = () => store.tensorRangeSync(name, index * stride, stride);
  thunk.tensorName = name;
  thunk.blockIndex = index;
  thunk.blockDims = dims;
  // 🔴 AND WHERE THE VALUES COME FROM, NOT ONLY WHAT THEY ARE. A caller that
  // means to decode this range somewhere other than the main thread needs the
  // store and the range, and calling the thunk to find out would be the decode
  // it is trying to avoid. See HttpTensorStore.tensorSource.
  thunk.store = store;
  thunk.first = index * stride;
  thunk.count = stride;
  return thunk;
}

/**
 * `stacked`, but null where the bundle does not carry the tensor at all.
 *
 * 🔴 FOR A CONVENTION A SECOND MODEL ADDS AND AlphaFold 3 HAS NO NAME FOR.
 * boltz2's conditioned transition carries an extra up-gate (`ffw_a_to_b`) that
 * every other family lacks, and asking `stacked` for it throws inside
 * `store.shape`. Gating on the WEIGHT rather than on a model name is the same
 * rule the LayerNorm offsets follow: the converter has already decided, and a
 * second list of model names is a second thing to keep in step.
 */
export function stackedIfPresent(store, name, index, dims = 1) {
  return store.manifest?.tensors?.[name] === undefined
    ? null : stacked(store, name, index, dims);
}

/** Every tensor a descriptor will read, so their shards can be opened at once. */
function fieldNames(fields, into = []) {
  for (const value of Object.values(fields)) {
    if (typeof value === "function") into.push(value.tensorName);
    else if (value !== null && typeof value === "object" && !ArrayBuffer.isView(value)) {
      fieldNames(value, into);
    }
  }
  return into;
}

/**
 * A descriptor's thunks turned into properties that decode on first read.
 *
 * 🔴 MEMOISED, AND CLEARED ONLY ON REQUEST. A getter that decoded on EVERY read
 * would be a trap for the CPU reference paths, which read a weight inside a
 * loop over residues; with the memo they behave exactly as they did when the
 * arrays were eager. What changes is that a consumer which knows it is finished
 * - the GPU block encoder, once the weights are resident on the device - can
 * say so with releaseWeights and get the memory back.
 */
/** A descriptor's shape, with zeros where its values would be; see `bind`. */
function standIn(fields) {
  const object = {};
  for (const [key, value] of Object.entries(fields)) {
    if (typeof value === "function") {
      if (!Number.isInteger(value.count)) {
        throw new Error(`${value.tensorName ?? key} has no count; a stand-in needs one`);
      }
      object[key] = new Float32Array(value.count);
    } else if (value !== null && typeof value === "object" && !ArrayBuffer.isView(value)) {
      object[key] = standIn(value);
    } else {
      object[key] = value;
    }
  }
  return object;
}

function materialise(fields, memo) {
  const object = {};
  Object.defineProperty(object, SOURCES, { value: fields });
  for (const [key, value] of Object.entries(fields)) {
    if (typeof value === "function") {
      Object.defineProperty(object, key, {
        enumerable: true,
        get() {
          let held = memo.get(value);
          if (held === undefined) { held = value(); memo.set(value, held); }
          return held;
        },
      });
    } else if (value !== null && typeof value === "object" && !ArrayBuffer.isView(value)) {
      object[key] = materialise(value, memo);
    } else {
      object[key] = value;
    }
  }
  return object;
}

const RELEASE = Symbol("release decoded weights");

/**
 * The thunks behind a bound descriptor, for a caller that wants the SOURCE of
 * a weight rather than its values - see `stacked`.
 *
 * 🔴 A SYMBOL, SO IT IS NOT A FIELD. `fieldNames` walks a descriptor's own
 * enumerable properties and a string key here would look like another tensor
 * to it, and to every loop that iterates a weight object.
 */
// One symbol for every loader; see shared/weights/weight-sources.js for what two
// of them cost. Imported AND re-exported, because a bare `export ... from`
// does not bind the name in this module and every use here is local.
import { SOURCES } from "../../weights/weight-sources.js";

export { SOURCES };

/**
 * Let go of everything a lazily loaded weight object has decoded.
 *
 * Safe at any time and on anything: a released field decodes again when it is
 * next read, and an object that was never lazy ignores this entirely. Call it
 * once a block's weights are on the device.
 */
export function releaseWeights(weights) {
  weights?.[RELEASE]?.();
}

/**
 * Open the shards a descriptor needs, then bind it to properties.
 *
 * Every store can decode a whole tensor; only the HTTP store can decode a range
 * of one. Where it cannot, the descriptor is materialised eagerly from whole
 * tensors, which is what this did before and is still correct - just larger.
 */
export async function bind(store, fields, options = {}) {
  // 🔴 SHAPES ONLY, FOR A COMPILE THAT MUST NOT WAIT FOR THE DOWNLOAD. Every
  // shader in the pairformer is generated from WIDTHS and OFFSET TABLES, and an
  // offset table is a running sum of tensor LENGTHS - which `stacked` already
  // knows from `store.shape` alone, before a single byte of any shard has
  // arrived. So a stand-in tree of correctly sized ZEROS compiles bit for bit
  // the same pipelines as the real weights, and it can be built at the moment
  // the manifest lands.
  //
  // 🔴 ZEROS AND NOT `{length}`, because that is what makes it free of every
  // packer. `packTransitionWeights(x).offsets` sums lengths and then
  // concatenates; handed real arrays it just concatenates zeros and the
  // offsets are right, and nothing has to learn a second way to be measured.
  // The tree is one block's, so it is a few tens of MiB and transient.
  //
  // 🔴 AND A WARM THAT GETS IT WRONG IS WASTED WORK, NEVER A WRONG ANSWER: the
  // run still asks the pipeline cache for its own keys. A stand-in that
  // disagrees compiles shaders nobody uses.
  if (options.shapesOnly === true) return standIn(fields);
  if (typeof store.tensorRangeSync !== "function" || typeof store.open !== "function") {
    const eager = {};
    for (const [key, value] of Object.entries(fields)) {
      if (typeof value === "function") eager[key] = await sliceOf(store, value);
      else if (value !== null && typeof value === "object" && !ArrayBuffer.isView(value)) {
        eager[key] = await bind(store, value);
      } else eager[key] = value;
    }
    return eager;
  }
  const names = fieldNames(fields);
  await Promise.all([...new Set(names)].map((name) => store.open(name)));
  const memo = new Map();
  const object = materialise(fields, memo);
  Object.defineProperty(object, RELEASE, { value: () => memo.clear() });
  return object;
}

/** The eager form of a thunk, for a store that cannot read a range. */
async function sliceOf(store, thunk) {
  const whole = await store.tensor(thunk.tensorName);
  const shape = store.shape(thunk.tensorName);
  const count = thunk.blockDims === 2 ? shape[0] * shape[1] : shape[0];
  const stride = whole.length / count;
  return whole.subarray(thunk.blockIndex * stride, (thunk.blockIndex + 1) * stride);
}

/** One block's slice of a tensor stacked over blocks. */
export async function layer(store, name, index) {
  const whole = await store.tensor(name);
  const shape = store.shape(name);
  const stride = whole.length / shape[0];
  if (index >= shape[0]) throw new Error(`${name} has ${shape[0]} blocks; asked for ${index}`);
  return whole.subarray(index * stride, (index + 1) * stride);
}

/**
 * A tensor's shape, as the SOURCE of a width rather than a literal beside it.
 *
 * 🔴 EVERY WIDTH IN THIS FILE USED TO BE A NUMBER TYPED NEXT TO THE TENSOR IT
 * DESCRIBES, and AlphaFold 3 is not the only checkpoint this graph reads. A
 * declared width is right for exactly one model and silent for every other: a
 * bundle whose pair representation is 384 channels wide loads through
 * `pairChannels: 128` without complaint, and what comes out is a kernel
 * dispatched over a third of its own tensor. Deriving it turns fifteen
 * declarations into fifteen assertions, and costs a shape lookup the store
 * already has in memory.
 */
/**
 * Whether a bundle carries a tensor at all, without raising if it does not.
 *
 * 🔴 A STORE'S `shape` THROWS ON A MISSING NAME, deliberately - every other
 * caller wants that. An OPTIONAL tensor is the one case that does not, and
 * there is exactly one: the distogram head's bias, which stock AlphaFold 3 has
 * not and OpenDDE has.
 */
function hasTensor(store, name) {
  return store.manifest?.tensors?.[name] !== undefined;
}

export function dims(store, name) {
  const shape = store.shape(name);
  if (shape === undefined || shape.length === 0) {
    throw new Error(`no shape for ${name}; a width cannot be derived from it`);
  }
  return shape;
}

/**
 * A pairformer stack's four widths, from the two tensors that state them.
 *
 * `single_attention_q_projection/weights` is
 * `[blocks, singleChannels, heads, dimension]` and `single_pair_logits_norm`
 * is the pair representation the logits are read from. The two stacks that
 * have a single track - the trunk pairformer and the confidence head's - are
 * the only callers, and OpenDDE's structural-token refiner is a third with
 * heads 8x48 where both of these are 16x24.
 */
function singleAttentionDims(store, root) {
  const [, singleChannels, heads, dimension] =
    dims(store, `${root}/single_attention_q_projection/weights`);
  const [, pairChannels] = dims(store, `${root}/single_pair_logits_norm/scale`);
  return [pairChannels, singleChannels, heads, dimension];
}

/**
 * The five pair-track modules, which every stack shares - as a DESCRIPTOR whose
 * leaves are thunks, not as decoded arrays. bind() turns one into an object.
 *
 * 🔴 THE GRID ATTENTION'S HEADS AND DIMENSION COME FROM ITS OWN PROJECTION.
 * `q_projection/weights` is `[blocks, heads, dimension, channels]`, so all
 * three numbers are in one shape - which is why they used to be passed in as
 * two arguments and why the four call sites each carried a different pair (the
 * trunk 4x32, the template stack 4x16). OpenDDE's are 12x32 in the trunk and
 * 2x32 in the template stack, and nothing but the tensor says so.
 */
function pairTrack(store, root, index) {
  const at = (leaf) => stacked(store, `${root}/${leaf}`, index);
  // (a PairMixer block has no triangle attention: no pairAttention fields, and the block runs without it)
  const attention = has(store, `${root}/pair_attention1/q_projection/weights`);
  const [, gridHeads, gridDimension] = attention ? dims(store, `${root}/pair_attention1/q_projection/weights`) : [];
  const triangle = (direction) => ({
    leftNormInputScale: at(`triangle_multiplication_${direction}/left_norm_input/scale`),
    leftNormInputOffset: at(`triangle_multiplication_${direction}/left_norm_input/offset`),
    projection: at(`triangle_multiplication_${direction}/projection/weights`),
    gate: at(`triangle_multiplication_${direction}/gate/weights`),
    centerNormScale: at(`triangle_multiplication_${direction}/center_norm/scale`),
    centerNormOffset: at(`triangle_multiplication_${direction}/center_norm/offset`),
    outputProjection: at(`triangle_multiplication_${direction}/output_projection/weights`),
    gatingLinear: at(`triangle_multiplication_${direction}/gating_linear/weights`),
  });
  const grid = (which) => ({
    heads: gridHeads, dimension: gridDimension,
    actNormScale: at(`pair_attention${which}/act_norm/scale`),
    actNormOffset: at(`pair_attention${which}/act_norm/offset`),
    pairBiasProjection: at(`pair_attention${which}/pair_bias_projection/weights`),
    qProjection: at(`pair_attention${which}/q_projection/weights`),
    kProjection: at(`pair_attention${which}/k_projection/weights`),
    vProjection: at(`pair_attention${which}/v_projection/weights`),
    gatingQuery: at(`pair_attention${which}/gating_query/weights`),
    outputProjection: at(`pair_attention${which}/output_projection/weights`),
    // 🔴 RoseTTAFold3 ONLY: both of these are biased there and bias-free
    // everywhere else. Off the TENSORS rather than off the dialect, because a
    // checkpoint either carries them or does not - and null means the term
    // does not exist rather than "assume zero". See pairformer.js
    // for why the GATE's bias is the one that matters.
    gatingQueryBias: has(store, `${root}/pair_attention${which}/gating_query/bias`)
      ? at(`pair_attention${which}/gating_query/bias`) : null,
    outputProjectionBias:
      has(store, `${root}/pair_attention${which}/output_projection/bias`)
        ? at(`pair_attention${which}/output_projection/bias`) : null,
    // 🔴 chai1's CONFIDENCE triangle attention has a (2c, 2c) output projection whose halves are applied to a
    // direction's output and its transpose, which at inference cancel to one projection per direction with the
    // two halves' weights SUMMED (af3-any-model modules.py, dual_output). Present only there.
    ...(has(store, `${root}/pair_attention${which}/output_projection_transposed/weights`)
      ? { outputProjectionTransposed: at(`pair_attention${which}/output_projection_transposed/weights`) } : {}),
  });
  return {
    triangleMultiplicationOutgoing: triangle("outgoing"),
    triangleMultiplicationIncoming: triangle("incoming"),
    ...(attention ? { pairAttention1: grid(1), pairAttention2: grid(2) } : {}),
    pairTransition: {
      inputLayerNormScale: at("pair_transition/input_layer_norm/scale"),
      inputLayerNormOffset: at("pair_transition/input_layer_norm/offset"),
      transition1: at("pair_transition/transition1/weights"),
      transition2: at("pair_transition/transition2/weights"),
    },
  };
}

export async function embedderWeights(store) {
  const T = (name) => store.tensor(`${EVO}/${name}`);
  // 🔴 THE RELATIVE ENCODING STATES BOTH ITS INPUT AND THE PAIR'S WIDTH. Its
  // projection is `[relativeWidth, pairChannels]`, and it is the one tensor
  // every AF3-lineage bundle has that names the pair track's width without
  // going through a block stack.
  const [relativeWidth, pairChannels] =
    dims(store, `${EVO}/~_relative_encoding/position_activations/weights`);
  const [, singleChannels] = dims(store, `${EVO}/single_activations/weights`);
  const [targetFeatWidth, msaChannels] = dims(store, `${EVO}/extra_msa_target_feat/weights`);
  return {
    pairChannels, singleChannels, msaChannels,
    targetFeatWidth, relativeWidth,
    leftSingle: await T("left_single/weights"),
    rightSingle: await T("right_single/weights"),
    prevEmbeddingNormScale: await T("prev_embedding_layer_norm/scale"),
    prevEmbeddingNormOffset: await T("prev_embedding_layer_norm/offset"),
    prevEmbedding: await T("prev_embedding/weights"),
    positionActivations: await T("~_relative_encoding/position_activations/weights"),
    // 🔴 [1, 128] - ONE input feature, the contact matrix. It was in the
    // shipped bundle and read by nothing, so every fold downloaded it and
    // multiplied it by no ligand bonds at all. See embedder.js.
    // (absent from chai1, whose token-pair stream has no bond column: af3-any-model skips _embed_bonds for it)
    ...(store.manifest?.tensors?.[`${EVO}/bond_embedding/weights`] === undefined
      ? { bondEmbedding: null } : { bondEmbedding: await T("bond_embedding/weights") }),
    // chai1's relative encoding and MSA embedding carry BIASES (its frozen single-chain token-pair columns are
    // folded into the first); absent everywhere else
    ...(store.manifest?.tensors?.[`${EVO}/~_relative_encoding/position_activations/bias`] === undefined ? {} : {
      positionActivationsBias: await T("~_relative_encoding/position_activations/bias"),
      msaActivationsBias: await T("msa_activations/bias"),
    }),
    // chai1's blob revision 3 (af3-any-model 1f9b3cf): its RelativeChain and RelativeEntity rows [9, pair] - the bias
    // above holds them at their single-chain classes only - and the trunk half of its declared-bond projection [1, pair].
    // Absent from revision 2, where they read as zero (as af3-any-model's loader zero-fills them)
    ...(hasTensor(store, `${EVO}/chai1_chain_entity`) ? { chaiChainEntity: await T("chai1_chain_entity") } : {}),
    ...(hasTensor(store, `${EVO}/chai1_bond_trunk/weights`) ? { chaiBondTrunk: await T("chai1_bond_trunk/weights") } : {}),
    // boltz2's DN row (Boltz's DNA unknown, its msa_proj column less N's: af3-any-model's converter); absent before it
    ...(hasTensor(store, `${EVO}/boltz2_dn_msa`) ? { boltz2DnMsa: await T("boltz2_dn_msa") } : {}),
    // 🔴 boltz2's z-INIT CARRIES TWO MORE TERMS AND BOTH CONTRIBUTE ON EVERY
    // INPUT. `token_bonds_type_embed` is an nn.Embedding over bond ORDER whose
    // row 0 - "no bond" - is a learned NONZERO vector, and
    // `contact_conditioning` is boltz's distance-restraint encoder whose
    // UNSPECIFIED class is a learned constant. Without them the pair came out
    // at relRMS 2.29e-1 from af3-any-model's before a single pairformer block
    // had run, and the fold was a 5.9 A ball. Absent from every other bundle.
    ...(store.manifest?.tensors?.[`${EVO}/token_bonds_type_embed/weights`]
      === undefined ? {} : {
      tokenBondsTypeEmbed: await T("token_bonds_type_embed/weights"),
      contactEncodingUnspecified: await T("contact_encoding_unspecified"),
      contactEncodingUnselected: await T("contact_encoding_unselected"),
      // ...and the encoder a pocket or contact constraint runs through (shared/af3/featurise/constraints.js
      // boltz2ContactTable): read on the host into a table of a few rows, never packed for the device
      contactFourierWeights: await T("contact_fourier/weights"),
      contactFourierBias: await T("contact_fourier/bias"),
      contactEncoderWeights: await T("contact_encoder/weights"),
      contactEncoderBias: await T("contact_encoder/bias"),
    }),
    // helico's three-state contact table (3 x C_z: 0 unknown, 1 no contact, 2 contact), added into z_init from the
    // batch's contactState - at the ROOT scope, outside the evoformer's. Absent from every other bundle; a helico
    // bundle without it is refused in trunkWeights (it would fold as though no contact map were ever given)
    ...(store.manifest?.tensors?.["contact_conditioning/weights"] === undefined ? {}
      : { helicoContact: await store.tensor("contact_conditioning/weights") }),
    msaActivations: await T("msa_activations/weights"),
    extraMsaTargetFeat: await T("extra_msa_target_feat/weights"),
    singleActivations: await T("single_activations/weights"),
    prevSingleEmbeddingNormScale: await T("prev_single_embedding_layer_norm/scale"),
    prevSingleEmbeddingNormOffset: await T("prev_single_embedding_layer_norm/offset"),
    prevSingleEmbedding: await T("prev_single_embedding/weights"),
  };
}

export async function templateWeights(store, dialect = undefined, options = {}) {
  // 🔴 `shapesOnly`: zeros of each tensor's manifest shape and stand-in blocks,
  // so the template embedder's pipelines can compile before its shards have
  // arrived - see `bind` and warmTrunkPipelines.
  const shapesOnly = options.shapesOnly === true;
  const T = shapesOnly
    ? async (name) => new Float32Array(dims(store, name).reduce((a, b) => a * b, 1))
    : (name) => store.tensor(name);
  const bound = (fields) => bind(store, fields, { shapesOnly });
  // 🔴 TWO TEMPLATE EMBEDDERS, AND THE DIALECT PICKS. AF3 and OpenDDE sum NINE
  // separate feature projections (`template_pair_embedding_0..8`); protenix2
  // and boltz2 concatenate the features and apply ONE (`a_proj`), with the
  // query and output paths renamed to `z_norm`/`z_proj` and `v_norm`/`u_proj`.
  // A sum of projections of the parts IS one projection of the concatenation,
  // so this is a packing and a naming difference rather than a different model
  // - but nothing about the names says so, and the AF3 loader simply cannot
  // find its tensors. See docs/AF3.md for the forward and the feature order.
  // 🔴 THE BUNDLE STATES WHICH, AND THE DIALECT IS CHECKED AGAINST IT RATHER
  // THAN ASKED FIRST. `a_proj` exists or it does not; unlike
  // `msaUpdateBeforeOuterProduct`, where both orderings load the same tensors
  // and only the dialect can say, there is nothing to guess here. So a caller
  // with no dialect - the weight-dimension tests build a synthetic store and
  // have none - reads the module the tensors describe, and a caller WITH one
  // still has it verified. Demanding the dialect outright broke three CPU
  // tests that had no business carrying one.
  const hasFused = store.manifest?.tensors?.[`${TEMPLATE}/a_proj/weights`] !== undefined;
  const fused = dialect?.fusedTemplateEmbedder ?? hasFused;
  if (dialect?.fusedTemplateEmbedder !== undefined && hasFused !== fused) {
    throw new Error(`this bundle ${hasFused ? "carries" : "does not carry"} `
      + "template a_proj and its dialect says otherwise");
  }
  if (fused) {
    const [queryChannels] = dims(store, `${TEMPLATE}/z_norm/scale`);
    const [featureWidth] = dims(store, `${TEMPLATE}/a_proj/weights`);
    // 🔴 THE STACK'S OWN WIDTH IS 64 IN FIVE CHECKPOINTS AND 256 IN
    // IntelliFold-2, and it was a `const CHANNELS = 64` in two files. Both
    // embedders carry ONE tensor that states it - the norm after the stack -
    // so it is read rather than typed, the way `queryChannels` above already
    // is. A wrong value here does not misfold: `splitInterleaved` refuses the
    // triangle weights outright, which is how if2's 256 was found.
    const [channels] = dims(store, `${TEMPLATE}/v_norm/scale`);
    return {
      fused: true, queryChannels, featureWidth, channels,
      blocks: [await bound(pairTrack(store, TEMPLATE_FUSED_STACK, 0)),
               await bound(pairTrack(store, TEMPLATE_FUSED_STACK, 1))],
      // v = z_proj(z_norm(z)) + a_proj(a_tij)
      queryEmbeddingNormScale: await T(`${TEMPLATE}/z_norm/scale`),
      queryEmbeddingNormOffset: await T(`${TEMPLATE}/z_norm/offset`),
      zProjection: await T(`${TEMPLATE}/z_proj/weights`),
      aProjection: await T(`${TEMPLATE}/a_proj/weights`),
      // ...then v_norm after the stack, and u_proj(relu(u)) out.
      outputLayerNormScale: await T(`${TEMPLATE}/v_norm/scale`),
      outputLayerNormOffset: await T(`${TEMPLATE}/v_norm/offset`),
      outputLinear: await T(`${TEMPLATE}/u_proj/weights`),
    };
  }
  // 🔴 THE TEMPLATE STACK'S GRID ATTENTION IS NARROWER THAN THE TRUNK'S, and
  // by a different factor in every checkpoint: AF3's is 4 heads of 16 against
  // the trunk's 4 of 32, and OpenDDE's is 2 of 32 against the trunk's 12 of 32.
  // Both come out at 64 channels and neither number is derivable from the
  // other, so `pairTrack` reads them off `pair_attention1/q_projection`.
  const blocks = [await bound(pairTrack(store, TEMPLATE_STACK, 0)),
                  await bound(pairTrack(store, TEMPLATE_STACK, 1))];
  // 🔴 AND THE QUERY WIDTH IS THE TRUNK PAIR'S, NOT THE STACK'S. The embedder
  // reads the trunk's pair representation, normalises it and projects it DOWN
  // into the stack - so `queryChannels` is 128 here and 384 under OpenDDE,
  // while the stack it feeds stays 64 in both. `query_embedding_norm/scale` is
  // the one tensor that states the input width on its own.
  const [queryChannels] = dims(store, `${TEMPLATE_SINGLE}/query_embedding_norm/scale`);
  // ...and the stack's own width; see the note on the fused branch above.
  const [channels] = dims(store, `${TEMPLATE_SINGLE}/output_layer_norm/scale`);
  return {
    fused: false, queryChannels, channels, blocks,
    queryEmbeddingNormScale: await T(`${TEMPLATE_SINGLE}/query_embedding_norm/scale`),
    queryEmbeddingNormOffset: await T(`${TEMPLATE_SINGLE}/query_embedding_norm/offset`),
    templatePairEmbedding8: await T(`${TEMPLATE_SINGLE}/template_pair_embedding_8/weights`),
    templatePairEmbedding2: await T(`${TEMPLATE_SINGLE}/template_pair_embedding_2/weights`),
    templatePairEmbedding3: await T(`${TEMPLATE_SINGLE}/template_pair_embedding_3/weights`),
    // 🔴 THE SIX GEOMETRY FEATURES' WEIGHTS WERE IN THE BUNDLE ALL ALONG AND
    // WERE NOT READ. Only 2, 3 and 8 were loaded, because only those three are
    // reachable when every template slot is empty - so a checkpoint that has
    // always carried nine projections was being read for three. Four of these
    // are [64] rather than [39, 64] or [31, 64]: AF3 builds them with
    // `num_input_dims=0`, which makes the input a SCALAR per pair and the
    // weight a per-channel vector.
    templatePairEmbedding0: await T(`${TEMPLATE_SINGLE}/template_pair_embedding_0/weights`),
    templatePairEmbedding1: await T(`${TEMPLATE_SINGLE}/template_pair_embedding_1/weights`),
    templatePairEmbedding4: await T(`${TEMPLATE_SINGLE}/template_pair_embedding_4/weights`),
    templatePairEmbedding5: await T(`${TEMPLATE_SINGLE}/template_pair_embedding_5/weights`),
    templatePairEmbedding6: await T(`${TEMPLATE_SINGLE}/template_pair_embedding_6/weights`),
    templatePairEmbedding7: await T(`${TEMPLATE_SINGLE}/template_pair_embedding_7/weights`),
    outputLayerNormScale: await T(`${TEMPLATE_SINGLE}/output_layer_norm/scale`),
    outputLayerNormOffset: await T(`${TEMPLATE_SINGLE}/output_layer_norm/offset`),
    outputLinear: await T(`${TEMPLATE}/output_linear/weights`),
    // chai1's fused feature projection's bias, added once to the stack's input (FUSED_TEMPLATE_FEATURE_BIAS)
    ...(store.manifest?.tensors?.[`${TEMPLATE_SINGLE}/template_feature_bias`] === undefined ? {}
      : { templateFeatureBias: await T(`${TEMPLATE_SINGLE}/template_feature_bias`) }),
  };
}

/** Whether a bundle carries a tensor at all - for a term only some models have. */
function has(store, name) {
  return store.manifest?.tensors?.[name] !== undefined;
}

export async function msaBlockWeights(store, index) {
  const at = (leaf) => stacked(store, `${MSA_STACK}/${leaf}`, index);
  // `pair_logits/weights` is [blocks, pairChannels, heads] and `v_projection`
  // [blocks, msaChannels, heads, valueDim] - so the MSA attention's own two
  // widths and both of its head counts come out of its own tensors.
  const [, pairChannels] = dims(store, `${MSA_STACK}/msa_attention1/pair_logits/weights`);
  const [, msaChannels, msaHeads, msaDimension] =
    dims(store, `${MSA_STACK}/msa_attention1/v_projection/weights`);
  const [, , outerChannels] =
    dims(store, `${MSA_STACK}/outer_product_mean/left_projection/weights`);
  return bind(store, {
    pairChannels, msaChannels,
    ...pairTrack(store, MSA_STACK, index),
    outerProductMean: {
      outerChannels,
      layerNormInputScale: at("outer_product_mean/layer_norm_input/scale"),
      layerNormInputOffset: at("outer_product_mean/layer_norm_input/offset"),
      leftProjection: at("outer_product_mean/left_projection/weights"),
      rightProjection: at("outer_product_mean/right_projection/weights"),
      // 🔴 RoseTTAFold3's TWO PROJECTIONS ARE BIASED AND NOBODY ELSE'S ARE.
      // `proj_left`/`proj_right` are nn.Linear there, and both are trained away
      // from their zero init. Dropping them is NOT a constant offset on the
      // pair: the outer product is bilinear, so the two cross terms
      // `b_l (x) W_r x` and `W_l x (x) b_r` go with them. Upstream measured the
      // MSA module's outer product at corr 0.924 against native with otherwise
      // near-exact inputs. Off the TENSORS, because a checkpoint either carries
      // them or does not, and null means the term does not exist.
      leftProjectionBias: has(store, `${MSA_STACK}/outer_product_mean/left_projection/bias`)
        ? at("outer_product_mean/left_projection/bias") : null,
      rightProjectionBias:
        has(store, `${MSA_STACK}/outer_product_mean/right_projection/bias`)
          ? at("outer_product_mean/right_projection/bias") : null,
      outputW: at("outer_product_mean/output_w"),
      outputB: at("outer_product_mean/output_b"),
      // 🔴 chai1's outer product is GROUPED (af3-any-model modules.py): 8 groups of 8 x 8 products summed over
      // the rows, NOT averaged, then LayerNorm(eps 0.1) over the 512 before output_w - so it carries the norm
      // and states the group count by its width
      ...(has(store, `${MSA_STACK}/outer_product_mean/product_norm/scale`) ? {
        productNormScale: at("outer_product_mean/product_norm/scale"),
        productNormOffset: at("outer_product_mean/product_norm/offset"),
        groups: outerChannels * outerChannels / dims(store, `${MSA_STACK}/outer_product_mean/product_norm/scale`)[1],
      } : {}),
    },
    msaAttention1: {
      heads: msaHeads, dimension: msaDimension,
      actNormScale: at("msa_attention1/act_norm/scale"),
      actNormOffset: at("msa_attention1/act_norm/offset"),
      pairNormScale: at("msa_attention1/pair_norm/scale"),
      pairNormOffset: at("msa_attention1/pair_norm/offset"),
      pairLogits: at("msa_attention1/pair_logits/weights"),
      vProjection: at("msa_attention1/v_projection/weights"),
      gatingQuery: at("msa_attention1/gating_query/weights"),
      outputProjection: at("msa_attention1/output_projection/weights"),
    },
    msaTransition: {
      inputLayerNormScale: at("msa_transition/input_layer_norm/scale"),
      inputLayerNormOffset: at("msa_transition/input_layer_norm/offset"),
      transition1: at("msa_transition/transition1/weights"),
      transition2: at("msa_transition/transition2/weights"),
    },
  });
}

/**
 * @param {object} store
 * @param {number} index the block
 * @param {string} [root] which stack - the trunk's by default, and OpenDDE's
 *   structural-token REFINER is the other. It is the same block at a different
 *   shape: 8 single heads of 48 where the trunk has 16 of 24, and a pair
 *   transition of factor 2 where the trunk's is 4. Every one of those is
 *   derived from the weights, so this is a path and nothing else.
 */
export async function pairformerBlockWeights(store, index, root = PAIRFORMER, options = {}) {
  const at = (leaf) => stacked(store, `${root}/${leaf}`, index);
  const [pairChannels, singleChannels, singleHeads, singleDimension] =
    singleAttentionDims(store, root);
  return bind(store, {
    pairChannels, singleChannels,
    ...pairTrack(store, root, index),
    singlePairLogitsNormScale: at("single_pair_logits_norm/scale"),
    singlePairLogitsNormOffset: at("single_pair_logits_norm/offset"),
    singlePairLogitsProjection: at("single_pair_logits_projection/weights"),
    singleAttention: {
      heads: singleHeads, dimension: singleDimension,
      layerNormScale: at("single_attention_layer_norm/scale"),
      layerNormOffset: at("single_attention_layer_norm/offset"),
      qProjection: at("single_attention_q_projection/weights"),
      qBias: at("single_attention_q_projection/bias"),
      kProjection: at("single_attention_k_projection/weights"),
      vProjection: at("single_attention_v_projection/weights"),
      gatingQuery: at("single_attention_gating_query/weights"),
      outputProjection: at("single_attention_transition2/weights"),
    },
    singleTransition: {
      inputLayerNormScale: at("single_transition/input_layer_norm/scale"),
      inputLayerNormOffset: at("single_transition/input_layer_norm/offset"),
      transition1: at("single_transition/transition1/weights"),
      transition2: at("single_transition/transition2/weights"),
    },
  }, options);
}

/**
 * The distogram head: one projection, and for some checkpoints a bias.
 *
 * 🔴 STOCK AF3's `half_logits` IS BIAS-FREE AND OpenDDE's IS NOT, and the head
 * symmetrises by adding its own transpose - so a bias present here is applied
 * TWICE per logit. That is what OpenDDE trained with (it symmetrises after its
 * own linear, exactly as this graph does), which is why the bias crosses
 * unchanged; two of the four families upstream lists need theirs HALVED by the
 * converter instead, because their natives symmetrise the pair first. The
 * tensor's presence is the gate, not the model name - but the dialect has to
 * AGREE with it, or a bundle silently loses a term that spreads its softmax
 * across every bin.
 */
export async function distogramWeights(store, dialect = af3Dialect(store)) {
  const name = "diffuser/distogram_head/half_logits/weights";
  const [pairChannels, bins] = dims(store, name);
  const biasName = "diffuser/distogram_head/half_logits/bias";
  // 🔴 `shape` THROWS ON A MISSING TENSOR RATHER THAN RETURNING undefined, which
  // is right for every other caller and wrong for an optional one. Asking the
  // manifest is the presence check; asking the store is the error.
  const present = hasTensor(store, biasName);
  if (dialect?.distogramBias === undefined) {
    throw new Error("dialect.distogramBias has no default: stock AF3 trains no "
      + "bias on half_logits and OpenDDE does");
  }
  if (present !== dialect.distogramBias) {
    throw new Error(`this bundle ${present ? "carries" : "does not carry"} `
      + `${biasName}, and its dialect says ${dialect.distogramBias}; one of the `
      + "two is wrong and the fold would be silently different either way");
  }
  // chai1's head (sokrypton/chai-lab@dgram, post hoc): LN, a GELU hidden layer, then half_logits, symmetrised
  // by the MEAN (dialect.mlpDistogram) - so half_logits reads the hidden width, not the pair's
  const mlp = dialect?.mlpDistogram === true;
  return {
    halfLogits: await store.tensor(name), pairChannels: mlp ? dims(store, "diffuser/distogram_head/hidden/weights")[0]
      : pairChannels, bins,
    ...(present ? { halfLogitsBias: await store.tensor(biasName) } : {}),
    ...(mlp ? {
      inputLayerNormScale: await store.tensor("diffuser/distogram_head/input_layer_norm/scale"),
      inputLayerNormOffset: await store.tensor("diffuser/distogram_head/input_layer_norm/offset"),
      hidden: await store.tensor("diffuser/distogram_head/hidden/weights"),
      hiddenBias: await store.tensor("diffuser/distogram_head/hidden/bias"),
      hiddenWidth: pairChannels,
    } : {}),
  };
}

export async function confidenceWeights(store) {
  const T = (name) => store.tensor(`${CONFIDENCE}/${name}`);
  const [stackPairChannels, stackSingleChannels, stackSingleHeads, stackSingleDimension] =
    singleAttentionDims(store, CONFIDENCE_STACK);
  // 🔴 THE SCOPE THAT STATES THESE DEPENDS ON WHICH HEAD THIS IS. boltz2 has no
  // `~_embed_features` at all - it rebuilds z under `~_boltz2_reembed` - and no
  // `plddt_logits_ln`, because it normalises before no head. Both widths still
  // come off a tensor rather than a constant; only which tensor moves.
  const reembedScope = store.manifest?.tensors?.[
    `${CONFIDENCE}/~_boltz2_reembed/left_target_feat_project/weights`] !== undefined;
  const [targetFeatWidth, pairChannels] = dims(store, reembedScope
    ? `${CONFIDENCE}/~_boltz2_reembed/left_target_feat_project/weights`
    : `${CONFIDENCE}/~_embed_features/left_target_feat_project/weights`);
  const [singleChannels] = dims(store, reembedScope
    ? `${CONFIDENCE}/~_boltz2_reembed/s_norm/scale`
    : `${CONFIDENCE}/plddt_logits_ln/scale`);
  // 🔴 boltz2's CONFIDENCE PAIRFORMER IS 8 BLOCKS AND EVERY OTHER MODEL'S IS 4,
  // and this was a 4 typed into the loop - the same hardcode that ran three
  // quarters of its TRUNK. Its head then ran half its stack while every term of
  // its re-embedding was exact, which is the shape of error a per-term
  // comparison cannot see: the inputs agree and the depth does not.
  const [stackBlocks] = dims(store, `${CONFIDENCE_STACK}/single_attention_q_projection/bias`);
  const blocks = [];
  for (let index = 0; index < stackBlocks; index += 1) {
    const at = (leaf) => stacked(store, `${CONFIDENCE_STACK}/${leaf}`, index);
    blocks.push(await bind(store, {
      pairChannels: stackPairChannels, singleChannels: stackSingleChannels,
      ...pairTrack(store, CONFIDENCE_STACK, index),
      singlePairLogitsNormScale: at("single_pair_logits_norm/scale"),
      singlePairLogitsNormOffset: at("single_pair_logits_norm/offset"),
      singlePairLogitsProjection: at("single_pair_logits_projection/weights"),
      singleAttention: {
        heads: stackSingleHeads, dimension: stackSingleDimension,
        layerNormScale: at("single_attention_layer_norm/scale"),
        layerNormOffset: at("single_attention_layer_norm/offset"),
        qProjection: at("single_attention_q_projection/weights"),
        qBias: at("single_attention_q_projection/bias"),
        kProjection: at("single_attention_k_projection/weights"),
        vProjection: at("single_attention_v_projection/weights"),
        gatingQuery: at("single_attention_gating_query/weights"),
        outputProjection: at("single_attention_transition2/weights"),
      },
      singleTransition: {
        inputLayerNormScale: at("single_transition/input_layer_norm/scale"),
        inputLayerNormOffset: at("single_transition/input_layer_norm/offset"),
        transition1: at("single_transition/transition1/weights"),
        transition2: at("single_transition/transition2/weights"),
      },
    }));
  }
  // 🔴 boltz2's HEAD IS A DIFFERENT MODULE IN FRONT OF THE SAME PAIRFORMER. It
  // REBUILDS z and s from the trunk's outputs under a `~_boltz2_reembed` scope -
  // nine terms, not AF3's two - carries no LayerNorm before any logit head
  // (`NO_HEAD_NORM`), and splits its PDE and PAE into intra- and inter-chain
  // heads. So three groups of tensors are conditional, and which ones a bundle
  // has is what says which head it is.
  const has = (name) =>
    store.manifest?.tensors?.[`${CONFIDENCE}/${name}`] !== undefined;
  const reembed = has("~_boltz2_reembed/z_norm/scale");
  const headNorm = has("logits_ln/scale");
  return {
    dialect: af3Dialect(store),
    pairChannels, singleChannels, targetFeatWidth, blocks,
    ...(reembed ? {
      reembed: {
        sInputsNormScale: await T("~_boltz2_reembed/s_inputs_norm/scale"),
        sInputsNormOffset: await T("~_boltz2_reembed/s_inputs_norm/offset"),
        sNormScale: await T("~_boltz2_reembed/s_norm/scale"),
        sNormOffset: await T("~_boltz2_reembed/s_norm/offset"),
        sInputToS: await T("~_boltz2_reembed/s_input_to_s/weights"),
        zNormScale: await T("~_boltz2_reembed/z_norm/scale"),
        zNormOffset: await T("~_boltz2_reembed/z_norm/offset"),
        relPosProject: await T("~_boltz2_reembed/rel_pos_project/weights"),
        tokenBondsProject: await T("~_boltz2_reembed/token_bonds_project/weights"),
        tokenBondsTypeEmbed: await T("~_boltz2_reembed/token_bonds_type_embed/weights"),
        contactEncodingUnspecified: await T("contact_encoding_unspecified"),
        contactEncodingUnselected: await T("contact_encoding_unselected"),
        contactFourierWeights: await T("~_boltz2_reembed/contact_fourier/weights"),
        contactFourierBias: await T("~_boltz2_reembed/contact_fourier/bias"),
        contactEncoderWeights: await T("~_boltz2_reembed/contact_encoder/weights"),
        contactEncoderBias: await T("~_boltz2_reembed/contact_encoder/bias"),
        leftTargetFeatProject: await T("~_boltz2_reembed/left_target_feat_project/weights"),
        rightTargetFeatProject: await T("~_boltz2_reembed/right_target_feat_project/weights"),
        sToZProdIn1: await T("~_boltz2_reembed/s_to_z_prod_in1/weights"),
        sToZProdIn2: await T("~_boltz2_reembed/s_to_z_prod_in2/weights"),
        sToZProdOut: await T("~_boltz2_reembed/s_to_z_prod_out/weights"),
        distogramFeatProject: await T("~_boltz2_reembed/distogram_feat_project/weights"),
      },
    } : {
      leftTargetFeatProject: await T("~_embed_features/left_target_feat_project/weights"),
      rightTargetFeatProject: await T("~_embed_features/right_target_feat_project/weights"),
      distogramFeatProject: await T("~_embed_features/distogram_feat_project/weights"),
      // 🔴 RoseTTAFold3's two s_inputs columns our target_feat drops, kept as
      // their own rows; see absentTargetFeatTerms.
      ...(has("~_embed_features/left_target_feat_project_absent/weights") ? {
        leftTargetFeatProjectAbsent: await T("~_embed_features/left_target_feat_project_absent/weights"),
        rightTargetFeatProjectAbsent: await T("~_embed_features/right_target_feat_project_absent/weights"),
      } : {}),
      // 🔴 protenix2 ADDS A SECOND DISTANCE TERM, unbinned: a bias-free Linear
      // on the RAW distance, carrying the sub-bin resolution the one-hot throws
      // away. Its binning is otherwise AF3's exactly, so nothing about the
      // shapes says it is there.
      ...(has("~_embed_features/distance_feat_project/weights") ? {
        distanceFeatProject: await T("~_embed_features/distance_feat_project/weights"),
      } : {}),
    }),
    // 🔴 protenix2 LayerNormS THE TRUNK SINGLE BEFORE ANY USE, clamped to
    // +/-512 first - the confidence pairformer and every head see the
    // normalised one where AF3 uses it raw. Ours entered the head at std 211,
    // which is the same class of gate-invisible divergence as a missing global
    // norm: every output plausible, none of them right.
    ...(has("input_single_norm/scale") ? {
      inputSingleNormScale: await T("input_single_norm/scale"),
      inputSingleNormOffset: await T("input_single_norm/offset"),
    } : {}),
    // 🔴 THE HEAD LayerNormS ARE ABSENT, NOT IDENTITY. A LayerNorm with scale 1
    // and offset 0 still re-centres and rescales, so a bundle without them is a
    // head that does not normalise - which cannot be expressed as a weight and
    // is why those six tensors have no source in boltz2's checkpoint.
    ...(headNorm ? {
      logitsLnScale: await T("logits_ln/scale"),
      logitsLnOffset: await T("logits_ln/offset"),
      paeLogitsLnScale: await T("pae_logits_ln/scale"),
      paeLogitsLnOffset: await T("pae_logits_ln/offset"),
      plddtLnScale: await T("plddt_logits_ln/scale"),
      plddtLnOffset: await T("plddt_logits_ln/offset"),
      // (chai1 has no experimentally-resolved head: af3-any-model's NO_RESOLVED_HEAD)
      ...(has("experimentally_resolved_ln/scale") ? {
        resolvedLnScale: await T("experimentally_resolved_ln/scale"),
        resolvedLnOffset: await T("experimentally_resolved_ln/offset"),
      } : {}),
    } : {}),
    leftHalfDistanceLogits: await T("left_half_distance_logits/weights"),
    paeLogits: await T("pae_logits/weights"),
    // ...and the inter-chain halves, which on a MONOMER never fire: the two are
    // disjoint hard masks, so a single-chain gate cannot see them at all.
    ...(has("inter_half_distance_logits/weights") ? {
      interHalfDistanceLogits: await T("inter_half_distance_logits/weights"),
      paeInterLogits: await T("pae_inter_logits/weights"),
    } : {}),
    plddtLogits: await T("plddt_logits/weights"),
    experimentallyResolvedLogits: has("experimentally_resolved_logits/weights")
      ? await T("experimentally_resolved_logits/weights") : null,
  };
}

/**
 * The dialect a bundle's own manifest names.
 *
 * 🔴 THE BUNDLE SAYS WHICH GRAPH IT IS, SO A CALLER CANNOT GET IT WRONG.
 * `tools/export_af3_model.py` writes `model.name` into every manifest precisely
 * because AlphaFold 3's parameters and a ported checkpoint build the same
 * graph, land in the same directory shape, and differ in branches that are
 * silent when taken wrongly. Deriving the dialect here rather than accepting it
 * from the caller means the weights and the graph cannot disagree.
 *
 * 🔴 AND AN UNNAMED BUNDLE RAISES. Defaulting to stock AF3 would make a
 * ported bundle with a missing field fold through the wrong branches and
 * return a structure, which is the failure mode this whole file avoids.
 */
export function af3Dialect(store) {
  const name = store?.manifest?.model?.name;
  if (typeof name !== "string") {
    throw new Error("this bundle's manifest does not name its model, so its "
      + "dialect cannot be derived; re-export it with tools/export_af3_model.py");
  }
  return dialectFor(name);
}



/** OpenDDE's structural-token stacks: the expander, and the refiner's root. */
export const STRUCTURAL_EXPANDER = "diffuser/structural_token_expander";
export const STRUCTURAL_REFINER = "diffuser/structural_token_refiner/trunk_pairformer";

/**
 * The seventeen tensors OpenDDE expands its residue representations with.
 *
 * 🔴 THE PAIR PROJECTION IS THE BIGGEST TENSOR IN THE MODEL AFTER THE TRUNK'S.
 * `pair_block_proj` is [49, 384, 384] - one matrix per ORDERED role pair, so 49
 * and not 28 - which is 7.2 M parameters and 28.9 MiB in float32.
 */
export async function structuralExpanderWeights(store) {
  const T = (name) => store.tensor(`${STRUCTURAL_EXPANDER}/${name}`);
  const [roles, singleInputChannels] = dims(store, `${STRUCTURAL_EXPANDER}/single_input_role_embedding`);
  const [, pairChannels] = dims(store, `${STRUCTURAL_EXPANDER}/same_parent_embedding`);
  const [, singleChannels] = dims(store, `${STRUCTURAL_EXPANDER}/single_role_embedding`);
  return {
    roles, singleInputChannels, singleChannels, pairChannels,
    singleInputRoleEmbedding: await T("single_input_role_embedding"),
    singleRoleEmbedding: await T("single_role_embedding"),
    singleSplitNormScale: await T("single_split_norm/scale"),
    singleSplitNormOffset: await T("single_split_norm/offset"),
    singleSplit1: await T("single_split_1/weights"),
    singleSplit2: await T("single_split_2/weights"),
    pairBlockProj: await T("pair_block_proj"),
    sameParentEmbedding: await T("same_parent_embedding"),
    sameResidueTwinEmbedding: await T("same_residue_twin_embedding"),
    prevBbChainEmbedding: await T("prev_bb_chain_embedding"),
    nextBbChainEmbedding: await T("next_bb_chain_embedding"),
    rolePairTypeEmbedding: await T("role_pair_type_embedding"),
    // 🔴 FOUR OF THESE ARE RANK-ZERO, which a reader expecting a vector will
    // index as [0] and a reader expecting a scalar will not. They arrive as
    // one-element arrays; the reference takes [0].
    attnBiasSameParent: await T("attn_bias_same_parent"),
    attnBiasSameResidueTwin: await T("attn_bias_same_residue_twin"),
    attnBiasPrevBbChain: await T("attn_bias_prev_bb_chain"),
    attnBiasNextBbChain: await T("attn_bias_next_bb_chain"),
    attnBiasRolePairType: await T("attn_bias_role_pair_type"),
  };
}

export const OPENDDE_CONFIDENCE = "diffuser/confidence_head";
export const OPENDDE_CONFIDENCE_STACK =
  `${OPENDDE_CONFIDENCE}/pairformer_stack/trunk_pairformer`;

/**
 * OpenDDE's confidence head, which is its own parametrisation and not AF3's.
 *
 * 🔴 IT SHARES NOT ONE TENSOR NAME WITH AlphaFold 3's HEAD. AF3 embeds
 * target_feat and a distogram into a pair, runs four pairformer blocks and
 * reads out with `~_embed_features/*`; OpenDDE initialises its pair from
 * `s_inputs` as a row and a column, adds a distance embedding of the PREDICTED
 * structure, runs its own four blocks, and reads pLDDT and
 * experimentally-resolved as a per-ATOM einsum against a [24, c_s, bins]
 * tensor selected by the atom's dense slot. `confidenceWeights` refuses this
 * bundle for that reason, and this is the other loader.
 *
 * 🔴 AND ITS PAIRFORMER IS A FOURTH SHAPE AGAIN: 16 single heads of 24 like
 * the trunk's, 12 grid heads like everything else here, and a pair transition
 * of factor 4 - where the structural-token REFINER, four blocks of the same
 * module, is 8 heads of 48 at factor 2. Every one is read off the weights.
 */
export async function openddeConfidenceWeights(store, blocks = 4) {
  const T = (name) => store.tensor(`${OPENDDE_CONFIDENCE}/${name}`);
  const [distanceBins, pairChannels] = dims(store, `${OPENDDE_CONFIDENCE}/linear_no_bias_d/weights`);
  const [singleInputChannels] = dims(store, `${OPENDDE_CONFIDENCE}/linear_no_bias_s1/weights`);
  const [, paeBins] = dims(store, `${OPENDDE_CONFIDENCE}/linear_no_bias_pae/weights`);
  const [, pdeBins] = dims(store, `${OPENDDE_CONFIDENCE}/linear_no_bias_pde/weights`);
  const [denseSlots, singleChannels, plddtBins] =
    dims(store, `${OPENDDE_CONFIDENCE}/plddt_weight`);
  const [, , resolvedBins] = dims(store, `${OPENDDE_CONFIDENCE}/resolved_weight`);
  const stack = [];
  for (let index = 0; index < blocks; index += 1) {
    stack.push(await pairformerBlockWeights(store, index, OPENDDE_CONFIDENCE_STACK));
  }
  return {
    pairChannels, singleChannels, singleInputChannels,
    distanceBins, paeBins, pdeBins, plddtBins, resolvedBins, denseSlots,
    inputStrunkLnScale: await T("input_strunk_ln/scale"),
    inputStrunkLnOffset: await T("input_strunk_ln/offset"),
    s1: await T("linear_no_bias_s1/weights"),
    s2: await T("linear_no_bias_s2/weights"),
    distance: await T("linear_no_bias_d/weights"),
    distanceRaw: await T("linear_no_bias_d_wo_onehot/weights"),
    paeLnScale: await T("pae_ln/scale"),
    paeLnOffset: await T("pae_ln/offset"),
    pae: await T("linear_no_bias_pae/weights"),
    pdeLnScale: await T("pde_ln/scale"),
    pdeLnOffset: await T("pde_ln/offset"),
    pde: await T("linear_no_bias_pde/weights"),
    plddtLnScale: await T("plddt_ln/scale"),
    plddtLnOffset: await T("plddt_ln/offset"),
    plddtWeight: await T("plddt_weight"),
    resolvedLnScale: await T("resolved_ln/scale"),
    resolvedLnOffset: await T("resolved_ln/offset"),
    resolvedWeight: await T("resolved_weight"),
    blocks: stack,
  };
}

/** The refiner: four pairformer blocks on the structural tokens. */
export async function structuralRefinerWeights(store, blocks = 4) {
  const out = [];
  for (let index = 0; index < blocks; index += 1) {
    out.push(await pairformerBlockWeights(store, index, STRUCTURAL_REFINER));
  }
  return out;
}

/** Everything the trunk needs. `pairformerBlocks` is capped for quick checks. */
/**
 * How many blocks this bundle's trunk stacks actually carry.
 *
 * 🔴 boltz2's PAIRFORMER IS 64 BLOCKS AND EVERY OTHER MODEL'S IS 48, and this
 * was a default typed into `trunkWeights` and into `fold.js`. So a boltz2 fold
 * ran three quarters of its trunk and nothing objected: the weights for blocks
 * 48..63 were downloaded and never read, and the stage-by-stage comparison
 * against af3-any-model agreed to 1.55e-4 at every depth it was asked about
 * because it was asked about depths BOTH sides truncated to. Read from the
 * stack's own leading axis; a caller may still override to bisect.
 */
export function trunkDepths(store) {
  const mixer = has(store, `${PAIRMIXER}/single_attention_q_projection/bias`);
  return {
    pairformerBlocks: dims(store, `${mixer ? PAIRFORMER_AFTER_MIXER : PAIRFORMER}/single_attention_q_projection/bias`)[0],
    msaBlocks: dims(store, `${MSA_STACK}/outer_product_mean/output_b`)[0],
    pairMixerBlocks: mixer ? dims(store, `${PAIRMIXER}/single_attention_q_projection/bias`)[0] : 0,
  };
}

export async function trunkWeights(store, pairformerBlocks, msaBlocks, options = {}) {
  // 🔴 THE BUNDLE'S DEPTH DECIDES, AND A DISAGREEMENT IS AN ERROR. This used to
  // default to AlphaFold 3's 48 and 4 and take whatever a caller typed, and a
  // stack is ONE stacked tensor - so asking for 48 blocks of boltz2's 64 loads
  // the first 48 slices, runs them, and returns a trunk that never finished.
  // Nothing fails. web/af3-model.js had `trunkWeights(store, 48, 4)` typed in
  // and boltz2 folded its 128-row alignment to pLDDT 72.4 against the 96.1 the
  // same batch reaches with all 64, which reads as "the MSA is not being used"
  // and is a truncated trunk. Absent, the depths are read; present, they are
  // CHECKED, because a tool that means to walk a prefix should say so and a
  // tool that guessed should hear about it.
  const bundle = trunkDepths(store);
  for (const [what, asked, has] of [
    ["pairformer", pairformerBlocks, bundle.pairformerBlocks],
    ["MSA", msaBlocks, bundle.msaBlocks],
  ]) {
    if (asked !== undefined && asked !== has && !(options.allowPrefix && asked < has)) {
      throw new Error(`this bundle has ${has} ${what} blocks, not ${asked}`
        + " - a stacked weight will happily give you a prefix of itself and the"
        + " fold that comes out is silently wrong. Pass no count to take the"
        + " bundle's own, or { allowPrefix: true } if a short stack is the"
        + " point - which it is for a bench and never for a fold.");
    }
  }
  pairformerBlocks = pairformerBlocks ?? bundle.pairformerBlocks;
  msaBlocks = msaBlocks ?? bundle.msaBlocks;
  const msa = [];
  // 🔴 helico (msaFree) was trained with NO MSA module: its bundle carries the module's untrained initialisation, which
  // no pass may run - so its blocks are not read, and every backend's MSA stack runs over an empty list (the twin of
  // colabfold-cuda's `if (msaFree) msaBlocks = 0`)
  const msaFree = af3Dialect(store).msaFree === true;
  if (!msaFree) for (let index = 0; index < msaBlocks; index += 1) msa.push(await msaBlockWeights(store, index));
  // Mol-1: its PairMixer stack, and the pairformer at its own width between two bias-free adapters - stated by the
  // dialect and checked against the tensors, as the native walk does
  const dialect = af3Dialect(store);
  if (dialect.pairMixer === undefined) {
    throw new Error("dialect.pairMixer has no default: Mol-1 runs a PairMixer stack and a narrower trunk, no other model does");
  }
  if ((bundle.pairMixerBlocks > 0) !== dialect.pairMixer) {
    throw new Error(`this bundle ${bundle.pairMixerBlocks > 0 ? "carries" : "does not carry"} a PairMixer stack`
      + " (trunk_pairmixer) and its dialect says otherwise");
  }
  const pairformer = [];
  for (let index = 0; index < pairformerBlocks; index += 1) {
    pairformer.push(await pairformerBlockWeights(store, index,
      bundle.pairMixerBlocks > 0 ? PAIRFORMER_AFTER_MIXER : PAIRFORMER));
  }
  const pairMixer = [];
  for (let index = 0; index < bundle.pairMixerBlocks; index += 1) {
    pairMixer.push(await pairformerBlockWeights(store, index, PAIRMIXER));
  }
  const pairWidth = pairMixer.length === 0 ? null : {
    trunkChannels: dims(store, `${EVO}/trunk_pair_in/weights`)[1],
    trunkPairIn: await store.tensor(`${EVO}/trunk_pair_in/weights`),
    trunkPairOut: await store.tensor(`${EVO}/trunk_pair_out/weights`),
  };
  // 🔴 THE DIALECT IS STAMPED ON THE EMBEDDER TOO, because the embedder is
  // where it decides something: OpenDDE builds the pair from `s_init` and stock
  // AF3 from `target_feat`, and the reference and the shader both read it off
  // the weights they were handed rather than from a caller who might not pass
  // one. Deriving it once here keeps a single source.
  // helico's contact table and its dialect go together, both ways (colabfold-cuda's helicoContacts refuses the same):
  // its weights folded under another dialect would run the untrained MSA module, and a helico bundle with no table
  // would fold as though no contact map were ever given
  const embedder = { ...await embedderWeights(store), dialect };
  if (embedder.helicoContact !== undefined && !msaFree) {
    throw new Error("these weights are Helico's (contact_conditioning) and the dialect is another model's: fold them as helico");
  }
  if (msaFree && embedder.helicoContact === undefined) {
    throw new Error("a helico bundle carries contact_conditioning/weights at the root scope, and this one does not"
      + " (export it with --include diffuser contact_conditioning)");
  }
  return {
    dialect,
    embedder,
    template: await templateWeights(store, dialect),
    msaBlocks: msa,
    pairformerBlocks: pairformer,
    pairMixerBlocks: pairMixer,
    pairWidth,
    distogram: await distogramWeights(store, dialect),
  };
}
