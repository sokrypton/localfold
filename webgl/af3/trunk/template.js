/**
 * AF3's template embedder, which contributes whether or not there are templates.
 *
 * 🔴 THIS IS THE MODULE EVERYONE SKIPS AND NOBODY SHOULD. "On a de novo protein
 * with FOUR EMPTY TEMPLATE SLOTS its output measures std 13.1 against a pair
 * whose own std is 55 - about a quarter of the representation entering the MSA
 * stack. It is not a residual correction that a missing template makes zero."
 * Nine features are summed and only six are template geometry; the other three
 * are the QUERY's own aatype (twice, once per axis) and the query pair itself,
 * so with no template the module becomes a learned transform of the query - and
 * then runs it through two blocks, a LayerNorm, a relu and a projection.
 * AF2-multimer had the identical trap and it cost this project a week there.
 *
 *     query  = Linear(LayerNorm(pair))                computed ONCE
 *     slot:  act = query + W2[aatype_j] + W3[aatype_i]
 *                       + (occupied ? the six geometry features : 0)
 *            act = templateBlock(act) x 2
 *            act = LayerNorm(act)
 *     out    = Linear(relu(sum_slots(act) / (1e-7 + slots)))
 *
 * 🔴 DIVIDED BY THE SLOT COUNT, NOT BY HOW MANY SLOTS ARE REAL. "Four empty
 * slots each produce the SAME embedding, so the sum is four times one of them
 * and the division puts it back - the module behaves as though there were
 * exactly one template, whatever the slot count. With one real template among
 * four slots the real one is therefore worth a QUARTER of what it would be
 * alone, which is AF3's arithmetic and not an oversight to correct."
 *
 * 🔴 AND FIVE OF THE SIX GEOMETRY FEATURES ARE SCALARS TIMES A VECTOR, NOT
 * MATRIX PRODUCTS. "AF3 builds them with `num_input_dims=0`, which makes the
 * weight a per-channel scale rather than a projection - so reading any of these
 * four as a [1, 64] matmul is right by accident and reading them as [39, 64] or
 * [31, 64] is a shape error that only shows up as a wrong answer."
 *
 * 🔴 AND WHICH aatype ROW AN EMPTY SLOT GETS IS THE DIALECT'S, AND ONLY THE
 * FIRST EMPTY SLOT GETS IT. "OpenDDE and protenix2 take protenix's featuriser,
 * which fills its one empty template with the GAP restype and zero-pads the
 * rest... Writing 0 everywhere put row 0 (ALA) where row 21 belongs and was
 * worth 2.83e-1 on the module and 2.07e-2 on the trunk's `z_after_template`
 * seam - a defect that needed no template to appear."
 *
 * 🔴 AND THE CHAIN MASK IS PER SLOT AND MAY NOT DEFAULT TO "EVERYTHING". It did,
 * "and a two-chain query with a template on each chain then scored relRMS 1.09
 * against AF3 - the cross-chain geometry is most of the module's answer... It
 * went unnoticed because every check had a ONE-CHAIN query, where all-ones and
 * per-chain are the same array."
 */
import { geometrySlot } from "../../../shared/af3/featurise/template-input.js";
import { ONE_TARGET, PRELUDE, sized, memoSource } from "../../runtime/execution.js";
import { drain } from "../../runtime/steps.js";
import { add, relu, scale } from "../../runtime/elementwise.js";
import { layerNorm } from "../../kernels/layer-norm.js";
import { linear } from "../../kernels/linear.js";
import { pairHalf } from "./pairformer-block.js";
import {
  releaseGridAttentionWeights, uploadGridAttentionWeights,
} from "./grid-attention.js";
import { releaseTransitionWeights, uploadTransitionWeights } from "./transition.js";
import { releaseTriangleWeights, uploadTriangleWeights } from "./triangle.js";
import {
  DGRAM_BINS, GEOMETRY_STRIDE, coverageOf, multichainMaskFor,
  packTemplateGeometry, templateGeometry,
} from "../../../shared/af3/featurise/template-features.js";

/** @typedef {import("../../runtime/storage.js").Tensor} Tensor */

/** AF3's template restype vocabulary: 31 classes, with 21 the GAP. */
export const RESTYPES = 31;
export const GAP_RESTYPE = 21;

export const TEMPLATE_WEIGHTS = [
  "queryEmbeddingNormScale", "queryEmbeddingNormOffset",
  "templatePairEmbedding8", "templatePairEmbedding2", "templatePairEmbedding3",
  "templatePairEmbedding0", "templatePairEmbedding1",
  "templatePairEmbedding4", "templatePairEmbedding5", "templatePairEmbedding6",
  "templatePairEmbedding7",
  "outputLayerNormScale", "outputLayerNormOffset", "outputLinear",
];

/**
 * The FUSED embedder's weights (boltz2, protenix2, mol1, rosettafold3): `v = z_proj(z_norm(z)) + a_proj(a)` over a
 * concatenated feature row, the stack, `v_norm`, then `u_proj(relu(mean))` - cpu/af3/trunk/template.js's
 * `fusedTemplateEmbedding`. `a_proj`'s rows are zero-padded to a multiple of four (109 and 66 are widths), and the
 * features with them, which changes no sum.
 */
export const FUSED_TEMPLATE_WEIGHTS = [
  "queryEmbeddingNormScale", "queryEmbeddingNormOffset", "zProjection", "aProjection",
  "outputLayerNormScale", "outputLayerNormOffset", "outputLinear",
];

/** A feature width rounded up to whole texels: the fused path's columns and `a_proj`'s rows are padded to it. */
export const paddedFeatureWidth = (width) => Math.ceil(width / 4) * 4;

/** `[rows][width]` -> `[rows][padded]`, zeros in the new columns (a no-op copy when the width is already whole). */
export function padFeatureRows(values, rows, width) {
  const padded = paddedFeatureWidth(width);
  if (padded === width) return values;
  const out = new Float32Array(rows * padded);
  for (let r = 0; r < rows; r += 1) out.set(values.subarray(r * width, (r + 1) * width), r * padded);
  return out;
}

/**
 * One slot's nine features, summed into the stack's input in one draw.
 *
 * The aatype one-hots are gathers rather than matrix products - a 31-wide input
 * is not a multiple of four, so `kernels/linear.js` refuses it, and a one-hot
 * needs one row anyway. The geometry arrives packed six floats to a pair
 * (`packTemplateGeometry`), with the distogram bin stored PLUS ONE so that a
 * zeroed buffer is an empty slot.
 */
const slotInputSourceUncached = (tokens, channels, occupied) => sized({ L: tokens, ELEMENTS: tokens * tokens * channels }, `${PRELUDE}${ONE_TARGET}
const int C4 = ${channels / 4};
const int STRIDE = ${GEOMETRY_STRIDE};
uniform sampler2D queryTex;
uniform sampler2D codeTex;
uniform sampler2D rowWeightTex;
uniform sampler2D columnWeightTex;
${occupied ? `uniform sampler2D geometryTex;
uniform sampler2D dgramWeightTex;
uniform sampler2D maskWeightTex;
uniform sampler2D unitXWeightTex;
uniform sampler2D unitYWeightTex;
uniform sampler2D unitZWeightTex;
uniform sampler2D backboneWeightTex;` : ""}

void main() {
  int texel = linearTexel();
  if (texel * 4 >= ELEMENTS) { result = vec4(0.0); return; }
  int group = texel % C4;
  int pair = texel / C4;
  int i = pair / L;
  int j = pair - i * L;

  // Feature 8, the query pair, already projected and slot-independent.
  vec4 total = fetch4(queryTex, texel);
  // Features 2 and 3: feature 2 varies along j, feature 3 along i.
  int rowCode = int(fetch1(codeTex, j));
  int columnCode = int(fetch1(codeTex, i));
  if (rowCode >= 0 && rowCode < ${RESTYPES}) {
    total += fetch4(rowWeightTex, rowCode * C4 + group);
  }
  if (columnCode >= 0 && columnCode < ${RESTYPES}) {
    total += fetch4(columnWeightTex, columnCode * C4 + group);
  }
${occupied ? `  // Feature 0, the distogram: the bin is stored plus one, so zero is no bin.
  int g = pair * STRIDE;
  int bin = int(fetch1(geometryTex, g));
  if (bin > 0) total += fetch4(dgramWeightTex, (bin - 1) * C4 + group);
  // Features 1, 4, 5, 6 and 7: a SCALAR times a per-channel vector.
  total += fetch1(geometryTex, g + 1) * fetch4(maskWeightTex, group);
  total += fetch1(geometryTex, g + 2) * fetch4(unitXWeightTex, group);
  total += fetch1(geometryTex, g + 3) * fetch4(unitYWeightTex, group);
  total += fetch1(geometryTex, g + 4) * fetch4(unitZWeightTex, group);
  total += fetch1(geometryTex, g + 5) * fetch4(backboneWeightTex, group);`
    : "  // An empty slot has no geometry: every one of the six is exactly zero."}
  result = total;
}`);

/**
 * The per-token restype code for one slot, on the host.
 *
 * @typedef {{aatype: ArrayLike<number>, atomMask: ArrayLike<number>,
 *   atomPositions: ArrayLike<number>, spanChains?: boolean}} TemplateSlot
 *
 * @param {{template?: TemplateSlot | null, tokens: number, slot: number,
 *   firstEmpty: number, emptyTemplateAatype?: number | null,
 *   templateGapWhereNoAtoms?: boolean, templateUncoveredChainGap?: boolean, asymId?: ArrayLike<number>}} input
 */
export function slotCodes(input) {
  const { template, tokens, slot, firstEmpty } = input;
  const out = new Float32Array(tokens);
  if (template === undefined || template === null) {
    // 🔴 THE FIRST EMPTY SLOT, NOT SLOT ZERO: "with a real template in slot 0
    // the featuriser's 'one empty template' is the first unoccupied one".
    const gap = input.emptyTemplateAatype ?? null;
    // (Protenix's per-chain padding: the GAP slot only when no slot has a template - protenixSlotPadding)
    const code = input.templateGapWhereNoAtoms === true
      ? GAP_RESTYPE
      : (gap !== null && slot === firstEmpty && (firstEmpty === 0 || input.protenixTemplateSlots !== true) ? gap : 0);
    return out.fill(code);
  }
  const dense = template.atomMask.length / tokens;
  for (let token = 0; token < tokens; token += 1) {
    let code = template.aatype[token];
    if (input.templateGapWhereNoAtoms === true) {
      let covered = false;
      for (let atom = 0; atom < dense; atom += 1) {
        if (template.atomMask[token * dense + atom] > 0) { covered = true; break; }
      }
      if (!covered) code = GAP_RESTYPE;
    }
    out[token] = code;
  }
  // (AF3: a chain this template does not cover reads zeros, not the gap - unless the family keeps the gap,
  // templateUncoveredChainGap; webgpu/af3/trunk/template.js and cpp af3_export.h are its twins)
  if (input.templateUncoveredChainGap !== true && input.asymId !== undefined) {
    const coveredChains = new Set();
    for (let token = 0; token < tokens; token += 1) if (template.aatype[token] !== GAP_RESTYPE) coveredChains.add(input.asymId[token]);
    for (let token = 0; token < tokens; token += 1) if (!coveredChains.has(input.asymId[token])) out[token] = 0;
  }
  return out;
}

/**
 * One slot's packed geometry, or undefined for an empty slot.
 *
 * 🔴 AN EMPTY SLOT SKIPS THE WORK RATHER THAN COMPUTING ZEROS, which is what the
 * reference does and what the `occupied` branch of the kernel above expresses:
 * "the distogram is multiplied by a pseudo-beta mask that is zero, the unit
 * vectors by a backbone mask that is zero, and the two masks are themselves two
 * of the features".
 */
export function slotGeometry(input) {
  const { template, tokens } = input;
  if (template === undefined || template === null) return undefined;
  const chainMask = input.multichainMask2d ?? (() => {
    if (input.asymId === undefined) {
      throw new Error(
        "a template needs `asymId` (or `multichainMask2d`): AF3 masks the geometry features"
        + " across chains, and assuming one chain silently lets a template speak about"
        + " pairs it has never seen in one coordinate frame");
    }
    return multichainMaskFor(input.asymId, tokens, {
      coverage: coverageOf(template, tokens),
      spanChains: template.spanChains === true,
    });
  })();
  // (OpenBind-0: a modified residue measured from its CB and backbone frame - geometrySlot)
  return packTemplateGeometry(/** @type {any} */ (
    templateGeometry(geometrySlot(template, input.policy), chainMask, tokens)), tokens);
}

/**
 * @param {import("../../runtime/execution.js").Execution} execution
 */
export function uploadTemplateWeights(execution, weights) {
  /** @type {any} */
  const fused = weights.fused === true;
  const out = {
    channels: weights.channels,
    queryChannels: weights.queryChannels,
    fused,
    featureWidth: fused ? paddedFeatureWidth(weights.featureWidth) : 0,
  };
  for (const name of (fused ? FUSED_TEMPLATE_WEIGHTS : TEMPLATE_WEIGHTS)) {
    let values = weights[name];
    if (values === undefined) throw new Error(`af3 template weights: ${name} is missing`);
    // a_proj is [featureWidth][channels], in-major: padding the features pads its ROWS
    if (name === "aProjection") values = padRows(values, weights.featureWidth, weights.channels);
    out[name] = execution.uploadWeight(values, `w.af3.template.${name}`);
  }
  out.blocks = weights.blocks.map((block) => ({
    triangleMultiplicationOutgoing: uploadTriangleWeights(
      execution, block.triangleMultiplicationOutgoing),
    triangleMultiplicationIncoming: uploadTriangleWeights(
      execution, block.triangleMultiplicationIncoming),
    pairAttention1: uploadGridAttentionWeights(execution, block.pairAttention1),
    pairAttention2: uploadGridAttentionWeights(execution, block.pairAttention2),
    pairTransition: uploadTransitionWeights(execution, block.pairTransition),
  }));
  return out;
}

/** `[rows][columns]` with zero rows appended up to a multiple of four. */
function padRows(values, rows, columns) {
  const padded = paddedFeatureWidth(rows);
  if (padded === rows) return values;
  const out = new Float32Array(padded * columns);
  out.set(values.subarray(0, rows * columns));
  return out;
}

export function releaseTemplateWeights(execution, weights) {
  for (const name of (weights.fused ? FUSED_TEMPLATE_WEIGHTS : TEMPLATE_WEIGHTS)) execution.release(weights[name]);
  for (const block of weights.blocks) {
    releaseTriangleWeights(execution, block.triangleMultiplicationOutgoing);
    releaseTriangleWeights(execution, block.triangleMultiplicationIncoming);
    releaseGridAttentionWeights(execution, block.pairAttention1);
    releaseGridAttentionWeights(execution, block.pairAttention2);
    releaseTransitionWeights(execution, block.pairTransition);
  }
}

/**
 * @param {import("../../runtime/execution.js").Execution} execution
 * @param {{pair: Tensor, pairMask: Tensor, tokens: number, templates: number,
 *   weights: ReturnType<typeof uploadTemplateWeights>,
 *   codes: Tensor[], geometry: (Tensor | undefined)[],
 *   swapTransposedBias?: boolean, divideByLength?: boolean, epsilon?: number,
 *   onSlot?: (slot: number, values: Float32Array) => void}} call
 * @returns {Tensor} `tokens^2 * queryChannels`, the term the embedder's pair
 *   gets ADDED - the caller adds it, because the stack read the pair before it
 */
export function templateEmbedding(execution, call) {
  return drain(templateEmbeddingSteps(execution, call));
}

/** `templateEmbedding` as a generator: yields after each template slot (its own pairformer blocks). */
export function* templateEmbeddingSteps(execution, call) {
  const {
    pair, pairMask, tokens, templates, weights: w, codes, geometry,
    swapTransposedBias = false, divideByLength = false, epsilon = 1e-5,
  } = call;
  // `repeats[slot]`: how many slots this one's embedding stands for - 0 for a slot identical to an earlier one (empty,
  // the same restype codes), which then is not run at all; the earlier slot's embedding is weighted by the count
  if (w.fused) return yield* fusedTemplateEmbeddingSteps(execution, call);
  const repeats = call.repeats ?? Array.from({ length: templates }, () => 1);
  const channels = w.channels;
  const queryChannels = w.queryChannels;
  const pairs = tokens * tokens;
  if (codes.length !== templates || geometry.length !== templates) {
    throw new RangeError(
      `af3 template: ${codes.length} code sets and ${geometry.length} geometry sets`
      + ` for ${templates} slots`);
  }
  if (channels % 4 !== 0) {
    throw new RangeError(`af3 template: channels must be a multiple of 4, got ${channels}`);
  }

  // Feature 8 does not depend on the slot, so it and its projection run ONCE -
  // "which is most of the module's arithmetic when the slots are empty and all
  // of it when there are none".
  const normalised = layerNorm(execution, {
    x: pair, weight: w.queryEmbeddingNormScale, bias: w.queryEmbeddingNormOffset,
    rows: pairs, channels: queryChannels, epsilon, variance: "fast",
  });
  const queryTerm = linear(execution, {
    x: normalised, weight: w.templatePairEmbedding8, rows: pairs,
    inChannels: queryChannels, outChannels: channels, weightLayout: "in-major",
  });
  execution.release(normalised);

  let summed;
  for (let slot = 0; slot < templates; slot += 1) {
    if (repeats[slot] === 0) continue;
    const occupied = geometry[slot] !== undefined;
    let act = execution.allocate(pairs * channels, `af3.template.slot${slot}`);
    execution.dispatch({
      source: slotInputSource(tokens, channels, occupied),
      output: act,
      inputs: {
        queryTex: queryTerm, codeTex: codes[slot],
        rowWeightTex: w.templatePairEmbedding2,
        columnWeightTex: w.templatePairEmbedding3,
        ...(occupied
          ? {
            geometryTex: geometry[slot],
            dgramWeightTex: w.templatePairEmbedding0,
            maskWeightTex: w.templatePairEmbedding1,
            unitXWeightTex: w.templatePairEmbedding4,
            unitYWeightTex: w.templatePairEmbedding5,
            unitZWeightTex: w.templatePairEmbedding6,
            backboneWeightTex: w.templatePairEmbedding7,
          }
          : {}),
      },
      label: `af3.template.slot:${tokens}x${channels}${occupied ? ":occupied" : ":empty"}`,
    });
    for (const block of w.blocks) {
      act = pairHalf(execution, {
        pair: act, pairMask, tokens, channels, weights: block,
        swapTransposedBias, divideByLength, epsilon,
      }, true);
    }
    let embedded = layerNorm(execution, {
      x: act, weight: w.outputLayerNormScale, bias: w.outputLayerNormOffset,
      rows: pairs, channels, epsilon, variance: "fast",
    });
    execution.release(act);
    // 🔴 REPORTED PER SLOT, BECAUSE THE SUM HIDES WHICH SLOT WAS WRONG. AF3
    // captures its own tap at exactly this point - after the blocks and the
    // LayerNorm, before the summation and the output projection - so a checker
    // can hold ONE slot's channels to it and see the geometry on its own.
    // "Summed and projected, a wrong unit vector and a wrong distogram bin are
    // the same number."
    if (call.onSlot !== undefined) {
      const values = Float32Array.from(execution.read(embedded));
      for (let other = slot; other < templates; other += 1) {
        if (other === slot || (repeats[other] === 0 && call.repeatOf?.[other] === slot)) call.onSlot(other, values);
      }
    }
    if (repeats[slot] > 1) {
      const weighted = scale(execution, embedded, repeats[slot]);
      execution.release(embedded);
      embedded = weighted;
    }
    if (summed === undefined) {
      summed = embedded;
    } else {
      const next = add(execution, summed, embedded);
      execution.release(summed);
      execution.release(embedded);
      summed = next;
    }
    yield { stage: "template", slot };
  }
  execution.release(queryTerm);
  if (summed === undefined) {
    throw new RangeError("af3 template: at least one slot is required - AF3 pads to four");
  }

  // Divided by the SLOT COUNT, then a relu, then the projection.
  const averaged = scale(execution, summed, 1 / (1e-7 + templates));
  execution.release(summed);
  const activated = relu(execution, averaged);
  execution.release(averaged);
  const out = linear(execution, {
    x: activated, weight: w.outputLinear, rows: pairs,
    inChannels: channels, outChannels: queryChannels, weightLayout: "in-major",
  });
  execution.release(activated);
  out.label = "af3.template";
  return out;
}

/**
 * The FUSED embedder (boltz2, protenix2, mol1, rosettafold3), on the passes the caller built: `fusedPasses` is
 * `[{features, repeat}]` - a pass's `[pairs][featureWidth]` columns (shared/af3/featurise/template-fused-features.js,
 * padded) and how many slots it stands for - and `divisor` what the sum is divided by (every slot, or boltz2's present
 * templates). Which passes exist is the dialect's and is decided host-side in model/fold.js, as webgpu/'s does.
 *
 *     v = z_proj(z_norm(z)) + a_proj(a);  v = stack(v) [+ v: templateStackOuterResidual];  v_norm;  sum * repeat
 *     out = u_proj(relu(sum / divisor))
 */
function* fusedTemplateEmbeddingSteps(execution, call) {
  const {
    pair, pairMask, tokens, weights: w, fusedPasses, divisor, outerResidual = false,
    swapTransposedBias = false, divideByLength = false, epsilon = 1e-5,
  } = call;
  const channels = w.channels;
  const queryChannels = w.queryChannels;
  const pairs = tokens * tokens;
  // the query half does not depend on the slot: once
  const normalised = layerNorm(execution, {
    x: pair, weight: w.queryEmbeddingNormScale, bias: w.queryEmbeddingNormOffset,
    rows: pairs, channels: queryChannels, epsilon, variance: "fast",
  });
  const queryTerm = linear(execution, {
    x: normalised, weight: w.zProjection, rows: pairs,
    inChannels: queryChannels, outChannels: channels, weightLayout: "in-major",
  });
  execution.release(normalised);
  let summed;
  for (let index = 0; index < fusedPasses.length; index += 1) {
    const { features, repeat } = fusedPasses[index];
    if (repeat === 0) continue;
    const featureTerm = linear(execution, {
      x: features, weight: w.aProjection, rows: pairs,
      inChannels: w.featureWidth, outChannels: channels, weightLayout: "in-major",
    });
    const input = add(execution, queryTerm, featureTerm);
    execution.release(featureTerm);
    let act = input;
    for (let block = 0; block < w.blocks.length; block += 1) {
      act = pairHalf(execution, {
        pair: act, pairMask, tokens, channels, weights: w.blocks[block],
        swapTransposedBias, divideByLength, epsilon,
      }, !(outerResidual && block === 0));
    }
    if (outerResidual) {
      // boltz2 wraps the whole stack in a residual and protenix2 does not (cpu/af3/trunk/template.js)
      const wrapped = add(execution, act, input);
      execution.release(act);
      execution.release(input);
      act = wrapped;
    }
    let embedded = layerNorm(execution, {
      x: act, weight: w.outputLayerNormScale, bias: w.outputLayerNormOffset,
      rows: pairs, channels, epsilon, variance: "fast",
    });
    execution.release(act);
    if (repeat !== 1) {
      const weighted = scale(execution, embedded, repeat);
      execution.release(embedded);
      embedded = weighted;
    }
    if (summed === undefined) {
      summed = embedded;
    } else {
      const next = add(execution, summed, embedded);
      execution.release(summed);
      execution.release(embedded);
      summed = next;
    }
    yield { stage: "template", slot: index };
  }
  // boltz2 with no template: every pass weighs nothing and the term is u_proj(relu(0)) - zero (no bias)
  if (summed === undefined) summed = execution.zeros(pairs * channels, "af3.template.summed");
  const averaged = scale(execution, summed, 1 / (1e-7 + divisor));
  execution.release(summed);
  execution.release(queryTerm);
  const activated = relu(execution, averaged);
  execution.release(averaged);
  const out = linear(execution, {
    x: activated, weight: w.outputLinear, rows: pairs,
    inChannels: channels, outChannels: queryChannels, weightLayout: "in-major",
  });
  execution.release(activated);
  out.label = "af3.template";
  return out;
}

// Every builder above, memoised on its arguments (`memoSource` in webgl/runtime/execution.js).
export const slotInputSource = memoSource(slotInputSourceUncached);
