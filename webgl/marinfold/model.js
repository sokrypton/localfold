/**
 * MarinFold's pairwise contact readout on WebGL2 - the same `predictMarinfoldContacts` as cpu/marinfold/model.js
 * (the reference, itself held to colabfold-cuda's `cf-mfold --exact`) and webgpu/marinfold/model.js, with a `gl`
 * (a WebGL2RenderingContext from webgl/runtime/context.js createWebGL2Context) where WebGPU takes a device.
 *
 *     predictMarinfoldContacts({ store, config, sequence, ensemble = 8, seed = 0, rowChunk = 16, onProgress, signal,
 *                                gl })
 *       -> { L, score: Float32Array(L * L), json }
 *
 * The readout (shared/marinfold/prompt.js): per realisation ONE causal prefill of the 2L + 8 token prompt, whose last
 * row gives lp1[i] = log P(<p_i> | prefix), then ONE batched step of L rows - row i is <p_i> at position P, seeing the
 * P prefix slots and its own slot only - giving lp2[i, j]. Both are a full log-softmax over the 2845-token vocabulary
 * gathered at the L position tokens. P[i, j] = exp(lp1[i] + lp2[i, j]) + exp(lp1[j] + lp2[j, i]), averaged over the
 * ensemble; one Mt19937_64 seeded with `seed` draws every realisation's prompt, in order, as cf-mfold.
 *
 * 🔴 THE STEP RUNS `rowChunk` ROWS AT A TIME AND THAT CHANGES NOTHING, because a step row never sees another step
 * row: each chunk's own keys and values come straight out of its own projection (kernels.js `scoresSource`, OWN) and
 * the cache holds the P prefix slots only. `onProgress` is called after every chunk with the running map, so a page
 * draws it filling in. THE PREFILL IS CHUNKED TOO (`prefillChunk` rows), which changes nothing either - a prefix row
 * sees the slots before it, and a chunk's slots are appended to the cache before its attention - and it bounds the
 * activations, the 16384-wide mlpUp output and the scores, at any length.
 *
 * 🔴 AND THE STEP'S ROWS ARE ALL AT ROTARY POSITION P (qwen3.cuh's posStride 0): L candidates for the SAME next
 * token. Rotating them by their cache slot instead runs, scores every pair, and ranks them almost at chance.
 *
 * Layout and kernels: ./kernels.js. Weights: ./weights.js (quantised codes stay codes on the device; 1.1 GB at int5).
 * The weights stay resident between calls on one context (a page folding twice does not upload twice);
 * `releaseMarinfoldWeights(gl)` lets them go, which the page does after every run (web/marinfold-model.js).
 */
import {
  MARINFOLD_DEFAULT_ENSEMBLE, MarinfoldScore, Mt19937_64, buildMarinfoldPrompt, checkMarinfoldLength,
  marinfoldContactsJson, marinfoldResidues,
} from "../../shared/marinfold/prompt.js";
import { marinfoldInverseFrequencies } from "../../cpu/marinfold/model.js";
import { Execution } from "../runtime/execution.js";
import { blockRepackSource } from "../kernels/linear.js";
import {
  attendSource, projectSource, qkNormRopeSource, rmsStatsSource, rowsCopySource, scoresSource,
} from "./kernels.js";
import { embeddingRows, releaseMarinfoldWeightTree, uploadMarinfoldWeights } from "./weights.js";

/** Pooled textures above this are deleted rather than kept (a fold allocates the same few shapes thousands of times). */
const POOL_LIMIT_BYTES = 256 * 1024 * 1024;
/** Prefix rows a prefill pass runs at once, before the context's capacity lowers it. */
export const MARINFOLD_PREFILL_CHUNK = 128;

/** What stays on a context between calls: one at a time. */
let resident = null;

function executionFor(gl, given) {
  if (given !== undefined) return given;
  if (gl === undefined || gl === null) {
    throw new Error("MarinFold on WebGL2 needs `gl` (webgl/runtime/context.js createWebGL2Context)");
  }
  if (resident?.gl === gl) return resident.execution;
  return new Execution(gl, { pooling: true, poolLimitBytes: POOL_LIMIT_BYTES });
}

/**
 * Release the weights (and the pooled textures) a previous call left on this context - `gl` or the Execution a
 * caller passed. Nothing to do when nothing is resident there.
 */
export function releaseMarinfoldWeights(glOrExecution) {
  if (resident === null) return;
  if (glOrExecution !== undefined && glOrExecution !== resident.gl && glOrExecution !== resident.execution) return;
  releaseMarinfoldWeightTree(resident.execution, resident.weights);
  resident.execution.storage.drainPool?.();
  resident = null;
}

/** The largest of 8, 4, 2, 1 that fits `rows` and the context's draw buffers: rows a projection fragment owns. */
function blockRowsFor(execution, rows) {
  const most = Math.min(8, execution.maxDrawBuffers ?? 4, rows);
  return [8, 4, 2, 1].find((b) => b <= most);
}

/**
 * `x @ W` (and `+ residual`) for a weight of one or more input-row slabs: each slab a draw into row planes and a
 * repack that adds what came before - the residual for the first, the running sum after.
 *
 * @returns {any} `[rows][weight.out]`, the caller's to release
 */
function project(ex, { x, rows, xStride4, xMode = 0, stats, scale, up4 = 0, weight, residual, label }) {
  const rowFastest = ex.marinfoldRowFastest !== false;
  const blockRows = blockRowsFor(ex, rows);
  const rowQuads = Math.ceil(rows / blockRows);
  const { out, out4, codec } = weight;
  const glslCodec = codec === null ? null : { bits: codec.bits, block: codec.block, signed: codec.signed };
  let acc = residual;
  let owned = false;
  for (const slab of weight.slabs) {
    const planes = Array.from({ length: blockRows }, (_, b) => ex.allocate(rowQuads * out, `mfold.plane${b}`));
    ex.dispatch({
      source: projectSource(glslCodec, xMode, blockRows, rowFastest),
      outputs: planes,
      inputs: {
        xTex: x,
        ...(xMode === 1 ? { statsTex: stats, scaleTex: scale } : {}),
        ...(codec === null ? { weightTex: slab.weight } : { codeTex: slab.codes, tableTex: slab.table }),
      },
      optionalInts: {
        ROWS: rows, OUT: out, OUT4: out4, RQ: rowQuads, K0_4: slab.k0 / 4, KN4: slab.kn / 4, XSTRIDE4: xStride4,
        ...(xMode === 2 ? { UP4: up4 } : {}),
      },
      label: `mfold.project:${label}:${rows}x${slab.kn}x${out}`,
      meta: { kernel: "project", codec: glslCodec, xMode, blockRows, rowFastest },
    });
    const next = ex.allocate(rows * out, `mfold.${label}`);
    ex.dispatch({
      source: blockRepackSource(blockRows, rowFastest, 0, acc !== undefined),
      output: next,
      inputs: {
        ...Object.fromEntries(planes.map((plane, b) => [`plane${b}`, plane])),
        ...(acc !== undefined ? { residualTex: acc } : {}),
      },
      optionalInts: { ROWS: rows, OUT4: out4, RQ: rowQuads },
      label: `mfold.repack:${label}:${rows}x${out}`,
      meta: { kernel: "repack", blockRows, residual: acc !== undefined, rowFastest },
    });
    for (const plane of planes) ex.release(plane);
    if (owned) ex.release(acc);
    acc = next;
    owned = true;
  }
  return acc;
}

/** 1/rms of each of `rows` rows of `channels`, a tensor of `rows` floats. */
function rmsStats(ex, x, rows, channels, epsilon) {
  const out = ex.allocate(rows, "mfold.rms");
  ex.dispatch({
    source: rmsStatsSource(),
    output: out,
    inputs: { xTex: x },
    optionalInts: { ROWS: rows, C4: channels / 4, XSTRIDE4: channels / 4 },
    floats: { EPS: epsilon },
    label: `mfold.rms:${rows}`,
    meta: { kernel: "rms" },
  });
  return out;
}

/** Rows of `src` into a target of `outRows` x `w4` texels, over `old` (or zeros) - see `rowsCopySource`. */
function rowsCopy(ex, { outRows, w4, dst0, n, src, src0, src4, off4, old, label }) {
  const out = ex.allocate(outRows * w4 * 4, `mfold.${label}`);
  ex.dispatch({
    source: rowsCopySource(),
    output: out,
    inputs: { srcTex: src, oldTex: old ?? src },
    optionalInts: { OUT_ROWS: outRows, W4: w4, DST0: dst0, N: n, SRC0: src0, SRC4: src4, OFF4: off4 },
    ints: { HAS_OLD: old === undefined ? 0 : 1 },
    label: `mfold.rows:${label}`,
    meta: { kernel: "rows" },
  });
  return out;
}

/** cos and sin of each position against the rotary frequencies, `[row][cos D/2 | sin D/2]` - ropeTableK's angles. */
export function ropeTable(inverseFrequencies, positions) {
  const half = inverseFrequencies.length;
  const table = new Float32Array(positions.length * 2 * half);
  for (let r = 0; r < positions.length; r += 1) {
    for (let i = 0; i < half; i += 1) {
      const angle = Math.fround(Math.fround(positions[r]) * inverseFrequencies[i]);
      table[r * 2 * half + i] = Math.cos(angle);
      table[r * 2 * half + half + i] = Math.sin(angle);
    }
  }
  return table;
}

/**
 * A full log-softmax over each row's first `vocab` logits (rows `stride` apart), gathered at `columns` -
 * gatherLogSoftmaxK, in float64. Never renormalised over the gathered columns.
 */
export function gatherLogSoftmax(logits, rows, stride, vocab, columns) {
  const out = new Float64Array(rows * columns.length);
  for (let r = 0; r < rows; r += 1) {
    const base = r * stride;
    let m = -Infinity;
    for (let v = 0; v < vocab; v += 1) m = Math.max(m, logits[base + v]);
    let sum = 0;
    for (let v = 0; v < vocab; v += 1) sum += Math.exp(logits[base + v] - m);
    const lse = Math.log(sum) + m;
    for (let i = 0; i < columns.length; i += 1) out[r * columns.length + i] = logits[base + columns[i]] - lse;
  }
  return out;
}

/**
 * One block over `rows` tokens. `pass.step`: false for a prefill chunk at slots [slot0, slot0 + rows) - its keys and
 * values appended to `cache` (which is replaced in place) before its causal attention - true for a step chunk at
 * position P over the P-slot cache and each row's own slot.
 *
 * @returns {any} the block's output `[rows][hidden]`; `x` stays the caller's
 */
function block(ex, model, layer, x, rows, pass, cache) {
  const { config, weights } = model;
  const w = weights.layers[layer];
  const C = config.hidden, H = config.heads, KVH = config.kvHeads, D = config.headDim, D4 = D / 4;
  const qkv4 = (H + 2 * KVH) * D4, kv4 = KVH * D4, eps = config.rmsEps;

  const stats = rmsStats(ex, x, rows, C, eps);
  const qkv = project(ex, { x, rows, xStride4: C / 4, xMode: 1, stats, scale: w.attnNorm, weight: w.qkv,
    label: "qkv" });
  ex.release(stats);
  const rotate = (heads, offset4, scale, label) => {
    const out = ex.allocate(rows * heads * D, `mfold.${label}`);
    ex.dispatch({
      source: qkNormRopeSource(D),
      output: out,
      inputs: { qkvTex: qkv, scaleTex: scale, csTex: pass.cosSin },
      optionalInts: { ROWS: rows, HEADS_OUT: heads, SRC4: qkv4, SRC_OFF4: offset4, CS_STEP: pass.step ? 0 : 1 },
      floats: { EPS: eps },
      label: `mfold.qk-rope:${label}:${rows}`,
      meta: { kernel: "rope", D },
    });
    return out;
  };
  const query = rotate(H, 0, w.qNorm, "q");
  const key = rotate(KVH, H * D4, w.kNorm, "k");

  if (!pass.step) {
    const K = rowsCopy(ex, { outRows: pass.P, w4: kv4, dst0: pass.slot0, n: rows, src: key, src0: 0, src4: kv4,
      off4: 0, old: cache.K[layer], label: "cache-k" });
    const V = rowsCopy(ex, { outRows: pass.P, w4: kv4, dst0: pass.slot0, n: rows, src: qkv, src0: 0, src4: qkv4,
      off4: (H + KVH) * D4, old: cache.V[layer], label: "cache-v" });
    if (cache.K[layer] !== undefined) ex.release(cache.K[layer]);
    if (cache.V[layer] !== undefined) ex.release(cache.V[layer]);
    cache.K[layer] = K;
    cache.V[layer] = V;
  }
  const keys = pass.step ? pass.P + 1 : pass.slot0 + rows;
  const nkp4 = Math.ceil(keys / 4);
  const reach = pass.step
    ? { PC: pass.P, LIM0: pass.P, LIMSTEP: 0, OWN: 1 }
    : { PC: pass.slot0 + rows, LIM0: pass.slot0 + 1, LIMSTEP: 1, OWN: 0 };
  const scores = ex.allocate(rows * H * nkp4 * 4, "mfold.scores");
  ex.dispatch({
    source: scoresSource(H, KVH, D),
    output: scores,
    inputs: { qTex: query, kTex: cache.K[layer], kOwnTex: pass.step ? key : cache.K[layer] },
    optionalInts: { ROWS: rows, NKP4: nkp4, PC: reach.PC, LIM0: reach.LIM0, LIMSTEP: reach.LIMSTEP },
    ints: { OWN: reach.OWN },
    label: `mfold.scores:${rows}x${keys}`,
    meta: { kernel: "scores", H, KVH, D },
  });
  ex.release(query);
  const context = ex.allocate(rows * H * D, "mfold.context");
  ex.dispatch({
    source: attendSource(H, KVH, D),
    output: context,
    inputs: { sTex: scores, vTex: cache.V[layer], vOwnTex: pass.step ? qkv : cache.V[layer] },
    optionalInts: { ROWS: rows, NKP4: nkp4, PC: reach.PC, LIM0: reach.LIM0, LIMSTEP: reach.LIMSTEP,
      VOWN4: qkv4, VOWN_OFF4: (H + KVH) * D4 },
    ints: { OWN: reach.OWN },
    label: `mfold.attend:${rows}x${keys}`,
    meta: { kernel: "attend", H, KVH, D },
  });
  ex.release(scores);
  ex.release(key);
  ex.release(qkv);

  const afterAttention = project(ex, { x: context, rows, xStride4: (H * D) / 4, weight: w.attnOut, residual: x,
    label: "attn-out" });
  ex.release(context);
  const ffnStats = rmsStats(ex, afterAttention, rows, C, eps);
  const up = project(ex, { x: afterAttention, rows, xStride4: C / 4, xMode: 1, stats: ffnStats, scale: w.ffnNorm,
    weight: w.mlpUp, label: "mlp-up" });
  ex.release(ffnStats);
  const out = project(ex, { x: up, rows, xStride4: (2 * config.inter) / 4, xMode: 2, up4: config.inter / 4,
    weight: w.mlpDown, residual: afterAttention, label: "mlp-down" });
  ex.release(up);
  ex.release(afterAttention);
  return out;
}

/** The final norm and the lmHead over `rows` rows (or the last one alone), read back: `rows x lmHead.out`. */
function logitsOf(ex, model, x, rows, lastOnly) {
  const { config, weights } = model;
  const C = config.hidden;
  let source = x;
  let n = rows;
  if (lastOnly) {
    source = rowsCopy(ex, { outRows: 1, w4: C / 4, dst0: 0, n: 1, src: x, src0: rows - 1, src4: C / 4, off4: 0,
      label: "last-row" });
    n = 1;
  }
  const stats = rmsStats(ex, source, n, C, config.rmsEps);
  const logits = project(ex, { x: source, rows: n, xStride4: C / 4, xMode: 1, stats, scale: weights.finalNorm,
    weight: weights.lmHead, label: "lm-head" });
  ex.release(stats);
  if (source !== x) ex.release(source);
  const values = Float32Array.from(ex.read(logits));
  ex.release(logits);
  return values;
}

/** The rows a pass may run at once on this context: its scores and its widest activation must fit one texture. */
function rowsThatFit(ex, config, keys, wanted) {
  const capacity = ex.storage.capacity ?? Infinity;
  const perRow = Math.max(config.heads * Math.ceil(keys / 4) * 4, 2 * config.inter, config.heads * config.headDim);
  const most = Math.floor(capacity / perRow);
  if (most < 1) throw new RangeError(`MarinFold: ${keys} keys do not fit this context's textures`);
  return Math.max(1, Math.min(wanted, most));
}

/**
 * The pairwise readout on one explicit prompt - cpu/marinfold/model.js marinfoldReadout's twin, and cf-mfold
 * `--probe`'s. `onChunk(lp1, part, row0, rows)` after the prefill (part null) and after every step chunk.
 */
export async function marinfoldReadoutWebGl2(ex, model, ids, positionTokens,
  { rowChunk = 16, prefillChunk = MARINFOLD_PREFILL_CHUNK, onChunk, signal } = {}) {
  const { config, inverseFrequencies } = model;
  const P = ids.length, L = positionTokens.length;
  const cache = { K: [], V: [] };
  try {
    // --- the prefix, causal, `prefillChunk` rows at a time --------------------------------------------------------
    const prefillRows = rowsThatFit(ex, config, P, prefillChunk);
    let lastLogits = null;
    for (let slot0 = 0; slot0 < P; slot0 += prefillRows) {
      signal?.throwIfAborted?.();
      const rows = Math.min(prefillRows, P - slot0);
      const chunkIds = ids.subarray(slot0, slot0 + rows);
      const cosSin = ex.upload(ropeTable(inverseFrequencies, Array.from({ length: rows }, (_, r) => slot0 + r)),
        "mfold.cos-sin");
      let x = ex.upload(await model.embedRows(chunkIds), "mfold.x");
      const pass = { step: false, slot0, P, cosSin };
      for (let layer = 0; layer < config.layers; layer += 1) {
        const next = block(ex, model, layer, x, rows, pass, cache);
        ex.release(x);
        x = next;
      }
      if (slot0 + rows === P) lastLogits = logitsOf(ex, model, x, rows, true);
      ex.release(x);
      ex.release(cosSin);
    }
    const stride = model.weights.lmHead.out;
    const lp1 = gatherLogSoftmax(lastLogits, 1, stride, config.vocab, positionTokens);
    await onChunk?.(lp1, null, 0, 0);

    // --- the step: L rows at position P, `rowChunk` at a time ------------------------------------------------------
    const stepRows = rowsThatFit(ex, config, P + 1, Math.max(1, Math.min(rowChunk, L)));
    const cosSin = ex.upload(ropeTable(inverseFrequencies, [P]), "mfold.cos-sin");
    try {
      for (let row0 = 0; row0 < L; row0 += stepRows) {
        signal?.throwIfAborted?.();
        const rows = Math.min(stepRows, L - row0);
        let x = ex.upload(await model.embedRows(positionTokens.subarray(row0, row0 + rows)), "mfold.x");
        const pass = { step: true, P, cosSin };
        for (let layer = 0; layer < config.layers; layer += 1) {
          const next = block(ex, model, layer, x, rows, pass, cache);
          ex.release(x);
          x = next;
        }
        const logits = logitsOf(ex, model, x, rows, false);
        ex.release(x);
        const part = gatherLogSoftmax(logits, rows, stride, config.vocab, positionTokens);
        await onChunk?.(lp1, part, row0, rows);
      }
    } finally {
      ex.release(cosSin);
    }
  } finally {
    for (const tensor of [...cache.K, ...cache.V]) if (tensor !== undefined) ex.release(tensor);
  }
}

/** A macrotask, so a page paints the map between chunks rather than after the whole run. */
const yieldToPage = () => new Promise((resolve) => {
  if (typeof setTimeout === "function") setTimeout(resolve, 0);
  else resolve();
});

/**
 * The backend API (the shared contract; cpu/marinfold/model.js has the same): the ensemble-averaged pairwise score and
 * cf-mfold's contacts.json, `onProgress` after the weights, after each prefill and after every row chunk.
 *
 * Beyond the contract: `execution` (an Execution to run on instead of one made for `gl`), `prefillChunk`, `name` (the
 * record's entry_id) and `slabElements` (a cap on a weight slab, for a test that wants several).
 */
export async function predictMarinfoldContacts({ store, config, sequence, ensemble = MARINFOLD_DEFAULT_ENSEMBLE,
  seed = 0, rowChunk = 16, onProgress, signal, gl, execution: given, prefillChunk = MARINFOLD_PREFILL_CHUNK,
  name = "sequence", slabElements }) {
  config = config ?? store?.manifest?.marinfold;
  if (!config) throw new Error("no MarinFold config: pass `config` (manifest.marinfold)");
  const { hidden, heads, kvHeads, headDim, inter } = config;
  if (hidden % 4 !== 0 || inter % 4 !== 0 || headDim % 8 !== 0 || heads % kvHeads !== 0) {
    throw new Error(`MarinFold on WebGL2: hidden ${hidden}, inter ${inter}, ${heads}/${kvHeads} heads of ${headDim} -`
      + " widths must be multiples of four, the head of eight, and the query heads a multiple of the key heads");
  }
  const residues = marinfoldResidues(sequence);
  checkMarinfoldLength(residues, config);
  const L = residues.length;
  const ex = executionFor(gl, given);

  // --- the weights, resident across calls on this context -----------------------------------------------------------
  if (resident !== null && (resident.execution !== ex || resident.store !== store)) releaseMarinfoldWeights();
  if (resident === null) {
    const weights = await uploadMarinfoldWeights(ex, store, config, {
      signal, slabElements,
      onLoaded: (loaded, total) => onProgress?.({ phase: "weights", loaded, total, realisation: 0, ensemble,
        rowsDone: 0, L }),
    });
    resident = { gl: gl ?? null, execution: ex, store, weights };
  }
  const model = {
    config, weights: resident.weights, embedRows: embeddingRows(store, hidden),
    inverseFrequencies: marinfoldInverseFrequencies(config),
  };

  // --- the realisations ---------------------------------------------------------------------------------------------
  const before = new Set(ex.storage.live);
  const rng = new Mt19937_64(seed);
  const score = new MarinfoldScore(L);
  try {
    for (let e = 0; e < ensemble; e += 1) {
      const { ids, positionTokens } = buildMarinfoldPrompt(config, residues, rng);
      await marinfoldReadoutWebGl2(ex, model, ids, positionTokens, {
        rowChunk, prefillChunk, signal,
        onChunk: async (lp1, part, row0, rows) => {
          if (part !== null) score.addRows(lp1, part, row0, rows);
          await onProgress?.({ phase: part === null ? "prefill" : "rows", realisation: e, ensemble,
            rowsDone: part === null ? 0 : row0 + rows, L, map: score.average(true) });
          await yieldToPage();
        },
      });
      score.endRealisation();
    }
  } finally {
    // whatever a stop or a throw left mid-pass; the weights were live before and stay
    for (const tensor of [...ex.storage.live]) if (!before.has(tensor)) ex.release(tensor);
  }
  const final = score.average();
  await onProgress?.({ phase: "done", realisation: ensemble - 1, ensemble, rowsDone: L, L, map: final });
  return { L, score: final, json: marinfoldContactsJson(final, L, { name, ensemble }) };
}
