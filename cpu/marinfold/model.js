// MarinFold's network and its pairwise readout, on the CPU.
//
// The reference the WebGPU and WebGL2 backends are held to, written from colabfold-cuda's mfold/src/qwen3.cuh and
// mfold.cu line for line - and checked against `cf-mfold --exact` by tools/check-marinfold-reference.js. A Qwen3
// decoder of 24 blocks:
//
//   h       = RMSNorm(x; attnNorm) @ qkv            -> [q | k | v], 32 query heads over 8 key/value heads, head 64
//   q, k    = RMSNorm(q; qNorm), RMSNorm(k; kNorm)  PER HEAD, over the 64 of one head, BEFORE the rotation
//   q, k    = RoPE(q, k)                            llama3-scaled, rotate_half (d pairs with d + 32)
//   x       = x + attn(q, k, v) @ attnOut           causal over the prefix; a step row sees the prefix and itself
//   x       = x + (silu(u[:inter]) * u[inter:]) @ mlpDown,   u = RMSNorm(x; ffnNorm) @ mlpUp    (GATE HALF FIRST)
//
// then RMSNorm(x; finalNorm) @ lmHead, a full log-softmax over the 2845-token vocabulary gathered at the L position
// tokens. Every linear is input-major, [in, out] row-major, as the export writes it.
//
// 🔴 THE STEP'S ROWS ARE ALL AT POSITION P. They are L different candidates for the same next token: their cache
// SLOTS differ (P + r), their rotary POSITION does not. Rotating them by their slot runs, scores every pair, and ranks
// them almost at chance (qwen3.cuh's ropeTableK).
//
// 🔴 AND THE STEP IS CHUNKED HERE WITHOUT CHANGING ITS ANSWER. A row attends to the P prefix slots and to its OWN slot
// only - never to another row's - so running the L rows rowChunk at a time over a cache of P + rowChunk slots is the
// same arithmetic as cf-mfold's one step over P + L. That is what lets a page draw the map filling in.
//
// Accumulation is float64 inside every reduction and every product; each op's OUTPUT is rounded to float32, where
// cf-mfold's buffers are float32. Slow (minutes for a 12-residue protein: the whole 1.47 B parameters per token) and
// meant to be: it is the obvious version.
import {
  MARINFOLD_DEFAULT_ENSEMBLE, MarinfoldScore, Mt19937_64, buildMarinfoldPrompt, checkMarinfoldLength,
  marinfoldContactsJson, marinfoldResidues,
} from "../../shared/marinfold/prompt.js";

/** a block tensor's name in the bundle: tools/export_marinfold_model.py pads the layer to two digits */
export function marinfoldBlockTensor(layer, name) {
  return `mfold/blocks/${String(layer).padStart(2, "0")}/${name}`;
}

/**
 * The rotary frequencies, float32 as qwen3.cuh's invFreq computes them: theta^(-2i/D), then llama3's piecewise
 * rescale by wavelength (a wave longer than originalMax/lowFreq divided by the factor, one shorter than
 * originalMax/highFreq left alone, the two mixed between). A Float32Array of headDim / 2.
 */
export function marinfoldInverseFrequencies(config) {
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

/** RMSNorm of `rows` rows of `C`, float64 inside, into a new Float32Array */
export function marinfoldRmsNorm(x, rows, C, scale, eps) {
  const y = new Float32Array(rows * C);
  for (let r = 0; r < rows; r += 1) {
    let sum = 0;
    for (let c = 0; c < C; c += 1) { const v = x[r * C + c]; sum += v * v; }
    const inv = 1 / Math.sqrt(sum / C + eps);
    for (let c = 0; c < C; c += 1) y[r * C + c] = x[r * C + c] * inv * scale[c];
  }
  return y;
}

/** x (rows x inner) @ W (inner x outer, row-major), float64 accumulation, a Float32Array out */
export function marinfoldLinear(x, rows, inner, W, outer) {
  if (W.length !== inner * outer) throw new Error(`weight of ${W.length} is not ${inner} x ${outer}`);
  const acc = new Float64Array(rows * outer);
  for (let k = 0; k < inner; k += 1) {
    const wk = k * outer;
    for (let r = 0; r < rows; r += 1) {
      const xv = x[r * inner + k];
      if (xv === 0) continue;
      const base = r * outer;
      for (let o = 0; o < outer; o += 1) acc[base + o] += xv * W[wk + o];
    }
  }
  return Float32Array.from(acc);
}

/** a key/value cache of `slots` slots a layer: K[l], V[l] each slots x kvHeads x headDim */
export function marinfoldKvCache(config, slots) {
  const width = slots * config.kvHeads * config.headDim;
  return {
    slots,
    K: Array.from({ length: config.layers }, () => new Float32Array(width)),
    V: Array.from({ length: config.layers }, () => new Float32Array(width)),
  };
}

/**
 * The weights a forward reads, fetched from a LocalFold tensor store (FileTensorStore or HttpTensorStore - both
 * hand back decoded Float32Arrays, quantised or not) and kept: `get(name)` is a promise of the array.
 */
export function marinfoldWeights(store) {
  const cache = new Map();
  return {
    get(name) {
      let pending = cache.get(name);
      if (pending === undefined) {
        pending = Promise.resolve(store.tensor(name)).then((v) => (v instanceof Float32Array ? v : Float32Array.from(v)));
        cache.set(name, pending);
      }
      return pending;
    },
  };
}

/**
 * One forward over `ids.length` tokens - mfold::forward. The tokens are written into the cache at
 * [slot0, slot0 + rows); row r attends to every slot < limit[r] and to slot own[r] when it is not -1; row r is at
 * rotary position pos0 + r * posStride. Returns the logits (logitRows.length x vocab) of the rows asked for, or null.
 */
export async function marinfoldForward(weights, config, { ids, cache, slot0, limit, own = null, pos0, posStride,
                                                          logitRows = [] }) {
  const rows = ids.length, C = config.hidden, D = config.headDim, H = config.heads, KV = config.kvHeads;
  const qkvCols = (H + 2 * KV) * D, inter = config.inter, eps = config.rmsEps, half = D / 2;
  if (slot0 + rows > cache.slots) throw new Error(`${rows} tokens at slot ${slot0} overrun a ${cache.slots}-slot cache`);
  const table = await weights.get("mfold/embed/weights");
  let x = new Float32Array(rows * C);
  for (let r = 0; r < rows; r += 1) x.set(table.subarray(ids[r] * C, (ids[r] + 1) * C), r * C);

  const inv = marinfoldInverseFrequencies(config);
  const cos = new Float64Array(rows * half), sin = new Float64Array(rows * half);
  for (let r = 0; r < rows; r += 1) {
    for (let i = 0; i < half; i += 1) {
      const angle = Math.fround(Math.fround(pos0 + r * posStride) * inv[i]);
      cos[r * half + i] = Math.cos(angle);
      sin[r * half + i] = Math.sin(angle);
    }
  }
  const scale = 1 / Math.sqrt(D), group = H / KV;
  const qs = new Float64Array(D), score = new Float64Array(cache.slots), acc = new Float64Array(D);

  for (let l = 0; l < config.layers; l += 1) {
    const w = (name) => weights.get(marinfoldBlockTensor(l, name));
    const xn = marinfoldRmsNorm(x, rows, C, await w("attnNorm/scale"), eps);
    const qkv = marinfoldLinear(xn, rows, C, await w("qkv/weights"), qkvCols);
    // per-head RMSNorm of the H query heads and KV key heads, then rotate_half - qkNormRopeK
    const qScale = await w("qNorm/scale"), kScale = await w("kNorm/scale");
    const normed = new Float64Array(D);
    for (let r = 0; r < rows; r += 1) {
      for (let h = 0; h < H + KV; h += 1) {
        const p = r * qkvCols + h * D, s = h < H ? qScale : kScale;
        let sum = 0;
        for (let d = 0; d < D; d += 1) sum += qkv[p + d] * qkv[p + d];
        const n = 1 / Math.sqrt(sum / D + eps);
        for (let d = 0; d < D; d += 1) normed[d] = Math.fround(qkv[p + d] * n * s[d]);
        for (let d = 0; d < D; d += 1) {
          const i = d < half ? d : d - half, c = cos[r * half + i], sn = sin[r * half + i];
          qkv[p + d] = d < half ? normed[d] * c - normed[d + half] * sn : normed[d] * c + normed[d - half] * sn;
        }
      }
    }
    // the key and value halves into the cache - stashKvK
    const K = cache.K[l], V = cache.V[l];
    for (let r = 0; r < rows; r += 1) {
      const src = r * qkvCols, dst = (slot0 + r) * KV * D;
      K.set(qkv.subarray(src + H * D, src + (H + KV) * D), dst);
      V.set(qkv.subarray(src + (H + KV) * D, src + (H + 2 * KV) * D), dst);
    }
    // attention over slots [0, limit[r]) and own[r] - attnK
    const ctx = new Float32Array(rows * H * D);
    for (let r = 0; r < rows; r += 1) {
      const lim = limit[r], mine = own === null ? -1 : own[r];
      for (let h = 0; h < H; h += 1) {
        const kh = Math.floor(h / group);
        for (let d = 0; d < D; d += 1) qs[d] = qkv[r * qkvCols + h * D + d];
        const keys = [];
        for (let k = 0; k < lim; k += 1) keys.push(k);
        if (mine >= 0) keys.push(mine);
        let m = -Infinity;
        for (let t = 0; t < keys.length; t += 1) {
          const kp = (keys[t] * KV + kh) * D;
          let dot = 0;
          for (let d = 0; d < D; d += 1) dot += qs[d] * K[kp + d];
          score[t] = dot * scale;
          if (score[t] > m) m = score[t];
        }
        let total = 0;
        acc.fill(0);
        for (let t = 0; t < keys.length; t += 1) {
          const e = Math.exp(score[t] - m), vp = (keys[t] * KV + kh) * D;
          total += e;
          for (let d = 0; d < D; d += 1) acc[d] += e * V[vp + d];
        }
        for (let d = 0; d < D; d += 1) ctx[(r * H + h) * D + d] = acc[d] / total;
      }
    }
    const proj = marinfoldLinear(ctx, rows, H * D, await w("attnOut/weights"), C);
    for (let i = 0; i < x.length; i += 1) x[i] += proj[i];

    const fn = marinfoldRmsNorm(x, rows, C, await w("ffnNorm/scale"), eps);
    const up = marinfoldLinear(fn, rows, C, await w("mlpUp/weights"), 2 * inter);
    const gated = new Float32Array(rows * inter);
    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < inter; c += 1) {
        const g = up[r * 2 * inter + c];
        gated[r * inter + c] = (g / (1 + Math.exp(-g))) * up[r * 2 * inter + inter + c];
      }
    }
    const down = marinfoldLinear(gated, rows, inter, await w("mlpDown/weights"), C);
    for (let i = 0; i < x.length; i += 1) x[i] += down[i];
  }
  if (logitRows.length === 0) return null;
  const picked = new Float32Array(logitRows.length * C);
  logitRows.forEach((r, k) => picked.set(x.subarray(r * C, (r + 1) * C), k * C));
  const final = marinfoldRmsNorm(picked, logitRows.length, C, await weights.get("mfold/finalNorm/scale"), eps);
  return marinfoldLinear(final, logitRows.length, C, await weights.get("mfold/lmHead/weights"), config.vocab);
}

/**
 * A full log-softmax over each row's vocabulary, gathered at `columns` - gatherLogSoftmaxK. Never renormalised over
 * the gathered columns. A Float64Array (rows x columns.length).
 */
export function marinfoldGatherLogSoftmax(logits, rows, vocab, columns) {
  const out = new Float64Array(rows * columns.length);
  for (let r = 0; r < rows; r += 1) {
    let m = -Infinity;
    for (let v = 0; v < vocab; v += 1) m = Math.max(m, logits[r * vocab + v]);
    let sum = 0;
    for (let v = 0; v < vocab; v += 1) sum += Math.exp(logits[r * vocab + v] - m);
    const lse = Math.log(sum) + m;
    for (let i = 0; i < columns.length; i += 1) out[r * columns.length + i] = logits[r * vocab + columns[i]] - lse;
  }
  return out;
}

/**
 * The pairwise readout on one explicit prompt: lp1 (L) from the prefill's last row and lp2 (L x L) from the step,
 * run `rowChunk` rows at a time. `onChunk(lp1, lp2Chunk, row0, rows)` is called after the prefill (rows 0, lp2Chunk
 * null) and after every chunk. Returns { lp1, lp2 }. `cf-mfold --probe` is its twin.
 */
export async function marinfoldReadout(weights, config, ids, positionTokens, { rowChunk = 16, onChunk, signal } = {}) {
  const P = ids.length, L = positionTokens.length, chunk = Math.max(1, Math.min(rowChunk, L));
  const cache = marinfoldKvCache(config, P + chunk);
  const limit = Int32Array.from({ length: P }, (_, r) => r + 1);
  signal?.throwIfAborted?.();
  const prefill = await marinfoldForward(weights, config, {
    ids, cache, slot0: 0, limit, pos0: 0, posStride: 1, logitRows: [P - 1],
  });
  const lp1 = marinfoldGatherLogSoftmax(prefill, 1, config.vocab, positionTokens);
  await onChunk?.(lp1, null, 0, 0);
  const lp2 = new Float64Array(L * L);
  for (let row0 = 0; row0 < L; row0 += chunk) {
    signal?.throwIfAborted?.();
    const n = Math.min(chunk, L - row0);
    const stepIds = positionTokens.subarray(row0, row0 + n);
    const logits = await marinfoldForward(weights, config, {
      ids: stepIds, cache, slot0: P, limit: new Int32Array(n).fill(P),
      own: Int32Array.from({ length: n }, (_, r) => P + r), pos0: P, posStride: 0,
      logitRows: Array.from({ length: n }, (_, r) => r),
    });
    const part = marinfoldGatherLogSoftmax(logits, n, config.vocab, positionTokens);
    lp2.set(part, row0 * L);
    await onChunk?.(lp1, part, row0, n);
  }
  return { lp1, lp2 };
}

/**
 * The backend API every MarinFold backend exports (see the shared contract): the ensemble-averaged pairwise score
 * and cf-mfold's contacts.json. `onProgress` is called after each prefill and after every row chunk with the
 * running map, MarinfoldScore.average(true).
 */
export async function predictMarinfoldContacts({ store, config, sequence, ensemble = MARINFOLD_DEFAULT_ENSEMBLE,
                                                 seed = 0, rowChunk = 16, onProgress, signal, name = "sequence" }) {
  config = config ?? store.manifest?.marinfold;
  if (!config) throw new Error("no MarinFold config: pass `config` (manifest.marinfold)");
  const residues = marinfoldResidues(sequence);
  checkMarinfoldLength(residues, config);
  const L = residues.length, rng = new Mt19937_64(seed), score = new MarinfoldScore(L), weights = marinfoldWeights(store);
  for (let e = 0; e < ensemble; e += 1) {
    const { ids, positionTokens } = buildMarinfoldPrompt(config, residues, rng);
    let rowsDone = 0;
    await marinfoldReadout(weights, config, ids, positionTokens, {
      rowChunk, signal,
      onChunk: (lp1, part, row0, n) => {
        if (part !== null) { score.addRows(lp1, part, row0, n); rowsDone = row0 + n; }
        onProgress?.({ phase: part === null ? "prefill" : "rows", realisation: e, ensemble, rowsDone, L,
          map: score.average(true) });
      },
    });
    score.endRealisation();
  }
  const final = score.average();
  onProgress?.({ phase: "done", realisation: ensemble - 1, ensemble, rowsDone: L, L, map: final });
  return { L, score: final, json: marinfoldContactsJson(final, L, { name, ensemble }) };
}
