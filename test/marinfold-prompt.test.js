// MarinFold's readout without its weights: the prompt, the generator, the running score, the record, and the CPU
// reference's chunked step - on a tiny random Qwen3 so it runs in npm test. The real model is held to cf-mfold by
// tools/check-marinfold-reference.js.
import assert from "node:assert/strict";
import test from "node:test";

import {
  MARINFOLD_FLOOR_LOG, MARINFOLD_MIN_SEPARATION, MARINFOLD_RING, MarinfoldScore, Mt19937_64, buildMarinfoldPrompt,
  checkMarinfoldLength, marinfoldContactsJson, marinfoldResidues,
} from "../shared/marinfold/prompt.js";
import {
  marinfoldBlockTensor, marinfoldInverseFrequencies, marinfoldReadout, marinfoldWeights, predictMarinfoldContacts,
} from "../cpu/marinfold/model.js";

const AA = "ARNDCQEGHILKMFPSTWYV";
// manifest.marinfold's token block, as the real bundle carries it
const TOKENS = { contactsV1: 2, beginSequence: 8, beginStatements: 9, contact: 5, end: 10, nTerm: 3, cTerm: 4,
  unk: 2844, pos0: 143, posCount: 2701 };
const AMINO = Object.fromEntries([...AA].map((a, i) => [a, 86 + i]));
const REAL = { layers: 24, hidden: 2048, heads: 32, kvHeads: 8, headDim: 64, inter: 8192, vocab: 2845, ctx: 8192,
  rmsEps: 1e-5, rope: { theta: 500000, factor: 8, lowFreq: 1, highFreq: 4, originalMax: 8192 }, tokens: TOKENS,
  aminoAcidTokens: AMINO, ring: 2000, minSeparation: 6 };

test("std::mt19937_64: the 10000th draw of the default seed is the standard's", () => {
  const rng = new Mt19937_64(5489);
  let v;
  for (let i = 0; i < 10000; i += 1) v = rng.next();
  assert.equal(v, 9981545732273789042n);      // [rand.predef]: mt19937_64
});

test("one generator serves the realisations in order: same seed, same prompts; next prompt differs", () => {
  const residues = marinfoldResidues("MKTAYIAKQRQI");
  const a = new Mt19937_64(7), b = new Mt19937_64(7);
  const a0 = buildMarinfoldPrompt(REAL, residues, a), a1 = buildMarinfoldPrompt(REAL, residues, a);
  const b0 = buildMarinfoldPrompt(REAL, residues, b), b1 = buildMarinfoldPrompt(REAL, residues, b);
  assert.deepEqual(a0, b0);
  assert.deepEqual(a1, b1);
  assert.notDeepEqual(a0.ids, a1.ids);
});

test("the prompt is the contacts-v1 document cf-mfold builds", () => {
  const seq = "MKXTAYIAKQRQIZ";
  const residues = marinfoldResidues(` ${seq}\n`);
  assert.equal(residues.length, seq.length);
  assert.equal(residues[2], -1);
  const L = residues.length, rng = new Mt19937_64(11);
  for (let trial = 0; trial < 20; trial += 1) {
    const { ids, positionTokens } = buildMarinfoldPrompt(REAL, residues, rng);
    assert.equal(ids.length, 2 * L + 8);
    assert.deepEqual([ids[0], ids[1]], [TOKENS.contactsV1, TOKENS.beginSequence]);
    assert.deepEqual([ids[ids.length - 2], ids[ids.length - 1]], [TOKENS.beginStatements, TOKENS.contact]);
    // the positions are consecutive in the 2000-index ring from a drawn offset
    const offset = positionTokens[0] - TOKENS.pos0;
    assert.ok(offset >= 0 && offset < MARINFOLD_RING);
    for (let k = 0; k < L; k += 1) assert.equal(positionTokens[k], TOKENS.pos0 + (offset + k) % MARINFOLD_RING);
    // the statements are shuffled as UNITS: the multiset of pairs is exactly the expected one
    const got = [];
    for (let s = 2; s < ids.length - 2; s += 2) got.push(`${ids[s]},${ids[s + 1]}`);
    const want = residues.map((aa, k) => `${positionTokens[k]},${aa < 0 ? TOKENS.unk : AMINO[AA[aa]]}`);
    want.push(`${TOKENS.nTerm},${positionTokens[0]}`, `${TOKENS.cTerm},${positionTokens[L - 1]}`);
    assert.deepEqual(got.slice().sort(), want.slice().sort());
  }
});

test("the length checks are cf-mfold's", () => {
  assert.throws(() => checkMarinfoldLength(new Array(6).fill(0), REAL), /too short/);
  assert.doesNotThrow(() => checkMarinfoldLength(new Array(7).fill(0), REAL));
  assert.throws(() => checkMarinfoldLength(new Array(2001).fill(0), REAL), /ring/);
  assert.throws(() => checkMarinfoldLength(new Array(100).fill(0), { ...REAL, ctx: 200 }), /209 tokens/);
});

function randomLogs(n, rng) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i += 1) out[i] = -12 * rng();
  return out;
}
function lcg(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}

test("MarinfoldScore: chunked rows equal the unchunked sum, and the symmetric formula", () => {
  const L = 13, rng = lcg(3), lp1 = randomLogs(L, rng), lp2 = randomLogs(L * L, rng);
  lp2[5] = -1000;     // below the floor
  const whole = new MarinfoldScore(L);
  whole.addRows(lp1, lp2, 0, L);
  for (const chunk of [1, 4, 5, L]) {
    const parts = new MarinfoldScore(L);
    for (let r0 = 0; r0 < L; r0 += chunk) {
      const n = Math.min(chunk, L - r0);
      parts.addRows(lp1, lp2.subarray(r0 * L, (r0 + n) * L), r0, n);
    }
    assert.deepEqual(parts.sum, whole.sum, `chunk ${chunk}`);
  }
  const fl = (v) => Math.max(v, MARINFOLD_FLOOR_LOG);
  for (let i = 0; i < L; i += 1) {
    for (let j = 0; j < L; j += 1) {
      const want = Math.exp(fl(lp1[i]) + fl(lp2[i * L + j])) + Math.exp(fl(lp1[j]) + fl(lp2[j * L + i]));
      assert.ok(Math.abs(whole.sum[i * L + j] - want) <= 1e-15 * Math.max(1, want));
    }
  }
  // the average: a partial realisation counted as one, a finished one divided by the count
  whole.endRealisation();
  whole.addRows(lp1, lp2, 0, L);
  whole.endRealisation();
  const avg = whole.average();
  for (let k = 0; k < L * L; k += 1) assert.equal(avg[k], Math.fround(whole.sum[k] / 2));
});

test("marinfoldContactsJson: every |i-j| >= 6 pair, 1-based, highest first, ties in index order", () => {
  const L = 15, rng = lcg(9), score = new Float32Array(L * L);
  for (let i = 0; i < L; i += 1) for (let j = i; j < L; j += 1) score[i * L + j] = score[j * L + i] = Math.round(rng() * 20) / 20;
  const record = JSON.parse(marinfoldContactsJson(score, L, { name: "x", ensemble: 3 }));
  assert.equal(record.entry_id, "x");
  assert.equal(record.n_residues, L);
  assert.equal(record.n_ensemble, 3);
  assert.equal(record.min_seq_separation, MARINFOLD_MIN_SEPARATION);
  assert.equal(record.method, "pairwise");
  const n = L - MARINFOLD_MIN_SEPARATION;
  assert.equal(record.pairs.length, (n * (n + 1)) / 2);
  for (let k = 0; k < record.pairs.length; k += 1) {
    const [i, j] = record.pairs[k];
    assert.ok(i >= 1 && j <= L && j - i >= MARINFOLD_MIN_SEPARATION);
    assert.ok(Math.abs(record.score[k] - score[(i - 1) * L + j - 1]) < 1e-5);
    if (k > 0) {
      const [pi, pj] = record.pairs[k - 1];
      assert.ok(record.score[k - 1] >= record.score[k]);
      if (record.score[k - 1] === record.score[k]) assert.ok(pi < i || (pi === i && pj < j));
    }
  }
  assert.equal(JSON.parse(marinfoldContactsJson(score, L, { top: 4 })).pairs.length, 4);
});

test("the llama3 rotary table: short waves untouched, long ones divided by the factor", () => {
  const plain = marinfoldInverseFrequencies({ ...REAL, rope: { ...REAL.rope, factor: 1 } });
  const scaled = marinfoldInverseFrequencies(REAL);
  assert.equal(scaled.length, 32);
  assert.equal(plain[0], 1);
  for (let i = 0; i < 32; i += 1) {
    const wave = 2 * Math.PI / plain[i];
    if (wave < 8192 / 4) assert.equal(scaled[i], plain[i]);
    else if (wave > 8192) assert.ok(Math.abs(scaled[i] - plain[i] / 8) <= 1e-7 * plain[i]);
    else assert.ok(scaled[i] < plain[i] && scaled[i] > plain[i] / 8);
  }
});

// A tiny Qwen3 with the real token layout, so the readout's prompt fits its vocabulary.
const TINY = { ...REAL, layers: 2, hidden: 16, heads: 4, kvHeads: 2, headDim: 4, inter: 12 };
function tinyStore(config) {
  const rng = lcg(1234), tensors = new Map();
  const add = (name, n, scale, centre = 0) => tensors.set(name,
    Float32Array.from({ length: n }, () => centre + (rng() * 2 - 1) * scale));
  const { hidden: C, heads: H, kvHeads: KV, headDim: D, inter, vocab } = config;
  add("mfold/embed/weights", vocab * C, 1);
  for (let l = 0; l < config.layers; l += 1) {
    const b = (n) => marinfoldBlockTensor(l, n);
    add(b("attnNorm/scale"), C, 0.2, 1); add(b("ffnNorm/scale"), C, 0.2, 1);
    add(b("qNorm/scale"), D, 0.2, 1); add(b("kNorm/scale"), D, 0.2, 1);
    add(b("qkv/weights"), C * (H + 2 * KV) * D, 0.4); add(b("attnOut/weights"), H * D * C, 0.4);
    add(b("mlpUp/weights"), C * 2 * inter, 0.4); add(b("mlpDown/weights"), inter * C, 0.4);
  }
  add("mfold/finalNorm/scale", C, 0.2, 1);
  add("mfold/lmHead/weights", C * vocab, 1);
  return { manifest: { marinfold: config }, tensor: async (name) => {
    const t = tensors.get(name);
    if (t === undefined) throw new Error(`no tensor ${name}`);
    return t;
  } };
}

test("the CPU readout's chunked step equals its one-step answer, row for row", async () => {
  const store = tinyStore(TINY), weights = marinfoldWeights(store);
  const residues = marinfoldResidues("MKTAYIAKQRQ");
  const { ids, positionTokens } = buildMarinfoldPrompt(TINY, residues, new Mt19937_64(4));
  const whole = await marinfoldReadout(weights, TINY, ids, positionTokens, { rowChunk: residues.length });
  for (const rowChunk of [1, 3, 4]) {
    const calls = [];
    const part = await marinfoldReadout(weights, TINY, ids, positionTokens, {
      rowChunk, onChunk: (_, lp2, row0, n) => calls.push([lp2 === null, row0, n]),
    });
    assert.deepEqual(part.lp1, whole.lp1);
    assert.deepEqual(part.lp2, whole.lp2, `rowChunk ${rowChunk}`);
    assert.deepEqual(calls[0], [true, 0, 0]);
    assert.equal(calls.length, 1 + Math.ceil(residues.length / rowChunk));
  }
  // a full log-softmax gathered: every entry a log probability, the gathered columns summing below one
  let total = 0;
  for (const v of whole.lp1) { assert.ok(v < 0); total += Math.exp(v); }
  assert.ok(total < 1);
});

test("predictMarinfoldContacts: the contract's progress and result", async () => {
  const store = tinyStore(TINY);
  const phases = [];
  const result = await predictMarinfoldContacts({
    store, config: TINY, sequence: "MKTAYIAKQ", ensemble: 2, seed: 3, rowChunk: 4,
    onProgress: (p) => phases.push([p.phase, p.realisation, p.rowsDone, p.map.length]),
  });
  assert.equal(result.L, 9);
  assert.equal(result.score.length, 81);
  for (let i = 0; i < 9; i += 1) for (let j = 0; j < 9; j += 1) assert.equal(result.score[i * 9 + j], result.score[j * 9 + i]);
  assert.deepEqual(phases.map((p) => p.slice(0, 3)), [
    ["prefill", 0, 0], ["rows", 0, 4], ["rows", 0, 8], ["rows", 0, 9],
    ["prefill", 1, 0], ["rows", 1, 4], ["rows", 1, 8], ["rows", 1, 9], ["done", 1, 9]]);
  assert.equal(JSON.parse(result.json).n_ensemble, 2);
  // the shared generator: realisation 1 of seed 3 is not realisation 0 of any fresh generator at that seed
  const one = await predictMarinfoldContacts({ store, config: TINY, sequence: "MKTAYIAKQ", ensemble: 1, seed: 3 });
  assert.notDeepEqual(one.score, result.score);
});
