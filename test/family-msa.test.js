// Boltz-2's and RoseTTAFold3's own MSA construction and its per-cell species-pairing flag (shared/af3/featurise/
// family-msa.js), on a two-chain toy. The whole construction is held to colabfold-cuda's boltz_pool.h / rf3_pool.h
// on CASP17 9oeg (every msa, deletion, paired, profile and deletion-mean value identical); this pins the rules that
// decide the flag.
import test from "node:test";
import assert from "node:assert/strict";
import { applyBoltzMsa, applyRf3Msa, boltzChainMsa, splitMerged } from "../shared/af3/featurise/family-msa.js";

const toyBatch = (lengths) => {
  const T = lengths.reduce((a, b) => a + b, 0), asymId = [], residueIndex = [];
  lengths.forEach((n, c) => { for (let r = 0; r < n; r += 1) { asymId.push(c + 1); residueIndex.push(r + 1); } });
  return { tokens: T, asymId: Int32Array.from(asymId), residueIndex: Int32Array.from(residueIndex),
           seqMask: new Float32Array(T).fill(1), isLigand: new Int32Array(T), aatype: new Int32Array(T),
           msa: new Int8Array(T), profile: new Float32Array(T * 31), deletionMean: new Float32Array(T) };
};

test("Boltz-2: a paired row is flagged on the chains that share its key, and only those", () => {
  // chain 1 has hits at paired rows 1 and 2; chain 2 only at row 1 (row 2 is its no-hit gap row)
  const m1 = boltzChainMsa(">q\nAC\n>p1\nAD\n>p2\nGC\n", ">q\nAC\n>u1\nCC\n");
  const m2 = boltzChainMsa(">q\nKL\n>p1\nKM\n>p2\n--\n", ">q\nKL\n");
  assert.deepEqual(m1.map((s) => s.key), [0, 1, 2, -1]);
  assert.deepEqual(m2.map((s) => s.key), [0, 1]);
  const b = toyBatch([2, 2]);
  assert.equal(applyBoltzMsa(b, [m1, m2]), true);
  const row = (r) => Array.from(b.msaPaired.subarray(r * 4, r * 4 + 4));
  assert.deepEqual(row(0), [1, 1, 1, 1]);       // the query, every chain
  // key 0 is the query's own paired row, which both chains carry: Boltz-2 lays it down again, paired
  assert.deepEqual(row(1), [1, 1, 1, 1]);
  assert.deepEqual(Array.from(b.msa.subarray(4, 8)), [0, 4, 11, 10]);   // AC | KL
  assert.deepEqual(row(2), [1, 1, 1, 1]);       // key 1: both chains
  assert.deepEqual(Array.from(b.msa.subarray(8, 12)), [0, 3, 11, 12]);  // p1: AD | KM
  // ...and Boltz-2's never-matching `visited`: the same p1 rows come round again, unpaired
  assert.deepEqual(Array.from(b.msa.subarray(12, 16)), [0, 3, 11, 12]);
  // key 2 is chain 1's alone (chain 2's p2 is all gaps, so not in its CSV): not a pairing, so unpaired
  for (let r = 3; r < b.sequences; r += 1) assert.deepEqual(row(r), [0, 0, 0, 0]);
  assert.ok(b.deletionMatrix.every((d) => d === 0), "Boltz-2 keeps no deletion");
});

test("IntelliFold-2 keeps deletions and carries no flag", () => {
  const m = boltzChainMsa(">q\nAC\n", ">q\nAC\n>u\nAggC\n", 16384);
  const b = toyBatch([2]);
  applyBoltzMsa(b, [m], true);
  assert.equal(b.msaPaired, undefined);
  assert.equal(b.deletionMatrix[1 * 2 + 1], 2);
});

test("RoseTTAFold3: rows joined on TaxID are paired cell by cell, padding is not", () => {
  const a = ">q\nAC\n>x TaxID=7\nAD\n>y TaxID=9\nGC\n", b = ">q\nKL\n>z TaxID=7\nKM\n";
  const batch = toyBatch([2, 2]);
  assert.equal(applyRf3Msa(batch, ["AC", "KL"], ["protein", "protein"], ["", ""], [a, b]), true);
  const T = 4, rows = batch.sequences;
  assert.deepEqual(Array.from(batch.msaPaired.subarray(0, T)), [1, 1, 1, 1]);
  // TaxID 7 is in both: one row paired on all four cells; TaxID 9 only in chain 1: unpaired
  const paired = [];
  for (let r = 1; r < rows; r += 1) paired.push(Array.from(batch.msaPaired.subarray(r * T, r * T + T)).join(""));
  assert.deepEqual(paired.sort(), ["0000", "1111"]);
});

test("a merged paired block splits back per chain with every row kept (its row index is the key)", () => {
  const [one, two] = splitMerged(">1:q 2:q\nACKL\n>1:a 2:b\nAD--\n", [2, 2], [1, 2], true);
  assert.equal(one, ">q\nAC\n>a\nAD\n");
  assert.equal(two, ">q\nKL\n>b\n--\n");
});
