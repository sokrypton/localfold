// Boltz-2's and RoseTTAFold3's own MSA construction and its per-cell species-pairing flag (shared/af3/featurise/
// family-msa.js), on a two-chain toy. The whole construction is held to colabfold-cuda's boltz_pool.h / rf3_pool.h
// on CASP17 9oeg (every msa, deletion, paired, profile and deletion-mean value identical); this pins the rules that
// decide the flag.
import test from "node:test";
import assert from "node:assert/strict";
import { applyBoltzMsa, applyProtenixMsa, applyRf3Msa, boltzChainMsa, splitMerged } from "../shared/af3/featurise/family-msa.js";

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

test("RoseTTAFold3: ColabFold's paired rows pair row for row, and a header's TaxID pairs nothing", () => {
  // paired row 1 of each chain is one organism (ColabFold's pairing) though their headers name different TaxIDs;
  // the unpaired rows share TaxID 7 and must stay unpaired
  const pa = ">q\nAC\n>p1 TaxID=5\nAD\n", pb = ">q\nKL\n>p1 TaxID=6\nKM\n";
  const ua = ">q\nAC\n>x TaxID=7\nGC\n", ub = ">q\nKL\n>z TaxID=7\nKK\n";
  const batch = toyBatch([2, 2]);
  assert.equal(applyRf3Msa(batch, ["AC", "KL"], ["protein", "protein"], [pa, pb], [ua, ub]), true);
  const T = 4, rows = batch.sequences, flags = [], cells = [];
  for (let r = 1; r < rows; r += 1) {
    flags.push(Array.from(batch.msaPaired.subarray(r * T, r * T + T)).join(""));
    cells.push(Array.from(batch.msa.subarray(r * T, r * T + T)).join(","));
  }
  assert.deepEqual(Array.from(batch.msaPaired.subarray(0, T)), [1, 1, 1, 1]);
  assert.equal(flags.filter((f) => f === "1111").length, 1);
  assert.equal(cells[flags.indexOf("1111")], "0,3,11,12");             // AD | KM, side by side
  assert.ok(!cells.some((c, r) => flags[r] === "1111" && c.startsWith("7,")), "GC is not paired on its TaxID");
});

test("Protenix-2 (and Mol-1, OpenDDE): ColabFold's paired rows row for row, not re-paired by species", () => {
  // row 1 of each chain is one organism by ColabFold's pairing, though their UniRef taxa differ (9606 / 10090); species
  // pairing would put chain 1's row 1 beside chain 2's row 2 (both 9606). (Protenix reads no chain of 4 residues or fewer.)
  const pa = ">101\nACDEF\n>UniRef100_A_9606/\nADDEF\n>UniRef100_B_10090/\nGCDEF\n";
  const pb = ">102\nKLMNP\n>UniRef100_C_10090/\nKMMNP\n>UniRef100_D_9606/\nKKMNP\n";
  const batch = () => {
    const b = toyBatch([5, 5]);
    b.residueOfToken = Int32Array.from({ length: 10 }, (_, t) => t);
    b.msa = new Int8Array(10);
    return b;
  };
  const b = batch();
  assert.equal(applyProtenixMsa(b, [{ sequence: "ACDEF", kind: "protein", paired: pa, unpaired: ">101\nACDEF\n" },
                                    { sequence: "KLMNP", kind: "protein", paired: pb, unpaired: ">102\nKLMNP\n" }]), true);
  const row = (r) => Array.from(b.msa.subarray(r * 10, r * 10 + 10)).join(",");
  assert.equal(row(1), "0,3,3,6,13,11,12,12,2,14");    // ADDEF | KMMNP
  assert.equal(row(2), "7,4,3,6,13,11,11,12,2,14");    // GCDEF | KKMNP
  assert.throws(() => applyProtenixMsa(batch(), [
    { sequence: "ACDEF", kind: "protein", paired: pa, unpaired: "" },
    { sequence: "KLMNP", kind: "protein", paired: ">102\nKLMNP\n>UniRef100_C_10090/\nKMMNP\n", unpaired: "" }]),
  /row-aligned/);
});

test("a merged paired block splits back per chain with every row kept (its row index is the key)", () => {
  const [one, two] = splitMerged(">1:q 2:q\nACKL\n>1:a 2:b\nAD--\n", [2, 2], [1, 2], true);
  assert.equal(one, ">q\nAC\n>a\nAD\n");
  assert.equal(two, ">q\nKL\n>b\n--\n");
});
