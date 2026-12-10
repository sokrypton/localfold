/**
 * ESM2's input for Chai-1, from a featurised AF3-lineage batch: each protein chain's token ids and where each
 * token's embedding row comes from.
 *
 * chai-1's token features are mostly ESM2 3B's last hidden state (af3-any-model esm.py, model_features.py
 * `_attach_esm`): each PROTEIN chain run alone as [BOS, residues, EOS], BOS and EOS stripped, the rows concatenated
 * in chain order; a token takes its RESIDUE's row (so an atomised modified residue's atom tokens all take their
 * parent's), and a non-protein token takes zeros. The residue letters are the parent residues' (a modified residue
 * reads as its parent, as the job's sequence writes it).
 *
 * @param {object} batch a featurised batch (shared/af3/featurise/featurise.js): aatype, residueOfToken,
 *   chainOfResidue, chainKinds
 * @returns {{ids: Int32Array, chainLengths: Int32Array, tokenRow: Int32Array}} `ids` is every protein chain's
 *   [BOS, residues, EOS] back to back; `tokenRow[t]` the token's row in the concatenated residue rows, or -1
 */
export const ESM2_VOCAB = ["<cls>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P",
  "K", "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z", "O", ".", "-", "<null_1>", "<mask>"];
const BOS = 0, EOS = 2, UNK = 3;
// 🔴 A MODIFIED RESIDUE'S LETTER IS chai-lab's, NOT ITS CCD PARENT's: chai_lab 0.6.1 hands ESM2 entity_data.sequence,
// built by data/parsing/structure/sequence.py:55-72 - gemmi.find_tabulated_residue's one-letter code, upper-cased, if one
// of the twenty, else X. This is that function run over all 48,965 CCD codes under gemmi 0.6.5: 130 non-standard codes
// have a letter, every other code is X (colabfold-cpp e508d0e, fa1d6d2: af3_extras.h chaiEsmLetters)
export const CHAI_ESM_LETTERS = Object.freeze({
  "0AF": "W", "0TD": "D", "1MA": "A", "1MG": "G", "2MA": "A", "2MG": "G", "4OC": "C", "5CM": "C", "6MZ": "A",
  "7MG": "G", "8OG": "G", A: "A", ABA: "A", AGM: "R", AIB: "A", ALC: "A", ALY: "K", B3E: "E", BFD: "D", BMT: "T",
  C: "C", CAF: "C", CAS: "C", CBR: "C", CCC: "C", CGU: "E", CIR: "R", CME: "C", CR2: "G", CR8: "H", CRF: "T",
  CRO: "T", CRQ: "Q", CSD: "C", CSH: "S", CSO: "C", CSS: "C", CSX: "C", CXM: "M", DA: "A", DAB: "A", DAL: "A",
  DAR: "R", DAS: "D", DC: "C", DCY: "C", DG: "G", DGL: "E", DGN: "Q", DHA: "S", DHI: "H", DI: "I", DIL: "I",
  DLE: "L", DLY: "K", DN: "N", DOC: "C", DPN: "F", DPR: "P", DSG: "N", DSN: "S", DT: "T", DTH: "T", DTR: "W",
  DTY: "Y", DVA: "V", FGA: "E", FME: "M", FVA: "V", G: "G", GDP: "G", GHP: "G", GL3: "G", GYS: "S", HIC: "H",
  HYP: "P", I: "I", IAS: "D", KCX: "K", KPI: "K", LLP: "K", M2G: "G", M3L: "K", MA6: "A", MAA: "A", MDO: "A",
  MEA: "F", MED: "M", MEN: "N", MEQ: "Q", MHO: "M", MHS: "H", MIA: "A", MK8: "L", MLE: "L", MLY: "K", MLZ: "K",
  MSE: "M", MVA: "V", N: "N", NEP: "H", NLE: "L", NRQ: "M", OAS: "S", OCS: "C", OMC: "C", OMG: "G", OMY: "Y",
  ORN: "A", PCA: "E", PHD: "D", PHI: "F", PHL: "F", PTR: "Y", SAC: "S", SAR: "G", SCH: "C", SCY: "C", SEP: "S",
  SMC: "C", SME: "M", SNC: "C", SNN: "N", TOX: "W", TPO: "T", TPQ: "Y", TRQ: "W", TRY: "W", TYS: "Y", YCM: "C",
});
const AF3_LETTERS = "ARNDCQEGHILKMFPSTWYV";

export function esm2Inputs(batch) {
  const { aatype, residueOfToken, chainOfResidue, chainKinds } = batch;
  if (!aatype || !residueOfToken || !chainOfResidue || !chainKinds) {
    throw new Error("esm2Inputs needs a batch's aatype, residueOfToken, chainOfResidue and chainKinds");
  }
  const tokens = aatype.length;
  const index = new Map(ESM2_VOCAB.map((token, at) => [token, at]));
  // each residue's letter, off its first token's restype
  const letterOf = new Map();
  for (let t = 0; t < tokens; t += 1) {
    const r = residueOfToken[t];
    if (r < 0 || letterOf.has(r)) continue;
    letterOf.set(r, aatype[t] >= 0 && aatype[t] < 20 ? AF3_LETTERS[aatype[t]] : "X");
  }
  // (each modified residue's, from chai-lab's table)
  for (const span of batch.modifiedSpans ?? []) letterOf.set(span.residue, CHAI_ESM_LETTERS[span.code] ?? "X");
  const ids = [], chainLengths = [], rowOfResidue = new Map();
  let row = 0;
  for (let chain = 0; chain < chainKinds.length; chain += 1) {
    if (chainKinds[chain] !== "protein") continue;
    const residues = [];
    for (let r = 0; r < chainOfResidue.length; r += 1) if (chainOfResidue[r] === chain) residues.push(r);
    if (residues.length === 0) continue;
    ids.push(BOS);
    for (const r of residues) { ids.push(index.get(letterOf.get(r) ?? "X") ?? UNK); rowOfResidue.set(r, row++); }
    ids.push(EOS);
    chainLengths.push(residues.length);
  }
  const tokenRow = new Int32Array(tokens).fill(-1);
  for (let t = 0; t < tokens; t += 1) {
    const r = residueOfToken[t];
    if (r >= 0 && rowOfResidue.has(r)) tokenRow[t] = rowOfResidue.get(r);
  }
  return { ids: Int32Array.from(ids), chainLengths: Int32Array.from(chainLengths), tokenRow };
}
