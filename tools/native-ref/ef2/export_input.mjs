// One ESMFold2 input for the native CUDA port: the page's own features (js/shared/esmfold2/featurise.js,
// what js/webgpu/esmfold2/fold.js folds with), in cuda/af3's model.idx/model.bin format.
//
//   node --js-float16array cuda/ef2/export_input.mjs <out dir> --sequence=<SEQ>[:<SEQ>...] [--kinds=protein,dna]
//        [--ligands=GOL,ATP] [--smiles=OCC(O)CO|...] [--modify=SEP@3[@chain]]   |   --job=<AF3 job.json>
//
// Entries (i int32, t float32):
//   per token   i residue_index token_index asym_id entity_id sym_id mol_type res_type input_ids
//               i distogram_atom_idx    t aatype [T, 33] profile [T, 33] deletion_mean token_bonds [T, T]
//   per atom    t ref_pos [A, 3] ref_charge atom_mask    i ref_element ref_atom_name_chars [A, 4]
//               i ref_space_uid atom_to_token
//   the tower   i lm/ids lm/sequence_id (BOS/EOS per chain) lm/token_to_row (-1: not a protein token)
//   m meta/tokens, meta/atoms, meta/lm_rows, meta/classes
// and pdb.template beside them: the page's PDB records, each atom's index where its coordinates go
import { readFileSync, writeFileSync, mkdirSync, openSync, writeSync, closeSync, renameSync } from "node:fs";
import { featuriseForEsmfold2, languageModelInput } from "../../../js/shared/esmfold2/featurise.js";
import { representativeAtoms } from "../../../js/shared/esmfold2/representative-atoms.js";
import { toDensePositions } from "../../../js/shared/esmfold2/featurise.js";
import { toPdb } from "../../../js/shared/af3/structure/pdb.js";
import { CROSSLINKER_COMPONENTS } from "../../../js/shared/chem/crosslinkers.js";

const args = process.argv.slice(2);
const out = args[0];
const option = (name, fallback) => args.find((a) => a.startsWith(`--${name}=`))?.slice(name.length + 3) ?? fallback;
let sequence = option("sequence", "").trim().toUpperCase();
if (!out || out.startsWith("--") || (sequence === "" && option("job", "") === "")) {
  console.error("usage: export_input.mjs <out dir> --sequence=<SEQ>[:<SEQ>...] [--kinds=protein,dna,...]"
    + " [--ligands=GOL,ATP] [--smiles=OCC(O)CO|...] [--modify=SEP@3[@chain]] | --job=<AF3 job.json> [--max-msa=16384]");
  process.exit(1);
}
// what the page folds besides one protein chain, resolved as cuda/af3's exporter and the page do:
// --kinds (one per ":"-chain: protein, dna, rna), --ligands (CCD codes, from the RCSB), --smiles
// (built by js/shared/chem), --modify (CODE@position[@chain], chain index from 0), or an AF3 job file read
// by the page's own reader (js/fold/input/job-json.js, js/fold/input/entities.js: its ligands, glycans, modified residues
// and bases, declared bonds and userCCD)
const { ccdUrl, parseCcdComponent, ligandChain } = await import("../../../js/shared/af3/featurise/ccd-component.js");
const { nameSmilesLigands, smilesComponent } = await import("../../../js/shared/chem/component.js");
let kinds = option("kinds", ""), jobRequest = null, jobAlignments = null;
let jobSeed;            // the job's first modelSeed, recorded as job.seed: the port folds with it unless --seed (colabfold-cpp 632fc48)
const userComponents = new Map();
if (option("job", "") !== "") {
  if (sequence !== "") throw new Error("--job and --sequence both name the input");
  const { jobFromJson } = await import("../../../js/fold/input/job-json.js");
  const { expandEntities } = await import("../../../js/fold/input/entities.js");
  const job = jobFromJson(readFileSync(option("job", ""), "utf8"));
  jobSeed = job.seed;
  for (const note of job.notes) console.log(`job: ${note}`);
  // a job's own alignments are read as biohub's esm reads ProteinInput.msa (each chain's pairedMsa, then its
  // unpairedMsa past a shared query row); --a3m, when given, names the alignment instead (colabfold-cpp #58)
  if (job.alignments !== undefined && option("a3m", "") === "") jobAlignments = job.alignments;
  jobRequest = expandEntities(job.entities);
  // (refused where the job's alignments used to refuse it first: colabfold-cpp's exporter, the same sentence)
  if (jobRequest.templates.some((t) => t.kind === "upload")) throw new Error("ESMFold2 takes no template; this job has one");
  sequence = jobRequest.sequence;
  kinds = jobRequest.chainKinds.join(",");
  for (const block of (job.userCcd ?? "").split(/^(?=data_)/m).filter((b) => b.trim().startsWith("data_"))) {
    const component = parseCcdComponent(block);
    userComponents.set(component.code.toUpperCase(), component);
  }
}
// the experimental tier (esmfold2_lm600m / _lm300m, Synthyra's: msa_encoder.enabled false, disable_msa_features
// true) reads no alignment: one is refused, not dropped, when --fold-bundle names that checkpoint (*.bin.zst, or the
// one .source names - colabfold-cpp's checkpointName); a bundle that names none cannot say, and the port refuses there
{
  const bundle = args.find((a) => a.startsWith("--fold-bundle=") || a.startsWith("--weights="))?.replace(/^--[a-z-]+=/, "");
  if (bundle && (jobAlignments !== null || option("a3m", "") !== "")) {
    const { readdirSync, existsSync } = await import("node:fs");
    let blobs = readdirSync(bundle).filter((n) => n.length > 8 && n.endsWith(".bin.zst"));
    if (blobs.length > 1 && existsSync(`${bundle}/.source`)) {
      const named = readFileSync(`${bundle}/.source`, "utf8").trimEnd().split("/").pop();
      if (blobs.includes(named)) blobs = [named];
    }
    const base = blobs.length === 1 ? blobs[0].slice(0, -8).replace(/\.(int8|fp16|bf16)$/, "") : "";
    if (base === "esmfold2_lm300m" || base === "esmfold2_lm600m") {
      throw new Error(`${base} folds from the sequence alone (it reads no alignment)`);
    }
  }
}
const ccd = async (code) => {
  if (userComponents.has(code.toUpperCase())) return userComponents.get(code.toUpperCase());
  // (a crosslinker's bridge is built in, as on the native side's ComponentSource: XL-<name> is no CCD entry)
  if (CROSSLINKER_COMPONENTS[code.toUpperCase()]) return parseCcdComponent(CROSSLINKER_COMPONENTS[code.toUpperCase()]);
  const response = await fetch(ccdUrl(code));
  if (!response.ok) throw new Error(`could not fetch ${code}: ${response.status}`);
  return parseCcdComponent(await response.text());
};
const ligands = [], modifications = [];
for (const entry of jobRequest?.ligandCodes ?? []) {
  ligands.push(typeof entry === "string" ? await ccd(entry)
    : entry.codes ? ligandChain(await Promise.all(entry.codes.map(ccd)))
    : await smilesComponent(entry.smiles, { code: entry.code ?? "LIG" }));
}
for (const m of jobRequest?.modifications ?? []) modifications.push({ chain: m.chain, position: m.position, ...(await ccd(m.code)) });
for (const code of option("ligands", "").split(",").filter(Boolean)) ligands.push(await ccd(code));
const smiles = option("smiles", "").split("|").filter(Boolean);
const smilesNames = nameSmilesLigands(smiles);
for (let i = 0; i < smiles.length; i += 1) ligands.push(await smilesComponent(smiles[i], { code: smilesNames[i] }));
// (a ligand appended to a job takes the first chain label no job chain holds - colabfold-cpp esmfold2_export.h appendChainIds)
if (jobRequest?.chainIds !== undefined) {
  const { appendChainIds } = await import("../../../js/fold/input/entities.js");
  jobRequest.chainIds = appendChainIds(jobRequest.chainIds, option("ligands", "").split(",").filter(Boolean).length + smiles.length);
}
const modifyChainCount = sequence === "" ? 0 : sequence.split(":").length;
for (const spec of option("modify", "").split(",").filter(Boolean)) {
  const parts = spec.split("@");
  if (parts.length < 2 || parts.length > 3) {
    throw new Error(`invalid --modify "${spec}": expected CODE@position[@chain]`);
  }
  const [code, at, rawChain] = parts;
  if (!code) throw new Error(`invalid --modify "${spec}": missing CCD code`);
  if (!/^\d+$/.test(at)) throw new Error(`invalid --modify "${spec}": position must be an integer >= 1`);
  const position = Number(at);
  if (!Number.isSafeInteger(position) || position < 1) {
    throw new Error(`invalid --modify "${spec}": position must be an integer >= 1`);
  }
  let chainIndex = 0;
  if (rawChain !== undefined) {
    if (!/^\d+$/.test(rawChain)) throw new Error(`invalid --modify "${spec}": chain must be an integer >= 0`);
    chainIndex = Number(rawChain);
    if (!Number.isSafeInteger(chainIndex) || chainIndex < 0) {
      throw new Error(`invalid --modify "${spec}": chain must be an integer >= 0`);
    }
  }
  if (modifyChainCount === 0) {
    throw new Error(`invalid --modify "${spec}": job has no polymer chains`);
  }
  if (chainIndex >= modifyChainCount) {
    throw new Error(`invalid --modify "${spec}": chain ${chainIndex} out of range (0..${modifyChainCount - 1})`);
  }
  modifications.push({ chain: chainIndex, position, ...(await ccd(code)) });
}
const request = { sequence,
  ...(kinds === "" ? {} : { chainKinds: kinds.split(",") }),
  ...(ligands.length === 0 ? {} : { ligands }),
  ...(modifications.length === 0 ? {} : { modifications }),
  ...(jobRequest?.bonds === undefined ? {} : { bonds: jobRequest.bonds }),
  ...(jobRequest?.coordinationBonds === undefined ? {} : { coordinationBonds: jobRequest.coordinationBonds }) };
const f = featuriseForEsmfold2(request);
const lm = languageModelInput(f);
const T = f.tokens, A = f.atoms;

const entries = [];
const int = (name, v) => entries.push(["i", name, v instanceof Int32Array ? v : Int32Array.from(v)]);
const flt = (name, v) => entries.push(["t", name, v instanceof Float32Array ? v : Float32Array.from(v)]);
int("residue_index", f.residueIndex); int("token_index", f.tokenIndex); int("asym_id", f.asymId);
int("entity_id", f.entityId); int("sym_id", f.symId); int("mol_type", f.molType);
int("res_type", f.residueType); int("input_ids", f.inputIds);
// the page's contact rule (js/webgpu/esmfold2/distogram.js): per pair, how many distogram bins lie under
// its threshold - for the 128-bin distogram both published checkpoints carry, stamped, so the binary
// refuses them against any other
// (--fold-bundle=<dir>: the released models' 64-bin distogram is AlphaFold 3's grid, counted by AF3's rule)
{
  const { contactBinCountsByPair, contactBinCountsByPairBreaks } = await import("../../../js/shared/esmfold2/contacts.js");
  const bundleArg = process.argv.slice(2).find((a) => a.startsWith("--fold-bundle="))?.slice(14);
  const bins = bundleArg ? JSON.parse(readFileSync(`${bundleArg}/manifest.json`, "utf8")).trunk?.distogramBins ?? 128 : 128;
  if (bins !== 128 && bins !== 64) throw new Error(`a ${bins}-bin distogram: only 128 (2-52) and 64 (AF3's) are known`);
  int("contact_bins", bins === 128 ? contactBinCountsByPair(f.molType, f.residueType, f.tokens, 128)
                                   : contactBinCountsByPairBreaks(f.molType, f.residueType, f.tokens));
  entries.push(["m", "meta/contactBinsFor", bins]);
}
int("distogram_atom_idx", representativeAtoms(f, T));
// The alignment, as biohub's esm builds it (esm/models/esmfold2/prepare_input.py, paired_msa.py): a protein
// chain's rows from its A3M (--a3m=<path>[,<path>...], one per protein chain in order, empty for none) or
// its sequence alone; any other token its residue type in row 0 and a gap below. Rows past the query are
// stacked chain beside chain UNPAIRED (the vendor also pairs rows across chains by the taxonomy in their
// headers, which is not done here). Residue codes are ESMFold2's: the twenty at 2-21 in three-letter
// order, the gap 1, anything else 22. Its profile - the one-hot mean over rows - and its mean deletion
// value, (pi / 2) atan(d / 3) (the vendor's transform, where AF3's is 2 / pi), are the s_inputs columns
// both released models read; the full ESMFold2's MSA encoder reads the rows.
{
  const GAP = 1, UNK = 22, LETTERS = "ARNDCQEGHILKMFPSTWYV";
  const code = (ch) => ch === "-" ? GAP : LETTERS.includes(ch) ? LETTERS.indexOf(ch) + 2 : UNK;
  const parseA3m = (text) => {
    const rows = [], dels = [];
    for (const record of text.split(/^>/m).slice(1)) {
      const seq = record.split("\n").slice(1).join("").replace(/\s/g, "");
      const r = [], d = []; let ins = 0;
      for (const ch of seq) {
        if (ch === "." || (ch >= "a" && ch <= "z")) { ins += 1; continue; }
        r.push(code(ch.toUpperCase())); d.push(ins); ins = 0;
      }
      rows.push(r); dels.push(d);
    }
    return { rows, dels };
  };
  const chainSeqs = sequence === "" ? [] : sequence.split(":");
  const chainKinds = chainSeqs.length === 0 ? [] : (kinds === "" ? chainSeqs.map(() => "protein") : kinds.split(","));
  const a3ms = option("a3m", "").split(",");
  const firstToken = new Map();
  for (let t = 0; t < T; t += 1) if (!firstToken.has(f.asymId[t])) firstToken.set(f.asymId[t], t);
  const asyms = [...firstToken.keys()];
  const chainMsa = new Map();
  let proteinAt = 0;
  const sameRow = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let c = 0; c < chainSeqs.length; c += 1) {
    const ownPaired = jobAlignments?.paired[c] || "", ownUnpaired = jobAlignments?.unpaired[c] || "";
    if (chainKinds[c] !== "protein") {
      if (ownPaired || ownUnpaired) throw new Error(`ESMFold2 has no encoder for supplied ${chainKinds[c].toUpperCase()} MSA`);
      continue;
    }
    const path = a3ms[proteinAt++] ?? "";
    let msa;
    if (path !== "") msa = parseA3m(readFileSync(path, "utf8"));
    else if (ownPaired || ownUnpaired) {
      // the chain's paired rows first, then its unpaired ones, the unpaired query dropped where it repeats the paired
      msa = ownPaired ? parseA3m(ownPaired) : { rows: [], dels: [] };
      if (ownUnpaired) {
        const u = parseA3m(ownUnpaired);
        if (msa.rows.length === 0) msa = u;
        else {
          const start = u.rows.length > 0 && sameRow(u.rows[0], msa.rows[0]) ? 1 : 0;
          msa.rows.push(...u.rows.slice(start)); msa.dels.push(...u.dels.slice(start));
        }
      }
    } else msa = { rows: [[...chainSeqs[c]].map(code)], dels: [new Array(chainSeqs[c].length).fill(0)] };
    const query = [...chainSeqs[c]].map(code);
    if (msa.rows.length === 0 || !sameRow(msa.rows[0], query)) {
      throw new Error("ESMFold2 MSA query is not its sequence (expected an ungapped query)");
    }
    if (msa.rows.some((row) => row.length !== query.length)) throw new Error("ESMFold2 MSA row has wrong aligned length");
    chainMsa.set(asyms[c], msa);
  }
  // (16384 rows, or the page's Max MSA where it overrides that: the first rows, the query among them - the encoder
  // subsamples past the bundle's msaMaxDepth only when more than that many are left)
  const maxMsa = option("max-msa", "") === "" ? 16384 : Number(option("max-msa", ""));
  if (!(Number.isInteger(maxMsa) && maxMsa >= 1)) throw new Error(`ESMFold2 Max MSA ${option("max-msa", "")}: want a whole number of rows`);
  const depth = Math.min(maxMsa, Math.max(1, ...[...chainMsa.values()].map((m) => m.rows.length)));
  const rows = new Int32Array(depth * T).fill(GAP), dels = new Float32Array(depth * T);
  for (let t = 0; t < T; t += 1) {
    const msa = chainMsa.get(f.asymId[t]);
    if (!msa) { rows[t] = f.residueType[t]; continue; }
    const width = msa.rows[0].length;
    const col = Math.min(f.residueIndex[t] - f.residueIndex[firstToken.get(f.asymId[t])], width - 1);
    for (let r = 0; r < Math.min(depth, msa.rows.length); r += 1) {
      rows[r * T + t] = msa.rows[r][col]; dels[r * T + t] = msa.dels[r][col];
    }
  }
  const profile = new Float32Array(T * 33), deletionMean = new Float32Array(T);
  for (let r = 0; r < depth; r += 1) for (let t = 0; t < T; t += 1) {
    profile[t * 33 + rows[r * T + t]] += 1 / depth;
    deletionMean[t] += (Math.PI / 2) * Math.atan(dels[r * T + t] / 3) / depth;
  }
  int("msa/rows", rows); flt("msa/deletion", dels);
  entries.push(["m", "meta/msa_depth", depth]);
  flt("profile", profile); flt("deletion_mean", deletionMean);
}
flt("aatype", f.aatype);
flt("token_bonds", f.tokenBonds);
flt("ref_pos", f.refPos); flt("ref_charge", f.refCharge); flt("atom_mask", f.mask);
int("ref_element", f.refElement); int("ref_atom_name_chars", f.refAtomNameChars);
int("ref_space_uid", f.refSpaceUid); int("atom_to_token", f.atomToToken);
int("lm/ids", lm.ids); int("lm/sequence_id", lm.sequenceId); int("lm/token_to_row", lm.tokenToRow);
if (jobSeed !== undefined) entries.push(["m", "job.seed", jobSeed]);
entries.push(["m", "meta/tokens", T], ["m", "meta/atoms", A], ["m", "meta/lm_rows", lm.ids.length],
             ["m", "meta/classes", f.aatype.length / T]);

mkdirSync(out, { recursive: true });
const fd = openSync(`${out}/model.bin`, "w");
const lines = [];
let offset = 0;
for (const [kind, name, value] of entries) {
  if (kind === "m") { lines.push(`m ${name} ${value}`); continue; }
  lines.push(`${kind} ${name} ${offset} ${value.length}`);
  writeSync(fd, Buffer.from(value.buffer, value.byteOffset, value.byteLength));
  offset += value.length;
}
closeSync(fd);
// chain_ids.txt: the job's chain ids in asym order, one a line - what the native writers name chains by (colabfold-cpp
// standalone.h writeChainIds); always written, empty for a --sequence input
writeFileSync(`${out}/chain_ids.txt`, (jobRequest?.chainIds ?? []).map((id) => `${id}\n`).join(""));
writeFileSync(`${out}/model.idx.tmp`, lines.join("\n") + "\n");
renameSync(`${out}/model.idx.tmp`, `${out}/model.idx`);
// the structure's records, from the page's own writer (residue and atom names, chains, HETATM, CONECT),
// with each atom's INDEX where its coordinates go - x = index / 1000, y = index % 1000 - for the
// native fold to substitute (pdb.template)
{
  const coordinates = new Float32Array(A * 3);
  for (let atom = 0; atom < A; atom += 1) { coordinates[atom * 3] = Math.floor(atom / 1000); coordinates[atom * 3 + 1] = atom % 1000; }
  writeFileSync(`${out}/pdb.template`, toPdb(f.batch, toDensePositions(f, coordinates), undefined,
                                                    { links: jobRequest?.bonds, chainIds: jobRequest?.chainIds }) + "\n");
}
console.log(`${T} tokens, ${A} atoms (${f.liveAtoms} live), ${lm.ids.length} tower rows -> ${out}`);
