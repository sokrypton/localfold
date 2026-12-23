// One BioEmu2 input for the native CUDA port: js/shared/bioemu2/featurise.js's features (the transcription of
// af3-any-model's pipeline/bioemu2_features.py), in cuda/af3's model.idx/model.bin format.
//
//   node cuda/bioemu2/export_input.mjs <out dir> --job=<AF3 job.json> | --sequence=<SEQ>[:<SEQ>...]
//        [--mode=structure|equilibrium] [--contacts=<contacts.json>]
//        [--propagate-from=<pdb|cif>] [--lag-ns=1] [--propagation-steps=1]
//        [--a3m=<merged.a3m> | --a3m=<a.a3m>,<b.a3m>,...] [--paired-a3m=...]
//
// An alignment as the page hands one to its featuriser (js/fold/bioemu2/model.js bioemu2Features): ONE path is the merged
// A3M over the job's protein chains, split back a chain (js/shared/bioemu2/inputs.js splitA3mByChains) and given to every
// chain of that sequence; several paths are one a protein chain, in job order. A SMILES ligand's template is the
// page's too (inputs.js smilesTemplates). cuda/featurise's bioemu2-featurise is this file in C++, byte for byte.
//
// Entries (i int32, t float32), the vendor's own names (BioEmu2's atoms padded to a multiple of 32):
//   per token   i res_type residue_index asym_id entity_id sym_id token_center_atom_index token_pad_mask
//               i method_feature pocket_feature    t deletion_mean profile [T, 33]
//   per pair    t token_bonds contact_threshold    i contact_class (the contact_conditioning one-hot's index)
//   the MSA     i msa (an index, [S, T]) msa_paired has_deletion msa_mask    t deletion_value
//   per atom    t template_coords [N, 3] charge coords_cond [N, 3]    i element name_encoding [N, 4]
//               i token_idx_at_atom ref_space_uid atom_pad_mask atom_mask
//   propagation t x0 [N, 3] (the starting frame, uncentred)
//   steering    (--steering[=<stereo_chemistry.yaml>], for the edm_gd / edm_fk samplers) every table
//               js/shared/bioemu2/steering-tables.js builds, before potentials.js's hostTables (which depends on the
//               potentials, so the sampler applies it): i steer/<table> (a (k, n) table row-major), t steer/<table>,
//               and the bond and angle references as i steer/bond_ref.bits / steer/angle_ref.bits (each double's
//               low and high words: the angle bounds are taken from the DOUBLE in degrees).
//               The stereochemistry is CCP4 MON_LIB's (LGPL), fetched from BioEmu2's repository and never shipped.
//   m meta/tokens, meta/atoms (padded), meta/real_atoms, meta/msa_rows, meta/n_valid_rows, meta/mode (0 structure,
//     1 equilibrium), meta/dt, meta/is_dynamics_conditioned, meta/propagation_steps
// and beside them pdb.template (the structure's records in the JOB's chain order, each atom's index where its
// coordinates go - x = index / 1000, y = index % 1000 - as cuda/ef2's) and confidence.template.json (the output's
// tokens in job order, as BioEmu2 tokens, with their chain and residue ids).
import { readFileSync, writeFileSync, mkdirSync, openSync, writeSync, closeSync, renameSync, existsSync } from "node:fs";
import { homedir } from "node:os";
import { join, dirname } from "node:path";
import { featuriseBioemu2, bioemu2JobFromAf3Json, parseContacts, addPropagation, METHOD, a3mRows } from "../../../js/shared/bioemu2/featurise.js";
import { ccdUrl, ELEMENT_SYMBOLS } from "../../../js/shared/af3/featurise/ccd-component.js";
import { STANDARD_COMPONENTS } from "../../../js/shared/af3/featurise/standard-components.js";
import { CROSSLINKER_COMPONENTS } from "../../../js/shared/chem/crosslinkers.js";
import { pdbLinkRecords } from "../../../js/shared/af3/structure/pdb.js";
import { smilesTemplates as pageSmilesTemplates, splitA3mByChains } from "../../../js/shared/bioemu2/inputs.js";
import { steeringTables, parseStereoTables, STEREO_URL, STEREO_COMMIT } from "../../../js/shared/bioemu2/steering-tables.js";

const args = process.argv.slice(2);
const out = args[0];
const option = (name, fallback) => args.find((a) => a.startsWith(`--${name}=`))?.slice(name.length + 3) ?? fallback;
if (!out || out.startsWith("--") || (option("job", "") === "" && option("sequence", "") === "")) {
  console.error("usage: export_input.mjs <out dir> --job=<job.json> | --sequence=<SEQ>[:<SEQ>...] [--mode=structure|equilibrium]"
    + " [--contacts=<json>] [--propagate-from=<pdb|cif>] [--lag-ns=1] [--propagation-steps=1]");
  process.exit(1);
}
let json;
if (option("job", "") !== "") json = JSON.parse(readFileSync(option("job", ""), "utf8"));
else {
  json = { sequences: option("sequence", "").split(":").map((s, i) => ({ protein: { id: String.fromCharCode(65 + i), sequence: s.toUpperCase() } })) };
}
const job = bioemu2JobFromAf3Json(json, { a3mGiven: option("a3m", "") !== "", pairedA3mGiven: option("paired-a3m", "") !== "" });
// (--propagate-from samples in equilibrium mode, its default there: colabfold-cpp 3b6b4f1)
const propagating = option("propagate-from", "") !== "";
const mode = option("mode", propagating ? "equilibrium" : "structure");
if (propagating && mode !== "equilibrium") throw new Error(`--propagate-from samples in equilibrium mode, not --mode=${mode}`);
if (!(mode in METHOD)) throw new Error(`--mode=${mode}: structure or equilibrium`);

// ---- the components the job names, resolved before the (synchronous) featuriser runs: the job's userCCD, the
// fixtures, the per-component cache ~/.cache/localfold/ccd (what the native binaries keep), else the RCSB
const userComponents = new Map();
for (const block of (json.userCCD ?? "").split(/^(?=data_)/m).filter((b) => b.trim().startsWith("data_"))) {
  const code = block.match(/_chem_comp\.id\s+(\S+)/)?.[1]?.replace(/['"]/g, "").toUpperCase();
  if (code) userComponents.set(code, block);
}
const needed = new Set();
for (const chain of job.chains) {
  for (const m of chain.modifications ?? []) needed.add(m.code.toUpperCase());
  for (const code of chain.ccdCodes ?? []) needed.add(code.toUpperCase());
  if (chain.kind === "protein" && chain.sequence.includes("X")) needed.add("UNK");
  if (chain.kind === "rna" && chain.sequence.includes("N")) needed.add("N");
  if (chain.kind === "dna" && chain.sequence.includes("N")) needed.add("DN");
  if (chain.kind === "protein" && /[^ARNDCEQGHILKMFPSTWYV]/.test(chain.sequence)) needed.add("ALA");
}
const here = dirname(new URL(import.meta.url).pathname);
const cacheDir = join(homedir(), ".cache", "localfold", "ccd");
const texts = new Map();
for (const code of needed) {
  if (STANDARD_COMPONENTS[code]) continue;
  if (CROSSLINKER_COMPONENTS[code]) continue;   // a crosslinker's bridge: built in, read by the featuriser itself
  if (userComponents.has(code)) { texts.set(code, userComponents.get(code)); continue; }
  const fixture = join(here, "..", "..", "js", "tools", "fixtures", "ccd", `${code}.cif`);
  const cached = join(cacheDir, `${code}.cif`);
  if (existsSync(fixture)) { texts.set(code, readFileSync(fixture, "utf8")); continue; }
  if (existsSync(cached)) { texts.set(code, readFileSync(cached, "utf8")); continue; }
  const response = await fetch(ccdUrl(code));
  if (!response.ok) throw new Error(`could not fetch ${code}: ${response.status}`);
  const text = await response.text();
  mkdirSync(cacheDir, { recursive: true });
  writeFileSync(cached, text);
  texts.set(code, text);
}
const ccd = (code) => texts.get(code.toUpperCase()) ?? userComponents.get(code.toUpperCase());

// ---- a SMILES ligand's template: js/shared/chem's conformer (see the note in js/shared/bioemu2/featurise.js)
const smilesTemplates = {};
// (--smiles-from=<dump>: a js/tools/oracle/dump_bioemu2.py dump's own templates - af3-any-model's seeded RDKit draw - so
// the oracle compares one conformer on both sides)
if (option("smiles-from", "") !== "") {
  const { readBioemu2Dump, smilesTemplatesOf } = await import("../../../js/tools/bioemu2-dump.js");
  Object.assign(smilesTemplates, smilesTemplatesOf(readBioemu2Dump(option("smiles-from", "")).stages));
}
if (Object.keys(smilesTemplates).length === 0) Object.assign(smilesTemplates, await pageSmilesTemplates(job));

// ---- the alignments, as the page hands them over (see the header)
const proteins = job.chains.filter((c) => c.kind === "protein");
const alignmentsOf = (arg) => {
  if (arg === "") return null;
  const paths = arg.split(",");
  if (paths.length === 1) return splitA3mByChains(readFileSync(paths[0], "utf8"), proteins.map((c) => c.sequence.length));
  if (paths.length !== proteins.length) {
    throw new Error(`${paths.length} alignments for ${proteins.length} protein chain(s): name one a chain, or one merged`);
  }
  return paths.map((path) => readFileSync(path, "utf8"));
};
const unpairedA3ms = alignmentsOf(option("a3m", ""));
const pairedA3ms = alignmentsOf(option("paired-a3m", ""));
if (pairedA3ms !== null && unpairedA3ms === null) throw new Error("--paired-a3m needs --a3m beside it");
if (unpairedA3ms !== null) {
  if (option("a3m", "").split(",").length === 1) {
    // each copy reads its own columns; a copy whose columns are empty (a homomer's alignment may be one copy wide:
    // colabfold-cpp 19481ee) reads the FIRST copy of its sequence that has rows (colabfold-cpp #57)
    const hasRows = proteins.map((c, at) => a3mRows(unpairedA3ms[at]).length > 0);
    const bySequence = new Map();
    proteins.forEach((c, at) => {
      if (hasRows[at] && !bySequence.has(c.sequence.toUpperCase())) bySequence.set(c.sequence.toUpperCase(), at);
    });
    proteins.forEach((chain, at) => {
      const first = bySequence.get(chain.sequence.toUpperCase());
      if (first === undefined) throw new Error(`the merged alignment has no columns for chain ${chain.id}`);
      const from = hasRows[at] ? at : first;
      chain.unpairedMsa = unpairedA3ms[from];
      chain.pairedMsa = pairedA3ms === null ? null : pairedA3ms[a3mRows(pairedA3ms[at]).length === 0 ? from : at];
    });
  } else {
    proteins.forEach((chain, at) => { chain.unpairedMsa = unpairedA3ms[at]; chain.pairedMsa = pairedA3ms?.[at] ?? null; });
  }
}
const contacts = option("contacts", "") ? parseContacts(JSON.parse(readFileSync(option("contacts", ""), "utf8"))) : null;
let { features: f, atomKeys, tokens: T, atoms: realAtoms, atomsPadded: N, topology } =
  featuriseBioemu2(job, { ccd, mode, contacts, smilesTemplates,
    ...(option("max-msa", "") === "" ? {} : { maxMsa: Number(option("max-msa", "")) }) });

const CHAIN_CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

// ---- the job's residue numbering (colabfold-cpp af3_export.h residueNumbers): modelResidueNumbering moves a polymer
// residue's residue_index (a gap inside a chain; the chain's own origin is kept, colabfold-cpp #57), residueNumbering
// is the number the output labels it with. Each maps a polymer chain id to one number a residue.
const residueNumbers = (field) => {
  const numbering = json[field];
  const byChain = new Map();
  if (numbering === undefined || numbering === null) return byChain;
  if (typeof numbering !== "object" || Array.isArray(numbering)) throw new Error(`${field} must map chain IDs to residue numbers`);
  for (const entry of json.sequences) {
    const [kind, body] = Object.entries(entry)[0];
    if (kind !== "protein" && kind !== "rna" && kind !== "dna") continue;
    for (const id of Array.isArray(body.id) ? body.id : [body.id]) {
      const values = numbering[id];
      if (values === undefined) continue;
      if (!Array.isArray(values) || values.length !== body.sequence.length) throw new Error(`${field} length differs from sequence for ${id}`);
      const numbers = [];
      for (const value of values) {
        if (typeof value !== "number" || !Number.isInteger(value)) throw new Error(`${field} must contain integers`);
        if (field === "modelResidueNumbering") {
          if (value < 1 || value > 99999 || (numbers.length && value <= numbers.at(-1))) {
            throw new Error(`${field} must contain increasing integers in 1..99999`);
          }
        } else if (value < -9999 || value > 99999 || numbers.includes(value)) {
          throw new Error(`${field} must contain distinct integers in -9999..99999`);
        }
        numbers.push(value);
      }
      byChain.set(id, numbers);
    }
  }
  return byChain;
};
const modelNumbers = residueNumbers("modelResidueNumbering");
const outputNumbers = residueNumbers("residueNumbering");
const polymerChain = new Set(job.chains.filter((c) => ["protein", "rna", "dna"].includes(c.kind)).map((c) => c.id));
const outputResidue = (chain, residue) => {
  const n = polymerChain.has(chain) ? outputNumbers.get(chain) : undefined;
  return n === undefined ? residue : n[residue - 1];
};
atomKeys.forEach(([chain, residue], atom) => {
  const n = polymerChain.has(chain) ? modelNumbers.get(chain) : undefined;
  if (n !== undefined) f.residue_index[topology.tokenIdxAtAtom[atom]] = topology.residueIdx[atom] + (n[residue - 1] - n[0]) - (residue - 1);
});

// ---- propagation: the starting frame, every atom read by (chain, residue, name) from a PDB or an mmCIF. An mmCIF's
// atom is found by its position (label_seq_id), or for a residue the job renumbers by its OUTPUT number (auth_seq_id,
// the job's residueNumbering) first; a PDB's by its output number, else its position, else under the chain's
// one-letter name (colabfold-cpp #57)
const propagateFrom = option("propagate-from", "");
const propagationSteps = Number(option("propagation-steps", "1"));
let x0 = null;
if (propagateFrom !== "") {
  if (mode !== "structure" && mode !== "equilibrium") throw new Error("unreachable");
  const text = readFileSync(propagateFrom, "utf8");
  const where = new Map(), whereLabel = new Map();
  const cif = /^data_/m.test(text) && /_atom_site\./.test(text);
  const key = (chain, residue, name) => `${chain}|${residue}|${name}`;
  if (cif) {
    // the atom_site loop's own rows (one table, quoted values kept whole)
    const columns = [], rows = [];
    let inAtomSite = false;
    for (const raw of text.split("\n")) {
      const line = raw.trim();
      if (line === "" || line[0] === "#") { if (rows.length) inAtomSite = false; continue; }
      if (line.startsWith("_atom_site.")) {
        if (rows.length) break;
        inAtomSite = true;
        columns.push(line.slice(11).split(/[ \t]/)[0]);
        continue;
      }
      if (!inAtomSite) continue;
      if (line === "loop_" || line[0] === "_" || line.startsWith("data_")) { inAtomSite = false; continue; }
      rows.push(line);
    }
    const col = (name) => columns.indexOf(name);
    const cGroup = col("group_PDB"), cAuthAsym = col("auth_asym_id"), cLabelAsym = col("label_asym_id");
    const cAuthSeq = col("auth_seq_id"), cLabelSeq = col("label_seq_id"), cAtom = col("label_atom_id");
    const cX = col("Cartn_x"), cY = col("Cartn_y"), cZ = col("Cartn_z");
    for (const line of rows) {
      const v = [];
      for (let i = 0; i < line.length;) {
        while (i < line.length && (line[i] === " " || line[i] === "\t")) i += 1;
        if (i >= line.length) break;
        if (line[i] === "'" || line[i] === '"') {
          const q = line[i++], start = i;
          while (i < line.length && !(line[i] === q && (i + 1 === line.length || line[i + 1] === " " || line[i + 1] === "\t"))) i += 1;
          v.push(line.slice(start, i));
          if (i < line.length) i += 1;
        } else {
          const start = i;
          while (i < line.length && line[i] !== " " && line[i] !== "\t") i += 1;
          v.push(line.slice(start, i));
        }
      }
      const at = (i) => (i >= 0 && i < v.length ? v[i] : "");
      if (cGroup >= 0 && at(cGroup) !== "ATOM" && at(cGroup) !== "HETATM") continue;
      if (v.length < columns.length) continue;
      const chain = at(cAuthAsym >= 0 ? cAuthAsym : cLabelAsym);
      const labelChain = cLabelAsym >= 0 ? at(cLabelAsym) : chain;
      const authSeq = cAuthSeq >= 0 ? at(cAuthSeq) : "", labelSeq = cLabelSeq >= 0 ? at(cLabelSeq) : "";
      const name = at(cAtom);
      const xyz = [Number(at(cX)), Number(at(cY)), Number(at(cZ))];
      const given = (s) => s !== "" && s !== "." && s !== "?";
      if (given(authSeq)) {
        where.set(key(chain, Number(authSeq), name), xyz);
        if (labelChain !== chain) where.set(key(labelChain, Number(authSeq), name), xyz);
      }
      if (given(labelSeq)) {
        whereLabel.set(key(chain, Number(labelSeq), name), xyz);
        if (labelChain !== chain) whereLabel.set(key(labelChain, Number(labelSeq), name), xyz);
        if (!given(authSeq)) where.set(key(chain, Number(labelSeq), name), xyz);
      }
    }
  } else {
    for (const line of text.split("\n")) {
      if (!/^(ATOM  |HETATM)/.test(line)) continue;
      // (a five-digit residue number runs into the insertion-code column, as this exporter writes one)
      const seqEnd = /[0-9]/.test(line[26] ?? "") ? 27 : 26;
      where.set(key(line[21] ?? "undefined", Number(line.slice(22, seqEnd)), line.slice(12, 16).trim()),
                [Number(line.slice(30, 38)), Number(line.slice(38, 46)), Number(line.slice(46, 54))]);
    }
  }
  const chainLetter = new Map(job.chains.map((c, i) => [c.id, c.id.length === 1 ? c.id : CHAIN_CHARACTERS[i % CHAIN_CHARACTERS.length]]));
  const missing = [], found = [];
  for (const [c, r, n] of atomKeys) {
    const outR = outputResidue(c, r);
    // (an mmCIF's label_seq_id is the position, so it comes first unless the job renumbers this residue: a deposited
    // file's auth_seq_id may be offset from it)
    const lookup = (ch) => (cif && outR === r ? whereLabel.get(key(ch, r, n)) : undefined) ?? where.get(key(ch, outR, n))
      ?? (cif ? whereLabel.get(key(ch, r, n)) : outR !== r ? where.get(key(ch, r, n)) : undefined);
    let xyz = lookup(c);
    if (xyz === undefined && !cif && chainLetter.has(c) && chainLetter.get(c) !== c) xyz = lookup(chainLetter.get(c));
    if (xyz === undefined) missing.push([c, outR, n]); else found.push(xyz);
  }
  if (missing.length) throw new Error(`${propagateFrom} lacks ${missing.length} atom(s) of this input, e.g. ${JSON.stringify(missing.slice(0, 3))}`);
  const flat = Float32Array.from(found.flat());
  f = addPropagation(f, flat, Number(option("lag-ns", "1")));
  x0 = new Float32Array(N * 3); x0.set(flat);
}

// ---- the entries
const STEER_INTS = ["atom_pad_mask", "atom_chain_id", "chain_sizes", "symmetric_chain_index", "interchain_steric_atom_mask",
  "interchain_bonded_pair_key", "polymer_steric_atom_mask", "polymer_bonded_pair_key", "polymer_local_clash_index",
  "bond_index", "angle_index", "rdkit_bounds_index", "rdkit_bounds_bond_mask", "rdkit_bounds_angle_mask",
  "chiral_atom_index", "chiral_atom_orientations", "stereo_bond_index", "stereo_bond_orientations", "planar_bond_index"];
const STEER_FLOATS = ["atom_vdw_radius", "rdkit_upper_bounds", "rdkit_lower_bounds"];
const entries = [];
const int = (name, v) => entries.push(["i", name, v instanceof Int32Array ? v : Int32Array.from(v)]);
const flt = (name, v) => entries.push(["t", name, v instanceof Float32Array ? v : Float32Array.from(v)]);
for (const name of ["res_type", "residue_index", "asym_id", "entity_id", "sym_id", "token_center_atom_index",
                    "token_pad_mask", "method_feature", "pocket_feature", "msa", "msa_paired", "has_deletion", "msa_mask",
                    "element", "name_encoding", "token_idx_at_atom", "ref_space_uid", "atom_pad_mask", "atom_mask"]) {
  int(name, f[name]);
}
for (const name of ["deletion_mean", "profile", "token_bonds", "contact_threshold", "deletion_value",
                    "template_coords", "charge", "coords_cond"]) {
  flt(name, f[name]);
}
const cls = new Int32Array(T * T);
for (let p = 0; p < T * T; p += 1) for (let k = 0; k < 5; k += 1) if (f.contact_conditioning[p * 5 + k]) cls[p] = k;
int("contact_class", cls);
if (x0) flt("x0", x0);
// ---- the steering potentials' tables (see the header)
const steering = args.find((a) => a === "--steering" || a.startsWith("--steering="));
if (steering !== undefined) {
  let path = steering.startsWith("--steering=") ? steering.slice(11) : "";
  if (path === "") {
    path = join(homedir(), ".cache", "alphafold3", "bioemu2", `stereo_chemistry.${STEREO_COMMIT}.yaml`);
    if (!existsSync(path)) {
      const response = await fetch(STEREO_URL);
      if (!response.ok) throw new Error(`could not fetch BioEmu2's stereochemistry tables: ${response.status}`);
      mkdirSync(dirname(path), { recursive: true });
      writeFileSync(path, await response.text());
    }
  }
  const t = steeringTables(topology, parseStereoTables(readFileSync(path, "utf8")),
                           { asymId: f.asym_id, entityId: f.entity_id }, { ccd });
  const flat = (v) => (Array.isArray(v) && v.length && (Array.isArray(v[0]) || ArrayBuffer.isView(v[0]))
    ? v.flatMap((r) => Array.from(r)) : Array.from(v, (x) => (x === true ? 1 : x === false ? 0 : x)));
  for (const name of STEER_INTS) int(`steer/${name}`, flat(t[name]));
  for (const name of STEER_FLOATS) flt(`steer/${name}`, flat(t[name]));
  for (const name of ["bond_ref", "angle_ref"]) {
    const words = new Int32Array(Float64Array.from(t[name].flat()).buffer);
    int(`steer/${name}.bits`, words);
  }
}
const S = f.msa.length / T;
let nValid = 0;
for (let s = 0; s < S; s += 1) {
  let any = false; for (let t = 0; t < T; t += 1) any = any || f.msa_mask[s * T + t] !== 0;
  nValid += any ? 1 : 0;
}
// the job's first modelSeed, recorded as job.seed: the port folds with it unless --seed (colabfold-cpp 632fc48)
{
  const seeds = json.modelSeeds;
  const first = Array.isArray(seeds) ? seeds[0] : seeds;
  if (first !== undefined && first !== null) {
    const v = Number(first);
    if (!Number.isFinite(v) || v < 0) throw new Error(`modelSeeds: ${v} is not a seed`);
    entries.push(["m", "job.seed", Math.floor(v)]);
  }
}
entries.push(["m", "meta/tokens", T], ["m", "meta/atoms", N], ["m", "meta/real_atoms", realAtoms],
             ["m", "meta/msa_rows", S], ["m", "meta/n_valid_rows", Math.max(nValid, 1)],
             ["m", "meta/mode", mode === "equilibrium" ? 1 : 0], ["m", "meta/dt", f.dt],
             ["m", "meta/is_dynamics_conditioned", f.is_dynamics_conditioned ? 1 : 0],
             ["m", "meta/propagation_steps", x0 ? propagationSteps : 0]);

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

// ---- the structure's records and the output's tokens, in the job's chain order
const chainOrder = job.chains.map((c) => c.id);
const tokenChain = new Int32Array(T);            // BioEmu2 token -> its chain (an index into chainOrder)
const atomsOfChain = new Map(chainOrder.map((id) => [id, []]));
atomKeys.forEach((key, atom) => atomsOfChain.get(key[0]).push(atom));
const records = [];
const outTokens = [], tokenChainIds = [], tokenResIds = [];
// each written atom (BioEmu2 atom, chain, residue, residue name, atom name, element, mol type + 1, HETATM) and its place
// among them, which the declared bonds below are written as (colabfold-cpp d63f50f)
const atomMetadata = [], atomOrder = new Map();
const polymer = new Map(job.chains.map((c) => [c.id, ["protein", "rna", "dna"].includes(c.kind)]));
const modified = new Map(job.chains.map((c) => [c.id, new Set((c.modifications ?? []).map((m) => m.position))]));
let serial = 1;
chainOrder.forEach((id, c) => {
  const atoms = atomsOfChain.get(id);
  const letter = id.length === 1 ? id : CHAIN_CHARACTERS[c % CHAIN_CHARACTERS.length];
  let lastToken = -1;
  for (const atom of atoms) {
    const [, residue, name] = atomKeys[atom];
    const token = topology.tokenIdxAtAtom[atom];
    tokenChain[token] = c;
    if (token !== lastToken) { outTokens.push(token); tokenChainIds.push(id); tokenResIds.push(outputResidue(id, residue)); lastToken = token; }
    const het = !polymer.get(id) || modified.get(id).has(residue);
    let resName = topology.labels[atom];
    const kind = job.chains[c].kind;
    if (!het && (kind === "dna" || kind === "rna") && resName !== "UNK") resName = resName.padStart(3);
    const element = topology.element[atom] === 0 ? "X" : ELEMENT_SYMBOLS[topology.element[atom] - 1] ?? "X";
    const symbol = element.length === 1 ? element : element[0] + element.slice(1).toLowerCase();
    const field = name.length < 4 && symbol.length === 1 ? ` ${name}`.padEnd(4) : name.padEnd(4).slice(0, 4);
    atomOrder.set(`${id}\u0000${residue}\u0000${name}`, atomOrder.size);
    atomMetadata.push([atom, id, outputResidue(id, residue), resName, name, symbol.toUpperCase(), topology.molType[atom] + 1, het ? 1 : 0]);
    records.push((het ? "HETATM" : "ATOM  ") + String(serial % 100000).padStart(5) + " " + field + " "
      + resName.slice(0, 3).padStart(3) + " " + letter + String(outputResidue(id, residue)).padStart(4).padEnd(8)
      + Math.floor(atom / 1000).toFixed(3).padStart(8) + (atom % 1000).toFixed(3).padStart(8) + (0).toFixed(3).padStart(8)
      + "  1.00  0.00          " + symbol.toUpperCase().padStart(2));
    serial += 1;
  }
  records.push("TER");
});
// ...and a LINK record for each declared bond (a crosslink's two among them), first, as the page's writer puts them:
// the native port copies every line that is not an atom record, so the fold's PDB carries them
const letterOf = new Map(chainOrder.map((id, c) => [id, id.length === 1 ? id : CHAIN_CHARACTERS[c % CHAIN_CHARACTERS.length]]));
// (every declared bond, a coordination bond's too: the model never read one, the structure states it)
const declared = [...(job.bondedAtomPairs ?? []), ...(job.coordinationBonds ?? [])];
const links = pdbLinkRecords(records, declared.map((pair) =>
  pair.map(([id, residue, atom]) => [letterOf.get(id) ?? id, outputResidue(id, residue), atom])));
const pdb = [...links, ...records].join("\n") + "\nEND\n";
writeFileSync(`${out}/pdb.template`, pdb);
writeFileSync(`${out}/confidence.template.json`, JSON.stringify({
  tokens: outTokens, token_chain_ids: tokenChainIds, token_res_ids: tokenResIds, atoms: atomMetadata,
  bonds: declared.map((pair) => pair.map(([id, residue, atom]) => {
    const at = atomOrder.get(`${id}\u0000${residue}\u0000${atom}`);
    if (at === undefined) throw new Error("Output bond references a missing atom");
    return at;
  })),
}));
writeFileSync(`${out}/model.idx.tmp`, lines.join("\n") + "\n");
renameSync(`${out}/model.idx.tmp`, `${out}/model.idx`);
console.log(`${T} tokens, ${realAtoms} atoms (${N} padded), ${S} MSA rows, ${mode}${x0 ? `, propagating ${propagationSteps} step(s)` : ""} -> ${out}`);
