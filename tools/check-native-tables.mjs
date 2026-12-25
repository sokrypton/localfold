// Hold colabfold-js's featuriser tables to colabfold-cpp's, field by field, through `featurise dump-tables`.
//
//   node --js-float16array tools/check-native-tables.mjs [--featurise=<path>]   (default cuda/cpp/featurise/featurise)
//
// 🔴 THE DATA FLOWS ONE WAY: af3-any-model (JAX) -> colabfold-cpp (the native featurisers) -> colabfold-js (the web
// port). colabfold-cpp owns tables.inc, dialects.inc and crosslinkers.inc - the last generated from af3-any-model by its
// featurise/gen_crosslinkers.py, the dialect matrix held to af3-any-model's model_config.py by featurise/check_dialects.py.
// The web featuriser keeps its own copies (reference conformers, per-family conformer sets, modified parents, the
// standard components, element symbols, the MSA alphabet, the family aliases, every dialect's conventions, the
// crosslinkers); this asks the native binary for its tables as JSON and fails on any value that differs, naming it.
// (Until 2026-12-16 a generator here wrote the C++ FROM the JavaScript - upstream from the web port - which is why
// this is a comparison and not a generator.)
import { spawnSync } from "node:child_process";

const repo = new URL("..", import.meta.url).pathname;
const arg = process.argv.find((a) => a.startsWith("--featurise="));
const binary = arg ? arg.slice("--featurise=".length) : `${repo}cuda/cpp/featurise/featurise`;
const run = spawnSync(binary, ["dump-tables"], { encoding: "utf8", maxBuffer: 1 << 28 });
if (run.error || run.status !== 0) {
  console.error(`${binary} dump-tables failed (${run.error?.message ?? `exit ${run.status}`}): build it with bash cuda/build.sh featurise`);
  process.exit(1);
}
const native = JSON.parse(run.stdout);

const js = `${repo}js/shared/`;
const { REFERENCE_CONFORMERS, RESIDUE_TYPES } = await import(`${js}af3/featurise/reference-conformers.js`);
const { DNA_CONFORMERS, RNA_CONFORMERS } = await import(`${js}af3/featurise/reference-conformers-nucleic.js`);
const { UNK_CCD_CONFORMER } = await import(`${js}af3/featurise/reference-conformers-unk.js`);
const { MODIFIED_PARENTS } = await import(`${js}af3/featurise/modified-parents.js`);
const { STANDARD_COMPONENTS } = await import(`${js}af3/featurise/standard-components.js`);
const { ELEMENT_SYMBOLS } = await import(`${js}af3/featurise/ccd-component.js`);
const { AF3_MSA_CODES } = await import(`${js}af3/featurise/msa-features.js`);
const { BOLTZ2_RAW_CONFORMERS } = await import(`${js}af3/featurise/boltz2-conformers.js`);
const { CHAI1_CONFORMERS } = await import(`${js}af3/featurise/chai1-conformers.js`);
const { PROTENIX_CONFORMERS } = await import(`${js}af3/featurise/protenix-conformers.js`);
const { INTELLIFOLD2_CONFORMERS } = await import(`${js}af3/featurise/intellifold2-conformers.js`);
const { ESMFOLD2_CONFORMERS } = await import(`${js}af3/featurise/esmfold2-conformers.js`);
const { BOLTZ2_CONFORMER_SETS } = await import(`${js}af3/featurise/boltz2-conformer-sets.js`);
const { CHIRAL_KEYS } = await import(`${js}af3/featurise/chiral-keys.js`);
const { DIALECTS, DIALECT_ALIASES } = await import(`${js}af3/dialect.js`);
const { RDKIT_VALENCE, RDKIT_DEFAULT_VALENCE } = await import(`${js}af3/featurise/rdkit-valence.js`);
const { CROSSLINKERS, CROSSLINKER_ALIASES, NHS_ATOMS, DIAZIRINE_ATOMS, CROSSLINKER_COMPONENTS }
  = await import(`${js}chem/crosslinkers.js`);

// each JavaScript table in the dump's shape (dump_tables.h)
const entry = (e, terminal) => ({ aatype: e.aatype, internal: e.internal, terminal: e[terminal] });
const entries = (table, codes, terminal) => Object.fromEntries(codes.map((c) => [c, entry(table[c], terminal)]));
const raw = (table) => Object.fromEntries(Object.entries(table).map(([r, atoms]) =>
  [r, Object.entries(atoms).map(([n, [x, y, z]]) => [n, x, y, z])]));
// a std::map on the native side is sorted by key; a JavaScript object orders integer-like keys first - compare as sets
const sorted = (pairs) => [...pairs].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
const mine = {
  proteinConformers: entries(REFERENCE_CONFORMERS, [...RESIDUE_TYPES], "cTerminal"),
  dnaConformers: entries(DNA_CONFORMERS, Object.keys(DNA_CONFORMERS), "fivePrime"),
  rnaConformers: entries(RNA_CONFORMERS, Object.keys(RNA_CONFORMERS), "fivePrime"),
  unkCcdConformer: entry(UNK_CCD_CONFORMER, "cTerminal"),
  modifiedParents: sorted(Object.entries(MODIFIED_PARENTS)),
  standardComponents: sorted(Object.entries(STANDARD_COMPONENTS)),
  elementSymbols: [...ELEMENT_SYMBOLS],
  msaCodes: Object.fromEntries(sorted(Object.entries(AF3_MSA_CODES))),
  boltz2RawConformers: raw(BOLTZ2_RAW_CONFORMERS),
  chai1Conformers: raw(CHAI1_CONFORMERS),
  protenixConformers: raw(PROTENIX_CONFORMERS),
  intellifold2Conformers: raw(INTELLIFOLD2_CONFORMERS),
  esmfold2Conformers: raw(ESMFOLD2_CONFORMERS),
  boltz2ConformerSets: Object.fromEntries(Object.entries(BOLTZ2_CONFORMER_SETS).map(([r, sets]) =>
    [r, sets.map((atoms) => Object.entries(atoms).map(([n, [x, y, z]]) => [n, x, y, z]))])),
  chiralKeys: Object.fromEntries(sorted(Object.entries(CHIRAL_KEYS))),
  familyAliases: Object.entries(DIALECT_ALIASES),
  // (rosettafold3's link chemistry: RDKit's radical-free valences and default valence, one generator for both twins)
  rdkitValence: Object.fromEntries(Object.entries(RDKIT_VALENCE).map(([e, masks]) =>
    [e, { defaultValence: RDKIT_DEFAULT_VALENCE[e], masks }])),
  crosslinkers: {
    table: Object.entries(CROSSLINKERS).map(([name, d]) => ({ name, code: d.code, ends: d.ends, attach: d.attach,
                                                              component: CROSSLINKER_COMPONENTS[d.code] })),
    aliases: Object.entries(CROSSLINKER_ALIASES),
    nhsAtoms: Object.entries(NHS_ATOMS),
    diazirineAtoms: Object.entries(DIAZIRINE_ATOMS),
  },
};
const theirs = { ...native };
theirs.msaCodes = Object.fromEntries(sorted(Object.entries(native.msaCodes)));
theirs.modifiedParents = sorted(native.modifiedParents);
theirs.standardComponents = sorted(native.standardComponents);
theirs.chiralKeys = Object.fromEntries(sorted(Object.entries(native.chiralKeys)));

const failures = [];
const compare = (path, a, b) => {
  if (failures.length > 40) return;
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b)) { failures.push(`${path}: ${JSON.stringify(a)} against ${JSON.stringify(b)}`); return; }
    if (a.length !== b.length) failures.push(`${path}: ${a.length} entries here, ${b.length} native`);
    for (let i = 0; i < Math.min(a.length, b.length); ++i) compare(`${path}[${i}]`, a[i], b[i]);
    return;
  }
  if (a !== null && b !== null && typeof a === "object" && typeof b === "object") {
    const ka = Object.keys(a), kb = Object.keys(b);
    const missing = kb.filter((k) => !(k in a)), extra = ka.filter((k) => !(k in b));
    if (missing.length || extra.length) failures.push(`${path}: only native ${JSON.stringify(missing)}, only here ${JSON.stringify(extra)}`);
    if (ka.join() !== kb.join() && !missing.length && !extra.length) failures.push(`${path}: the same keys in another order`);
    for (const k of ka) if (k in b) compare(`${path}.${k}`, a[k], b[k]);
    return;
  }
  if (a !== b) failures.push(`${path}: ${JSON.stringify(a)} here, ${JSON.stringify(b)} native`);
};
for (const table of Object.keys(mine)) compare(table, mine[table], theirs[table]);

// the dialect matrix: each family column against DIALECTS[family], a cell written as dialects.inc writes it
// (true, false, null, a number, s:<string>, [a list]; an object's fields as <object>.<field>; "" for a field the family
// does not state)
const cell = (v) => v === undefined ? "" : v === null ? "null" : typeof v === "boolean" ? String(v)
  : typeof v === "number" ? String(v) : typeof v === "string" ? `s:${v}`
  : Array.isArray(v) ? `[${v.join(", ")}]` : undefined;
// Rows that exist natively only for a VARIANT colabfold-js does not have (cpp/featurise/variants.h: opendde_v2, helico, helixfold3):
// a variant may override only a row its family states, so each base family states it false there. Here they are
// held to exactly that - false for every family - which is what leaving them unset means to the web featuriser.
const NATIVE_VARIANT_ROWS = ["emptyTemplateGapAll", "unknownMasked", "msaFree", "ccdIdealConformers",
                             "helixfold3Conformers", "hf3EmptyTemplates", "hf3Features", "dedupeUnpairedMsa",
                             // (helixfold3's network: its template features and the trunk and sampler conventions)
                             "hf3TemplateFeatures", "relposSameResidue", "bf16TriAttBias", "templateMultichainMask",
                             "seqIndexRope", "samplerGammaTokenCutoff"];
const { families, rows } = native.dialects;
for (const key of NATIVE_VARIANT_ROWS) {
  if (!(key in rows)) failures.push(`dialects.${key}: named a native variant row here, and native has no such row - delete it`);
  // (samplerGammaTokenCutoff is a number whose unset value is null; every other row here is a boolean and must read false)
  else if (rows[key].some((c) => c !== "false" && !(c === "null" && key === "samplerGammaTokenCutoff"))) failures.push(`dialects.${key}: a base family states it natively (${rows[key]}), so colabfold-js must too`);
}
for (const [i, family] of families.entries()) {
  const d = DIALECTS[family];
  if (d === undefined) { failures.push(`dialects: ${family} is a native family colabfold-js has no dialect for`); continue; }
  const stated = new Set();
  for (const [key, cells] of Object.entries(rows)) {
    if (NATIVE_VARIANT_ROWS.includes(key) && d[key] === undefined) continue;
    const [head, ...rest] = key.split(".");
    let v = d[head];
    for (const k of rest) v = v === undefined || v === null ? undefined : v[k];
    if (v !== undefined && v !== null && typeof v === "object" && !Array.isArray(v)) {
      // (an object's row: its fields are their own rows, and the object's own cell says only that it is stated)
      stated.add(head);
      continue;
    }
    stated.add(head);
    if (cell(v) !== cells[i]) failures.push(`dialects.${family}.${key}: ${cell(v) === "" ? "unset" : cell(v)} here, ${cells[i] === "" ? "unset" : cells[i]} native`);
  }
  for (const k of Object.keys(d)) {
    if (!stated.has(k) && typeof d[k] !== "function") failures.push(`dialects.${family}.${k}: stated here, no native row`);
  }
}
for (const family of Object.keys(DIALECTS)) {
  if (!families.includes(family)) failures.push(`dialects: ${family} is colabfold-js's family with no native column`);
}

const counted = Object.keys(mine).length + 1;
if (failures.length) {
  for (const f of failures) console.error(`DIFFERS ${f}`);
  console.error(`${failures.length} differences between colabfold-js and colabfold-cpp's tables`);
  process.exit(1);
}
console.log(`colabfold-js's ${counted} featuriser tables match colabfold-cpp's (${families.length} dialect families, ${Object.keys(rows).length} rows)`);
