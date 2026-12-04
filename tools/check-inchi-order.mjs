#!/usr/bin/env node
/**
 * Does `inchiRoundTrip` build the molecule RDKit's InChI round trip builds?
 *
 *     /home/ubuntu/.venv-rdkit/bin/python tools/oracle/dump_rdkit_inchi_order.py
 *     node tools/check-inchi-order.mjs [--verbose] [--dump=<json>] [--native=<chem-probe>]
 *         [--bioemu2=<colabfold-cuda oracle-dumps/bioemu2-smiles.json>]
 *
 * The molecule is `Chem.MolFromInchi(Chem.MolToInchi(Chem.MolFromSmiles(s)))`,
 * which BioEmu2's featuriser reads every SMILES ligand through
 * (bioemu2_features.py `smiles_template`), so the bar is EQUALITY on all of
 * it: atom order (as each round-trip atom's input atom, AuxInfo's /N), every
 * atom's element, charge, hydrogens, aromaticity and chiral tag, every bond's
 * ends, type and E/Z, and the BioEmu2 template - names, elements, charges,
 * bonds - computed as the featuriser computes it.
 *
 * Two arms, because the round trip is two programs and a failure should say
 * which one:
 *   restore   the oracle's own InChI string through this port's restoration
 *             (shared/chem/inchi-parse.js + inchi-restore.js + inchi-rdkit.js):
 *             is the InChI -> molecule half right?
 *   full      the SMILES through inchiRoundTrip: generation AND restoration.
 *
 * 🔴 RE-WRITINGS: every molecule appears as RDKit's own re-writings (another
 * atom order), and a round trip that is right on one writing and wrong on
 * another is wrong. The molecule must be the same; `order` must follow the
 * writing.
 *
 * 🔴 AND A GATE THAT CANNOT FAIL IS NOT A GATE: `--falsify` copies
 * shared/chem/ to a scratch directory, plants one known wrong turn at a time
 * (the network search scanning a vertex's edges backwards, a mobile group's
 * hydrogens handed out from its first endpoint instead of its last, RDKit's
 * cleanUp skipped, the implicit hydrogen placed first rather than last in a
 * chiral tag) and requires every one of them to turn the restore arm red.
 *
 * With `--native=<binary>` the C++ twin (colabfold-cuda's cpp/featurise,
 * `chem-probe inchi-order`) must equal this port's answers exactly.
 */

import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { restoreInchi, rdkitMoleculeOf, bioemu2Names, stereoOfInchi, tagsFor }
  from "../shared/chem/inchi-order.js";
import { inchiRoundTrip } from "../shared/chem/inchi-roundtrip.js";

const arg = (name) => {
  const a = process.argv.find((x) => x.startsWith(`--${name}=`));
  return a ? a.slice(name.length + 3) : null;
};
const DUMP = arg("dump") ?? "oracle-dumps/rdkit-inchi-order.json";
const verbose = process.argv.includes("--verbose");

let dump;
try {
  dump = JSON.parse(readFileSync(DUMP, "utf8"));
} catch {
  console.error(`no ${DUMP}. Generate it with:\n`
    + "  /home/ubuntu/.venv-rdkit/bin/python tools/oracle/dump_rdkit_inchi_order.py");
  process.exit(2);
}

const TYPE = { SINGLE: 1, DOUBLE: 2, TRIPLE: 3, AROMATIC: 12 };
const TAG = { UNSPECIFIED: 0, TETRAHEDRAL_CW: 1, TETRAHEDRAL_CCW: 2 };
const STEREO = { STEREONONE: 0, STEREOANY: 1, STEREOZ: 2, STEREOE: 3 };

/** The molecule and template from a restored structure, in the dump's terms. */
function describe(mol, view, names) {
  const n = view.heavyCount;
  const atoms = [];
  for (let i = 0; i < n; i += 1) {
    const a = view.atoms[i];
    atoms.push({ z: a.element, charge: a.charge, hs: mol.atoms[i].hs, aromatic: a.aromatic, tag: a.tag });
  }
  const bonds = view.bonds.filter((b) => b.a < n && b.b < n)
    .map((b) => ({ from: b.a, to: b.b, type: b.aromatic ? 12 : b.type, stereo: b.stereo }));
  const heavy = [];
  for (let i = 0; i < n; i += 1) if (view.atoms[i].element !== 1) heavy.push(i);
  const index = new Map(heavy.map((i, k) => [i, k]));
  const template = {
    names,
    element: heavy.map((i) => view.atoms[i].element),
    charge: heavy.map((i) => view.atoms[i].charge),
    bonds: bonds.filter((b) => index.has(b.from) && index.has(b.to))
      .map((b) => [index.get(b.from), index.get(b.to)]),
  };
  return { atoms, bonds, template };
}

function compare(record, ours) {
  const why = [];
  if (ours.atoms.length !== record.atoms.length) {
    why.push(`${ours.atoms.length} atoms against ${record.atoms.length}`);
    return why;
  }
  ours.atoms.forEach((a, i) => {
    const o = record.atoms[i];
    if (a.z !== o.z) why.push(`atom ${i} element ${a.z} against ${o.z}`);
    if (a.charge !== o.charge) why.push(`atom ${i} charge ${a.charge} against ${o.charge}`);
    if (a.hs !== o.hs) why.push(`atom ${i} hydrogens ${a.hs} against ${o.hs}`);
    if (a.aromatic !== o.aromatic) why.push(`atom ${i} aromatic ${a.aromatic} against ${o.aromatic}`);
    if (a.tag !== TAG[o.tag]) why.push(`atom ${i} tag ${a.tag} against ${o.tag}`);
  });
  if (ours.bonds.length !== record.bonds.length) why.push(`${ours.bonds.length} bonds against ${record.bonds.length}`);
  else {
    ours.bonds.forEach((b, k) => {
      const o = record.bonds[k];
      if (b.from !== o.from || b.to !== o.to) why.push(`bond ${k} ${b.from}-${b.to} against ${o.from}-${o.to}`);
      if (b.type !== TYPE[o.type]) why.push(`bond ${k} type ${b.type} against ${o.type}`);
      if (b.stereo !== STEREO[o.stereo]) why.push(`bond ${k} stereo ${b.stereo} against ${o.stereo}`);
    });
  }
  const t = record.bioemu2;
  if (t && !t.error) {
    if (JSON.stringify(ours.template.names) !== JSON.stringify(t.names)) why.push(`names ${ours.template.names} against ${t.names}`);
    if (JSON.stringify(ours.template.element) !== JSON.stringify(t.element)) why.push("template elements");
    if (JSON.stringify(ours.template.charge) !== JSON.stringify(t.charge)) why.push("template charges");
    if (JSON.stringify(ours.template.bonds) !== JSON.stringify(t.bonds)) why.push("template bonds");
  }
  return why;
}

// ---- the restore arm: the oracle's InChI through this port's restoration
const arms = { restore: { pass: 0, fail: [], refused: new Map() }, full: { pass: 0, fail: [], refused: new Map() } };
const nativeIn = [];
let molecules = 0;
for (const record of dump.records) {
  if (record.error) continue;
  molecules += 1;
  let ours;
  try {
    const mol = restoreInchi(record.inchi);
    const st = stereoOfInchi(record.inchi, mol);
    const view = rdkitMoleculeOf(mol, tagsFor(mol, st.centres), st.doubles);
    ours = describe(mol, view, bioemu2Names(view));
  } catch (error) {
    const key = error.message.replace(/ \d+.*$/, "");
    arms.restore.refused.set(key, (arms.restore.refused.get(key) ?? 0) + 1);
    if (verbose) console.log(`restore ${record.name}#${record.variant} refused: ${error.message}`);
    continue;
  }
  const why = compare(record, ours);
  if (why.length) arms.restore.fail.push({ record, why });
  else arms.restore.pass += 1;
}

// ---- the full arm: the SMILES through generation and restoration
const jsResults = [];
for (const record of dump.records) {
  if (record.error) continue;
  let x;
  try {
    x = inchiRoundTrip(record.smiles);
  } catch (error) {
    const key = error.message.replace(/ \d+.*$/, "").slice(0, 90);
    arms.full.refused.set(key, (arms.full.refused.get(key) ?? 0) + 1);
    if (verbose) console.log(`full ${record.name}#${record.variant} refused: ${error.message}`);
    jsResults.push({ smiles: record.smiles, error: true });
    continue;
  }
  jsResults.push({ smiles: record.smiles, result: summary(x) });
  const why = compare(record, describe(x.mol, x.view, x.bioemu2.names));
  // AuxInfo /N lists the canonical atoms; an atom the round trip adds beyond
  // them (a stereo [H], a bare proton) has no input atom and must say -1
  const listed = x.order.slice(0, record.order.length);
  const extra = x.order.slice(record.order.length);
  if (JSON.stringify(listed) !== JSON.stringify(record.order) || extra.some((v) => v !== -1)) {
    why.push(`order ${x.order} against ${record.order}`);
  }
  if (why.length) arms.full.fail.push({ record, why });
  else arms.full.pass += 1;
}

/** What the C++ twin is held to, field for field. */
function summary(x) {
  return { atoms: x.atoms.map((a, i) => [a.element, a.charge, x.mol.atoms[i].hs]),
    bonds: x.bonds.map((b) => [b.from, b.to, b.order]), order: x.order, bioemu2: x.bioemu2 };
}

console.log(`RDKit ${dump.rdkit} / InChI ${dump.inchi}: ${molecules} SMILES`);
for (const [name, arm] of Object.entries(arms)) {
  const refused = [...arm.refused.values()].reduce((s, x) => s + x, 0);
  console.log(`${name.padEnd(8)} ${arm.pass}/${molecules} equal to RDKit's round trip; `
    + `${arm.fail.length} differ; ${refused} refused`);
  for (const [why, count] of arm.refused) console.log(`           refused ${count}: ${why}`);
  for (const { record, why } of arm.fail.slice(0, verbose ? 1000 : 12)) {
    console.log(`  ${record.name}#${record.variant}: ${why.slice(0, 3).join("; ")}`);
  }
}
// ---- the C++ twin: the same SMILES, the same answers
const nativeArg = arg("native");
let nativeOk = true;
if (nativeArg) {
  const dir = mkdtempSync(join(tmpdir(), "inchi-order-"));
  const file = join(dir, "smiles.txt");
  writeFileSync(file, jsResults.map((r) => r.smiles).join("\n") + "\n");
  const lines = execFileSync(nativeArg, ["inchi-order", file], { maxBuffer: 1 << 30 }).toString().trim().split("\n");
  let same = 0;
  const differ = [];
  jsResults.forEach((r, i) => {
    const theirs = JSON.parse(lines[i]);
    const mine = r.error ? { error: true } : r.result;
    if (JSON.stringify(theirs.error ? { error: true } : theirs) === JSON.stringify(mine)) same += 1;
    else differ.push(r.smiles);
  });
  console.log(`native   ${same}/${jsResults.length} equal to this port (refusals included)`);
  for (const s0 of differ.slice(0, 10)) console.log(`  differs: ${s0}`);
  nativeOk = differ.length === 0;
}

// ---- BioEmu2's own template for its SMILES fixture (af3-any-model's smiles_template)
const bioArg = arg("bioemu2");
let bioOk = true;
if (bioArg) {
  const stages = JSON.parse(readFileSync(bioArg, "utf8")).stages;
  const smilesOf = { "smiles.B": "C(O)C(O)CO" };   // fixtures/bioemu2/smiles.json, chain B
  for (const [key, smiles] of Object.entries(smilesOf)) {
    const t = stages[key];
    const decode = (f) => {
      const buf = Buffer.from(f.b64, "base64");
      const T = f.dtype === "f32" ? Float32Array : Int32Array;
      return Array.from(new T(buf.buffer, buf.byteOffset, buf.length / 4));
    };
    const want = { names: t.names, element: decode(t.element), charge: decode(t.charge),
      bonds: (() => { const b = decode(t.bonds); const out = []; for (let k = 0; k < b.length; k += 2) out.push([b[k], b[k + 1]]); return out; })() };
    const got = inchiRoundTrip(smiles).bioemu2;
    const same = JSON.stringify(want) === JSON.stringify({ names: got.names, element: got.element, charge: got.charge, bonds: got.bonds });
    console.log(`bioemu2  ${key} ${smiles}: ${same ? "equal to" : "DIFFERS from"} the reference template`);
    if (!same) { bioOk = false; console.log(`  ours ${JSON.stringify(got)}\n  theirs ${JSON.stringify(want)}`); }
  }
}

// ---- falsification: each planted fault must cost molecules
let falsifyOk = true;
if (process.argv.includes("--falsify")) {
  const { cpSync, readFileSync: rf, writeFileSync: wf } = await import("node:fs");
  const here = new URL("../shared/", import.meta.url).pathname;
  const faults = [
    ["inchi-bns.js", "for (let i = 0; i < degree; i += 1) {",
      "for (let i0 = 0; i0 < degree; i0 += 1) { const i = i0 === 0 ? 0 : degree - i0;", "the search scans edges backwards"],
    ["inchi-restore.js", "const j = minusFirst ? jj : m - 1 - jj;", "const j = minusFirst ? m - 1 - jj : jj;",
      "mobile hydrogens handed out from the first endpoint"],
    ["inchi-order.js", "  inchiCleanUp(mol);\n", "\n", "RDKit's InchiToMol cleanUp skipped"],
    ["inchi-order.js", "if (mol.atoms[atom].hs === 1) ref.push(-1);", "if (mol.atoms[atom].hs === 1) ref.unshift(-1);",
      "the implicit hydrogen first in a chiral tag"],
  ];
  for (const [file, from, to, what] of faults) {
    const dir = mkdtempSync(join(tmpdir(), "inchi-falsify-"));
    cpSync(here, join(dir, "shared"), { recursive: true });
    const target = join(dir, "shared", "chem", file);
    const text = rf(target, "utf8");
    if (!text.includes(from)) { console.log(`falsify  cannot plant "${what}": its line moved`); falsifyOk = false; continue; }
    wf(target, text.replace(from, to));
    const m = await import(join(dir, "shared", "chem", "inchi-order.js"));
    let pass = 0;
    for (const record of dump.records) {
      if (record.error) continue;
      try {
        const mol = m.restoreInchi(record.inchi);
        const st = m.stereoOfInchi(record.inchi, mol);
        const view = m.rdkitMoleculeOf(mol, m.tagsFor(mol, st.centres), st.doubles);
        if (compare(record, describe(mol, view, m.bioemu2Names(view))).length === 0) pass += 1;
      } catch { /* a refusal is not a pass */ }
    }
    const red = pass < arms.restore.pass;
    console.log(`falsify  ${what}: ${pass}/${arms.restore.pass} still pass - ${red ? "the gate fails, as it must" : "THE GATE DID NOT NOTICE"}`);
    if (!red) falsifyOk = false;
  }
}

const ok = Object.values(arms).every((a) => a.fail.length === 0) && nativeOk && bioOk && falsifyOk;
process.exit(ok ? 0 : 1);
