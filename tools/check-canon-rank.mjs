#!/usr/bin/env node
/**
 * Does `canonicalRankAtoms` give RDKit's CanonicalRankAtoms, and does the
 * molecule it ranks have RDKit's bond types?
 *
 *     /home/ubuntu/.venv-rdkit/bin/python tools/oracle/dump_rdkit_canon_rank.py
 *     node tools/check-canon-rank.mjs [--verbose] [--native=<chem-probe>] [--dump=<json>]
 *
 * A stress set of real chemistry nobody chose: `dump_rdkit_canon_rank.py --ccd
 * <components.cif> [--sample N]` writes oracle-dumps/rdkit-canon-rank-ccd.json
 * and `--dump=` reads it.
 *
 * 🔴 THE NAMES ARE A MODEL INPUT, so the bar is EQUALITY: every rank of every
 * atom of `Chem.AddHs(Chem.MolFromSmiles(s))`, hydrogens included, over the 74
 * corpus molecules, the ones that reach what the corpus does not (CASP
 * ligands, ions, E/Z pairs, ring stereo, symmetric cages, perceived
 * aromaticity) and RDKit's own re-writings of each - because tie breaking reads
 * the ATOM ORDER, a ranking right on one writing and wrong on another is
 * wrong, and only re-writings can show it.
 *
 * 🔴 AND THE BOND TYPES, WHICH EVERY FAMILY READS. A genuine featuriser takes a
 * SMILES ligand's bond orders off RDKit's sanitised molecule, where the bond
 * between two aromatic atoms of DIFFERENT rings (an aryl-aryl link written
 * `c1ccccc1c1ccccc1`) is SINGLE and a Kekule-written ring is AROMATIC.
 * `smilesComponent`'s bond list is compared, type for type, against RDKit's.
 *
 * 🔴 AND THE WHOLE MOLECULE THE RANKS ARE COMPUTED ON - atom order, every
 * atom's neighbour order, chiral tags, ring counts, charges, bond ends, types
 * and E/Z - because a tag only moves a rank where it breaks a symmetric tie,
 * so a wrong hand on a unique atom passes the rank arm and is still wrong.
 *
 * With `--native=<binary>` the same ranks and bond types are asked of the C++
 * twin (colabfold-cuda's cpp/featurise, `chem-probe canon-rank`), which must
 * equal this port's exactly.
 */

import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { canonicalRankAtoms } from "../shared/chem/canon-rank.js";
import { rdkitView, rdkitBondOrders as smilesBondOrders } from "../shared/chem/rdkit-view.js";
import { parseSmiles } from "../shared/chem/smiles.js";
import { ELEMENT_SYMBOLS as ELEMENTS } from "../shared/af3/featurise/ccd-component.js";

const dumpArg = process.argv.find((a) => a.startsWith("--dump="));
const DUMP = dumpArg ? dumpArg.slice("--dump=".length) : "oracle-dumps/rdkit-canon-rank.json";
const verbose = process.argv.includes("--verbose");
const nativeArg = process.argv.find((a) => a.startsWith("--native="));

let dump;
try {
  dump = JSON.parse(readFileSync(DUMP, "utf8"));
} catch {
  console.error(`no ${DUMP}. Generate it with:\n`
    + "  /home/ubuntu/.venv-rdkit/bin/python tools/oracle/dump_rdkit_canon_rank.py");
  process.exit(2);
}

const TYPE = { SINGLE: 1, DOUBLE: 2, TRIPLE: 3, AROMATIC: 12 };
const TAG = { UNSPECIFIED: 0, TETRAHEDRAL_CW: 1, TETRAHEDRAL_CCW: 2 };
const STEREO = { STEREONONE: 0, STEREOZ: 2, STEREOE: 3 };

const failures = new Map();
const fail = (record, what) => {
  const key = `${record.name}#${record.variant}`;
  if (!failures.has(key)) failures.set(key, { record, what: [] });
  failures.get(key).what.push(what);
};

let molecules = 0;
let viewPass = 0;
const viewFailures = (record) => failures.get(`${record.name}#${record.variant}`)?.what.length ?? 0;
const refused = new Set();
let rankPass = 0;
let bondPass = 0;
let bondsCompared = 0;
const jsResults = [];
for (const record of dump.records) {
  if (record.error) continue;
  molecules += 1;
  let ours;
  try {
    ours = canonicalRankAtoms(record.smiles);
  } catch (error) {
    fail(record, `threw: ${error.message}`);
    refused.add(record.name);
    jsResults.push(null);
    continue;
  }
  jsResults.push({ smiles: record.smiles, ranks: ours.ranks });
  const same = ours.ranks.length === record.ranks.length
    && ours.ranks.every((r, i) => r === record.ranks[i]);
  if (same) rankPass += 1;
  else fail(record, `ranks ${JSON.stringify(ours.ranks)} against RDKit ${JSON.stringify(record.ranks)}`);

  // 🔴 AND THE MOLECULE THE RANKS ARE COMPUTED ON, asserted whole rather than
  // only read when a rank is wrong: a chiral tag decides a rank only where it
  // breaks a symmetric tie, so the wrong hand on a unique atom ranks the same -
  // and is still the wrong molecule. Atom order, every atom's neighbour ORDER,
  // its tag relative to that order, its ring count; every bond's ends, type
  // and E/Z label.
  const view = rdkitView(record.smiles);
  const seenBefore = viewFailures(record);
  if (view.atoms.length !== record.atoms.length) {
    fail(record, `RDKit's molecule has ${record.atoms.length} atoms, this one ${view.atoms.length}`);
  } else {
    view.atoms.forEach((atom, i) => {
      const theirs = record.atoms[i];
      const symbol = theirs.symbol.toUpperCase();
      if (ELEMENTS[atom.element - 1] !== symbol) fail(record, `atom ${i} element ${ELEMENTS[atom.element - 1]} against ${symbol}`);
      const nbrs = view.atomBonds[i].map((b) => (view.bonds[b].a === i ? view.bonds[b].b : view.bonds[b].a));
      if (nbrs.join(",") !== theirs.neighbours.join(",")) fail(record, `atom ${i} neighbours ${nbrs} against ${theirs.neighbours}`);
      if (TAG[theirs.tag] !== atom.tag) fail(record, `atom ${i} tag ${atom.tag} against ${theirs.tag}`);
      if (theirs.rings !== atom.rings) fail(record, `atom ${i} rings ${atom.rings} against ${theirs.rings}`);
      if (theirs.charge !== atom.charge) fail(record, `atom ${i} charge ${atom.charge} against ${theirs.charge}`);
    });
    view.bonds.forEach((bond, k) => {
      const theirs = record.bonds[k];
      if (!theirs) { fail(record, `bond ${k} is not in RDKit's molecule`); return; }
      if ((theirs.from !== bond.a || theirs.to !== bond.b)) fail(record, `bond ${k} ${bond.a}-${bond.b} against ${theirs.from}-${theirs.to}`);
      const type = bond.aromatic ? 12 : bond.type;
      const want = theirs.aromatic ? 12 : TYPE[theirs.type];
      if (type !== want) fail(record, `bond ${k} type ${type} against ${theirs.type}`);
      if ((STEREO[theirs.stereo] ?? -1) !== bond.stereo) fail(record, `bond ${k} stereo ${bond.stereo} against ${theirs.stereo}`);
    });
  }
  if (viewFailures(record) === seenBefore) viewPass += 1;

  // Bond types as the component carries them, against RDKit's heavy bonds.
  const graph = parseSmiles(record.smiles);
  const orders = smilesBondOrders(graph);
  const rdkitTypes = new Map();
  for (const bond of record.bonds) {
    const a = record.atoms[bond.from];
    const b = record.atoms[bond.to];
    rdkitTypes.set(`${Math.min(bond.from, bond.to)}-${Math.max(bond.from, bond.to)}`,
      bond.aromatic ? 4 : TYPE[bond.type]);
  }
  // Isotope-labelled hydrogens are atoms of RDKit's graph and merged here, so
  // map our heavy indices onto RDKit's by skipping them.
  const before = view.heavyCount;                        // RDKit's atoms before AddHs
  const kept = [];
  record.atoms.forEach((atom, i) => {
    if (i >= before) return;
    // a hydrogen RDKit keeps as an atom and `parseSmiles` folds into its host
    const merged = atom.symbol === "H" && atom.charge === 0 && atom.neighbours.length === 1
      && record.atoms[atom.neighbours[0]].symbol !== "H";
    if (!merged) kept.push(i);
  });
  let bondsOk = graph.atoms.length === kept.length;
  if (bondsOk) {
    graph.bonds.forEach((bond, k) => {
      bondsCompared += 1;
      const x = kept[bond.from];
      const y = kept[bond.to];
      const want = rdkitTypes.get(`${Math.min(x, y)}-${Math.max(x, y)}`);
      if (want !== orders[k]) {
        bondsOk = false;
        fail(record, `component bond ${bond.from}-${bond.to} order ${orders[k]} against RDKit ${want}`);
      }
    });
  } else {
    fail(record, `component has ${graph.atoms.length} heavy atoms against RDKit's ${kept.length}`);
  }
  if (bondsOk) bondPass += 1;
}

let nativeLine = "";
if (nativeArg) {
  const binary = nativeArg.slice("--native=".length);
  const dir = mkdtempSync(join(tmpdir(), "canon-rank-"));
  const input = join(dir, "smiles.txt");
  const list = dump.records.filter((r) => !r.error).map((r) => r.smiles);
  writeFileSync(input, list.join("\n") + "\n");
  const out = execFileSync(binary, ["canon-rank", input], { encoding: "utf8", maxBuffer: 1 << 28 });
  const lines = out.trimEnd().split("\n");
  let agree = 0;
  let bondAgree = 0;
  const records = dump.records.filter((r) => !r.error);
  records.forEach((record, k) => {
    const line = lines[k] ?? "";
    const [rankText, bondText] = line.split("\t");
    let js;
    let jsBonds;
    try {
      js = canonicalRankAtoms(record.smiles).ranks.join(",");
    } catch (error) {
      js = `error: ${error.message}`;
    }
    try {
      jsBonds = smilesBondOrders(parseSmiles(record.smiles)).join(",");
    } catch (error) {
      jsBonds = `error: ${error.message}`;
    }
    if (rankText === js) agree += 1;
    else fail(record, `native ranks ${rankText} against JS ${js}`);
    if (bondText === jsBonds) bondAgree += 1;
    else fail(record, `native bond orders ${bondText} against JS ${jsBonds}`);
  });
  nativeLine = `\nnative twin  ranks ${agree}/${records.length}, bond orders ${bondAgree}/${records.length} equal to this port`;
}

const distinct = new Set(dump.records.map((r) => r.name)).size;
// 🔴 A METAL BONDED TO A HYPERVALENT ATOM IS WHERE THIS STOPS, SAID OUT LOUD.
// RDKit's `cleanUpOrganometallics` turns such a bond DATIVE, which changes the
// bond type, the rings (a dative bond closes none) and so the ranks; it is not
// reproduced, and a dative arrow `->` in the SMILES is refused by the parser.
const NONMETALS = new Set(["H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl",
  "Ar", "As", "Se", "Br", "Kr", "Te", "I", "Xe", "At", "Rn"]);
const hasMetal = (record) => (record.atoms ?? []).some((atom) => !NONMETALS.has(atom.symbol));
const wrong = new Map();
for (const { record } of failures.values()) wrong.set(record.name, wrong.get(record.name) || hasMetal(record));
const metalWrong = [...wrong.values()].filter(Boolean).length;
console.log(`RDKit ${dump.rdkit}: ${molecules} SMILES of ${distinct} molecules`
  + ` - ${distinct - wrong.size} exact in every writing; ${wrong.size} not`
  + ` (${metalWrong} of them metal complexes, ${refused.size} with a writing the parser refuses)`);
console.log(`ranks        ${rankPass}/${molecules} equal to CanonicalRankAtoms`);
console.log(`molecule     ${viewPass}/${molecules} equal to RDKit's AddHs(MolFromSmiles) - atoms, neighbour order, tags, rings, charges, bond types, E/Z`);
console.log(`bond types   ${bondPass}/${molecules} molecules (${bondsCompared} bonds) equal to RDKit's${nativeLine}`);
if (failures.size > 0) {
  const shown = verbose ? [...failures.values()] : [...failures.values()].slice(0, 12);
  for (const { record, what } of shown) {
    console.log(`  ${record.name} #${record.variant} ${record.smiles}`);
    for (const line of what.slice(0, verbose ? 40 : 4)) console.log(`      ${line}`);
  }
  if (!verbose && failures.size > shown.length) console.log(`  ... ${failures.size - shown.length} more (--verbose)`);
  process.exit(1);
}
