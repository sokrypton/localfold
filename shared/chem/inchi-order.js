/**
 * The molecule RDKit's InChI round trip builds from a SMILES,
 *
 *     Chem.MolFromInchi(Chem.MolToInchi(Chem.MolFromSmiles(smiles)))
 *
 * without RDKit and without the InChI library - both are ORACLES here, never
 * dependencies (docs/SMILES.md). BioEmu2's featuriser (af3-any-model's port of
 * microsoft/bioemu2, bioemu2_features.py `smiles_template`) reads a SMILES
 * ligand through exactly that round trip, so a ligand's atom ORDER, elements,
 * charges, hydrogens, bonds and BioEmu2 atom names are the round trip's:
 * InChI's canonical numbering, the mobile-hydrogen tautomer InChI restores (an
 * amide comes back as an imidic acid), and its charge normalisation.
 *
 * The pieces, each a port held to its oracle:
 *   inchi-parse.js     the layers of a standard InChI
 *   inchi-restore.js   the library's structure restoration (InChI 1.07.3)
 *   inchi-bns.js       its balanced network search
 *   inchi-fixmobh.js   its NormalizeAndCompare fixes (FixMobileHRestoredStructure)
 *   inchi-protons.js   its proton balance (the /p layer)
 *   inchi-norm.js      the normalisation, which the proton balance re-runs
 *   inchi-rdkit.js     RDKit's InchiToMol and its cleanUp
 *   rdkit-view.js      RDKit's sanitisation, aromaticity and stereo perception
 *   canon-rank.js      RDKit's CanonicalRankAtoms, for the BioEmu2 names
 *
 * The C++ twin is colabfold-cuda's cpp/featurise/inchi_order.h.
 */

import { parseInchi } from "./inchi-parse.js";
import { atomsFromComponent, buildRestoreNetwork, restoreBonds, elementNumber }
  from "./inchi-restore.js";
import { restoreProtons, stereoMarks } from "./inchi-protons.js";
import { fixMobileHRestored } from "./inchi-fixmobh.js";
import { inchiCleanUp } from "./inchi-rdkit.js";
import { rdkitViewOfGraph } from "./rdkit-view.js";
import { rankMolAtoms } from "./canon-rank.js";
import { rdkitCleanUp, parseSmiles, rdkitBondOrder } from "./smiles.js";
import { ELEMENT_SYMBOLS } from "../af3/featurise/ccd-component.js";

/**
 * The InChI library's GetStructFromINCHI for a standard InChI: atoms in
 * canonical order, component after component, with bond orders, hydrogens and
 * charges restored. {atoms: [{z, charge, hs, radical}], bonds: [{a, b, type}]}
 * with the bonds as RDKit's InchiToMol adds them (each from its lower atom,
 * lower atoms first, neighbours ascending).
 */
export function restoreInchi(inchi) {
  return restoreParsed(parseInchi(inchi));
}

/**
 * The same from parseInchi's structure (inchiRoundTrip builds one without a
 * string). `trace`, when given, collects the proton balance's trace.
 */
export function restoreParsed(parsed, trace = null) {
  if (parsed.layers.i !== undefined) throw new Error("inchi-order: an isotopic layer (/i) is not ported");
  // every component restored first: the /p layer's protons are placed after,
  // across all of them (AddProtonAndIsoHBalanceToMobHStruct)
  const restored = [];
  const byRevrs = [];
  for (const comp of parsed.components) {
    const n = comp.atoms.length;
    if (n === 0) {
      // a component of hydrogens only (H2, a hydride): InChI's connection
      // table holds ONE hydrogen atom, carrying the rest as its hydrogens
      if (comp.hydrogens < 1) throw new Error("inchi-order: an empty component");
      restored.push([{
        z: 1, valence: 0, neighbor: [], bondType: [], chemBondsValence: 0,
        numH: comp.hydrogens - 1, endpoint: 0, charge: comp.charge, radical: 0,
      }]);
      byRevrs.push(0);
      continue;
    }
    if (n === 1) {
      restored.push([{
        z: elementNumber(comp.atoms[0]), valence: 0, neighbor: [], bondType: [], chemBondsValence: 0,
        numH: comp.fixedH[0], endpoint: 0, charge: comp.charge, radical: 0,
      }]);
      byRevrs.push(0);
      continue;
    }
    const at = atomsFromComponent(comp);
    const built = buildRestoreNetwork(at, comp.groups, comp.charge);
    restoreBonds(built, at);
    // NormalizeAndCompare: the restored component re-InChIfied and compared
    const fixed = fixMobileHRestored(comp, at, built, stereoMarks(comp).sbParity);
    // a component's charge the network could not place (it is left as a
    // radical) is what MoveRadToAtomsAddCharges moves onto atoms: not ported
    let placed = 0;
    for (const a of fixed.at2) placed += a.charge;
    if (placed !== comp.charge - fixed.byRevrs) {
      throw new Error("inchi-order: a charge the restoration leaves as a radical (MoveRadToAtomsAddCharges) is not ported");
    }
    restored.push(fixed.at2);
    byRevrs.push(fixed.byRevrs);
  }
  const bareProtons = restoreProtons(parsed, restored, byRevrs, trace);
  const atoms = [];
  const bonds = [];
  const pendingH = [];
  parsed.components.forEach((comp, c) => {
    const out = restored[c];
    const offset = atoms.length;
    const n = out.length;
    for (let i = 0; i < n; i += 1) {
      atoms.push({ z: out[i].z, charge: out[i].charge, hs: out[i].numH, radical: out[i].radical });
    }
    if (n === 1) return;
    for (let i = 0; i < n; i += 1) {
      out[i].neighbor.forEach((j, k) => {
        if (j > i) bonds.push({ a: offset + i, b: offset + j, type: out[i].bondType[k] });
      });
    }
    // 🔴 A STEREO DOUBLE BOND'S END WITH NO OTHER HEAVY NEIGHBOUR (=N-H) is
    // given its hydrogen as an atom, which RDKit's removeHs keeps because it
    // is the only thing that says which side is which
    for (const sb of comp.stereoBonds) {
      if (sb.parity !== "+" && sb.parity !== "-") continue;
      for (const [end, partner] of [[sb.a, sb.b], [sb.b, sb.a]]) {
        if (out[end].neighbor.some((x) => x !== partner) || !atoms[offset + end].hs) continue;
        pendingH.push(offset + end);
      }
    }
  });
  // MakeProtonComponent: an InChI of bare protons (InChI=1S/p+1) restores as H+ atoms
  for (let i = 0; i < bareProtons; i += 1) atoms.push({ z: 1, charge: 1, hs: 0, radical: 0 });
  pendingH.sort((x, y) => x - y);
  for (const end of pendingH) {
    atoms[end].hs -= 1;
    atoms.push({ z: 1, charge: 0, hs: 0, radical: 0 });
    bonds.push({ a: end, b: atoms.length - 1, type: 1 });
  }
  if (pendingH.length) bonds.sort((x, y) => x.a - y.a || x.b - y.b);
  return { atoms, bonds };
}

/** RDKit's molecule after InchiToMol's cleanUp and sanitisation, as an rdkitView. */
export function rdkitMoleculeOf(mol, tags = null, doubles = []) {
  inchiCleanUp(mol);
  const graph = {
    atoms: mol.atoms.map((a) => ({
      symbol: ELEMENT_SYMBOLS[a.z - 1].toUpperCase(), element: a.z, aromatic: false,
      charge: a.charge, isotope: 0, hydrogens: a.hs, chirality: null, mapClass: 0, bracket: true,
    })),
    bonds: mol.bonds.map((b) => ({ from: b.a, to: b.b, order: b.type, direction: null, ring: false })),
    writtenNeighbours: mol.atoms.map(() => []),
    components: fragmentLabels(mol.atoms.length, mol.bonds),
  };
  rdkitCleanUp(graph.atoms, graph.bonds, graph.writtenNeighbours);
  setDirections(graph, doubles.filter((d) => !d.any));
  const view = rdkitViewOfGraph(graph, tags);
  // an undefined ('?') double bond: InchiToMol's STEREOANY, which no perception clears
  for (const d of doubles) {
    if (!d.any) continue;
    const k = graph.bonds.findIndex((b) => (b.from === d.a && b.to === d.b) || (b.from === d.b && b.to === d.a));
    if (k >= 0) view.bonds[view.rdOf[k]].stereo = 1;
  }
  return view;
}

/** BioEmu2's names: element + counter, visiting atoms in CanonicalRankAtoms' rank VALUES as indices. */
export function bioemu2Names(view) {
  const ranks = rankMolAtoms(view);
  const names = new Array(view.atoms.length).fill(null);
  const counter = new Map();
  for (const idx of ranks) {
    const el = ELEMENT_SYMBOLS[view.atoms[idx].element - 1].toUpperCase();
    counter.set(el, (counter.get(el) ?? 0) + 1);
    names[idx] = `${el}${counter.get(el)}`;
  }
  // RemoveAllHs: every hydrogen goes, a kept stereo [H] included
  return names.slice(0, view.heavyCount).filter((_, i) => view.atoms[i].element !== 1);
}

/**
 * The InChI's stereo as RDKit's tags and double-bond marks on the restored
 * molecule. A tetrahedral parity is '+' when the neighbours' canonical numbers
 * increase CLOCKWISE seen from the hydrogen (or the lowest-numbered neighbour),
 * /m1 says the structure is the inverse of /t; RDKit's CHI_CW means the
 * neighbours after the first, in its bond order with an implicit hydrogen
 * last, run clockwise seen from the first. A double-bond parity is '-' when
 * the higher-numbered neighbours of its two ends are on the same side.
 */
export function stereoOfInchi(inchi, mol) {
  void mol;
  return stereoOfParsed(parseInchi(inchi));
}

export function stereoOfParsed(parsed) {
  const centres = [];
  const doubles = [];
  let offset = 0;
  for (const comp of parsed.components) {
    for (const c of comp.stereoCentres) {
      if (c.parity !== "+" && c.parity !== "-") continue;
      let plus = c.parity === "+";
      if (comp.inverted) plus = !plus;
      centres.push({ atom: offset + c.atom, plus });
    }
    for (const b of comp.stereoBonds) {
      if (b.parity === "?") { doubles.push({ a: offset + b.a, b: offset + b.b, any: true }); continue; }
      if (b.parity !== "+" && b.parity !== "-") continue;
      doubles.push({ a: offset + b.a, b: offset + b.b, cis: b.parity === "-" });
    }
    offset += comp.atoms.length;
  }
  return { centres, doubles };
}

const permutationParity = (from, to) => {
  const p = to.map((x) => from.indexOf(x));
  let parity = 0;
  const seen = new Array(p.length).fill(false);
  for (let i = 0; i < p.length; i += 1) {
    if (seen[i]) continue;
    let len = 0;
    for (let j = i; !seen[j]; j = p[j]) { seen[j] = true; len += 1; }
    parity ^= (len - 1) & 1;
  }
  return parity;
};

/** RDKit tags (CHI_CW 1, CHI_CCW 2) for the centres; neighbour order = RDKit's around each atom. */
export function tagsFor(mol, centres) {
  const n = mol.atoms.length;
  const around = Array.from({ length: n }, () => []);
  mol.bonds.forEach((b) => { around[b.a].push(b.b); around[b.b].push(b.a); });
  const tags = new Array(n).fill(0);
  for (const { atom, plus } of centres) {
    const ref = around[atom].slice();
    if (mol.atoms[atom].hs === 1) ref.push(-1);       // the implicit H, last in RDKit, lowest in InChI
    const sorted = ref.slice().sort((x, y) => x - y);
    let odd = permutationParity(sorted, ref);
    // InchiToMol: a three-coordinate centre without a hydrogen (S, P, N+)
    // takes one more swap
    if (around[atom].length === 3 && mol.atoms[atom].hs === 0) odd ^= 1;
    const cw = plus !== (odd === 1);
    tags[atom] = cw ? 1 : 2;
  }
  return tags;
}

/**
 * Bond directions ('/' '\\' relative to each bond's first atom) that make
 * every stereo double bond cis or trans in its higher-numbered neighbours,
 * the way a SMILES writes them; RDKit's legacy perception then labels the
 * bond E or Z by CIP, as it does after InchiToMol's assignBondDirs.
 */
function setDirections(graph, doubles) {
  const bondOf = new Map();
  graph.bonds.forEach((b, k) => { bondOf.set(`${Math.min(b.from, b.to)}-${Math.max(b.from, b.to)}`, k); });
  const key = (x, y) => `${Math.min(x, y)}-${Math.max(x, y)}`;
  const around = graph.atoms.map(() => []);
  graph.bonds.forEach((b) => { around[b.from].push(b.to); around[b.to].push(b.from); });
  const flip = (d) => (d === "/" ? "\\" : "/");
  const going = (x, y) => {   // direction of the bond read x -> y, or null
    const b = graph.bonds[bondOf.get(key(x, y))];
    if (b.direction === null) return null;
    return b.from === x ? b.direction : flip(b.direction);
  };
  const setGoing = (x, y, d) => {
    const b = graph.bonds[bondOf.get(key(x, y))];
    b.direction = b.from === x ? d : flip(d);
  };
  // 🔴 A POLYENE IN CHAIN ORDER: two of its bonds marked independently can leave the one between them no choice, and
  // retinoic acid was refused - so the next bond taken is one an already-marked bond reaches (colabfold-cpp 0a3b1f4)
  const todo = [...doubles];
  while (todo.length > 0) {
    let next = todo.findIndex((e) => [e.a, e.b].some((end) => around[end].some((x) => going(end, x) !== null)));
    if (next < 0) next = 0;
    const { a, b, cis } = todo.splice(next, 1)[0];
    const sideA = around[a].filter((x) => x !== b);
    const sideB = around[b].filter((x) => x !== a);
    if (!sideA.length || !sideB.length) continue;
    const la = Math.max(...sideA);
    const rb = Math.max(...sideB);
    // read each side through a bond that already carries a direction (a
    // conjugated neighbour set it) if there is one; the other neighbour on a
    // side is trans to the higher-numbered one, so the relation flips
    const refA = sideA.find((x) => going(x, a) !== null) ?? la;
    const refB = sideB.find((x) => going(b, x) !== null) ?? rb;
    const want = cis !== ((refA !== la) !== (refB !== rb));   // cis between refA and refB
    const da = going(refA, a);
    const db = going(b, refB);
    if (da === null && db === null) { setGoing(refA, a, "/"); setGoing(b, refB, want ? "\\" : "/"); }
    else if (da !== null && db === null) setGoing(b, refB, want ? flip(da) : da);
    else if (da === null) setGoing(refA, a, want ? flip(db) : db);
    else if ((da === db) === want) throw new Error("inchi-order: conflicting double-bond directions");
    // each end's other bond too, which may be the one that leads to the next double bond
    for (const x of sideA) if (going(x, a) === null) setGoing(x, a, flip(going(refA, a)));
    for (const x of sideB) if (going(b, x) === null) setGoing(b, x, flip(going(b, refB)));
  }
}

/**
 * The molecule RDKit's MolToInchi hands the InChI library for a SMILES: its
 * atoms in RDKit's order with charge, isotope and hydrogens - as -1 ("let
 * InChI count them") for C N O F Cl Br I and as RDKit's total for every
 * other element - and every bond once, Kekule, in RDKit's bond order with
 * the lower atom first; plus the view RDKit's own molecule makes (tags,
 * E/Z), which the stereo layers are read from.
 */
export function inchiInput(smiles) {
  const graph = parseSmiles(smiles, { rdkitHydrogens: true });
  const view = rdkitViewOfGraph(graph);
  const LET_INCHI_COUNT = new Set([6, 7, 8, 9, 17, 35, 53]);
  const atoms = graph.atoms.map((a, i) => ({
    z: a.element, charge: a.charge, isotope: a.isotope ?? 0,
    // RDKit hands over its own count where it sees a radical (a bracket atom
    // short of its valence, `[O]`): MolToInchi's getNumRadicalElectrons branch
    implicitH: LET_INCHI_COUNT.has(a.element) && !hasRadical(graph, i) ? -1 : (a.hydrogens ?? 0),
    radical: 0,
  }));
  const bonds = rdkitBondOrder(graph.bonds).map((k) => {
    const b = graph.bonds[k];
    const rdFrom = b.ring && !b.fromOpener ? b.to : b.from;
    const rdTo = b.ring && !b.fromOpener ? b.from : b.to;
    return { a: Math.min(rdFrom, rdTo), b: Math.max(rdFrom, rdTo), order: Math.round(b.order),
      begin: rdFrom };
  });
  reverseCleanUp(atoms, bonds);
  return { atoms, bonds, graph, view };
}

/**
 * MolToInchi's rCleanUp: RDKit's perchlorate [O-][Cl+3]([O-])([O-])O goes
 * back to OCl(=O)(=O)=O before the library sees it - every O but the one
 * neutral one double-bonded and neutral, the Cl neutral.
 */
function reverseCleanUp(atoms, bonds) {
  atoms.forEach((cl, i) => {
    if (cl.z !== 17 || cl.charge !== 3) return;
    const around = bonds.filter((b) => b.a === i || b.b === i);
    const os = around.map((b) => (b.a === i ? b.b : b.a));
    if (os.length !== 4 || os.some((o) => atoms[o].z !== 8)) return;
    const neutral = os.filter((o) => atoms[o].charge === 0);
    if (neutral.length > 1) return;
    if (neutral.length === 0) throw new Error("inchi-order: a perchlorate with no neutral oxygen is not ported");
    around.forEach((b, k) => {
      if (os[k] === neutral[0]) return;
      b.order = 2;
      atoms[os[k]].charge = 0;
    });
    cl.charge = 0;
  });
}

/** Each atom's fragment label (smiles.js fragmentsOf): ring perception counts fragments off it. */
function fragmentLabels(n, bonds) {
  const label = new Array(n).fill(-1);
  const around = Array.from({ length: n }, () => []);
  for (const b of bonds) { around[b.a].push(b.b); around[b.b].push(b.a); }
  let next = 0;
  for (let i = 0; i < n; i += 1) {
    if (label[i] >= 0) continue;
    label[i] = next;
    const stack = [i];
    while (stack.length) {
      const u = stack.pop();
      for (const w of around[u]) if (label[w] < 0) { label[w] = next; stack.push(w); }
    }
    next += 1;
  }
  return label;
}

/**
 * RDKit's assignRadicals, for the case MolToInchi reads: a bracket atom of
 * C N O F Cl Br I whose valence (bond orders + hydrogens) falls short of the
 * default valence of its isoelectronic neutral element carries radicals.
 */
function hasRadical(graph, i) {
  const a = graph.atoms[i];
  if (!a.bracket) return false;
  const DEFAULT = { 5: 3, 6: 4, 7: 3, 8: 2, 9: 1, 16: 2, 17: 1, 35: 1, 53: 1, 15: 3, 14: 4 };
  const dv = DEFAULT[a.element - a.charge];
  if (dv === undefined) return false;
  let valence = a.hydrogens ?? 0;
  for (const b of graph.bonds) if (b.from === i || b.to === i) valence += Math.round(b.order);
  return valence < dv;
}
