/**
 * A SMILES as RDKit reads it: `Chem.AddHs(Chem.MolFromSmiles(smiles))`.
 *
 * 🔴 THIS IS NOT RDKIT AND DOES NOT LOAD IT. RDKit is an ORACLE here
 * (docs/SMILES.md); this file re-derives the four things RDKit's molecule
 * carries that `parseSmiles` does not, because `canon-rank.js` reads them:
 *
 *   aromaticity   RDKit PERCEIVES it on the Kekule structure (its default
 *                 model, Aromaticity.cpp) - `C1=CC=CC=C1` is aromatic and the
 *                 aryl-aryl bond of `c1ccccc1c1ccccc1` is SINGLE, however
 *                 either was written.
 *   chiral tags   relative to RDKit's own bond order (chain bonds as created,
 *                 every ring closure after them, the added hydrogens last),
 *                 and only where RDKit's legacy stereo perception (Chirality.cpp,
 *                 `legacyStereoPerception` with cleanIt) KEEPS them: a tag on
 *                 an atom that is not a stereocentre is removed.
 *   bond stereo   STEREOE / STEREOZ as that same perception labels a double
 *                 bond, from the `/` `\\` marks and RDKit's legacy CIP ranks.
 *   ring counts   how many of RDKit's rings (its symmetrised SSSR, which
 *                 `smallestRings` already reproduces) hold each atom.
 *
 * Then AddHs: every heavy atom's hydrogens appended as atoms, heavy atom by
 * heavy atom, each bonded last in its heavy atom's list.
 *
 * 🔴 AND NOT ITS PROPERTIES: AddHs clears the computed ones, so
 * `_ringStereoAtoms` and `_CIPCode` are gone by the time CanonicalRankAtoms
 * runs - measured, `HasProp('_ringStereoAtoms')` is false on every atom of
 * `Chem.AddHs(...)` - and the ring-stereo branches of the ranking never fire.
 * Ring stereo still decides which TAGS survive, so it is computed here and
 * then forgotten, as RDKit does.
 *
 * The C++ twin is colabfold-cuda's cpp/featurise/canon_rank.h, line for line.
 */

import { parseSmiles, adjacency, rdkitBondOrder } from "./smiles.js";
import { smallestRings } from "./rings.js";
import { writtenNeighbourOrder } from "./stereo.js";

// RDKit's periodic table (atomic_data.cpp), by atomic number 0..118, read
// from RDKit 2026.03.6's own `GetPeriodicTable()`.
const DEFAULT_VALENCE = [-1, 1, 0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2,
  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, 4, 3, 2, 1, 0, 1, 2, -1, -1, -1, -1, -1,
  -1, -1, -1, -1, -1, 3, 2, 3, 2, 1, 0, 1, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 3, 2, 1, 0, 1, 2, -1,
  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
  -1, -1, -1, -1, -1, -1, -1];
const OUTER_ELECTRONS = [0, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2,
  3, 4, 5, 6, 7, 8, 9, 10, 11, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
  2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 4, 5,
  6, 7, 8, 9, 10, 11, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
  13, 14, 15, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2];
const COMMON_ISOTOPE = [0, 1, 4, 7, 9, 11, 12, 14, 16, 19, 20, 23, 24, 27, 28, 31, 32,
  35, 40, 39, 40, 45, 48, 51, 52, 55, 56, 59, 58, 63, 64, 69, 74, 75, 80, 79, 84, 85,
  88, 89, 90, 93, 98, 97, 102, 103, 106, 107, 114, 115, 120, 121, 130, 127, 132, 133,
  138, 139, 140, 141, 142, 145, 152, 153, 158, 159, 164, 165, 166, 169, 174, 175, 180,
  181, 184, 187, 192, 193, 195, 197, 202, 205, 208, 209, 209, 210, 222, 223, 226, 227,
  232, 231, 238, 236, 238, 241, 243, 247, 249, 252, 257, 258, 259, 262, 267, 268, 271,
  270, 269, 278, 281, 281, 285, 284, 289, 288, 293, 292, 294];

const at = (table, z) => (z >= 0 && z < table.length ? table[z] : -1);

/** RDKit's Bond::BondType and Bond::BondStereo values, as the ranking compares them. */
export const SINGLE = 1;
export const DOUBLE = 2;
export const TRIPLE = 3;
export const AROMATIC = 12;
export const STEREONONE = 0;
export const STEREOZ = 2;
export const STEREOE = 3;
/** RDKit's Atom::ChiralType. */
export const CHI_UNSPECIFIED = 0;
export const CHI_CW = 1;
export const CHI_CCW = 2;

/** RDKit's countSwapsToInterconvert(ref, probe) (RDGeneral/utils.h). */
export function countSwaps(ref, probeIn) {
  const probe = probeIn.slice();
  let swaps = 0;
  for (let i = 0; i < ref.length; i += 1) {
    if (probe[i] !== ref[i]) {
      let j = i;
      while (j < probe.length && probe[j] !== ref[i]) j += 1;
      if (j === probe.length) throw new Error("countSwaps: could not find probe element");
      const t = probe[i]; probe[i] = probe[j]; probe[j] = t;
      swaps += 1;
    }
  }
  return swaps;
}

/**
 * The graph re-ordered and annotated as RDKit's sanitised molecule, before its
 * stereo perception: RDKit's bond order, its ring information and its
 * perceived aromaticity.
 */
function rdkitMolecule(graph) {
  const n = graph.atoms.length;
  // ---- RDKit's bond order (see `rdkitBondOrder`).
  const rdOrder = rdkitBondOrder(graph.bonds);   // RDKit index -> ours
  const rdOf = new Array(graph.bonds.length);
  rdOrder.forEach((ours, rd) => { rdOf[ours] = rd; });

  const bonds = rdOrder.map((ours) => {
    const bond = graph.bonds[ours];
    return {
      ours,
      a: bond.ring && !bond.fromOpener ? bond.to : bond.from,   // RDKit's begin atom
      b: bond.ring && !bond.fromOpener ? bond.from : bond.to,
      order: bond.order,                            // the Kekule order
      type: bond.order === 1 ? SINGLE : bond.order === 2 ? DOUBLE
        : bond.order === 3 ? TRIPLE : 0,
      aromatic: false,
      stereo: STEREONONE,
    };
  });
  const atomBonds = Array.from({ length: n }, () => []);
  bonds.forEach((bond, index) => { atomBonds[bond.a].push(index); atomBonds[bond.b].push(index); });
  const other = (bondIndex, atom) => (bonds[bondIndex].a === atom
    ? bonds[bondIndex].b : bonds[bondIndex].a);

  const atoms = graph.atoms.map((atom) => ({
    element: atom.element,
    isotope: atom.isotope,
    charge: atom.charge,
    map: atom.mapClass,
    hs: atom.hydrogens ?? 0,
    explicitHs: atom.bracket ? (atom.hydrogens ?? 0) : 0,
    tag: CHI_UNSPECIFIED,
    aromatic: false,
    rings: 0,
  }));

  // ---- Ring information: RDKit's symmetrised SSSR.
  const rings = smallestRings(graph);
  const bondKey = (x, y) => (x < y ? `${x}-${y}` : `${y}-${x}`);
  const bondByPair = new Map();
  bonds.forEach((bond, index) => bondByPair.set(bondKey(bond.a, bond.b), index));
  const bondRings = rings.map((ring) => ring.map((atom, k) =>
    bondByPair.get(bondKey(atom, ring[(k + 1) % ring.length]))));
  const bondRingCount = new Array(bonds.length).fill(0);
  const bondMinRing = new Array(bonds.length).fill(0);
  rings.forEach((ring, r) => {
    for (const atom of ring) atoms[atom].rings += 1;
    for (const bond of bondRings[r]) {
      bondRingCount[bond] += 1;
      if (bondMinRing[bond] === 0 || ring.length < bondMinRing[bond]) bondMinRing[bond] = ring.length;
    }
  });
  const inRingOfSize = (atom, size) => rings.some((ring) => ring.length === size && ring.includes(atom));

  perceiveAromaticity(atoms, bonds, atomBonds, other, rings, bondRings, bondRingCount);
  return { atoms, bonds, atomBonds, other, rings, bondRings, bondRingCount, bondMinRing,
    inRingOfSize, rdOf };
}

/**
 * Each bond of a parsed SMILES as RDKit types it after sanitisation: 4 where
 * RDKit's aromaticity model makes it AROMATIC, else its Kekule order. The
 * bond between two aromatic atoms of different rings is SINGLE however it was
 * written, and a Kekule-written aromatic ring is AROMATIC - which is what a
 * genuine featuriser reads off `Chem.MolFromSmiles`.
 */
export function rdkitBondOrders(graph) {
  const { bonds, rdOf } = rdkitMolecule(graph);
  return graph.bonds.map((bond, k) => {
    const rd = bonds[rdOf[k]];
    return rd.type === AROMATIC ? 4 : Math.round(bond.order);
  });
}

/**
 * RDKit's molecule for a SMILES, with hydrogens added.
 *
 * @returns {{atoms: object[], bonds: object[], atomBonds: number[][],
 *            heavyCount: number}}
 *   atoms[i] = {element, isotope, charge, map, tag, aromatic, rings}; the
 *   heavy atoms (and isotope-labelled hydrogens, which RDKit keeps) in SMILES
 *   order, then the added hydrogens. bonds[k] = {a, b, type, aromatic,
 *   stereo} in RDKit's bond order. atomBonds[i] = bond indices in RDKit's
 *   order around atom i.
 */
export function rdkitView(smiles) {
  return rdkitViewOfGraph(parseSmiles(smiles, { rdkitHydrogens: true }));
}

/**
 * The same, for a molecule that did not come from a SMILES: `graph` has
 * parseSmiles's shape (atoms {element, isotope, charge, mapClass, hydrogens,
 * bracket, chirality}, bonds {from, to, order, ring, direction} in RDKit's
 * bond order, writtenNeighbours) and `presetTags`, when given, are RDKit's
 * chiral tags per heavy atom (CHI_*) in place of tags read off `@`/`@@` - the
 * legacy stereo perception then keeps or removes them as it does a SMILES's.
 * shared/chem/inchi-order.js builds the InChI round trip's molecule this way.
 */
export function rdkitViewOfGraph(graph, presetTags = null) {
  const n = graph.atoms.length;
  const lists = adjacency(graph);
  const molecule = rdkitMolecule(graph);
  const { atoms, bonds, atomBonds, other, rings, bondRings, bondRingCount, bondMinRing,
    inRingOfSize, rdOf } = molecule;

  // ---- Chiral tags relative to RDKit's bond order. RDKit puts an implicit
  // hydrogen LAST, and AddHs appends its explicit one last, so one tag serves
  // the molecule before and after. The written order with the hydrogen in its
  // OpenSMILES place, against that, is RDKit's own GetBondOrdering - its
  // ring closures at the atom's place, its implicit hydrogen absent, which
  // moves it last at the same parity.
  if (presetTags) presetTags.forEach((tag, index) => { atoms[index].tag = tag; });
  else graph.atoms.forEach((atom, index) => {
    if (atom.chirality !== "@" && atom.chirality !== "@@") return;
    const written = writtenNeighbourOrder(graph, lists, index);
    if (written === null) return;
    const hydrogens = written.filter((entry) => entry === "H").length;
    if (hydrogens !== atoms[index].hs || hydrogens > 1) return;
    const ref = atomBonds[index].map((bond) => other(bond, index));
    if (hydrogens === 1) ref.push("H");
    if (ref.length !== written.length || ref.length < 3) return;
    let swaps = countSwaps(ref, written);
    // 🔴 AND RDKit'S OWN QUIRK, chiralAtomNeedsTagInversion (Canon.cpp): a
    // centre of degree three with no fourth valence (no hydrogen in its
    // bracket), ONE ring-closure digit and no multiple bond takes an extra
    // swap - "F[C@]1CCO1 needs to remain @ just as it does in F[C@](Cl)CCO1".
    // It is not geometry, it is what RDKit's tag MEANS, and a bridgehead
    // amine (`[N@]2`) or a sulfonium (`[S@+]2`) reads the other hand without
    // it. (Its other half, a first atom with one bracket H, is the "H" placed
    // first above.)
    const entries = graph.writtenNeighbours[index];
    const degree = entries.filter((e) => typeof e === "number" || e === "H").length;
    const merged = entries.filter((e) => e === "H").length;
    const bracketHs = (atom.hydrogens ?? 0) - merged;
    const closures = entries.filter((e) => typeof e === "number" && graph.bonds[e].ring).length;
    const unsaturated = entries.some((e) => typeof e === "number"
      && (graph.bonds[e].order > 1 || graph.bonds[e].aromatic));
    if (degree === 3 && bracketHs !== 1 && closures === 1 && !unsaturated) swaps += 1;
    let tag = atom.chirality === "@" ? CHI_CCW : CHI_CW;
    if (swaps % 2) tag = tag === CHI_CCW ? CHI_CW : CHI_CCW;
    atoms[index].tag = tag;
  });

  legacyStereoPerception({
    graph, atoms, bonds, atomBonds, other, rings, bondRings, bondRingCount,
    bondMinRing, inRingOfSize,
  });

  // ---- AddHs.
  const all = atoms.map((atom) => ({ ...atom }));
  for (let i = 0; i < n; i += 1) {
    for (let k = 0; k < atoms[i].hs; k += 1) {
      const h = all.length;
      all.push({ element: 1, isotope: 0, charge: 0, map: 0, hs: 0, explicitHs: 0,
                 tag: CHI_UNSPECIFIED, aromatic: false, rings: 0 });
      atomBonds.push([]);
      bonds.push({ ours: -1, a: i, b: h, order: 1, type: SINGLE, aromatic: false,
                   stereo: STEREONONE });
      atomBonds[i].push(bonds.length - 1);
      atomBonds[h].push(bonds.length - 1);
    }
  }
  for (const atom of all) atom.hs = 0;
  return { atoms: all, bonds, atomBonds, heavyCount: n, rdOf };
}

// ------------------------------------------------------------ Aromaticity.cpp

const VACANT = 0;
const ONE = 1;
const TWO = 2;
const ONE_OR_TWO = 3;
const ANY = 4;
const NONE = 5;

function moreElectroNegative(z1, z2) {
  const ne1 = at(OUTER_ELECTRONS, z1);
  const ne2 = at(OUTER_ELECTRONS, z2);
  if (ne1 > ne2) return true;
  if (ne1 === ne2 && z1 < z2) return true;
  return false;
}

function perceiveAromaticity(atoms, bonds, atomBonds, other, rings, bondRings, bondRingCount) {
  const degree = (i) => atomBonds[i].length;
  const sumOrders = (i) => atomBonds[i].reduce((total, b) => total + bonds[b].order, 0);
  const explicitValence = (i) => sumOrders(i) + atoms[i].explicitHs;

  const incidentNonCyclicMultiple = (i) => {
    for (const b of atomBonds[i]) {
      if (bondRingCount[b] === 0 && bonds[b].order >= 2) return other(b, i);
    }
    return -1;
  };
  const incidentCyclicMultiple = (i) =>
    atomBonds[i].some((b) => bondRingCount[b] > 0 && bonds[b].order >= 2);
  const incidentMultiple = (i) => sumOrders(i) !== degree(i);

  const countAtomElec = (i) => {
    const z = atoms[i].element;
    const dv = at(DEFAULT_VALENCE, z);
    if (dv <= 1) return -1;
    const deg = degree(i) + atoms[i].hs;
    if (deg > 3) return -1;
    let nlp = at(OUTER_ELECTRONS, z) - dv;
    nlp = Math.max(nlp - atoms[i].charge, 0);
    let res = (dv - deg) + nlp;
    if (res > 1) {
      const unsaturations = explicitValence(i) - degree(i);
      if (unsaturations > 1) res = 1;
    }
    return res;
  };

  const donorType = (i) => {
    let nelec = countAtomElec(i);
    if (nelec < 0) return NONE;
    if (nelec === 0) {
      if (incidentNonCyclicMultiple(i) >= 0) return VACANT;
      if (incidentCyclicMultiple(i)) return ONE;
      return NONE;
    }
    if (nelec === 1) {
      const who = incidentNonCyclicMultiple(i);
      if (who >= 0) {
        return moreElectroNegative(atoms[who].element, atoms[i].element) ? VACANT : ONE;
      }
      if (incidentMultiple(i)) return ONE;
      if (atoms[i].charge === 1) return VACANT;
      return NONE;
    }
    const who = incidentNonCyclicMultiple(i);
    if (who >= 0 && moreElectroNegative(atoms[who].element, atoms[i].element)) nelec -= 1;
    return nelec % 2 === 1 ? ONE : TWO;
  };

  const candidate = (i, edon) => {
    const z = atoms[i].element;
    if (z > 18 && z !== 34 && z !== 52) return false;
    if (edon === NONE) return false;
    const dv = at(DEFAULT_VALENCE, z);
    const totalValence = sumOrders(i) + atoms[i].hs;
    if (dv > 0 && totalValence > at(DEFAULT_VALENCE, z - atoms[i].charge)) return false;
    const unsaturations = explicitValence(i) - degree(i);
    if (unsaturations > 1) {
      let multiple = 0;
      for (const b of atomBonds[i]) {
        if (bonds[b].type === DOUBLE || bonds[b].type === TRIPLE) multiple += 1;
        if (multiple > 1) break;
      }
      if (multiple > 1) return false;
    }
    return true;
  };

  const natoms = atoms.length;
  const acands = new Array(natoms).fill(false);
  const aseen = new Array(natoms).fill(false);
  const edon = new Array(natoms).fill(NONE);
  const cRings = [];
  const cBondRings = [];
  rings.forEach((ring, r) => {
    let allAromatic = true;
    for (const i of ring) {
      if (aseen[i]) {
        if (!acands[i]) allAromatic = false;
        continue;
      }
      aseen[i] = true;
      let type = donorType(i);
      // the macrocycle fix: an ether O or S in a ring of nine or more is a bridge
      if (type === TWO && ring.length >= 9) {
        const z = atoms[i].element;
        if ((z === 8 || z === 16) && degree(i) === 2 && atoms[i].charge === 0
          && !atomBonds[i].some((b) => bonds[b].type === DOUBLE || bonds[b].type === TRIPLE)) {
          type = NONE;
        }
      }
      edon[i] = type;
      acands[i] = candidate(i, type);
      if (!acands[i]) allAromatic = false;
    }
    if (allAromatic) { cRings.push(ring); cBondRings.push(bondRings[r]); }
  });

  // makeRingNeighborMap(brings, 24, 1): neighbours share exactly one bond.
  const neighMap = cBondRings.map(() => []);
  for (let i = 0; i < cBondRings.length; i += 1) {
    if (cBondRings[i].length > 24) continue;
    for (let j = i + 1; j < cBondRings.length; j += 1) {
      if (cBondRings[j].length > 24) continue;
      const shared = cBondRings[i].filter((b) => cBondRings[j].includes(b)).length;
      if (shared > 0 && shared <= 1) { neighMap[i].push(j); neighMap[j].push(i); }
    }
  }
  const pickFused = (curr, res, done) => {
    done[curr] = true;
    res.push(curr);
    for (const neigh of neighMap[curr]) if (!done[neigh]) pickFused(neigh, res, done);
  };
  const checkFused = (rids) => {
    const done = new Array(neighMap.length).fill(false);
    for (let r = 0; r < neighMap.length; r += 1) if (!rids.includes(r)) done[r] = true;
    const fused = [];
    pickFused(rids[0], fused, done);
    return fused.length === rids.length;
  };

  const applyHuckel = (ring) => {
    let rlw = 0;
    let rup = 0;
    let anyCount = 0;
    for (const i of ring) {
      const type = edon[i];
      if (type === ANY) { anyCount += 1; if (anyCount > 1) return false; }
      let lw = 0;
      let up = 0;
      if (type === ANY || type === ONE_OR_TWO) { lw = 1; up = 2; }
      else if (type === ONE) { lw = 1; up = 1; }
      else if (type === TWO) { lw = 2; up = 2; }
      rlw += lw;
      rup += up;
    }
    if (rup >= 6) {
      for (let rie = rlw; rie <= rup; rie += 1) if ((rie - 2) % 4 === 0) return true;
      return false;
    }
    return rup === 2;
  };

  const markAromatic = (ringIds, doneBonds) => {
    const count = new Map();
    for (const r of ringIds) for (const b of cBondRings[r]) count.set(b, (count.get(b) ?? 0) + 1);
    for (const [b, c] of count) {
      if (c !== 1) continue;
      bonds[b].aromatic = true;
      if (bonds[b].type === SINGLE || bonds[b].type === DOUBLE) {
        bonds[b].type = AROMATIC;
        atoms[bonds[b].a].aromatic = true;
        atoms[bonds[b].b].aromatic = true;
      }
      doneBonds.add(b);
    }
  };

  const nextCombination = (comb, tot) => {
    const nelem = comb.length;
    let celem = nelem - 1;
    while (comb[celem] === tot - nelem + celem) {
      celem -= 1;
      if (celem < 0) return -1;
    }
    comb[celem] += 1;
    for (let i = celem + 1; i < nelem; i += 1) comb[i] = comb[i - 1] + 1;
    return celem;
  };

  const applyHuckelToFused = (fused) => {
    const nrings = fused.length;
    const fusedBonds = new Set();
    for (const r of fused) for (const b of cBondRings[r]) fusedBonds.add(b);
    const nRingBonds = fusedBonds.size;
    const doneBonds = new Set();
    let pos = -1;
    let curSize = 0;
    let comb = [];
    for (;;) {
      if (pos === -1) {
        curSize += 1;
        if (curSize > Math.min(nrings, 6) || doneBonds.size >= nRingBonds) break;
        comb = Array.from({ length: curSize }, (_, k) => k);
        pos = 0;
      } else {
        pos = nextCombination(comb, nrings);
      }
      if (pos === -1) continue;
      const curRs = comb.map((k) => fused[k]);
      if (neighMap.length > 0 && !checkFused(curRs)) continue;
      const inSystem = new Array(natoms).fill(0);
      for (const r of curRs) for (const i of cRings[r]) inSystem[i] += 1;
      const unon = [];
      for (let i = 0; i < natoms; i += 1) if (inSystem[i] === 1 || inSystem[i] === 2) unon.push(i);
      if (applyHuckel(unon)) markAromatic(curRs, doneBonds);
    }
  };

  const fusDone = new Array(cRings.length).fill(false);
  let curr = 0;
  while (curr < cRings.length) {
    const fused = [];
    pickFused(curr, fused, fusDone);
    applyHuckelToFused(fused);
    let rix = 0;
    for (; rix < cRings.length; rix += 1) if (!fusDone[rix]) { curr = rix; break; }
    if (rix === cRings.length) break;
  }
}

// ------------------------------------------------------------ Chirality.cpp (legacy)

const twiceBondType = (type) => (type === SINGLE ? 2 : type === DOUBLE ? 4
  : type === TRIPLE ? 6 : type === AROMATIC ? 3 : 0);

const lexCompare = (x, y) => {
  const len = Math.min(x.length, y.length);
  for (let k = 0; k < len; k += 1) if (x[k] !== y[k]) return x[k] < y[k] ? -1 : 1;
  return x.length - y.length;
};

/** iterateCIPRanks (Chirality.cpp), on the heavy molecule. */
function iterateCIPRanks(context, invars, ranks, seedWithInvars) {
  const { atoms, bonds, atomBonds, other } = context;
  const numAtoms = atoms.length;
  const entries = invars.map((value) => [value]);
  const sortable = entries.map((_, i) => ({ atom: i, rank: -1 }));
  const cmp = (p, q) => lexCompare(entries[p.atom], entries[q.atom]);

  const findSegments = () => {
    const segments = [];
    let numIndependent = sortable.length;
    let current = sortable[0];
    let running = 0;
    current.rank = running;
    let inEqual = false;
    for (let i = 1; i < sortable.length; i += 1) {
      const entry = sortable[i];
      if (cmp(current, entry) === 0) {
        entry.rank = running;
        numIndependent -= 1;
        if (!inEqual) { inEqual = true; segments.push([i - 1, -1]); }
      } else {
        running += 1;
        entry.rank = running;
        current = entry;
        if (inEqual) { segments[segments.length - 1][1] = i; inEqual = false; }
      }
    }
    if (inEqual) segments[segments.length - 1][1] = sortable.length - 1;
    return { segments, numIndependent };
  };
  const recompute = () => { for (const entry of sortable) ranks[entry.atom] = entry.rank; };

  sortable.sort(cmp);
  let { segments, numIndependent: numRanks } = findSegments();
  recompute();
  for (let i = 0; i < numAtoms; i += 1) {
    if (seedWithInvars) entries[i][0] = invars[i];
    else { entries[i][0] = atoms[i].element; entries[i].push(ranks[i]); }
  }
  const cipRankIndex = seedWithInvars ? 1 : 2;
  const maxIts = Math.floor(numAtoms / 2) + 1;
  let numIts = 0;
  let lastNumRanks = -1;

  // computeBondFeatures: each neighbour with twice its bond order, plus the
  // value-initialised {0, 0} entry the sort range runs one past.
  const features = atoms.map((_, i) => {
    const list = atomBonds[i].map((b) => {
      const nbr = other(b, i);
      let count;
      if (bonds[b].type === DOUBLE && atoms[nbr].element === 15
        && (atomBonds[nbr].length === 3 || atomBonds[nbr].length === 4)) count = 1;
      else count = twiceBondType(bonds[b].type);
      return { count, idx: nbr };
    });
    list.push({ count: 0, idx: 0 });
    return list;
  });

  while (segments.length > 0 && numIts < maxIts
    && (lastNumRanks < 0 || lastNumRanks < numRanks)) {
    for (let index = 0; index < numAtoms; index += 1) {
      const list = features[index];
      if (list.length - 1 > 1) stableSort(list, (p, q) => ranks[q.idx] - ranks[p.idx]);
      const entry = entries[index];
      for (const { count, idx } of list) for (let c = 0; c < count; c += 1) entry.push(ranks[idx] + 1);
      for (let h = 0; h < atoms[index].hs; h += 1) entry.push(0);
    }
    lastNumRanks = numRanks;
    for (const [first, last] of segments) {
      const part = sortable.slice(first, last + 1).sort(cmp);
      for (let k = 0; k < part.length; k += 1) sortable[first + k] = part[k];
    }
    ({ segments, numIndependent: numRanks } = findSegments());
    recompute();
    if (lastNumRanks !== numRanks) {
      for (let i = 0; i < numAtoms; i += 1) {
        entries[i].length = cipRankIndex + 1;
        for (let k = 0; k <= cipRankIndex; k += 1) if (entries[i][k] === undefined) entries[i][k] = 0;
        entries[i][cipRankIndex] = ranks[i];
      }
    }
    numIts += 1;
  }
}

/** A stable sort in place (libstdc++'s std::sort is an insertion sort below 17 elements). */
function stableSort(list, compare) {
  for (let i = 1; i < list.length; i += 1) {
    const value = list[i];
    let j = i;
    while (j > 0 && compare(value, list[j - 1]) < 0) { list[j] = list[j - 1]; j -= 1; }
    list[j] = value;
  }
}

function assignAtomCIPRanks(context) {
  const { atoms } = context;
  const invars = atoms.map((atom) => {
    const num = atom.element % 128;
    let mass = 0;
    if (atom.isotope) {
      mass = atom.isotope - at(COMMON_ISOTOPE, atom.element);
      if (mass >= 0) mass += 1;
    }
    mass += 512;
    mass = mass < 0 ? 0 : mass % 1024;
    let mapnum = atom.map ? atom.map : -1;
    mapnum = (mapnum + 1) % 1024;
    return ((num * 1024) + mass) * 1024 + mapnum;
  });
  const ranks = new Array(atoms.length).fill(0);
  iterateCIPRanks(context, invars, ranks, false);
  return ranks;
}

function legacyStereoPerception(context) {
  const { atoms, bonds, atomBonds, other, bondRingCount, bondMinRing, inRingOfSize, graph } = context;
  const degree = (i) => atomBonds[i].length;
  const explicitValence = (i) => atomBonds[i].reduce((total, b) => total
    + (bonds[b].type === AROMATIC ? 1.5 : bonds[b].order), 0) + atoms[i].explicitHs;
  const cip = new Array(atoms.length).fill(null);
  const shouldDetect = (b) => bondRingCount[b] === 0 || bondMinRing[b] >= 8;

  // A double bond's neighbour marks, each relative to the atom it is read
  // from: RDKit's ENDUPRIGHT '/' and ENDDOWNRIGHT '\\' are relative to the
  // bond's begin atom and reversed when read from its end.
  const direction = (b, atom) => {
    if (bonds[b].ours < 0) return null;
    const ours = graph.bonds[bonds[b].ours];
    if (ours.direction === null) return null;
    if (ours.from === atom) return ours.direction;
    return ours.direction === "/" ? "\\" : "/";
  };

  const isBridgehead = (i) => {
    if (degree(i) < 3) return false;
    const ringBonds = atomBonds[i].filter((b) => bondRingCount[b] > 0);
    if (ringBonds.length < 3) return false;
    const { bondRings } = context;
    const overlap = new Array(bondRings.length).fill(false);
    for (let r = 0; r < bondRings.length; r += 1) {
      if (!bondRings[r].some((b) => ringBonds.includes(b))) continue;
      for (let s = r + 1; s < bondRings.length; s += 1) {
        let shared = 0;
        let inS = false;
        for (const b of bondRings[s]) {
          if (ringBonds.includes(b)) inS = true;
          if (bondRings[r].includes(b)) shared += 1;
          if (shared >= 2 && inS) { overlap[r] = true; overlap[s] = true; break; }
        }
      }
      if (!overlap[r]) return false;
    }
    return true;
  };
  // 🔴 AN APPROXIMATION, SAID OUT LOUD: RDKit asks a three-coordinate N for
  // SP3 hybridisation and no conjugated bond. Neither is computed here; an N
  // with a multiple bond, or bonded to an atom that has one, is taken as
  // conjugated. It only decides an N in a three-ring or at a bridgehead.
  const nConjugated = (i) => atomBonds[i].some((b) => bonds[b].type !== SINGLE
    || atomBonds[other(b, i)].some((c) => bonds[c].type !== SINGLE));

  const potentialCentre = (i, ranks) => {
    let legal = true;
    let dupes = false;
    const nz = degree(i);
    const tnz = nz + atoms[i].hs;
    const z = atoms[i].element;
    if (tnz > 4) legal = false;
    else {
      if (tnz < 3) legal = false;
      else if (nz < 3 && z !== 15 && z !== 33) legal = false;
      else if (nz === 3) {
        if (atoms[i].hs === 1) {
          if (atomBonds[i].some((b) => {
            const o = other(b, i);
            return atoms[o].element === 1 && atoms[o].isotope === 0;
          })) legal = false;
        } else {
          legal = false;
          if (z === 7) {
            if (!nConjugated(i) && (inRingOfSize(i, 3) || isBridgehead(i))) legal = true;
          } else if (z === 15 || z === 33) {
            legal = true;
          } else if (z === 16 || z === 34) {
            const ev = explicitValence(i);
            if (ev === 4 || (ev === 3 && atoms[i].charge === 1)) legal = true;
          }
        }
      }
      if (legal && ranks !== null) {
        const seen = new Set();
        for (const b of atomBonds[i]) {
          const r = ranks[other(b, i)];
          if (seen.has(r)) { dupes = true; break; }
          seen.add(r);
        }
      }
    }
    return { legal, dupes };
  };

  // cleanIt: no double bond starts with a label.
  for (const bond of bonds) bond.stereo = STEREONONE;

  let hasStereoAtoms = false;
  let hasPotentialStereoAtoms = false;
  for (let i = 0; i < atoms.length; i += 1) {
    if (!hasStereoAtoms && atoms[i].tag !== CHI_UNSPECIFIED) hasStereoAtoms = true;
    else if (!hasPotentialStereoAtoms) hasPotentialStereoAtoms = potentialCentre(i, null).legal;
  }
  let hasStereoBonds = false;
  let hasPotentialStereoBonds = false;
  bonds.forEach((bond, b) => {
    if (bond.type !== DOUBLE || hasStereoBonds) return;
    let specified = false;
    for (const end of [bond.a, bond.b]) {
      if (atomBonds[end].some((c) => direction(c, end) !== null)) { hasStereoBonds = true; specified = true; break; }
    }
    if (!hasPotentialStereoBonds && !specified && shouldDetect(b)) hasPotentialStereoBonds = true;
  });

  let ranks = null;
  const getRanks = () => { if (ranks === null) ranks = assignAtomCIPRanks(context); return ranks; };

  const assignAtomCodes = () => {
    let changed = false;
    let unassigned = 0;
    for (let i = 0; i < atoms.length; i += 1) {
      const tag = atoms[i].tag;
      if (tag === CHI_UNSPECIFIED) continue;
      if (cip[i] !== null) continue;
      getRanks();
      const { legal, dupes } = potentialCentre(i, ranks);
      if (legal) unassigned += 1;
      if (legal && !dupes) {
        changed = true;
        unassigned -= 1;
        const nbrs = atomBonds[i].map((b) => ({ rank: ranks[other(b, i)], bond: b }));
        stableSort(nbrs, (p, q) => p.rank - q.rank);
        let swaps = countSwaps(nbrs.map((x) => x.bond), atomBonds[i]);
        if (nbrs.length === 3 && atoms[i].hs === 1) swaps += 1;
        let t = tag;
        if (swaps % 2) t = t === CHI_CCW ? CHI_CW : CHI_CCW;
        cip[i] = t === CHI_CCW ? "S" : "R";
      }
    }
    return { pending: unassigned > 0, changed };
  };

  const neighbourDirs = (atom, ref) => {
    let seenDir = false;
    const list = [];
    for (const b of atomBonds[atom]) {
      if (b === ref) continue;
      const dir = direction(b, atom);
      if (dir !== null) seenDir = true;
      list.push({ atom: other(b, atom), dir });
    }
    if (!seenDir) return [];
    if (list.length === 2 && ranks[list[0].atom] === ranks[list[1].atom]) return [];
    if (list[0].dir === null) {
      list[0].dir = list[1].dir === "\\" ? "/" : "\\";
    } else if (list.length > 1 && list[1].dir === null) {
      list[1].dir = list[0].dir === "\\" ? "/" : "\\";
    }
    return list;
  };

  const assignBondCodes = () => {
    let assigned = false;
    let unassigned = 0;
    bonds.forEach((bond, b) => {
      if (bond.type !== DOUBLE || bond.stereo !== STEREONONE) return;
      getRanks();
      if (!shouldDetect(b)) return;
      const da = degree(bond.a);
      const db = degree(bond.b);
      if (!((da === 2 || da === 3) && (db === 2 || db === 3))) return;
      unassigned += 1;
      const begin = neighbourDirs(bond.a, b);
      const end = neighbourDirs(bond.b, b);
      if (begin.length === 0 || end.length === 0) return;
      const pick = (list) => (list.length === 1 || ranks[list[0].atom] > ranks[list[1].atom]
        ? list[0] : list[1]);
      const conflicting = (list) => list.length === 2 && list[0].dir === list[1].dir;
      if (conflicting(begin) || conflicting(end)) {
        bond.stereo = STEREONONE;   // (not a change: every round meets this bond again)
      } else {
        bond.stereo = pick(begin).dir === pick(end).dir ? STEREOZ : STEREOE;
        assigned = true;
      }
      unassigned -= 1;
    });
    return { pending: unassigned > 0, assigned };
  };

  let keepGoing = hasStereoAtoms || hasStereoBonds;
  while (keepGoing) {
    let changedAtoms = false;
    let changedBonds = false;
    if (hasStereoAtoms || hasPotentialStereoAtoms) {
      const result = assignAtomCodes();
      hasStereoAtoms = result.pending;
      changedAtoms = result.changed;
    }
    if (hasStereoBonds || hasPotentialStereoBonds) {
      const result = assignBondCodes();
      hasStereoBonds = result.pending;
      changedBonds = result.assigned;
    }
    keepGoing = (hasStereoAtoms || hasStereoBonds) && (changedAtoms || changedBonds);
    if (keepGoing) {
      // rerankAtoms
      let factor = 100;
      while (factor < atoms.length) factor *= 10;
      const invars = atoms.map((_, i) => {
        let value = ranks[i] * factor;
        if (cip[i] === "S") value += 10;
        else if (cip[i] === "R") value += 20;
        for (const c of atomBonds[i]) {
          if (bonds[c].type === DOUBLE) {
            if (bonds[c].stereo === STEREOE) value += 1;
            else if (bonds[c].stereo === STEREOZ) value += 2;
          }
        }
        return value;
      });
      iterateCIPRanks(context, invars, ranks, true);
    }
  }

  // cleanIt: ring stereo special cases (findChiralAtomSpecialCases), then
  // every tag without a CIP code or a ring-stereo partner is removed.
  const ringCandidate = new Map();
  const candidateForRing = (i) => {
    if (ringCandidate.has(i)) return ringCandidate.get(i);
    let res = false;
    if (atoms[i].rings > 0) {
      if (atoms[i].element === 7 && degree(i) + atoms[i].hs === 3
        && !inRingOfSize(i, 3) && !isBridgehead(i)) {
        return false;                               // not cached, as RDKit
      }
      const nonRing = [];
      const ringNbrs = [];
      const ringRanks = new Set();
      for (const b of atomBonds[i]) {
        const o = other(b, i);
        if (bondRingCount[b] === 0) nonRing.push(o);
        else { ringNbrs.push(o); ringRanks.add(ranks[o]); }
      }
      if (nonRing.length === 2) {
        res = ranks[nonRing[0]] !== ranks[nonRing[1]] && ringNbrs.length !== ringRanks.size;
      } else if (nonRing.length === 1) {
        res = ringNbrs.length > ringRanks.size;
      } else if (nonRing.length === 0) {
        res = (ringNbrs.length === 4 && ringRanks.size === 3)
          || (ringNbrs.length === 3 && ringRanks.size === 2);
      }
    }
    ringCandidate.set(i, res);
    return res;
  };
  const possible = new Array(atoms.length).fill(false);
  const hasRingProp = new Array(atoms.length).fill(false);
  const atomsSeen = new Array(atoms.length).fill(false);
  const atomsUsed = new Array(atoms.length).fill(false);
  const bondsSeen = new Array(bonds.length).fill(false);
  for (let i = 0; i < atoms.length; i += 1) {
    if (atomsSeen[i]) continue;
    if (atoms[i].tag === CHI_UNSPECIFIED || cip[i] !== null || atoms[i].rings === 0
      || !candidateForRing(i)) continue;
    const queue = [];
    for (const b of atomBonds[i]) {
      if (bondsSeen[b]) continue;
      bondsSeen[b] = true;
      if (bondRingCount[b] > 0) {
        const o = other(b, i);
        if (!atomsSeen[o]) { queue.push(o); atomsUsed[o] = true; }
      }
    }
    let partners = 0;
    while (queue.length > 0) {
      const r = queue.shift();
      atomsSeen[r] = true;
      if (atoms[r].tag !== CHI_UNSPECIFIED && cip[r] === null && candidateForRing(r)) {
        partners += 1;
        hasRingProp[r] = true;
        possible[r] = true;
        possible[i] = true;
      }
      for (const b of atomBonds[r]) {
        if (bondsSeen[b]) continue;
        bondsSeen[b] = true;
        if (bondRingCount[b] > 0) {
          const o = other(b, r);
          if (!atomsSeen[o] && !atomsUsed[o]) { queue.push(o); atomsUsed[o] = true; }
        }
      }
    }
    if (partners > 0) hasRingProp[i] = true;
    else possible[i] = false;
    atomsSeen[i] = true;
  }
  for (let i = 0; i < atoms.length; i += 1) {
    if (atoms[i].tag !== CHI_UNSPECIFIED && cip[i] === null
      && (!possible[i] || !hasRingProp[i])) {
      atoms[i].tag = CHI_UNSPECIFIED;
    }
  }
}
