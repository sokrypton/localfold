/**
 * RDKit's CanonicalRankAtoms, without RDKit.
 *
 * 🔴 THE NAMES ARE A MODEL INPUT. Boltz-2, IntelliFold-2, ESMFold2 and BioEmu2
 * name a SMILES ligand's atoms the way their genuine featurisers do -
 *
 *     mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
 *     rank = AllChem.CanonicalRankAtoms(mol)
 *     name = atom.GetSymbol().upper() + str(rank[atom.GetIdx()] + 1)
 *
 * - and an atom name reaches the model (`ref_atom_name_chars`), so a name
 * that is not RDKit's is a different input. This is RDKit's
 * `Canon::rankMolAtoms` (GraphMol/new_canon.h and new_canon.cpp, Release
 * 2026_03_6, Greg Landrum after Roger Sayle; BSD) at the Python defaults -
 * breakTies, includeChirality, includeIsotopes, includeAtomMaps,
 * includeStereoGroups, includeRingStereo all on, includeChiralPresence and
 * useNonStereoRanks off - ported comparator for comparator, including the
 * state the comparators MUTATE (each atom's neighbour list is re-sorted
 * whenever it is compared) and libstdc++'s merge order in `hanoi`, because
 * the tie-breaking reads both.
 *
 * 🔴 THE HARD HALF IS THE MOLECULE, NOT THE ALGORITHM. The ranking reads RDKit's
 * molecule - its perceived aromaticity, which chiral tags its stereo
 * perception keeps, its E/Z labels, its ring counts, its atom order with the
 * hydrogens AddHs appends - and `rdkit-view.js` is where each of those is
 * re-derived. Held to RDKit itself by `tools/check-canon-rank.mjs`.
 *
 * The C++ twin is colabfold-cuda's cpp/featurise/canon_rank.h.
 */

import { rdkitView, AROMATIC, STEREONONE, STEREOE, STEREOZ, CHI_UNSPECIFIED, CHI_CW,
  CHI_CCW, countSwaps } from "./rdkit-view.js";
import { ELEMENT_SYMBOLS } from "../af3/featurise/ccd-component.js";

const STEREOANY = 1;

function compareStereo(x, y) {
  const st1 = x.stype;
  const st2 = y.stype;
  if (st1 === STEREONONE) return st2 === STEREONONE ? 0 : -1;
  if (st2 === STEREONONE) return 1;
  if (st1 === STEREOANY) return st2 === STEREOANY ? 0 : -1;
  if (st2 === STEREOANY) return 1;
  if ((st1 === STEREOE || st1 === STEREOZ) && (st2 === STEREOE || st2 === STEREOZ)) {
    return st1 < st2 ? -1 : st1 > st2 ? 1 : 0;
  }
  // STEREOCIS / STEREOTRANS never come out of a SMILES parse here.
  throw new Error("canonicalRankAtoms: cis/trans bond stereo is not implemented");
}

/** bondholder::compare, div 1. */
function compareBonds(x, y) {
  if (x.bondType !== y.bondType) return x.bondType < y.bondType ? -1 : 1;
  if (x.bondStereo !== y.bondStereo) return x.bondStereo < y.bondStereo ? -1 : 1;
  const scdiv = x.nbrSymClass - y.nbrSymClass;
  if (scdiv) return scdiv;
  if (x.bondStereo && y.bondStereo) {
    const cs = compareStereo(x, y);
    if (cs) return cs;
  }
  return 0;
}
const greater = (x, y) => compareBonds(x, y) > 0;

function updateAtomNeighborIndex(atoms, nbrs) {
  for (const nbr of nbrs) nbr.nbrSymClass = atoms[nbr.nbrIdx].index;
  for (let i = 1; i < nbrs.length; i += 1) {
    if (!greater(nbrs[i], nbrs[i - 1])) continue;
    const value = nbrs[i];
    let j = i;
    do {
      nbrs[j] = nbrs[j - 1];
      j -= 1;
    } while (j && greater(value, nbrs[j - 1]));
    nbrs[j] = value;
  }
}

const vectorLess = (x, y) => {
  const len = Math.min(x.length, y.length);
  for (let k = 0; k < len; k += 1) if (x[k] !== y[k]) return x[k] < y[k];
  return x.length < y.length;
};

/**
 * The ranks RDKit gives every atom of `Chem.AddHs(Chem.MolFromSmiles(smiles))`,
 * and the heavy-atom names the four families build from them.
 *
 * @param {string} smiles
 * @returns {{ranks: number[], heavyAtomNames: string[], heavyCount: number}}
 *   `ranks` over all atoms, the added hydrogens last in RDKit's order;
 *   `heavyAtomNames` for the non-hydrogen atoms in SMILES order. An
 *   isotope-labelled hydrogen is an atom of RDKit's graph and of `ranks`, and
 *   - being a hydrogen - has no name, as in the families' own loops.
 */
export function canonicalRankAtoms(smiles) {
  const view = rdkitView(smiles);
  const ranks = rankMolAtoms(view);
  const heavyAtomNames = [];
  view.atoms.forEach((atom, i) => {
    if (atom.element === 1) return;
    heavyAtomNames.push(ELEMENT_SYMBOLS[atom.element - 1] + String(ranks[i] + 1));
  });
  return { ranks, heavyAtomNames, heavyCount: view.heavyCount };
}

/** Canon::rankMolAtoms over an `rdkitView`. */
export function rankMolAtoms(view) {
  const nAts = view.atoms.length;
  if (nAts === 0) return [];
  const { bonds, atomBonds } = view;
  const other = (b, i) => (bonds[b].a === i ? bonds[b].b : bonds[b].a);
  const inRing = (i) => view.atoms[i].rings > 0;

  // initCanonAtoms
  const atoms = view.atoms.map((atom, i) => ({
    atom,
    index: i,
    degree: atomBonds[i].length,
    totalNumHs: atom.hs,
    nbrIds: atomBonds[i].map((b) => other(b, i)),
    neighborNum: [],
    revistedNeighbors: [],
    bonds: null,
  }));
  atoms.forEach((ca, i) => {
    ca.bonds = atomBonds[i].map((b) => {
      const bond = bonds[b];
      return {
        bondType: bond.aromatic ? AROMATIC : bond.type,
        bondStereo: bond.stereo,
        nbrSymClass: 0,
        nbrIdx: other(b, i),
        stype: bond.stereo,
        bondIdx: b,
      };
    });
    stableSortDescending(ca.bonds);
  });

  const getChiralRank = (i) => {
    const perm = [];
    for (const nbr of atoms[i].nbrIds) {
      const rnk = atoms[nbr].index;
      if (perm.includes(rnk)) break;
      perm.push(rnk);
    }
    let res = 0;
    if (perm.length === atoms[i].degree) {
      const ctag = atoms[i].atom.tag;
      if (ctag === CHI_CW || ctag === CHI_CCW) {
        const sorted = perm.slice().sort((p, q) => p - q);
        const nswaps = countSwaps(perm, sorted);
        res = ctag === CHI_CW ? 2 : 1;
        if (nswaps % 2) res = res === 2 ? 1 : 2;
      }
    }
    return res;
  };

  // AtomCompareFunctor (no ring-stereo atoms survive AddHs, no stereo groups,
  // no non-stereo ranks, no chiral presence).
  const ftor = { useNbrs: false };
  ftor.compare = (i, j) => {
    let ivi = atoms[i].index;
    let ivj = atoms[j].index;
    if (ivi !== ivj) return ivi < ivj ? -1 : 1;
    // atom maps
    ivi = atoms[i].atom.map;
    ivj = atoms[j].atom.map;
    if (ivi !== ivj) return ivi < ivj ? -1 : 1;
    ivi = atoms[i].degree;
    ivj = atoms[j].degree;
    if (ivi !== ivj) return ivi < ivj ? -1 : 1;
    ivi = atoms[i].atom.element;
    ivj = atoms[j].atom.element;
    if (ivi !== ivj) return ivi < ivj ? -1 : 1;
    ivi = atoms[i].atom.isotope;
    ivj = atoms[j].atom.isotope;
    if (ivi !== ivj) return ivi < ivj ? -1 : 1;
    ivi = atoms[i].totalNumHs;
    ivj = atoms[j].totalNumHs;
    if (ivi !== ivj) return ivi < ivj ? -1 : 1;
    // 🔴 `unsigned int ivi` in RDKit: a NEGATIVE charge compares as 2^32 - 1,
    // above every positive one. Compared as signed, acetate's two oxygens swap.
    ivi = atoms[i].atom.charge >>> 0;
    ivj = atoms[j].atom.charge >>> 0;
    if (ivi !== ivj) return ivi < ivj ? -1 : 1;
    // chirality, with no stereo group
    ivi = atoms[i].atom.tag !== CHI_UNSPECIFIED ? 1 : 0;
    ivj = atoms[j].atom.tag !== CHI_UNSPECIFIED ? 1 : 0;
    if (ivi !== ivj) return ivi < ivj ? -1 : 1;
    if (ivi && ivj) {
      ivi = getChiralRank(i);
      ivj = getChiralRank(j);
      if (ivi !== ivj) return ivi < ivj ? -1 : 1;
    }
    // ring stereo: getAtomRingNbrCode is 0 everywhere (see rdkit-view.js)
    if (ftor.useNbrs) {
      updateAtomNeighborIndex(atoms, atoms[i].bonds);
      updateAtomNeighborIndex(atoms, atoms[j].bonds);
      const bi = atoms[i].bonds;
      const bj = atoms[j].bonds;
      for (let k = 0; k < bi.length && k < bj.length; k += 1) {
        const cmp = compareBonds(bi[k], bj[k]);
        if (cmp) return cmp;
      }
      if (bi.length !== bj.length) return bi.length < bj.length ? -1 : 1;
    }
    return 0;
  };

  const updateAtomNeighborNumSwaps = (nbrs, atomIdx) => {
    const result = [];
    const isRingAtom = inRing(atomIdx);
    for (const nbr of nbrs) {
      const nbrIdx = nbr.nbrIdx;
      const seen = [];
      let tooMany = false;
      if (isRingAtom && atoms[nbrIdx].atom.tag !== CHI_UNSPECIFIED) {
        const ref = [];
        for (let k = 0; k < atoms[nbrIdx].degree; k += 1) {
          const nn = atoms[nbrIdx].nbrIds[k];
          ref.push(nn);
          if (atomIdx !== nn) {
            if (seen.includes(atoms[nn].index)) tooMany = true;
            else seen.push(atoms[nn].index);
          }
        }
        const probe = [atomIdx];
        for (const bond of atoms[nbrIdx].bonds) if (bond.nbrIdx !== atomIdx) probe.push(bond.nbrIdx);
        if (tooMany) {
          result.push([nbr.nbrSymClass, 0]);
        } else {
          const nSwaps = countSwaps(ref, probe);
          const tag = atoms[nbrIdx].atom.tag;
          if (tag === CHI_CW) result.push([nbr.nbrSymClass, nSwaps % 2 ? 2 : 1]);
          else if (tag === CHI_CCW) result.push([nbr.nbrSymClass, nSwaps % 2 ? 1 : 2]);
        }
      } else {
        result.push([nbr.nbrSymClass, 0]);
      }
    }
    result.sort((p, q) => (p[0] - q[0]) || (p[1] - q[1]));
    return result;
  };

  const chiralityFtor = {
    compare(i, j) {
      updateAtomNeighborIndex(atoms, atoms[i].bonds);
      updateAtomNeighborIndex(atoms, atoms[j].bonds);
      const bi = atoms[i].bonds;
      const bj = atoms[j].bonds;
      for (let k = 0; k < bi.length && k < bj.length; k += 1) {
        const cmp = compareBonds(bi[k], bj[k]);
        if (cmp) return cmp;
      }
      const si = updateAtomNeighborNumSwaps(bi, i);
      const sj = updateAtomNeighborNumSwaps(bj, j);
      for (let k = 0; k < si.length && k < sj.length; k += 1) {
        const cmp = si[k][1] - sj[k][1];
        if (cmp) return cmp;
      }
      return 0;
    },
  };

  const symmetryFtor = {
    compare(i, j) {
      if (vectorLess(atoms[i].neighborNum, atoms[j].neighborNum)) return -1;
      if (vectorLess(atoms[j].neighborNum, atoms[i].neighborNum)) return 1;
      if (vectorLess(atoms[i].revistedNeighbors, atoms[j].revistedNeighbors)) return -1;
      if (vectorLess(atoms[j].revistedNeighbors, atoms[i].revistedNeighbors)) return 1;
      updateAtomNeighborIndex(atoms, atoms[i].bonds);
      updateAtomNeighborIndex(atoms, atoms[j].bonds);
      const bi = atoms[i].bonds;
      const bj = atoms[j].bonds;
      for (let k = 0; k < bi.length && k < bj.length; k += 1) {
        const cmp = compareBonds(bi[k], bj[k]);
        if (cmp) return cmp;
      }
      if (bi.length !== bj.length) return bi.length < bj.length ? -1 : 1;
      return 0;
    },
  };

  // ---- the partition machinery. `order` and the hanoi scratch share one
  // array (order at [0, n), scratch at [n, 2n)) so a C pointer is an offset
  // and memmove is copyWithin.
  const mem = new Int32Array(2 * nAts);
  const T = nAts;                                   // scratch base
  const count = new Int32Array(nAts);
  const next = new Int32Array(nAts);
  const changed = new Int32Array(nAts).fill(1);
  const touched = new Uint8Array(nAts);
  let activeset = -1;

  const hanoi = (base, nel, temp, compar) => {
    if (nel === 1) { count[mem[base]] = 1; return false; }
    if (nel === 2) {
      const n1 = mem[base];
      const n2 = mem[base + 1];
      const stat = (changed[n1] || changed[n2]) ? compar(n1, n2) : 0;
      if (stat === 0) { count[n1] = 2; count[n2] = 0; return false; }
      count[n1] = 1; count[n2] = 1;
      if (stat > 0) { mem[base] = n2; mem[base + 1] = n1; }
      return false;
    }
    let n1 = Math.floor(nel / 2);
    let n2 = nel - n1;
    const b1 = base;
    const t1 = temp;
    const b2 = base + n1;
    const t2 = temp + n1;
    let s1;
    let s2;
    let ptr;
    let result;
    if (hanoi(b1, n1, t1, compar)) {
      s2 = hanoi(b2, n2, t2, compar) ? t2 : b2;
      result = false;
      ptr = base;
      s1 = t1;
    } else {
      s2 = hanoi(b2, n2, t2, compar) ? t2 : b2;
      result = true;
      ptr = temp;
      s1 = b1;
    }
    const move = (dst, src, len) => { mem.copyWithin(dst, src, src + len); };
    for (;;) {
      const stat = (changed[mem[s1]] || changed[mem[s2]]) ? compar(mem[s1], mem[s2]) : 0;
      const len1 = count[mem[s1]];
      const len2 = count[mem[s2]];
      if (stat === 0) {
        count[mem[s1]] = len1 + len2;
        count[mem[s2]] = 0;
        move(ptr, s1, len1);
        ptr += len1;
        n1 -= len1;
        if (n1 === 0) {
          if (ptr !== s2) move(ptr, s2, n2);
          return result;
        }
        s1 += len1;
        move(ptr, s2, len2);
        ptr += len2;
        n2 -= len2;
        if (n2 === 0) { move(ptr, s1, n1); return result; }
        s2 += len2;
      } else if (stat < 0 && len1 > 0) {
        move(ptr, s1, len1);
        ptr += len1;
        n1 -= len1;
        if (n1 === 0) {
          if (ptr !== s2) move(ptr, s2, n2);
          return result;
        }
        s1 += len1;
      } else if (stat > 0 && len2 > 0) {
        move(ptr, s2, len2);
        ptr += len2;
        n2 -= len2;
        if (n2 === 0) { move(ptr, s1, n1); return result; }
        s2 += len2;
      } else {
        throw new Error("canonicalRankAtoms: hanoi reached an impossible state");
      }
    }
  };

  const refinePartitions = (compar, mode) => {
    let symclass = 0;
    while (activeset !== -1) {
      let partition = activeset;
      activeset = next[partition];
      next[partition] = -2;
      const len = count[partition];
      const offset = atoms[partition].index;
      if (hanoi(offset, len, T, compar)) mem.copyWithin(offset, T, T + len);
      for (let k = 0; k < len; k += 1) changed[mem[offset + k]] = 0;
      let index = mem[offset];
      for (let i = count[index]; i < len; i += 1) {
        index = mem[offset + i];
        if (count[index]) symclass = offset + i;
        atoms[index].index = symclass;
        for (const nbor of atoms[index].nbrIds) changed[nbor] = 1;
      }
      if (mode) {
        index = mem[offset];
        for (let i = count[index]; i < len; i += 1) {
          index = mem[offset + i];
          for (const nbor of atoms[index].nbrIds) touched[atoms[nbor].index] = 1;
        }
        for (let ii = 0; ii < nAts; ii += 1) {
          if (touched[ii]) {
            partition = mem[ii];
            if (count[partition] > 1 && next[partition] === -2) {
              next[partition] = activeset;
              activeset = partition;
            }
            touched[ii] = 0;
          }
        }
      }
    }
  };

  const activatePartitions = () => {
    activeset = -1;
    next.fill(-2);
    let i = 0;
    do {
      const j = mem[i];
      if (count[j] > 1) {
        next[j] = activeset;
        activeset = j;
        i += count[j];
      } else {
        i += 1;
      }
    } while (i < nAts);
    for (let k = 0; k < nAts; k += 1) changed[mem[k]] = 1;
  };

  const breakTies = (compar) => {
    for (let i = 0; i < nAts; i += 1) {
      const partition = mem[i];
      const oldPart = atoms[partition].index;
      while (count[partition] > 1) {
        const len = count[partition];
        const offset = atoms[partition].index + len - 1;
        const index = mem[offset];
        atoms[index].index = offset;
        count[partition] = len - 1;
        count[index] = 1;
        if (atoms[index].degree < 1) continue;
        for (const nbor of atoms[index].nbrIds) {
          touched[atoms[nbor].index] = 1;
          changed[nbor] = 1;
        }
        for (let ii = 0; ii < nAts; ii += 1) {
          if (touched[ii]) {
            const npart = mem[ii];
            if (count[npart] > 1 && next[npart] === -2) {
              next[npart] = activeset;
              activeset = npart;
            }
            touched[ii] = 0;
          }
        }
        refinePartitions(compar, true);
      }
      if (atoms[partition].index !== oldPart) i -= 1;
    }
  };

  // ---- rankWithFunctor(ftor, breakTies, order, useSpecial, useChirality, includeRingStereo)
  for (let i = 0; i < nAts; i += 1) { atoms[i].index = 0; mem[i] = i; count[i] = 0; }
  count[0] = nAts;
  ftor.useNbrs = true;
  activatePartitions();
  refinePartitions(ftor.compare, true);

  let ties = false;
  for (let i = 0; i < nAts; i += 1) if (!count[i]) ties = true;
  if (ties) {
    activatePartitions();
    refinePartitions(chiralityFtor.compare, true);
  }
  ties = false;
  let symRingAtoms = 0;
  let ringAtoms = 0;
  let branchingRingAtom = false;
  for (let i = 0; i < nAts; i += 1) {
    const oi = mem[i];
    if (view.atoms[oi].rings) {
      if (count[oi] > 2) symRingAtoms += count[oi];
      ringAtoms += 1;
      if (view.atoms[oi].rings > 1 && count[oi] > 1) branchingRingAtom = true;
    }
    if (!count[i]) ties = true;
  }
  if (ties && ringAtoms > 0 && Math.fround(symRingAtoms / ringAtoms) > 0.5
    && branchingRingAtom) {
    compareRingAtomsConcerningNumNeighbors(atoms, nAts, inRing);
    activatePartitions();
    refinePartitions(symmetryFtor.compare, true);
  }
  breakTies(ftor.compare);

  const res = new Array(nAts);
  for (let i = 0; i < nAts; i += 1) res[mem[i]] = atoms[mem[i]].index;
  return res;
}

/** std::sort(..., bondholder::greater) on a short list: libstdc++ sorts it by insertion, stably. */
function stableSortDescending(list) {
  for (let i = 1; i < list.length; i += 1) {
    const value = list[i];
    let j = i;
    while (j > 0 && greater(value, list[j - 1])) { list[j] = list[j - 1]; j -= 1; }
    list[j] = value;
  }
}

/** compareRingAtomsConcerningNumNeighbors (new_canon.cpp). */
function compareRingAtomsConcerningNumNeighbors(atoms, nAtoms, inRing) {
  for (let idx = 0; idx < nAtoms; idx += 1) {
    if (!inRing(idx)) continue;
    const visited = new Uint8Array(nAtoms);
    const lastLevel = new Uint8Array(nAtoms);
    const currentLevel = new Uint8Array(nAtoms);
    const revisited = new Int32Array(nAtoms);
    const neighborNum = [];
    const revistedNeighbors = [];
    let neighbors = [idx];
    // RDKit's sparse reset: the previous level's flags, non-ring atoms
    // included, are cleared only after this level has been counted.
    let lastIndices = [];
    while (neighbors.length > 0) {
      let numLevelNbrs = 0;
      const nextLevel = [];
      for (const nidx of neighbors) {
        if (!inRing(nidx)) continue;
        lastLevel[nidx] = 1;
        lastIndices.push(nidx);
        visited[nidx] = 1;
        for (const iidx of atoms[nidx].nbrIds) {
          if (!visited[iidx]) {
            currentLevel[iidx] = 1;
            numLevelNbrs += 1;
            visited[iidx] = 1;
            nextLevel.push(iidx);
          }
        }
      }
      const modified = [];
      for (const i of nextLevel) {
        for (const jidx of atoms[i].nbrIds) {
          if (currentLevel[jidx] || lastLevel[jidx]) {
            if (revisited[jidx] === 0) modified.push(jidx);
            revisited[jidx] += 1;
          }
        }
      }
      for (const i of lastIndices) lastLevel[i] = 0;
      lastIndices = nextLevel.slice();
      for (const i of nextLevel) lastLevel[i] = 1;
      for (const i of nextLevel) currentLevel[i] = 0;
      const tmp = modified.map((i) => revisited[i]).sort((p, q) => p - q);
      tmp.push(-1);
      revistedNeighbors.push(...tmp);
      for (const i of modified) revisited[i] = 0;
      neighborNum.push(numLevelNbrs, -1);
      neighbors = nextLevel;
    }
    atoms[idx].neighborNum = neighborNum;
    atoms[idx].revistedNeighbors = revistedNeighbors;
  }
}

