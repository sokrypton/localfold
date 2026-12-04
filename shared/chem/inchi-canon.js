/**
 * The InChI library's canonical numbering, without the InChI library.
 *
 * 🔴 THE NUMBERING IS THE STRING. A standard InChI's /c and /h layers are
 * written in canonical atom order, and its AuxInfo /N layer is that order as
 * input atom numbers, so a numbering that is not the library's writes a
 * different string - and, where atoms are constitutionally equivalent, a
 * different AuxInfo even when the string is the same. This reproduces the
 * constitutional part of the InChI library's canonicalization (InChI 1.07.3,
 * the version RDKit 2026.03.6 bundles; IUPAC/InChI Trust, MIT), function for
 * function:
 *
 *   GetBaseCanonRanking (ichican2.c), the layered passes:
 *     NoH      - the hydrogen-less skeleton (CanonGraph01, and CanonGraph02
 *                when FixCanonEquivalenceInfo finds the equitable partition
 *                was coarser than the automorphism orbits),
 *     NoTautH  - plus the H on atoms that are not tautomeric endpoints, as a
 *                comparison layer (CanonGraph03), constrained to the NoH CT,
 *     Base     - plus the t-groups as extra vertices ranked after every
 *                atom, joined to their endpoints by directed edges, with
 *                their (H, -) counts as a comparison layer (CanonGraph05),
 *                constrained to the NoTautH CT;
 *   CanonGraph - McKay's search ("Practical Graph Isomorphism", 1981) as the
 *                library writes it, with its layered comparisons
 *                (CtPartCompare/CtFullCompare and the kLeast bookkeeping),
 *                its auxiliary ranking deciding the visiting order inside a
 *                cell (USE_AUX_RANKING_ALL), and its gotos kept as labels;
 *   the refinement - SetInitialRanks2, DifferentiateRanks2/3/4 and
 *                SetNewRanksFromNeighLists* (ichimap2.c), with the library's
 *                own inchi_qsort and insertion sorts (ichisort.c), because the
 *                visiting order reads the order those leave atoms in.
 *
 * It keeps the state the library keeps between those passes, because the
 * answer depends on it: the partition stack is shared by all of them, the
 * root partition keeps the "already visited" mark bits CanonGraph sets on it,
 * and the neighbour lists are re-sorted in place by every pass.
 *
 * With `comp.stereo0D` it also reproduces the stereo half (the STEREO section
 * at the end of this file): which stereo elements the library keeps, the
 * numbering after it breaks constitutional ties by stereo, and the content of
 * /t, /b, /m and /s.
 *
 * NOT reproduced: the isotopic passes, the fixed-H (non-standard) pass,
 * stereo from coordinates or wedges (RDKit passes none; only 0D parities are
 * read), and 0D stereo across a cumulene (refused with an error).
 *
 * The InChI library and RDKit are ORACLES here, never dependencies
 * (docs/SMILES.md). The C++ twin will be colabfold-cuda's
 * cpp/featurise/inchi_order.h.
 */

import { ELEMENT_SYMBOLS } from "../af3/featurise/ccd-component.js";

// ichican2.c / mode.h constants
const INFINITY = 0x7fff; // INCHI_CANON_INFINITY
const EMPTY_CT = 0;
const EMPTY_H_NUMBER = INFINITY - 1;
const BASE_H_NUMBER = (INFINITY - 1) >> 1;
const NORMALLY_ALLOWED_MAX_SET_SIZE = 2048;
const MAX_LAYERS = 100;
const MARK = 0x8000; // rank_mark_bit
const MASK = 0x7fff; // rank_mask_bit
const MAXVAL = 20;
const T_NUM_NO_ISOTOPIC = 2;
// AT_INV_INDEXES (ichicant.h)
const AT_INV_HILL_ORDER = 0;
const AT_INV_NUM_CONNECTIONS = 1;
const AT_INV_NUM_TG_ENDPOINTS = 3;
const AT_INV_BREAK1 = 7;
const AT_INV_TAUT_ISO = 7;
const AT_INV_LENGTH = 10;

/* ------------------------------------------------------------------ sorts */

/** inchi_qsort (ichisort.c) over a[base .. base+num-1]; `comp` gets element values. Not stable. */
function inchiQsort(a, base, num, comp) {
  if (num < 2) return;
  const lostk = [];
  const histk = [];
  let stkptr = 0;
  let lo = base;
  let hi = base + num - 1;
  const swap = (x, y) => {
    if (x !== y) {
      const t = a[x];
      a[x] = a[y];
      a[y] = t;
    }
  };
  for (;;) {
    // recurse:
    const size = hi - lo + 1;
    let mid = lo + Math.floor(size / 2);
    if (comp(a[lo], a[mid]) > 0) swap(lo, mid);
    if (comp(a[lo], a[hi]) > 0) swap(lo, hi);
    if (comp(a[mid], a[hi]) > 0) swap(mid, hi);
    let loguy = lo;
    let higuy = hi;
    for (;;) {
      if (mid > loguy) {
        do loguy += 1; while (loguy < mid && comp(a[loguy], a[mid]) <= 0);
      }
      if (mid <= loguy) {
        do loguy += 1; while (loguy <= hi && comp(a[loguy], a[mid]) <= 0);
      }
      do higuy -= 1; while (higuy > mid && comp(a[higuy], a[mid]) > 0);
      if (higuy < loguy) break;
      swap(loguy, higuy);
      if (mid === higuy) mid = loguy;
    }
    higuy += 1;
    if (mid < higuy) {
      do higuy -= 1; while (higuy > mid && comp(a[higuy], a[mid]) === 0);
    }
    if (mid >= higuy) {
      do higuy -= 1; while (higuy > lo && comp(a[higuy], a[mid]) === 0);
    }
    let recursed = false;
    if (higuy - lo >= hi - loguy) {
      if (lo < higuy) {
        lostk[stkptr] = lo;
        histk[stkptr] = higuy;
        stkptr += 1;
      }
      if (loguy < hi) {
        lo = loguy;
        recursed = true;
      }
    } else {
      if (loguy < hi) {
        lostk[stkptr] = loguy;
        histk[stkptr] = hi;
        stkptr += 1;
      }
      if (lo < higuy) {
        hi = higuy;
        recursed = true;
      }
    }
    if (recursed) continue;
    stkptr -= 1;
    if (stkptr >= 0) {
      lo = lostk[stkptr];
      hi = histk[stkptr];
      continue;
    }
    return;
  }
}

/** insertions_sort (= tsort, ichicomn.h): swaps while comp(prev, cur) > 0. Stable. */
function insertionsSort(a, base, num, comp) {
  for (let k = 1, pk = base; k < num; k += 1, pk += 1) {
    let i = pk + 1;
    let j = pk + 1;
    while (j > base) {
      i -= 1;
      if (!(comp(a[i], a[j]) > 0)) break;
      const t = a[i];
      a[i] = a[j];
      a[j] = t;
      j = i;
    }
  }
}

/** insertions_sort_AT_NUMBERS (ichisort.c). Stable. */
function insertionsSortAtNumbers(a, base, num, comp) {
  for (let k = 1, pk = base; k < num; k += 1, pk += 1) {
    let i = pk;
    let j = pk + 1;
    const tmp = a[j];
    while (j > base && comp(a[i], tmp) > 0) {
      a[j] = a[i];
      j = i;
      i -= 1;
    }
    a[j] = tmp;
  }
}

/** insertions_sort_NeighList_AT_NUMBERS3: a neighbour list (list[0] = count) by rank. */
function sortNeighListByRank3(list, nRank) {
  const num = list[0];
  for (let k = 1, pk = 1; k < num; k += 1, pk += 1) {
    let i = pk;
    let j = pk + 1;
    const tmp = list[j];
    const rj = nRank[tmp];
    while (j > 1 && nRank[list[i]] > rj) {
      list[j] = list[i];
      j = i;
      i -= 1;
    }
    list[j] = tmp;
  }
}

/** insertions_sort_NeighList_AT_NUMBERS: the same, by swaps (SortNeighLists2). */
function sortNeighListByRank(list, nRank) {
  const num = list[0];
  for (let k = 1, pk = 1; k < num; k += 1, pk += 1) {
    let i = pk;
    let j = pk + 1;
    const rj = nRank[list[j]];
    while (j > 1 && nRank[list[i]] > rj) {
      const t = list[i];
      list[i] = list[j];
      list[j] = t;
      j = i;
      i -= 1;
    }
  }
}

/** insertions_sort_NeighList_AT_NUMBERS2 (ichican2.c): move neighbours ranked below max_rj to the front, sorted. */
function sortNeighListBelow(list, nRank, maxRj) {
  const num = list[0];
  for (let k = 1, pk = 1; k < num; k += 1, pk += 1) {
    let i = pk;
    let j = i + 1;
    const rj = MASK & nRank[list[j]];
    if (rj < maxRj) {
      while (j > 1 && rj < (MASK & nRank[list[i]])) {
        const t = list[i];
        list[i] = list[j];
        list[j] = t;
        j = i;
        i -= 1;
      }
    }
  }
}

/* ------------------------------------------------------------ comparisons */

/** CompareNeighListLex (ichisort.c). */
function compareNeighListLex(pp1, pp2, nRank) {
  const len1 = pp1[0];
  const len2 = pp2[0];
  let len = Math.min(len1, len2);
  let diff = 0;
  let p = 1;
  while (len > 0 && !diff) {
    len -= 1;
    diff = nRank[pp1[p]] - nRank[pp2[p]];
    p += 1;
  }
  return diff ? diff : len1 - len2;
}

/** CompareNeighListLexUpToMaxRank (ichisort.c). */
function compareNeighListLexUpToMaxRank(pp1, pp2, nRank, maxRank) {
  let len1 = pp1[0];
  let len2 = pp2[0];
  let diff = 0;
  while (len1 > 0 && nRank[pp1[len1]] > maxRank) len1 -= 1;
  while (len2 > 0 && nRank[pp2[len2]] > maxRank) len2 -= 1;
  let len = Math.min(len1, len2);
  let p = 1;
  while (len-- > 0 && !(diff = nRank[pp1[p]] - nRank[pp2[p]])) p += 1;
  return diff ? diff : len1 - len2;
}

/** CompNeighListRanks (ichisort.c). */
function compNeighListRanks(a1, a2, nRank, neighList) {
  const ret = nRank[a1] - nRank[a2];
  if (ret) return ret;
  return compareNeighListLex(neighList[a1], neighList[a2], nRank);
}

/** CompAtomInvariants2Only (ichisort.c), including its inverted second loop. */
function compAtomInvariants2Only(inv, a1, a2) {
  const p1 = inv[a1];
  const p2 = inv[a2];
  let i;
  for (i = 0; i < AT_INV_BREAK1; i += 1) {
    if (p1.val[i] === p2.val[i]) continue;
    return p1.val[i] - p2.val[i];
  }
  if (p1.isoSortKey !== p2.isoSortKey) return p1.isoSortKey > p2.isoSortKey ? 1 : -1;
  for (; i < AT_INV_LENGTH; i += 1) {
    // sic: the library continues on a difference and returns on equality
    if (p1.val[i] !== p2.val[i]) continue;
    return p1.val[i] - p2.val[i];
  }
  if (p1.isoAuxKey !== p2.isoAuxKey) return p1.isoAuxKey > p2.isoAuxKey ? 1 : -1;
  return 0;
}

function newInvariant() {
  return { val: new Uint16Array(AT_INV_LENGTH), isoSortKey: 0, isoAuxKey: 0 };
}

/* ------------------------------------------------------------- refinement */

/** SetInitialRanks2 (ichican2.c). */
function setInitialRanks2(numAtoms, inv, nNewRank, nAtomNumber) {
  for (let i = 0; i < numAtoms; i += 1) nAtomNumber[i] = i;
  inchiQsort(nAtomNumber, 0, numAtoms, (a, b) => compAtomInvariants2Only(inv, a, b) || a - b);
  let nNumDiffRanks = 1;
  if (numAtoms > 0) {
    let nCurrentRank = numAtoms;
    nNewRank[nAtomNumber[numAtoms - 1]] = nCurrentRank;
    for (let i = numAtoms - 1; i > 0; i -= 1) {
      if (compAtomInvariants2Only(inv, nAtomNumber[i - 1], nAtomNumber[i])) {
        nNumDiffRanks += 1;
        nCurrentRank = i;
      }
      nNewRank[nAtomNumber[i - 1]] = nCurrentRank;
    }
  }
  return nNumDiffRanks;
}

/** SortNeighLists2 (ichimap2.c), FIX_STEREOCOUNT_ERR not defined. */
function sortNeighLists2(numAtoms, nRank, neighList, nAtomNumber) {
  let nPrevRank = 0;
  for (let k = 0; k < numAtoms; k += 1) {
    const i = nAtomNumber[k];
    if ((nRank[i] !== k + 1 || nRank[i] === nPrevRank) && neighList[i][0] > 1) {
      sortNeighListByRank(neighList[i], nRank);
    }
    nPrevRank = nRank[i];
  }
}

/** SortNeighLists3 (ichimap2.c). */
function sortNeighLists3(numAtoms, nRank, neighList, nAtomNumber) {
  let nPrevRank = 0;
  for (let k = 0; k < numAtoms; k += 1) {
    const i = nAtomNumber[k];
    if ((nRank[i] !== k + 1 || nRank[i] === nPrevRank) && neighList[i][0] > 1) {
      sortNeighListByRank3(neighList[i], nRank);
    }
    nPrevRank = nRank[i];
  }
}

/** SetNewRanksFromNeighLists (ichimap2.c), with tsort and CompNeighListRanksOrd as DifferentiateRanks2 calls it. */
function setNewRanksFromNeighLists(numAtoms, neighList, nRank, nNewRank, nAtomNumber) {
  insertionsSort(nAtomNumber, 0, numAtoms,
    (a, b) => compNeighListRanks(a, b, nRank, neighList) || a - b);
  let nNumDiffRanks = 1;
  if (numAtoms > 0) {
    let nCurrentRank = numAtoms;
    nNewRank[nAtomNumber[numAtoms - 1]] = nCurrentRank;
    for (let i = numAtoms - 1; i > 0; i -= 1) {
      if (compNeighListRanks(nAtomNumber[i - 1], nAtomNumber[i], nRank, neighList)) {
        nNumDiffRanks += 1;
        nCurrentRank = i;
      }
      nNewRank[nAtomNumber[i - 1]] = nCurrentRank;
    }
  }
  return nNumDiffRanks;
}

/** SetNewRanksFromNeighLists3 (ichimap2.c). */
function setNewRanksFromNeighLists3(numAtoms, neighList, nRank, nNewRank, nAtomNumber) {
  let nNumDiffRanks = 0;
  let nNumNewRanks = 0;
  nNewRank.fill(0, 0, numAtoms);
  const comp = (a, b) => compareNeighListLex(neighList[a], neighList[b], nRank);
  for (let i = 0, r1 = 1; i < numAtoms; r1 += 1) {
    let j = nAtomNumber[i];
    let r2 = nRank[j];
    if (r1 === r2) {
      nNewRank[j] = r2;
      nNumDiffRanks += 1;
      i += 1;
      continue;
    }
    r1 = r2;
    insertionsSortAtNumbers(nAtomNumber, i, r2 - i, comp);
    j = r2 - 1;
    nNewRank[nAtomNumber[j]] = r2;
    nNumDiffRanks += 1;
    while (j > i) {
      if (compareNeighListLex(neighList[nAtomNumber[j - 1]], neighList[nAtomNumber[j]], nRank)) {
        r2 = j;
        nNumDiffRanks += 1;
        nNumNewRanks += 1;
      }
      j -= 1;
      nNewRank[nAtomNumber[j]] = r2;
    }
    i = r1;
  }
  return nNumNewRanks ? -nNumDiffRanks : nNumDiffRanks;
}

/** SetNewRanksFromNeighLists4 (ichimap2.c): neighbours ranked above maxRank are ignored. */
function setNewRanksFromNeighLists4(numAtoms, neighList, nRank, nNewRank, nAtomNumber, maxRank) {
  let nNumDiffRanks = 0;
  let nNumNewRanks = 0;
  nNewRank.fill(0, 0, numAtoms);
  const comp = (a, b) => compareNeighListLexUpToMaxRank(neighList[a], neighList[b], nRank, maxRank);
  for (let i = 0, r1 = 1; i < numAtoms; r1 += 1) {
    let j = nAtomNumber[i];
    let r2 = nRank[j];
    if (r1 === r2) {
      nNewRank[j] = r2;
      nNumDiffRanks += 1;
      i += 1;
      continue;
    }
    r1 = r2;
    insertionsSortAtNumbers(nAtomNumber, i, r2 - i, comp);
    j = r2 - 1;
    nNewRank[nAtomNumber[j]] = r2;
    nNumDiffRanks += 1;
    while (j > i) {
      if (compareNeighListLexUpToMaxRank(neighList[nAtomNumber[j - 1]], neighList[nAtomNumber[j]],
        nRank, maxRank)) {
        r2 = j;
        nNumDiffRanks += 1;
        nNumNewRanks += 1;
      }
      j -= 1;
      nNewRank[nAtomNumber[j]] = r2;
    }
    i = r1;
  }
  return nNumNewRanks ? -nNumDiffRanks : nNumDiffRanks;
}

function sameRanks(a, b, n) {
  for (let i = 0; i < n; i += 1) if (a[i] !== b[i]) return false;
  return true;
}

/**
 * DifferentiateRanks2 (ichimap2.c), bUseAltSort = 0. The library swaps its two
 * rank pointers each round; the loop ends when both hold the same ranks, so
 * both arrays are the answer on return.
 */
function differentiateRanks2(numAtoms, neighList, nNumCurrRanks, currRank, prevRank, nAtomNumber) {
  let pnCurr = currRank;
  let pnPrev = prevRank;
  inchiQsort(nAtomNumber, 0, numAtoms, (a, b) => (pnCurr[a] - pnCurr[b]) || a - b);
  do {
    const t = pnCurr;
    pnCurr = pnPrev;
    pnPrev = t;
    sortNeighLists2(numAtoms, pnPrev, neighList, nAtomNumber);
    nNumCurrRanks = setNewRanksFromNeighLists(numAtoms, neighList, pnPrev, pnCurr, nAtomNumber);
  } while (!sameRanks(pnPrev, pnCurr, numAtoms));
  return nNumCurrRanks;
}

/** DifferentiateRanks3 (ichimap2.c). */
function differentiateRanks3(numAtoms, neighList, nNumCurrRanks, currRank, prevRank, nAtomNumber) {
  let pnCurr = currRank;
  let pnPrev = prevRank;
  do {
    const t = pnCurr;
    pnCurr = pnPrev;
    pnPrev = t;
    sortNeighLists3(numAtoms, pnPrev, neighList, nAtomNumber);
    nNumCurrRanks = setNewRanksFromNeighLists3(numAtoms, neighList, pnPrev, pnCurr, nAtomNumber);
  } while (nNumCurrRanks < 0);
  if (pnCurr !== currRank) currRank.set(pnCurr.subarray(0, numAtoms));
  return nNumCurrRanks;
}

/** DifferentiateRanks4 (ichimap2.c): ignore neighbours ranked above maxRank (the t-groups). */
function differentiateRanks4(numAtoms, neighList, nNumCurrRanks, currRank, prevRank, nAtomNumber, maxRank) {
  let pnCurr = currRank;
  let pnPrev = prevRank;
  do {
    const t = pnCurr;
    pnCurr = pnPrev;
    pnPrev = t;
    sortNeighLists3(numAtoms, pnPrev, neighList, nAtomNumber);
    nNumCurrRanks = setNewRanksFromNeighLists4(numAtoms, neighList, pnPrev, pnCurr, nAtomNumber, maxRank);
  } while (nNumCurrRanks < 0);
  if (pnCurr !== currRank) currRank.set(pnCurr.subarray(0, numAtoms));
  return nNumCurrRanks;
}

/** SortedEquInfoToRanks (ichimap2.c). */
function sortedEquInfoToRanks(nSymmRank, nRank, nAtomNumber, numAtoms) {
  let nNumChanges = 0;
  let nNumDiffRanks = 1;
  const iInit = numAtoms - 1;
  if (iInit >= 0) {
    let j = nAtomNumber[iInit];
    let rOld = nSymmRank[j];
    let rNew = numAtoms;
    nRank[j] = numAtoms;
    for (let i = iInit; i > 0; i -= 1) {
      j = nAtomNumber[i - 1];
      if (nSymmRank[j] !== rOld) {
        nNumDiffRanks += 1;
        rNew = i;
        nNumChanges += rOld !== ((rNew + 1) & 0xffff) ? 1 : 0;
        rOld = nSymmRank[j];
      }
      nRank[j] = rNew;
    }
  }
  return { nNumDiffRanks, bChanged: nNumChanges !== 0 };
}

/** SortedRanksToEquInfo (ichimap2.c). */
function sortedRanksToEquInfo(nSymmRank, nRank, nAtomNumber, numAtoms) {
  let j = nAtomNumber[0];
  let rOld = nRank[j];
  let rNew = 1;
  nSymmRank[j] = 1;
  for (let i = 1; i < numAtoms; i += 1) {
    j = nAtomNumber[i];
    if (nRank[j] !== rOld) {
      rNew = i + 1;
      rOld = nRank[j];
    }
    nSymmRank[j] = rNew;
  }
}

/** FixCanonEquivalenceInfo (ichicano.c). Returns bChanged (bit 1: symm ranks, bit 2: current ranks). */
function fixCanonEquivalenceInfo(numAtTg, nSymmRank, nCurrRank, nTempRank, nAtomNumber) {
  inchiQsort(nAtomNumber, 0, numAtTg, (a, b) => (nSymmRank[a] - nSymmRank[b]) || a - b);
  const { bChanged: bChangeSymmRank } = sortedEquInfoToRanks(nSymmRank, nTempRank, nAtomNumber, numAtTg);
  const bChangeCurrRank = !sameRanks(nCurrRank, nTempRank, numAtTg);
  if (bChangeCurrRank) nCurrRank.set(nTempRank.subarray(0, numAtTg));
  if (bChangeSymmRank) sortedRanksToEquInfo(nSymmRank, nTempRank, nAtomNumber, numAtTg);
  return (bChangeSymmRank ? 1 : 0) | (bChangeCurrRank ? 2 : 0);
}

/* ------------------------------------------------------- partitions, sets */

/** pBCN->pRankStack seen as Partition pi[]: pi[k] = {Rank, AtNumber}, allocated on first use. */
function partitionAt(pi, k, nMax) {
  if (!pi[k]) pi[k] = { Rank: new Uint16Array(nMax), AtNumber: new Uint16Array(nMax) };
  return pi[k];
}

function partitionIsDiscrete(p, n) {
  for (let i = 0, r = 1; i < n; i += 1, r += 1) {
    if (r !== (MASK & p.Rank[p.AtNumber[i]])) return false;
  }
  return true;
}

function partitionCopy(to, from, n) {
  for (let i = 0; i < n; i += 1) {
    to.AtNumber[i] = from.AtNumber[i];
    to.Rank[i] = from.Rank[i] & MASK;
  }
}

/** PartitionGetFirstCell (ichican2.c): the first non-trivial cell after W[k-2], among the first n positions. */
function partitionGetFirstCell(p, W, k, n) {
  const cell = W[k - 1];
  let i = k > 1 ? W[k - 2].first + 1 : 0;
  if (i < n) {
    for (let r = i + 1; i < n && r === (MASK & p.Rank[p.AtNumber[i]]); i += 1, r += 1);
  }
  if (i < n) {
    cell.first = i;
    const r = MASK & p.Rank[p.AtNumber[i]];
    for (i += 1; i < n && r === (MASK & p.Rank[p.AtNumber[i]]); i += 1);
    cell.next = i;
    return cell.next - cell.first;
  }
  cell.first = INFINITY;
  cell.next = 0;
  return 0;
}

function cellMakeEmpty(W, k) {
  W[k - 1].first = INFINITY;
  W[k - 1].next = 0;
  W[k - 1].prev = -1;
}

/** CellGetMinNode (ichican2.c), USE_AUX_RANKING and USE_AUX_RANKING_ALL = 1. Returns atom+1 or INFINITY. */
function cellGetMinNode(p, cell, v, nAuxRank) {
  if (cell.first > cell.next) return INFINITY;
  let uMinAtNumb = INFINITY;
  if (nAuxRank) {
    let i;
    for (i = cell.first; i < cell.next; i += 1) {
      if (!(p.Rank[p.AtNumber[i]] & MARK)) break;
    }
    if (i === cell.next) return INFINITY;
    let uMinAuxRank = INFINITY;
    let nMinAtNumb = INFINITY;
    let nInpAtNumb;
    let uInpAuxRank;
    if (v) {
      nInpAtNumb = v - 1;
      uInpAuxRank = nAuxRank[nInpAtNumb];
    } else {
      nInpAtNumb = -1;
      uInpAuxRank = 0;
    }
    for (; i < cell.next; i += 1) {
      const nCurAtNumb = p.AtNumber[i];
      if (!(p.Rank[nCurAtNumb] & MARK)) {
        const uCurAuxRank = nAuxRank[nCurAtNumb];
        if ((uCurAuxRank === uInpAuxRank && nCurAtNumb > nInpAtNumb) || uCurAuxRank > uInpAuxRank) {
          if (uCurAuxRank === uMinAuxRank && nCurAtNumb < nMinAtNumb) {
            nMinAtNumb = nCurAtNumb;
          } else if (uCurAuxRank < uMinAuxRank) {
            uMinAuxRank = uCurAuxRank;
            nMinAtNumb = nCurAtNumb;
          }
        }
      }
    }
    uMinAtNumb = nMinAtNumb === INFINITY ? INFINITY : nMinAtNumb;
  } else {
    for (let i = cell.first; i < cell.next; i += 1) {
      const uCurAtNumb = p.AtNumber[i];
      if (uCurAtNumb >= v && !(p.Rank[uCurAtNumb] & MARK) && uCurAtNumb < uMinAtNumb) {
        uMinAtNumb = uCurAtNumb;
      }
    }
  }
  if (uMinAtNumb !== INFINITY) uMinAtNumb += 1;
  return uMinAtNumb;
}

function cellGetNumberOfNodes(p, cell) {
  let num = 0;
  for (let i = cell.first; i < cell.next; i += 1) {
    if (!(MARK & p.Rank[p.AtNumber[i]])) num += 1;
  }
  return num;
}

/** CellIntersectWithSet: mark every vertex of the cell that is not in set l. */
function cellIntersectWithSet(p, cell, sets, l) {
  if (cell.first >= cell.next) return;
  const bits = nodeSet(sets, l);
  for (let i = cell.first; i < cell.next; i += 1) {
    const j = p.AtNumber[i];
    if (!bits[j]) p.Rank[j] |= MARK;
  }
}

/** A NodeSet (bit sets 1..L) as lazily allocated byte arrays; set l is sets.bits[l-1]. */
function newNodeSets(n) {
  return { n, bits: [] };
}

function nodeSet(sets, l) {
  if (!sets.bits[l - 1]) sets.bits[l - 1] = new Uint8Array(sets.n);
  return sets.bits[l - 1];
}

function partitionGetMcrAndFixSet(p, mcrSets, fixSets, n, l) {
  const mcr = nodeSet(mcrSets, l);
  const fix = nodeSet(fixSets, l);
  mcr.fill(0);
  fix.fill(0);
  for (let i = 0, r = 1; i < n; i += 1, r += 1) {
    let j1 = p.AtNumber[i];
    const r1 = MASK & p.Rank[j1];
    if (r === r1) {
      fix[j1] = 1;
      mcr[j1] = 1;
    } else {
      for (r = r1; i + 1 < n && r === (MASK & p.Rank[p.AtNumber[i + 1]]); i += 1) {
        const j2 = p.AtNumber[i + 1];
        if (j1 > j2) j1 = j2;
      }
      mcr[j1] = 1;
    }
  }
}

function partitionSatisfiesLemma225(p, n) {
  let nPartitionSize = 0;
  let nNumNonTrivialCells = 0;
  let num = 0;
  for (let i = 0, r = 1; i < n; i += 1, r += 1) {
    if ((MASK & p.Rank[p.AtNumber[i]]) === r) {
      nPartitionSize += 1;
      if (num) {
        nNumNonTrivialCells += 1;
        num = 0;
      }
    } else {
      num += 1;
    }
  }
  return n <= nPartitionSize + 4 ||
    n === nPartitionSize + nNumNonTrivialCells ||
    n === nPartitionSize + nNumNonTrivialCells + 1;
}

function partitionGetTransposition(from, to, n, gamma) {
  for (let i = 0; i < n; i += 1) gamma[from.AtNumber[i]] = to.AtNumber[i];
}

/** nGetMcr2 (ichican2.c), with its path compression. */
function getMcr(eq, n) {
  let n1 = eq[n];
  if (n === n1) return n;
  let n2;
  while (n1 !== (n2 = eq[n1])) n1 = n2;
  const mcr = n1;
  n1 = n;
  while (mcr !== (n2 = eq[n1])) {
    eq[n1] = mcr;
    n1 = n2;
  }
  return mcr;
}

function join2Mcrs(eq, n1, n2) {
  n1 = getMcr(eq, n1);
  n2 = getMcr(eq, n2);
  if (n1 < n2) {
    eq[n2] = n1;
    return 1;
  }
  if (n2 < n1) {
    eq[n1] = n2;
    return 1;
  }
  return 0;
}

const mcrNode = (eq, v) => 1 + getMcr(eq, v - 1);

/** UnorderedPartitionJoin: p2 := p2 v p1; returns the number of changes. */
function unorderedPartitionJoin(p1, p2, n) {
  let nNumChanges = 0;
  for (let i = 0; i < n; i += 1) {
    const j = p1[i];
    if (j === i || p2[i] === p2[j]) continue;
    nNumChanges += join2Mcrs(p2, i, j);
  }
  return nNumChanges;
}

function transpositionGetMcrAndFixSetAndUnorderedPartition(gamma, mcrSets, fixSets, n, l, p) {
  const mcrBits = nodeSet(mcrSets, l);
  const fixBits = nodeSet(fixSets, l);
  mcrBits.fill(0);
  fixBits.fill(0);
  for (let i = 0; i < n; i += 1) p[i] = INFINITY;
  for (let i = 0; i < n; i += 1) {
    let next = gamma[i];
    let j = next;
    if (j === i) {
      fixBits[i] = 1;
      mcrBits[i] = 1;
      p[i] = next;
    } else if (!(MARK & next)) {
      gamma[i] |= MARK;
      let mcr = Math.min(j, i);
      while (!(MARK & (next = gamma[j]))) {
        gamma[j] |= MARK;
        j = next;
        if (mcr > j) mcr = j;
      }
      mcrBits[mcr] = 1;
      p[mcr] = mcr;
      for (let k = mcr; mcr !== (j = MASK & gamma[k]); k = j) p[j] = mcr;
    }
  }
  for (let i = 0; i < n; i += 1) gamma[i] &= MASK;
}

/* ----------------------------------------------------- connection tables */

/** CTableCreate (ichican2.c), the non-isotopic fields. */
function ctCreate(n, nTg, pCD) {
  const maxlenCt = pCD.nMaxLenLinearCT + 1;
  const maxlenNumH = pCD.NumH ? pCD.maxlenNumH + 1 : 0;
  // the library sizes the level arrays n+1; one level per refinement can reach n_tg+1
  return {
    Ctbl: new Uint16Array(maxlenCt),
    nextCtblPos: new Uint16Array(nTg + 2),
    nextAtRank: new Uint16Array(nTg + 2),
    NumH: maxlenNumH ? new Int16Array(maxlenNumH) : null,
    lenNumH: 0,
    maxlenNumH,
    lenCt: 0,
    nLenCTAtOnly: pCD.nLenCTAtOnly,
    maxlenCt,
    maxVert: n,
    lenPos: 0,
  };
}

function ctPartClear(ct, k) {
  const start = k > 1 ? ct.nextCtblPos[k - 1] : 0;
  if (ct.lenCt - start > 0) ct.Ctbl.fill(0, start, ct.lenCt);
  ct.lenCt = start;
  ct.lenPos = k;
}

/** CtPartFill (ichican2.c): the part of the CT that partition p fixes, at level k. */
function ctPartFill(G, pCD, p, ct, k, n, nTg, nMax) {
  k -= 1;
  let startCtbl;
  let startAtOrd;
  if (k) {
    startCtbl = ct.nextCtblPos[k - 1];
    startAtOrd = ct.nextAtRank[k - 1] - 1;
  } else {
    startCtbl = 0;
    startAtOrd = 0;
  }
  if (startAtOrd < 0) return;
  if (!(startAtOrd < nMax)) return;
  let r = MASK & p.Rank[p.AtNumber[startAtOrd]];
  let i;
  let m;
  for (i = startAtOrd; i < nTg && r === (MASK & p.Rank[m = p.AtNumber[i]]); i += 1, r = (r + 1) & 0xffff) {
    ct.Ctbl[startCtbl++] = r;
    const list = G[m];
    sortNeighListBelow(list, p.Rank, r);
    const nn = list[0];
    let rj;
    for (let j = 1; j <= nn && (rj = MASK & p.Rank[list[j]]) < r; j += 1) ct.Ctbl[startCtbl++] = rj;
  }
  if (pCD.NumH && ct.NumH) {
    let nn = Math.min(n, i);
    let j;
    for (j = startAtOrd; j < nn; j += 1) ct.NumH[j] = pCD.NumH[p.AtNumber[j]];
    for (; j < i; j += 1) {
      let dataPos = n + T_NUM_NO_ISOTOPIC * (p.AtNumber[j] - n);
      for (m = 0; m < T_NUM_NO_ISOTOPIC; m += 1) ct.NumH[nn++] = pCD.NumH[dataPos++];
    }
    ct.lenNumH = nn;
  } else {
    ct.lenNumH = 0;
  }
  ct.lenCt = startCtbl;
  ct.nextCtblPos[k] = startCtbl;
  ct.nextAtRank[k] = r;
  ct.lenPos = k + 1;
}

/** CtPartINCHI_CANON_INFINITY: terminate the CT after level k-1. */
function ctPartInfinity(ct, k) {
  k -= 1;
  const startCtbl = k ? ct.nextCtblPos[k - 1] : 0;
  if (!startCtbl || ct.Ctbl[startCtbl - 1] !== EMPTY_CT) ct.Ctbl[startCtbl] = EMPTY_CT;
}

/**
 * CtPartCompare (ichican2.c) with cmp = NULL and no fixed-H or isotopic
 * layers. Returns 0 or +/-(layer+1) (INCHI_CANON_MIN: positive = Ct1 better).
 */
function ctPartCompare(ct1, ct2, kLeast, k, bOnlyCommon, bSplitTautCompare) {
  let nLayer = 0;
  k -= 1;
  let i = -1;
  let diff = 0;
  let startCt1;
  let startCt2;
  let startAt1;
  let startAt2;
  if (k) {
    startCt1 = ct1.nextCtblPos[k - 1];
    startCt2 = ct2.nextCtblPos[k - 1];
    startAt1 = ct1.nextAtRank[k - 1] - 1;
    startAt2 = ct2.nextAtRank[k - 1] - 1;
  } else {
    startCt1 = startCt2 = 0;
    startAt1 = startAt2 = 0;
  }
  let endCt1 = ct1.nextCtblPos[k];
  let endCt2 = ct2.nextCtblPos[k];
  let endAt1 = ct1.nextAtRank[k] - 1;
  let endAt2 = ct2.nextAtRank[k] - 1;
  const maxVert = Math.min(ct1.maxVert, ct2.maxVert);
  let lenNumH;
  let midCt;
  let midAt;
  let midNumH = 0;
  body: {
    if ((diff = -(startCt1 - startCt2))) {
      if (bOnlyCommon && startCt1 >= ct1.nLenCTAtOnly && startCt2 >= ct2.nLenCTAtOnly &&
        ct1.Ctbl[startCt1] === EMPTY_CT && ct2.Ctbl[startCt2] === EMPTY_CT) {
        return 0;
      }
      if (bOnlyCommon) {
        startCt1 = Math.min(startCt1, startCt2);
        startAt1 = startAt2 = Math.min(startAt1, startAt2);
        if (ct1.lenCt === ct2.lenCt) {
          endCt1 = endCt2 = Math.max(endCt1, endCt2);
          endAt1 = endAt2 = Math.max(endAt1, endAt2);
        }
      } else if (startCt1 > startCt2 && ct1.maxVert > ct2.maxVert && startAt2 === ct2.maxVert) {
        return 0;
      } else {
        break body;
      }
    }
    lenNumH = ct1.lenNumH;
    if ((diff = -(endCt1 - endCt2))) {
      if (bOnlyCommon) {
        endCt1 = Math.min(endCt1, endCt2);
        endAt1 = endAt2 = Math.min(endAt1, endAt2);
        lenNumH = Math.min(ct1.lenNumH, ct2.lenNumH);
      } else if (endCt1 > endCt2 && ct1.maxlenCt > ct2.maxlenCt) {
        if (endAt2 === ct2.maxVert + 1) {
          endAt2 -= 1;
          lenNumH = endAt1 = endAt2;
          endCt2 -= 1;
          endCt1 = endCt2;
          diff = 0;
        } else if (endAt2 === ct2.maxVert) {
          lenNumH = endAt1 = endAt2;
          endCt1 = endCt2;
          diff = 0;
        } else {
          break body;
        }
      } else {
        break body;
      }
    }
    if (bSplitTautCompare) {
      midCt = Math.min(ct1.nLenCTAtOnly, ct2.nLenCTAtOnly);
      if (midCt > endCt1) midCt = endCt1;
      midAt = Math.min(maxVert, endAt1);
    } else {
      midCt = endCt1;
      midAt = endAt1;
    }
    void midAt;
    // layer 0: connection table without t-groups
    for (i = startCt1; i < midCt && ct1.Ctbl[i] === ct2.Ctbl[i]; i += 1);
    if (i < midCt) {
      diff = ct1.Ctbl[i] - ct2.Ctbl[i];
      break body;
    }
    // layer 1: H on non-endpoints
    nLayer += 1;
    if ((diff = -(startAt1 - startAt2))) break body;
    if ((diff = -(endAt1 - endAt2))) break body;
    if (ct1.NumH && ct2.NumH) {
      if (endAt1 < maxVert) midNumH = lenNumH = endAt1;
      else if (bSplitTautCompare) midNumH = maxVert;
      else midNumH = lenNumH;
      for (i = startAt1; i < midNumH && ct1.NumH[i] === ct2.NumH[i]; i += 1);
      if (i < midNumH) {
        diff = ct1.NumH[i] - ct2.NumH[i];
        break body;
      }
    }
    // layer 2: t-group part of the CT and t-group (H, -)
    nLayer += 1;
    for (i = midCt; i < endCt1 && ct1.Ctbl[i] === ct2.Ctbl[i]; i += 1);
    if (i < endCt1) {
      diff = ct1.Ctbl[i] - ct2.Ctbl[i];
      break body;
    }
    if (ct1.NumH && ct2.NumH) {
      for (i = midNumH; i < lenNumH && ct1.NumH[i] === ct2.NumH[i]; i += 1);
      if (i < lenNumH) {
        diff = ct1.NumH[i] - ct2.NumH[i];
        i += endCt1 - midCt;
        break body;
      }
    }
    // layers 3 (fixed H) and 4 (isotopic): absent here
    nLayer += 1;
    nLayer += 1;
  }
  // done:
  diff = -diff;
  if (diff) {
    diff = diff > 0 ? nLayer + 1 : -(nLayer + 1);
    if (kLeast) {
      if (!kLeast[nLayer].k) {
        kLeast[nLayer].k = diff > 0 ? k + 1 : -(k + 1);
        kLeast[nLayer].i = i;
      }
      if (nLayer) diff = 0;
    }
  }
  return diff;
}

/** CtFullCompare (ichican2.c), non-isotopic layers. */
function ctFullCompare(ct1, ct2, bOnlyCommon, bSplitTautCompare) {
  let nLayer = 0;
  let diff = 0;
  let i;
  const k1 = ct1.lenPos - 1;
  const k2 = ct2.lenPos - 1;
  const startCt1 = 0;
  const startAt1 = 0;
  let endCt1 = ct1.nextCtblPos[k1];
  let endCt2 = ct2.nextCtblPos[k2];
  const endAt1 = ct1.nextAtRank[k1] - 1;
  const maxVert = Math.min(ct1.maxVert, ct2.maxVert);
  let lenNumH1;
  let lenNumH2;
  let midNumH = 0;
  body: {
    if (bOnlyCommon) {
      endCt1 = Math.min(endCt1, endCt2);
      endCt1 = endCt2 = Math.min(endCt1, ct1.lenCt);
      if (ct1.Ctbl[endCt1] === EMPTY_CT || ct2.Ctbl[endCt1] === EMPTY_CT) {
        endCt1 = endCt2 = endCt1 - 1;
      }
      lenNumH1 = lenNumH2 = Math.min(ct1.lenNumH, ct2.lenNumH);
    } else {
      if (ct1.Ctbl[endCt1 - 1] === EMPTY_CT) endCt1 -= 1;
      if (ct2.Ctbl[endCt2 - 1] === EMPTY_CT) endCt2 -= 1;
      lenNumH1 = ct1.lenNumH;
      lenNumH2 = ct2.lenNumH;
    }
    if ((diff = -(endCt1 - endCt2))) break body;
    let midCt;
    if (bSplitTautCompare) {
      midCt = Math.min(ct1.nLenCTAtOnly, ct2.nLenCTAtOnly);
      if (midCt > endCt1) midCt = endCt1;
    } else {
      midCt = endCt1;
    }
    for (i = startCt1; i < midCt && ct1.Ctbl[i] === ct2.Ctbl[i]; i += 1);
    if (i < midCt) {
      diff = ct1.Ctbl[i] - ct2.Ctbl[i];
      break body;
    }
    nLayer += 1;
    if (ct1.NumH && ct2.NumH) {
      if ((diff = -(lenNumH1 - lenNumH2))) break body;
      if (endAt1 < maxVert) midNumH = lenNumH1 = endAt1;
      else if (bSplitTautCompare) midNumH = maxVert;
      else midNumH = lenNumH1;
      for (i = startAt1; i < midNumH && ct1.NumH[i] === ct2.NumH[i]; i += 1);
      if (i < midNumH) {
        diff = ct1.NumH[i] - ct2.NumH[i];
        break body;
      }
    }
    nLayer += 1;
    for (i = midCt; i < endCt1 && ct1.Ctbl[i] === ct2.Ctbl[i]; i += 1);
    if (i < endCt1) {
      diff = ct1.Ctbl[i] - ct2.Ctbl[i];
      break body;
    }
    if (ct1.NumH && ct2.NumH) {
      for (i = midNumH; i < lenNumH1 && ct1.NumH[i] === ct2.NumH[i]; i += 1);
      if (i < lenNumH1) {
        diff = ct1.NumH[i] - ct2.NumH[i];
        break body;
      }
    }
    nLayer += 1;
    nLayer += 1;
  }
  diff = -diff;
  if (diff) diff = diff > 0 ? nLayer + 1 : -(nLayer + 1);
  return diff;
}

function newKLeast() {
  const out = [];
  for (let i = 0; i < MAX_LAYERS; i += 1) out.push({ k: 0, i: 0 });
  return out;
}

function clearKLeast(kl) {
  for (const e of kl) {
    e.k = 0;
    e.i = 0;
  }
}

function ctFullCompareLayers(kl) {
  for (let iLayer = 0; iLayer < MAX_LAYERS; iLayer += 1) {
    if (kl[iLayer].k) return kl[iLayer].k > 0 ? iLayer + 1 : -(iLayer + 1);
  }
  return 0;
}

/** CtCompareLayersGetFirstDiff: returns {ret, L, I, k}. */
function ctCompareLayersGetFirstDiff(kl, nOneAdditionalLayer) {
  for (let iLayer = 0; iLayer < MAX_LAYERS; iLayer += 1) {
    if (kl[iLayer].k) return { ret: 1, L: iLayer, I: kl[iLayer].i, k: kl[iLayer].k };
  }
  if (nOneAdditionalLayer) return { ret: 0, L: nOneAdditionalLayer, I: -1, k: 0 };
  return { ret: 0, L: INFINITY, I: -1, k: 0 };
}

function ctPartCompareLayers(kl, lRhoFixPrev, nOneAdditionalLayer) {
  const d = ctCompareLayersGetFirstDiff(kl, nOneAdditionalLayer);
  if (d.ret > 0 && d.L <= lRhoFixPrev) return d.k > 0 ? d.L + 1 : -(d.L + 1);
  return 0;
}

function updateCompareLayers(kl, hzz) {
  for (const e of kl) {
    if (Math.abs(e.k) >= hzz) {
      e.k = 0;
      e.i = 0;
    }
  }
}

/** CtPartCopy (ichican2.c): copy level k of ct2 into ct1. */
function ctPartCopy(ct1, ct2, k) {
  k -= 1;
  let startCt1;
  let startCt2;
  let startAt1;
  let startAt2;
  if (k) {
    startCt1 = ct1.nextCtblPos[k - 1];
    startCt2 = ct2.nextCtblPos[k - 1];
    startAt1 = ct1.nextAtRank[k - 1] - 1;
    startAt2 = ct2.nextAtRank[k - 1] - 1;
  } else {
    startCt1 = startCt2 = 0;
    startAt1 = startAt2 = 0;
  }
  const endCt2 = ct2.nextCtblPos[k];
  const endAt2 = ct2.nextAtRank[k] - 1;
  const len2 = endCt2 - startCt2;
  for (let i = 0; i < len2; i += 1) ct1.Ctbl[startCt1 + i] = ct2.Ctbl[startCt2 + i];
  let len2H = 0;
  if (ct1.NumH && ct2.NumH) {
    len2H = endAt2 - startAt2;
    if (endAt2 > ct2.maxVert) len2H = ct2.lenNumH - startAt2;
    for (let i = 0; i < len2H; i += 1) ct1.NumH[startAt1 + i] = ct2.NumH[startAt2 + i];
  }
  ct1.lenCt = startCt1 + len2;
  ct1.nextCtblPos[k] = startCt1 + len2;
  ct1.nextAtRank[k] = ct2.nextAtRank[k];
  if (len2H) ct1.lenNumH = startAt1 + len2H;
  ct1.lenPos = k + 1;
}

function ctFullCopy(ct1, ct2) {
  for (let k = 0; k < ct2.lenPos; k += 1) ctPartCopy(ct1, ct2, k + 1);
}

/** GetOneAdditionalLayer (ichican2.c), non-isotopic. */
function getOneAdditionalLayer(pCD, fix) {
  if (!fix) return 0;
  let nLastLayer = -1;
  let nNumLast = 0;
  if (pCD.NumH && !fix.NumH) {
    nLastLayer = 1;
    nNumLast += 1;
  }
  if (pCD.nLenCTAtOnly < pCD.nLenLinearCT && fix.nLenCTAtOnly === fix.lenCt) {
    nLastLayer = 2;
    nNumLast += 1;
  }
  return nNumLast === 1 ? nLastLayer : 0;
}

/* --------------------------------------------------------------- the search */

const qzfixOk = (x) => x <= 0;

/** PartitionColorVertex: pi[k] := equitable refinement of pi[k-1] with vertex v individualised. */
function partitionColorVertex(G, pi, kPrev, v, n, nTg, nMax, bDigraph) {
  const p0 = pi[kPrev];
  const p1 = partitionAt(pi, kPrev + 1, nMax);
  const p2 = partitionAt(pi, kPrev + 2, nMax);
  partitionCopy(p1, p0, nTg);
  const sv = v - 1;
  if (sv >= nTg) throw new Error("inchi-canon: vertex out of range");
  const rv = p1.Rank[sv];
  let s = nMax + 1;
  let j;
  for (j = rv - 1; j >= 0 && rv === p1.Rank[s = p1.AtNumber[j]] && s !== sv; j -= 1);
  if (s !== sv) throw new Error("inchi-canon: vertex not found in its cell");
  let r = rv - 1;
  let i;
  for (i = j--; j >= 0 && rv === (r = p1.Rank[s = p1.AtNumber[j]]); i = j, j -= 1) p1.AtNumber[i] = s;
  r = i > 0 ? r + 1 : 1;
  p1.AtNumber[i] = sv;
  p1.Rank[sv] = r;
  if (bDigraph) return differentiateRanks4(nTg, G, 1, p1.Rank, p2.Rank, p1.AtNumber, n);
  return differentiateRanks3(nTg, G, 1, p1.Rank, p2.Rank, p1.AtNumber);
}

/**
 * CanonGraph (ichican2.c), label for label. pi[0] must be equitable. `fix`
 * is pzb_rho_fix (the previous pass's CT, which this pass must reproduce in
 * its shared layers). Returns the best CT; writes nSymmRank, nCanonRank,
 * nAtomNumberCanon.
 */
function canonGraph(n, nTg, nMax, bDigraph, G, pi, nSymmRank, nCanonRank, nAtomNumberCanon, pCD, fix) {
  const nNumLayers = pCD.NumH ? 1 : 0;
  const dig = bDigraph || nNumLayers;
  const bSplitTautCompare = bDigraph || nNumLayers;
  const lab = 1;
  const Lmax = NORMALLY_ALLOWED_MAX_SET_SIZE;
  const nOneAdditionalLayer = getOneAdditionalLayer(pCD, fix);
  const nAux = pCD.nAuxRank;

  const theta = new Uint16Array(nTg);
  const thetaFromGamma = new Uint16Array(nTg);
  const W = [];
  for (let q = 0; q < nTg; q += 1) W.push({ first: 0, next: 0, prev: 0 });
  const v = new Uint16Array(nTg + 1);
  const e = new Int8Array(nTg + 1);
  const Lambda = ctCreate(n, nTg, pCD);
  const zfZeta = ctCreate(n, nTg, pCD);
  const pzbRho = ctCreate(n, nTg, pCD);
  const Omega = newNodeSets(nTg);
  const Phi = newNodeSets(nTg);
  const curNodes = newNodeSets(nTg);
  const gamma = new Uint16Array(nTg);
  const zeta = { Rank: new Uint16Array(nTg), AtNumber: new Uint16Array(nTg) };
  const rho = { Rank: new Uint16Array(nTg), AtNumber: new Uint16Array(nTg) };
  const kLeastRho = newKLeast();
  const kLeastRhoFix = newKLeast();

  let k = 1;
  let index = 0;
  let l = 0;
  let hzRho = 0;
  let hRho = 0;
  let hZeta = 0;
  let hzZeta = 0;
  let tEqZeta = 0;
  let qzbRho = 0;
  let qzbRhoFix = 0;
  let hzbRhoFix = 1;
  let bRhoIsDiscrete = 1;
  let pzbRhoFixReached = 0;
  let lRhoFixPrev = 0;
  let iRhoFixPrev = -1;
  let r = 0;
  let bZetaEqRho = lab;
  let bZetaIsomorph = 0;
  let tvc = 0;
  let tvh = 0;
  let tLemma = 2;

  for (let q = 0; q < nTg; q += 1) theta[q] = q;

  const setFirstDiffFix = () => {
    const d = ctCompareLayersGetFirstDiff(kLeastRhoFix, nOneAdditionalLayer);
    lRhoFixPrev = d.L;
    iRhoFixPrev = d.I;
  };

  let label;
  if (partitionIsDiscrete(pi[k - 1], nTg)) {
    partitionCopy(rho, pi[k - 1], nTg);
    ctPartFill(G, pCD, pi[k - 1], pzbRho, 1, n, nTg, nMax);
    ctPartInfinity(pzbRho, 2);
    label = "exit";
  } else {
    if (!dig && partitionSatisfiesLemma225(pi[0], n)) tLemma = 1;
    ctPartClear(Lambda, 1);
    // L2 (first pass): reach the first leaf and save it in zeta and rho
    while (k) {
      partitionGetFirstCell(pi[k - 1], W, k, n);
      v[k - 1] = cellGetMinNode(pi[k - 1], W[k - 1], 0, nAux);
      e[k - 1] = 0;
      if (dig || !partitionSatisfiesLemma225(pi[k - 1], n)) tLemma = k + 1;
      partitionColorVertex(G, pi, k - 1, v[k - 1], n, nTg, nMax, bDigraph);
      k += 1;
      ctPartFill(G, pCD, pi[k - 1], Lambda, k - 1, n, nTg, nMax);
      if (fix && qzfixOk(qzbRhoFix)) {
        qzbRhoFix = ctPartCompare(Lambda, fix, kLeastRhoFix, k - 1, 1, bSplitTautCompare);
        if (qzfixOk(qzbRhoFix)) hzbRhoFix = k;
      }
      if (lab && qzfixOk(qzbRhoFix)) ctPartCopy(pzbRho, Lambda, k - 1);
      ctPartCopy(zfZeta, Lambda, k - 1);
      if (partitionIsDiscrete(pi[k - 1], n)) break;
    }
    hZeta = tEqZeta = hzZeta = k;
    ctPartInfinity(zfZeta, k);
    partitionCopy(zeta, pi[k - 1], nTg);
    if (fix) {
      if (qzbRhoFix === 0) {
        qzbRhoFix = ctFullCompare(Lambda, fix, 1, bSplitTautCompare);
        if (qzbRhoFix > 0) hzbRhoFix = 1;
      }
      if (hzbRhoFix > 1) partitionCopy(rho, pi[hzbRhoFix - 1], nTg);
      hzRho = hRho = hzbRhoFix;
      bRhoIsDiscrete = hzbRhoFix === k ? 1 : 0;
      if (bRhoIsDiscrete) {
        ctPartInfinity(pzbRho, k);
        pzbRhoFixReached = !qzbRhoFix ? 1 : 0;
        setFirstDiffFix();
      }
    } else {
      partitionCopy(rho, pi[k - 1], nTg);
      hzRho = hRho = k;
      ctPartInfinity(pzbRho, k);
    }
    qzbRho = 0;
    r = k;
    v[k - 1] = INFINITY;
    cellMakeEmpty(W, k);
    k -= 1;
    label = "L13";
  }

  for (;;) {
    switch (label) {
      case "L2": {
        partitionColorVertex(G, pi, k - 1, v[k - 1], n, nTg, nMax, bDigraph);
        k += 1;
        ctPartFill(G, pCD, pi[k - 1], Lambda, k - 1, n, nTg, nMax);
        e[k - 1] = 0;
        v[k - 1] = INFINITY;
        cellMakeEmpty(W, k);
        if (hzZeta === k - 1 && ctPartCompare(Lambda, zfZeta, null, k - 1, 0, bSplitTautCompare) === 0) {
          hzZeta = k;
        }
        if (fix && !qzbRhoFix) {
          qzbRhoFix = ctPartCompare(Lambda, fix, kLeastRhoFix, k - 1, 1, bSplitTautCompare);
          if (!qzbRhoFix && bRhoIsDiscrete) {
            qzbRhoFix = ctPartCompareLayers(kLeastRhoFix, lRhoFixPrev, nOneAdditionalLayer);
            if (qzbRhoFix) {
              const lDiff = Math.abs(qzbRhoFix) - 1;
              // sic: (L_rho_fix_diff == (L_rho_fix_prev && ...)) as the library writes it
              if (lDiff < lRhoFixPrev ||
                lDiff === ((lRhoFixPrev && kLeastRhoFix[lDiff].i < iRhoFixPrev) ? 1 : 0)) {
                qzbRhoFix = lDiff + 1;
              }
            }
          }
        }
        if (fix && qzfixOk(qzbRhoFix)) hzbRhoFix = k;
        if (lab && qzfixOk(qzbRhoFix)) {
          if (hzRho === k - 1 && !qzbRho && bRhoIsDiscrete) {
            qzbRho = ctPartCompare(Lambda, pzbRho, kLeastRho, k - 1, 0, bSplitTautCompare);
            if (!qzbRho && bRhoIsDiscrete) {
              qzbRho = ctPartCompareLayers(kLeastRho, lRhoFixPrev, 0);
              if (qzbRho) {
                const lDiff = Math.abs(qzbRho) - 1;
                if (lDiff < lRhoFixPrev ||
                  lDiff === ((lRhoFixPrev && kLeastRho[lDiff].i < iRhoFixPrev) ? 1 : 0)) {
                  qzbRho = -(lDiff + 1);
                }
              }
            }
            if (!qzbRho) hzRho = k;
          }
          if (qzbRho > 0 || (!qzbRho && !bRhoIsDiscrete)) {
            if (!nNumLayers) ctPartCopy(pzbRho, Lambda, k - 1);
          }
        }
        // L3:
        if (hzZeta === k || hzRho === k || (lab && qzbRho >= 0 && qzfixOk(qzbRhoFix))) {
          // L4:
          if (partitionIsDiscrete(pi[k - 1], n)) {
            label = "L7";
            break;
          }
          partitionGetFirstCell(pi[k - 1], W, k, n);
          v[k - 1] = cellGetMinNode(pi[k - 1], W[k - 1], 0, nAux);
          if (!(!dig && partitionSatisfiesLemma225(pi[k - 1], n))) tLemma = k + 1;
          e[k - 1] = 0;
          label = "L2";
          break;
        }
        label = "L6";
        break;
      }
      case "L6": {
        const k2 = k;
        k = Math.min(tLemma - 1, Math.max(tEqZeta - 1, hzRho));
        if (k2 === tLemma) {
          label = "L13";
          break;
        }
        if (dig) {
          label = "L13";
          break;
        }
        l = Math.min(l + 1, Lmax);
        partitionGetMcrAndFixSet(pi[tLemma - 1], Omega, Phi, nTg, l);
        label = "L12";
        break;
      }
      case "L7": {
        if (hZeta === 0) throw new Error("inchi-canon: CT_CANON_ERR");
        if (k !== hzZeta) {
          label = "L8";
          break;
        }
        if (ctFullCompare(Lambda, zfZeta, 0, bSplitTautCompare) === 0) {
          partitionGetTransposition(zeta, pi[k - 1], nTg, gamma);
          bZetaIsomorph = 1;
          label = "L10";
          break;
        }
        if (!nNumLayers) throw new Error("inchi-canon: CanonGraph -2");
        label = "L8";
        break;
      }
      case "L8": {
        if (!lab || (qzbRho < 0 && (!fix || qzbRhoFix > 0))) {
          label = "L6";
          break;
        }
        if (fix && qzbRhoFix === 0) {
          // CtFullCompareLayers, overridden by CtFullCompare when they disagree (the library's own "debug" path)
          qzbRhoFix = ctFullCompareLayers(kLeastRhoFix);
          const alt = ctFullCompare(Lambda, fix, 1, bSplitTautCompare);
          if (qzbRhoFix !== alt) qzbRhoFix = alt;
          if (!pzbRhoFixReached) pzbRhoFixReached = !qzbRhoFix ? 1 : 0;
          if (qzbRhoFix > 0) {
            qzbRhoFix = 0;
            label = "L6";
            break;
          }
          qzbRhoFix = 0;
        }
        if (qzbRho < 0) {
          label = "L6";
          break;
        }
        if (qzbRho > 0 || !bRhoIsDiscrete) {
          label = "L9";
          break;
        }
        if (k < r) {
          label = "L9";
          break;
        }
        qzbRho = ctFullCompareLayers(kLeastRho);
        const alt = ctFullCompare(Lambda, pzbRho, 0, bSplitTautCompare);
        if (qzbRho !== alt) qzbRho = alt;
        if (qzbRho > 0) {
          label = "L9";
          break;
        }
        if (qzbRho < 0) {
          qzbRho = 0;
          label = "L6";
          break;
        }
        if (r !== k) r = k;
        partitionGetTransposition(pi[k - 1], rho, nTg, gamma);
        bZetaIsomorph = 0;
        label = "L10";
        break;
      }
      case "L9": {
        partitionCopy(rho, pi[k - 1], nTg);
        if (nNumLayers) ctFullCopy(pzbRho, Lambda);
        bZetaEqRho = 0;
        qzbRho = 0;
        setFirstDiffFix();
        clearKLeast(kLeastRho);
        hRho = hzRho = k;
        ctPartInfinity(pzbRho, k);
        bRhoIsDiscrete = 1;
        label = "L6";
        break;
      }
      case "L10": {
        void bZetaEqRho;
        void bZetaIsomorph;
        l = Math.min(l + 1, Lmax);
        transpositionGetMcrAndFixSetAndUnorderedPartition(gamma, Omega, Phi, nTg, l, thetaFromGamma);
        if (!unorderedPartitionJoin(thetaFromGamma, theta, nTg)) {
          label = "L11";
          break;
        }
        if (tvc === mcrNode(theta, tvc)) {
          label = "L11";
          break;
        }
        k = hZeta;
        label = "L13";
        break;
      }
      case "L11": {
        k = lab ? hRho : hZeta;
        label = "L12";
        break;
      }
      case "L12": {
        if (e[k - 1] === 1 && v[k - 1] !== INFINITY) cellIntersectWithSet(pi[k - 1], W[k - 1], Omega, l);
        label = "L13";
        break;
      }
      case "L13": {
        if (k === 0) {
          label = "exit";
          break;
        }
        if (lab && k < hRho) hRho = k;
        if (k > hZeta) {
          if (v[k - 1] === INFINITY) {
            k -= 1;
            label = "L13";
            break;
          }
          label = "L17";
          break;
        }
        if (k === hZeta) {
          label = "L14";
          break;
        }
        hZeta = k;
        tvc = tvh = cellGetMinNode(pi[k - 1], W[k - 1], 0, nAux);
        label = "L14";
        break;
      }
      case "L14": {
        if (mcrNode(theta, v[k - 1]) === mcrNode(theta, tvh)) index += 1;
        v[k - 1] = cellGetMinNode(pi[k - 1], W[k - 1], v[k - 1], nAux);
        if (v[k - 1] === INFINITY) {
          label = "L16";
          break;
        }
        if (v[k - 1] !== mcrNode(theta, v[k - 1])) {
          label = "L14";
          break;
        }
        label = "L15";
        break;
      }
      case "L15": {
        tLemma = Math.min(tLemma, k + 1);
        hzZeta = Math.min(hzZeta, k);
        if (lab) {
          if (hzRho >= k) qzbRho = 0;
          if (hzRho > k) hzRho = k;
          updateCompareLayers(kLeastRho, hzRho);
        }
        if (fix) {
          if (hzbRhoFix >= k) qzbRhoFix = 0;
          if (hzbRhoFix > k) hzbRhoFix = k;
          updateCompareLayers(kLeastRhoFix, hzbRhoFix);
        }
        label = "L2";
        break;
      }
      case "L16": {
        if (tEqZeta === k + 1 && index === cellGetNumberOfNodes(pi[k - 1], W[k - 1])) tEqZeta = k;
        index = 0;
        k -= 1;
        label = "L13";
        break;
      }
      case "L17": {
        if (e[k - 1] === 0 && v[k - 1] !== INFINITY) {
          const cur = nodeSet(curNodes, 1);
          cur.fill(0);
          for (let q = 0; q < k - 1; q += 1) cur[v[q] - 1] = 1;
          for (let q = 1; q <= l; q += 1) {
            const phi = nodeSet(Phi, q);
            let all = true;
            for (let b = 0; b < nTg; b += 1) {
              if (cur[b] && !phi[b]) {
                all = false;
                break;
              }
            }
            if (all) cellIntersectWithSet(pi[k - 1], W[k - 1], Omega, q);
          }
        }
        e[k - 1] = 1;
        v[k - 1] = cellGetMinNode(pi[k - 1], W[k - 1], v[k - 1], nAux);
        if (v[k - 1] !== INFINITY) {
          label = "L15";
          break;
        }
        k -= 1;
        label = "L13";
        break;
      }
      case "exit": {
        if (!bRhoIsDiscrete) throw new Error("inchi-canon: CT_CANON_ERR (rho not discrete)");
        if (fix && ctFullCompare(fix, pzbRho, 1, bSplitTautCompare)) {
          throw new Error("inchi-canon: CT_CANON_ERR (fixed CT not reproduced)");
        }
        nSymmRank.fill(0, 0, nTg);
        for (let q = 0; q < nTg; q += 1) {
          const at = rho.AtNumber[q];
          const k2 = mcrNode(theta, at + 1) - 1;
          if (!nSymmRank[k2] || nSymmRank[k2] > rho.Rank[at]) nSymmRank[k2] = rho.Rank[at];
        }
        for (let q = 0; q < nTg; q += 1) {
          const at = rho.AtNumber[q];
          const k2 = mcrNode(theta, at + 1) - 1;
          nSymmRank[at] = nSymmRank[k2];
        }
        nCanonRank.set(rho.Rank.subarray(0, nTg));
        nAtomNumberCanon.set(rho.AtNumber.subarray(0, nTg));
        return pzbRho;
      }
      default:
        throw new Error(`inchi-canon: unknown label ${label}`);
    }
  }
}

/* ------------------------------------------------------------ invariants */

/** FillOutAtomInvariant2 for the hydrogen-less skeleton (bTautGroupsOnly = 0, no t-groups). */
function skeletonInvariants(comp, numAtoms) {
  const symbols = comp.atoms.map((a) => {
    const s = ELEMENT_SYMBOLS[a.z - 1] ?? "?";
    return s[0] + s.slice(1).toLowerCase(); // the library's elname: "Cl", not "CL"
  });
  let nNumCarbon = 0;
  let nNumH = 0;
  const others = [];
  const code = (s) => (s.length > 1 ? s.slice(0, 2) : `${s} `);
  for (const s of symbols) {
    if (s === "C") nNumCarbon += 1;
    else if (s === "H" || s === "D" || s === "T") nNumH += 1;
    else if (!others.includes(code(s))) others.push(code(s));
  }
  // qsort with memcmp of two bytes: a total order on distinct codes
  others.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const list = [];
  if (nNumCarbon) list.push("C ");
  list.push(...others);
  if (nNumH) list.push("H ");
  const inv = [];
  for (let i = 0; i < numAtoms; i += 1) {
    const x = newInvariant();
    // strstr over the concatenated two-byte codes: the first match may straddle two codes
    const flat = list.join("");
    const pos = flat.indexOf(code(symbols[i]));
    x.val[AT_INV_HILL_ORDER] = pos >= 0 ? Math.floor(pos / 2) + 1 : list.length;
    x.val[AT_INV_NUM_CONNECTIONS] = comp.atoms[i].neighbors.length;
    inv.push(x);
  }
  return inv;
}

/* ------------------------------------------------------------- the passes */

/**
 * The InChI library's canonical numbering of one connected component.
 *
 *   comp = { atoms: [{ z, neighbors: [atom indices], numH, endpoint }],
 *            tgroups: [{ numH, numMinus, endpoints: [atom indices] }],
 *            considerTaut }
 *
 * in INPUT numbering, as the library's normalised structure stands just
 * before canonicalization: hydrogens are not atoms, `numH` is the H that is
 * NOT mobile (it is ignored on an endpoint, as the library ignores it),
 * `endpoint` is 0 or the 1-based index of the atom's t-group, and t-group
 * g's mobile H and (-) are `numH` / `numMinus` (the /h layer's (H<numH>-<numMinus>,...)).
 * `considerTaut` is the library's FLAG_NORM_CONSIDER_TAUT (protons were added,
 * removed or moved by normalisation): with it, the Base pass runs even when
 * there is no t-group, as the library does.
 * The order of `atoms`, and of `tgroups`, is the library's: they decide which
 * of several automorphic numberings is reported. `endpoints` may be listed in
 * any order - the library keeps them by atom index.
 *
 * Returns { rank, symmRank, tgroupRank }: rank[i] is atom i's canonical
 * number (1-based, as in /c; AuxInfo /N lists the atoms by it), symmRank[i]
 * its constitutional equivalence class (nSymmRank: equal values are atoms no
 * constitutional layer tells apart), and tgroupRank[g] t-group g's position
 * (1-based) among the t-groups in canonical order, which is the order /h
 * writes them in.
 *
 * STEREO. With `comp.stereo0D` - exactly what RDKit's MolToInchi passes, in
 * component indices: {type: 't', central, neighbor: [4 indices; the central
 * atom itself at [0] when it has 3 neighbours], parity: 'odd'|'even'} and
 * {type: 'b', neighbor: [L, a, b, R], parity: 'odd'|'even'|'unknown'} - the
 * perception reads the library's normalised structure (inp_ATOM as
 * set_stereo_parity sees it), so each atom also needs
 *   bondTypes        one library bond type per neighbour, AFTER normalisation:
 *                    1 single, 2 double, 3 triple, 4 alternating, 8 tautomeric,
 *                    9 alt12ns (mark_alt_bonds_and_taut_groups). Kekule bonds
 *                    are not the same input: they change /b and /N measurably.
 *   chemBondsValence sum of bond orders as the library counts it (default: sum of bondTypes)
 *   hTotal           all implicit H on the atom, endpoints included (default: numH)
 *   charge, radical  formal charge; 0 or the library's RADICAL_* value
 *   cPoint           non-zero for a (+)-charge group atom (c_point)
 *   inpEndpoint      the endpoint before charge-only t-groups are dropped (default: endpoint)
 *   origIndex        the atom's input number, when the component is a subset (default: index)
 * and `comp.removedH` lists explicit terminal H the library removed but a 0D
 * parity names: [{neighbor, origIndex}]; stereo0D refers to removedH[k] as
 * atoms.length + k.
 * The result then adds { stereoCentres: [{atom, rank, parity}], stereoBonds:
 * [{a, b, rankA, rankB, parity}], inverted, absolute }: parity is '-', '+',
 * 'u' or '?' as /t and /b write it, in /t and /b order; `inverted` is /m1
 * (else /m0) and `absolute` is /s1, both meaningful only when there are
 * centres; and `rank` / `tgroupRank` become the stereo-tie-broken numbering
 * (the inverted one when /m1), which is what AuxInfo /N lists.
 */
export function canonicalNumbering(comp) {
  const numAtoms = comp.atoms.length;
  const tgroups = comp.tgroups ?? [];
  // GetBaseCanonRanking takes the tautomeric (Base) pass when there are
  // t-groups OR when normalisation moved protons (FLAG_NORM_CONSIDER_TAUT)
  const bReqTaut = tgroups.length > 0 || Boolean(comp.considerTaut);
  const numAtTg = numAtoms + tgroups.length;
  const numMax = numAtTg;
  if (numAtoms === 0) return { rank: [], symmRank: [], tgroupRank: [] };

  for (let i = 0; i < numAtoms; i += 1) {
    const g = comp.atoms[i].endpoint | 0;
    if (g < 0 || g > tgroups.length) throw new Error(`inchi-canon: atom ${i} has endpoint ${g}`);
  }
  // nEndpointAtomNumber: each t-group's endpoints by atom index (CountTautomerGroups)
  const tgEndpoints = tgroups.map(() => []);
  for (let i = 0; i < numAtoms; i += 1) {
    const g = comp.atoms[i].endpoint | 0;
    if (g) tgEndpoints[g - 1].push(i);
  }
  tgroups.forEach((t, g) => {
    if (t.endpoints && t.endpoints.length !== tgEndpoints[g].length) {
      throw new Error(`inchi-canon: t-group ${g + 1} lists ${t.endpoints.length} endpoints, atoms say ${tgEndpoints[g].length}`);
    }
  });

  // CreateNeighList: <count><neighbours...>[<t-group vertex>]
  const makeNeighList = (withTGroups) => {
    const out = [];
    for (let i = 0; i < numAtoms; i += 1) {
      const nb = comp.atoms[i].neighbors;
      const ep = withTGroups ? comp.atoms[i].endpoint | 0 : 0;
      const list = new Uint16Array(1 + nb.length + (ep ? 1 : 0));
      let len = 1;
      for (const j of nb) list[len++] = j;
      if (ep) list[len++] = numAtoms + ep - 1;
      list[0] = len - 1;
      out.push(list);
    }
    if (withTGroups) {
      tgEndpoints.forEach((eps) => {
        const list = new Uint16Array(1 + eps.length);
        list[0] = eps.length;
        eps.forEach((a, j) => { list[1 + j] = a; });
        out.push(list);
      });
    }
    return out;
  };
  const neighTaut = bReqTaut ? makeNeighList(true) : null;
  const neighNon = makeNeighList(false);

  // GetCanonLengths
  let nNumBonds = 0;
  for (const a of comp.atoms) nNumBonds += a.neighbors.length;
  nNumBonds = Math.floor(nNumBonds / 2);
  const nLenCTAtOnly = nNumBonds + numAtoms;
  let nLenCT = nLenCTAtOnly;
  if (bReqTaut) {
    for (const eps of tgEndpoints) nLenCT += eps.length;
    nLenCT += tgroups.length;
  }
  nLenCT = Math.max(1, nLenCT);

  const nSymmRankNoH = new Uint16Array(numMax);
  const nCanonRankNoH = new Uint16Array(numMax);
  const nAtomNumberCanonNoH = new Uint16Array(numMax);
  const nRank = new Uint16Array(numMax);
  const nAtomNumber = new Uint16Array(numMax);
  const nTempRank = new Uint16Array(numMax);
  const nRankAux = new Uint16Array(numMax);
  const nAtomNumberAux = new Uint16Array(numMax);

  // NoH: the hydrogen-less skeleton
  const inv = skeletonInvariants(comp, numAtoms);
  let nNumCurrRanks = setInitialRanks2(numAtoms, inv, nRank, nAtomNumber);
  nNumCurrRanks = differentiateRanks2(numAtoms, neighNon, nNumCurrRanks, nRank, nTempRank, nAtomNumber);
  const pi = [{ Rank: nRank, AtNumber: nAtomNumber }];

  const pCDOther = {
    NumH: null, maxlenNumH: 0, nAuxRank: null,
    nMaxLenLinearCT: nLenCTAtOnly + 1, nLenLinearCT: nLenCTAtOnly, nLenCTAtOnly,
  };
  let ctNoH = canonGraph(numAtoms, numAtoms, numMax, 0, neighNon, pi,
    nSymmRankNoH, nCanonRankNoH, nAtomNumberCanonNoH, pCDOther, null);
  const bChanged = fixCanonEquivalenceInfo(numAtoms, nSymmRankNoH, nRank, nTempRank, nAtomNumber);
  if (bChanged & 3) {
    ctNoH = canonGraph(numAtoms, numAtoms, numMax, 0, neighNon, pi,
      nSymmRankNoH, nCanonRankNoH, nAtomNumberCanonNoH, pCDOther, null);
  }

  // NoTautH: plus the H on atoms that are not endpoints
  const nSymmRankNoTautH = new Uint16Array(numMax);
  const nCanonRankNoTautH = new Uint16Array(numMax);
  const nAtomNumberCanonNoTautH = new Uint16Array(numMax);
  const numHNoTautH = new Int16Array(numAtoms + 1);
  for (let i = 0; i < numAtoms; i += 1) {
    const a = comp.atoms[i];
    numHNoTautH[i] = !a.endpoint && a.numH ? a.numH + BASE_H_NUMBER : EMPTY_H_NUMBER;
  }
  pCDOther.NumH = numHNoTautH;
  pCDOther.maxlenNumH = numAtoms + 1;
  pCDOther.nAuxRank = null;
  nTempRank.fill(0);
  for (let i = 0; i < numAtoms; i += 1) {
    if (nTempRank[nSymmRankNoH[i] - 1] < i) nTempRank[nSymmRankNoH[i] - 1] = i;
  }
  let needNoTautH = false;
  for (let i = 0; i < numAtoms; i += 1) {
    if (numHNoTautH[i] !== numHNoTautH[nTempRank[nSymmRankNoH[i] - 1]]) {
      needNoTautH = true;
      break;
    }
  }
  let ctNoTautH;
  if (needNoTautH) {
    const aux = [];
    for (let i = 0; i < numMax; i += 1) aux.push(newInvariant());
    for (let i = 0; i < numAtoms; i += 1) {
      aux[i].val[0] = nSymmRankNoH[i];
      aux[i].val[1] = numHNoTautH[i] & 0xffff;
    }
    nNumCurrRanks = setInitialRanks2(numAtoms, aux, nRankAux, nAtomNumberAux);
    differentiateRanks2(numAtoms, neighNon, nNumCurrRanks, nRankAux, nTempRank, nAtomNumberAux);
    pCDOther.nAuxRank = nRankAux;
    ctNoTautH = canonGraph(numAtoms, numAtoms, numMax, 1, neighNon, pi,
      nSymmRankNoTautH, nCanonRankNoTautH, nAtomNumberCanonNoTautH, pCDOther, ctNoH);
  } else {
    ctNoTautH = ctCreate(numAtoms, numAtoms, pCDOther);
    ctFullCopy(ctNoTautH, ctNoH);
    for (let i = 0; i < numAtoms; i += 1) ctNoTautH.NumH[nCanonRankNoH[i] - 1] = numHNoTautH[i];
    ctNoTautH.lenNumH = numAtoms;
    nSymmRankNoTautH.set(nSymmRankNoH.subarray(0, numAtoms));
    nCanonRankNoTautH.set(nCanonRankNoH.subarray(0, numAtoms));
    nAtomNumberCanonNoTautH.set(nAtomNumberCanonNoH.subarray(0, numAtoms));
  }

  if (!bReqTaut) {
    return finishNumbering(comp, {
      numAtoms, numAtTg: numAtoms, tgroups, tgEndpoints, neighList: neighNon,
      nCanonRank: nCanonRankNoTautH, nAtomNumberCanon: nAtomNumberCanonNoTautH, nSymmRank: nSymmRankNoTautH,
    });
  }

  // Base: the t-groups as vertices after every atom, their (H, -) as a layer
  const nSymmRankBase = new Uint16Array(numMax);
  const nCanonRankBase = new Uint16Array(numMax);
  const nAtomNumberCanonBase = new Uint16Array(numMax);
  const maxlenNumH = numAtoms + T_NUM_NO_ISOTOPIC * (numAtTg - numAtoms) + 1;
  const numH = new Int16Array(maxlenNumH);
  for (let i = 0; i < numAtoms; i += 1) {
    const a = comp.atoms[i];
    numH[i] = !a.endpoint && a.numH ? a.numH + BASE_H_NUMBER : EMPTY_H_NUMBER;
  }
  let kk = numAtoms;
  for (const t of tgroups) {
    const nums = [t.numH | 0, t.numMinus | 0];
    for (let j = 0; j < T_NUM_NO_ISOTOPIC; j += 1) numH[kk++] = nums[j] ? nums[j] + BASE_H_NUMBER : EMPTY_H_NUMBER;
  }
  const pCDBase = {
    NumH: numH, maxlenNumH, nAuxRank: null,
    nMaxLenLinearCT: nLenCT + 1, nLenLinearCT: nLenCT, nLenCTAtOnly,
  };
  // FillOutAtomInvariant2(bTautGroupsOnly = 1): zero for atoms, then the NoH ranks
  const tinv = [];
  for (let i = 0; i < numMax; i += 1) tinv.push(newInvariant());
  tgroups.forEach((t, g) => {
    const x = tinv[numAtoms + g];
    x.val[AT_INV_HILL_ORDER] = numAtTg;
    x.val[AT_INV_NUM_CONNECTIONS] = MAXVAL + 1;
    x.val[AT_INV_NUM_TG_ENDPOINTS] = tgEndpoints[g].length;
    // sic: both counts go to AT_INV_TAUT_ISO + j, not AT_INV_TG_NUMBERS + j
    x.val[AT_INV_TAUT_ISO + 0] = t.numH | 0;
    x.val[AT_INV_TAUT_ISO + 1] = t.numMinus | 0;
  });
  for (let i = 0; i < numAtoms; i += 1) tinv[i].val[0] = pi[0].Rank[i];
  nNumCurrRanks = setInitialRanks2(numAtTg, tinv, nRank, nAtomNumber);
  differentiateRanks4(numAtTg, neighTaut, nNumCurrRanks, nRank, nTempRank, nAtomNumber, numAtoms);
  const aux = [];
  for (let i = 0; i < numMax; i += 1) aux.push(newInvariant());
  for (let i = 0; i < numAtoms; i += 1) {
    aux[i].val[0] = nSymmRankNoTautH[i];
    aux[i].val[1] = numH[i] & 0xffff;
  }
  for (let j = numAtoms; j < numAtTg; j += 1) aux[j].val[0] = nRank[j];
  nNumCurrRanks = setInitialRanks2(numAtTg, aux, nRankAux, nAtomNumberAux);
  differentiateRanks4(numAtTg, neighTaut, nNumCurrRanks, nRankAux, nTempRank, nAtomNumberAux, numAtoms);
  pCDBase.nAuxRank = nRankAux;
  canonGraph(numAtoms, numAtTg, numMax, 1, neighTaut, pi,
    nSymmRankBase, nCanonRankBase, nAtomNumberCanonBase, pCDBase, ctNoTautH);

  return finishNumbering(comp, {
    numAtoms, numAtTg, tgroups, tgEndpoints, neighList: neighTaut,
    nCanonRank: nCanonRankBase, nAtomNumberCanon: nAtomNumberCanonBase, nSymmRank: nSymmRankBase,
  });
}

/** The constitutional result, then (with comp.stereo0D) the stereo half. */
function finishNumbering(comp, c) {
  const { numAtoms, numAtTg } = c;
  const result = {
    rank: Array.from(c.nCanonRank.subarray(0, numAtoms)),
    symmRank: Array.from(c.nSymmRank.subarray(0, numAtoms)),
    tgroupRank: [],
  };
  for (let g = 0; g < numAtTg - numAtoms; g += 1) result.tgroupRank.push(c.nCanonRank[numAtoms + g] - numAtoms);
  if (comp.stereo0D) Object.assign(result, stereoNumbering(comp, c));
  return result;
}

/* ===================================================================== */
/*                                STEREO                                  */
/* ===================================================================== */
/*
 * The stereo half: which stereo elements the library keeps, the numbering
 * after it breaks constitutional ties by stereo, and the /t, /b, /m, /s
 * content. Ported from ichister.c (perception, 0D parities only - the
 * geometry branches are not reached because RDKit passes no coordinates),
 * ichicans.c (FillOutStereoParities and the "known in advance" passes),
 * ichimap1.c / ichimap2.c / ichimap4.c (map_stereo_bonds4 / map_stereo_atoms4,
 * NumberOfTies, BreakNeighborsTie, RemoveCalculatedNonStereo) and
 * ichicano.c (Canon_INChI3's non-isotopic stereo part), ichimak2.c
 * (CopyLinearCTStereoToINChIStereo, UnmarkAllUndefinedUnknownStereo).
 */

// extr_ct.h, mode.h, ichister.h, inpdef.h
const AB_PARITY_NONE = 0;
const AB_PARITY_ODD = 1;
const AB_PARITY_EVEN = 2;
const AB_PARITY_UNKN = 3;
const AB_PARITY_UNDF = 4;
const AB_PARITY_IISO = 5;
const AB_PARITY_CALC = 6;
const AB_PARITY_0D = 8;
const AB_INV_PARITY_BITS = AB_PARITY_ODD ^ AB_PARITY_EVEN;
const BITS_PARITY = 0x07;
const MASK_CUMULENE_LEN = 0x38;
const KNOWN_PARITIES_EQL = 0x40;
const MULT_STEREOBOND = 0x08;
const MAX_CUMULENE_LEN = 2;
const MIN_DOT_PROD = 50;
const MAX_NUM_STEREO_BONDS = 3;
const MAX_NUM_STEREO_BOND_NEIGH = 3;
const MIN_NUM_STEREO_BOND_NEIGH = 2;
const MAX_NUM_STEREO_ATOM_NEIGH = 4;
const NUM_H_ISOTOPES = 3;
const MAX_ATOMS = 32766;
const BOND_SINGLE = 1;
const BOND_DOUBLE = 2;
const BOND_TRIPLE = 3;
const BOND_ALTERN = 4;
const BOND_TAUTOM = 8;
const BOND_ALT12NS = 9;
const BOND_MARK_ALL = 0xf0;
const STEREO_DBLE_EITHER = 3;
const FlagSC_0D = 1;
const FlagSB_0D = 2;
const PES_BIT_PHOSPHINE_STEREO = 2;
const PES_BIT_ARSINE_STEREO = 4;
const CMODE_NO_ALT_SBONDS = 0x000100;
const MIN_SB_RING_SIZE = 8;
// ichierr.h
const CT_ERR_FIRST = -30000;
const CT_OVERFLOW = CT_ERR_FIRST - 0;
const CT_OUT_OF_RAM = CT_ERR_FIRST - 2;
const CT_MAPCOUNT_ERR = CT_ERR_FIRST - 7;
const CT_TIMEOUT_ERR = CT_ERR_FIRST - 8;
const CT_ISO_H_ERR = CT_ERR_FIRST - 9;
const CT_STEREOCOUNT_ERR = CT_ERR_FIRST - 10;
const CT_STEREOBOND_ERROR = CT_ERR_FIRST - 12;
const CT_CALC_STEREO_ERR = CT_ERR_FIRST - 15;
const CT_CANON_ERR = CT_ERR_FIRST - 16;
const CT_STEREO_CANON_ERR = CT_ERR_FIRST - 17;
const CT_ERR_MIN = CT_ERR_FIRST - 19;
const CT_ERR_MAX = CT_ERR_FIRST;
const returnedError = (v) => CT_ERR_MIN <= v && v <= CT_ERR_MAX;

const PARITY_VAL = (x) => x & BITS_PARITY;
const ATOM_PARITY_KNOWN = (x) => 1 <= x && x <= 4;
const ATOM_PARITY_WELL_DEF = (x) => 1 <= x && x <= 2;
const ATOM_PARITY_NOT_UNKN = (x) => ATOM_PARITY_KNOWN(x) && x !== AB_PARITY_UNKN;
const PARITY_KNOWN = (x) => 1 <= PARITY_VAL(x) && PARITY_VAL(x) <= 4;
const PARITY_WELL_DEF = (x) => 1 <= PARITY_VAL(x) && PARITY_VAL(x) <= 2;
const PARITY_CALCULATE = (x) => AB_PARITY_CALC === PARITY_VAL(x);
const ALL_BUT_PARITY = (x) => x & ~BITS_PARITY;
const BOND_CHAIN_LEN = (x) => (x & MASK_CUMULENE_LEN) / MULT_STEREOBOND;
const IS_ALLENE_CHAIN = (x) => ((x & MASK_CUMULENE_LEN) / MULT_STEREOBOND) % 2;
const MAKE_BITS_CUMULENE_LEN = (x) => x * MULT_STEREOBOND;
const sChar = (x) => ((x & 0xff) ^ 0x80) - 0x80; // (S_CHAR) cast

/** insertions_sort (ichisort.c) returning the number of transpositions; a[] holds the keys. */
function insertionsSortCount(a, base, num, comp) {
  let numTrans = 0;
  for (let k = 1, pk = base; k < num; k += 1, pk += 1) {
    let i = pk + 1;
    let j = pk + 1;
    while (j > base) {
      i -= 1;
      if (!(comp(a[i], a[j]) > 0)) break;
      const t = a[i];
      a[i] = a[j];
      a[j] = t;
      numTrans += 1;
      j = i;
    }
  }
  return numTrans;
}
const compAtRank = (a, b) => a - b; // comp_AT_RANK / comp_AT_NUMB
/** insertions_sort with CompNeighborsAT_NUMBER (CT_NEIGH_INCREASE): sort neighbour ordinals by the neighbours' ranks. */
function sortNeighOrdinals(ordinals, num, neighbors, nRank) {
  return insertionsSortCount(ordinals, 0, num, (x, y) => nRank[neighbors[x]] - nRank[neighbors[y]]);
}

/* ---------------------------------------------------- ichicans.c */

function findAtomsWithParity(at, visited, fromAtom, curAtom) {
  if (visited[curAtom]) return 0;
  if (at[curAtom].parity) return 1;
  visited[curAtom] = 1;
  for (let i = 0; i < at[curAtom].valence; i += 1) {
    const next = at[curAtom].neighbor[i];
    if (next !== fromAtom && findAtomsWithParity(at, visited, curAtom, next)) return 1;
  }
  return 0;
}

function removeHalfStereoBond(at, jn, k1) {
  if (k1 < MAX_NUM_STEREO_BOND_NEIGH && at[jn].stereo_bond_neighbor[k1]) {
    let k2;
    for (k2 = k1; k2 < MAX_NUM_STEREO_BOND_NEIGH - 1; k2 += 1) {
      at[jn].stereo_bond_neighbor[k2] = at[jn].stereo_bond_neighbor[k2 + 1];
      at[jn].stereo_bond_ord[k2] = at[jn].stereo_bond_ord[k2 + 1];
      at[jn].stereo_bond_z_prod[k2] = at[jn].stereo_bond_z_prod[k2 + 1];
      at[jn].stereo_bond_parity[k2] = at[jn].stereo_bond_parity[k2 + 1];
    }
    at[jn].stereo_bond_neighbor[k2] = 0;
    at[jn].stereo_bond_ord[k2] = 0;
    at[jn].stereo_bond_z_prod[k2] = 0;
    at[jn].stereo_bond_parity[k2] = 0;
    if (!at[jn].stereo_bond_neighbor[0]) {
      at[jn].parity = 0;
      at[jn].stereo_atom_parity = 0;
      at[jn].final_parity = 0;
    }
    return 1;
  }
  return 0;
}

function setHalfStereoBondIllDefParity(at, jn, k1, newParity) {
  if (k1 < MAX_NUM_STEREO_BOND_NEIGH && at[jn].stereo_bond_neighbor[k1]) {
    const parity = at[jn].stereo_bond_parity[k1] ^ PARITY_VAL(at[jn].stereo_bond_parity[k1]);
    at[jn].stereo_bond_parity[k1] = parity | PARITY_VAL(newParity);
    at[jn].parity = PARITY_VAL(newParity);
    return 1;
  }
  return 0;
}

function setOneStereoBondIllDefParity(at, jc, k, newParity) {
  let ret = 0;
  const jn = at[jc].stereo_bond_neighbor[k] - 1;
  for (let k1 = 0, kn; k1 < MAX_NUM_STEREO_BOND_NEIGH && (kn = at[jn].stereo_bond_neighbor[k1]); k1 += 1) {
    if (kn - 1 === jc) {
      ret = setHalfStereoBondIllDefParity(at, jn, k1, newParity);
      break;
    }
  }
  if (ret) ret = setHalfStereoBondIllDefParity(at, jc, k, newParity);
  return ret;
}

function removeOneStereoBond(at, jc, k) {
  let ret = 0;
  const jn = at[jc].stereo_bond_neighbor[k] - 1;
  for (let k1 = 0, kn; k1 < MAX_NUM_STEREO_BOND_NEIGH && (kn = at[jn].stereo_bond_neighbor[k1]); k1 += 1) {
    if (kn - 1 === jc) {
      ret = removeHalfStereoBond(at, jn, k1);
      break;
    }
  }
  if (ret) ret = removeHalfStereoBond(at, jc, k);
  return ret;
}

function removeOneStereoCenter(at, jc) {
  if (at[jc].parity) {
    at[jc].parity = 0;
    at[jc].stereo_atom_parity = 0;
    at[jc].final_parity = 0;
    return 1;
  }
  return 0;
}

/** UnmarkNonStereo (FIX_OLEAN_SPIRO_CHIRALITY_DETECTION_BUG defined). */
function unmarkNonStereo(at, numAtoms, nRank, nAtomNumber, bIsotopic) {
  let numRemovedParities = 0;
  let numNoParityAtoms = 0;
  let numInSameRingSystem = 1;
  let numWithEqNeighInSameRingSystem = 0;
  const visited = new Uint8Array(numAtoms);
  const nNeighborNumber = [0, 0, 0, 0];
  let numRemovedParities0;
  do {
    numRemovedParities0 = numRemovedParities;
    let i1 = 0;
    let nPrevAtomRank = 0;
    let j = 0;
    for (let i = 0; i <= numAtoms; i += 1) {
      if (i === numAtoms || nPrevAtomRank !== nRank[j = nAtomNumber[i]]) {
        const i2 = i;
        if (i2 - i1 > numNoParityAtoms) {
          let jc = nAtomNumber[i1];
          numNoParityAtoms = 0;
          const val = at[jc].valence;
          const numImplicitH = at[jc].endpoint ? 0 : at[jc].num_H;
          if (val + numImplicitH > MAX_NUM_STEREO_ATOM_NEIGH) {
            // C: `continue` skips the bookkeeping at the bottom of this branch
            continue;
          }
          for (let k = 0; k < val; k += 1) nNeighborNumber[k] = k;
          for (let ic = i1; ic < i2; ic += 1) {
            jc = nAtomNumber[ic];
            sortNeighOrdinals(nNeighborNumber, val, at[jc].neighbor, nRank);
            let numNeighborsWithParity = -1;
            for (let k = 0, k1 = 0, nPrevNeighRank = 0; k <= val; k += 1) {
              if (k === val || nPrevNeighRank !== nRank[at[jc].neighbor[nNeighborNumber[k]]]) {
                const k2 = k;
                if (k2 - k1 > 1) {
                  numInSameRingSystem = 0;
                  let nRingSystem = 0;
                  for (let kn = k1; kn < k2; kn += 1) {
                    const cur = at[at[jc].neighbor[nNeighborNumber[kn]]].nRingSystem;
                    if (!nRingSystem) nRingSystem = cur;
                    else numInSameRingSystem += nRingSystem === cur ? 1 : 0;
                  }
                  numNeighborsWithParity = 0;
                  for (let kn = k1; kn < k2; kn += 1) {
                    visited.fill(0);
                    visited[jc] = 1;
                    numNeighborsWithParity += findAtomsWithParity(at, visited, jc, at[jc].neighbor[nNeighborNumber[kn]]);
                  }
                }
                if (!numNeighborsWithParity && !numInSameRingSystem) break;
                if (k + 1 < val) {
                  k1 = k;
                  nPrevNeighRank = nRank[at[jc].neighbor[nNeighborNumber[k]]];
                } else {
                  break;
                }
              }
            }
            if (numImplicitH > 1) {
              if ((bIsotopic && (at[jc].num_iso_H[0] > 1 || at[jc].num_iso_H[1] > 1 || at[jc].num_iso_H[2] > 1)) ||
                numImplicitH > NUM_H_ISOTOPES || !bIsotopic) {
                numNeighborsWithParity = 0;
              }
            }
            numNoParityAtoms += !numNeighborsWithParity ? 1 : 0;
            numWithEqNeighInSameRingSystem += numInSameRingSystem !== 0 ? 1 : 0;
          }
          if (numNoParityAtoms === i2 - i1 && numWithEqNeighInSameRingSystem !== i2 - i1) {
            for (let ic = i1; ic < i2; ic += 1) {
              jc = nAtomNumber[ic];
              at[jc].parity = 0;
              at[jc].stereo_atom_parity = 0;
              at[jc].final_parity = 0;
              at[jc].bHasStereoOrEquToStereo = 0;
              for (let k = 0, jn; k < MAX_NUM_STEREO_BOND_NEIGH && (jn = at[jc].stereo_bond_neighbor[k]); k += 1) {
                jn -= 1;
                for (let k1 = 0, kn; k1 < MAX_NUM_STEREO_BOND_NEIGH && (kn = at[jn].stereo_bond_neighbor[k1]); k1 += 1) {
                  if (kn - 1 === jc) {
                    removeHalfStereoBond(at, jn, k1);
                    break;
                  }
                }
                at[jc].stereo_bond_neighbor[k] = 0;
                at[jc].stereo_bond_ord[k] = 0;
                at[jc].stereo_bond_z_prod[k] = 0;
                at[jc].stereo_bond_parity[k] = 0;
              }
            }
            numRemovedParities += numNoParityAtoms;
          }
        }
        if (i < numAtoms) {
          nPrevAtomRank = nRank[j];
          i1 = i;
        }
        numNoParityAtoms = 0;
      }
      numNoParityAtoms += i < numAtoms && !at[j].parity ? 1 : 0;
    }
  } while (numRemovedParities !== numRemovedParities0);
  return numRemovedParities;
}

/** HalfStereoBondParity (ichimap2.c). */
function halfStereoBondParity(at, atNo1, iSbNeigh, nRank) {
  let at1Parity;
  if (at[atNo1].valence > MAX_NUM_STEREO_BOND_NEIGH || (at1Parity = at[atNo1].parity) <= 0) return 0;
  if (!PARITY_WELL_DEF(at1Parity)) {
    if (PARITY_KNOWN(at1Parity)) return at1Parity;
    return -at1Parity;
  }
  if (iSbNeigh < 0 || iSbNeigh >= MAX_NUM_STEREO_BOND_NEIGH) return CT_STEREOBOND_ERROR;
  for (let i = 0; i <= iSbNeigh; i += 1) if (!at[atNo1].stereo_bond_neighbor[i]) return CT_STEREOBOND_ERROR;
  const atNo2 = at[atNo1].neighbor[at[atNo1].stereo_bond_ord[iSbNeigh]];
  const r = [0, 0, 0];
  let j = 0;
  let iNeigh = -1;
  for (let i = 0; i < at[atNo1].valence; i += 1) {
    const k = at[atNo1].neighbor[i];
    if (k === atNo2) iNeigh = i;
    else r[j++] = nRank[k];
  }
  if (iNeigh < 0 || iNeigh !== at[atNo1].stereo_bond_ord[iSbNeigh]) return CT_STEREOBOND_ERROR;
  if ((j > 0 && !r[0]) || (j > 1 && !r[1])) return 0;
  if ((j === 2 && r[0] === r[1]) || iNeigh < 0) return AB_PARITY_CALC;
  return 2 - (at[atNo1].parity + iNeigh + (r[1] < r[0] ? 1 : 0)) % 2;
}

function ctAddDble(pCS, rank, rNeigh, parity) {
  if (pCS.nLenLinearCTStereoDble >= pCS.nMaxLenLinearCTStereoDble) return CT_OVERFLOW;
  const e = pCS.LinearCTStereoDble[pCS.nLenLinearCTStereoDble];
  e.at_num1 = rank;
  e.at_num2 = rNeigh;
  e.parity = parity;
  pCS.nLenLinearCTStereoDble += 1;
  return 0;
}

/** FillSingleStereoDescriptors (ichicans.c), into pCS's current LinearCTStereoCarb/Dble. */
function fillSingleStereoDescriptors(at, i, numTrans, nRank, pCS, bAllene) {
  if (!pCS.LinearCTStereoDble && !pCS.LinearCTStereoCarb) return 0;
  if (at[i].parity || at[i].stereo_bond_neighbor[0]) {
    const rank = nRank[i];
    let numAllene = 0;
    if (ATOM_PARITY_WELL_DEF(at[i].parity) && numTrans < 0) {
      const numNeigh = at[i].valence;
      const ord = [];
      for (let k = 0; k < numNeigh; k += 1) ord.push(k);
      numTrans = sortNeighOrdinals(ord, numNeigh, at[i].neighbor, nRank);
    }
    if (pCS.LinearCTStereoDble && at[i].stereo_bond_neighbor[0]) {
      const nStereoNeighNumber = [];
      const nStereoNeigh = [];
      let numStereo;
      for (numStereo = 0; numStereo < MAX_NUM_STEREO_BONDS && at[i].stereo_bond_neighbor[numStereo]; numStereo += 1) {
        nStereoNeighNumber.push(numStereo);
        nStereoNeigh.push(at[i].stereo_bond_neighbor[numStereo] - 1);
        numAllene += IS_ALLENE_CHAIN(at[i].stereo_bond_parity[numStereo]);
      }
      if ((bAllene > 0 && !numAllene) || (bAllene === 0 && numAllene)) return 0;
      sortNeighOrdinals(nStereoNeighNumber, numStereo, nStereoNeigh, nRank);
      for (let k = 0; k < numStereo; k += 1) {
        const stereoNeighOrd = nStereoNeighNumber[k];
        const stereoNeigh = nStereoNeigh[stereoNeighOrd];
        const rNeigh = nRank[stereoNeigh];
        if (rNeigh < rank) {
          const stereoBondParity = PARITY_VAL(at[i].stereo_bond_parity[stereoNeighOrd]);
          if (stereoBondParity === AB_PARITY_NONE) continue;
          let parity;
          if (ATOM_PARITY_KNOWN(stereoBondParity)) {
            parity = stereoBondParity;
          } else if (ATOM_PARITY_WELL_DEF(at[i].parity) && ATOM_PARITY_WELL_DEF(at[stereoNeigh].parity) &&
            MIN_DOT_PROD <= Math.abs(at[i].stereo_bond_z_prod[stereoNeighOrd])) {
            let stereoNeighOrd2 = -1;
            for (let j = 0, nn; j < MAX_NUM_STEREO_BONDS && (nn = at[stereoNeigh].stereo_bond_neighbor[j]); j += 1) {
              if (i + 1 === nn) {
                stereoNeighOrd2 = j;
                break;
              }
            }
            if (stereoNeighOrd2 >= 0) {
              const h1 = halfStereoBondParity(at, i, stereoNeighOrd, nRank);
              const h2 = halfStereoBondParity(at, stereoNeigh, stereoNeighOrd2, nRank);
              if (ATOM_PARITY_WELL_DEF(h1) && ATOM_PARITY_WELL_DEF(h2)) {
                parity = 2 - (h1 + h2 + (at[i].stereo_bond_z_prod[stereoNeighOrd] < 0 ? 1 : 0)) % 2;
              } else {
                return CT_STEREOBOND_ERROR;
              }
            } else {
              return CT_STEREOBOND_ERROR;
            }
          } else {
            if (AB_PARITY_NONE === (parity = Math.max(at[i].parity, at[stereoNeigh].parity))) continue;
            if (ATOM_PARITY_WELL_DEF(parity)) parity = AB_PARITY_UNDF;
          }
          const ret = ctAddDble(pCS, rank, rNeigh, parity);
          if (ret) return ret;
        }
      }
    }
    if (bAllene > 0) return 0;
    if (pCS.LinearCTStereoCarb && !at[i].stereo_bond_neighbor[0]) {
      if (pCS.nLenLinearCTStereoCarb >= pCS.nMaxLenLinearCTStereoCarb) return CT_OVERFLOW;
      const e = pCS.LinearCTStereoCarb[pCS.nLenLinearCTStereoCarb];
      e.at_num = rank;
      e.parity = ATOM_PARITY_WELL_DEF(at[i].parity) ? 2 - (at[i].parity + numTrans) % 2 : at[i].parity;
      pCS.nLenLinearCTStereoCarb += 1;
    }
  }
  return 0;
}

function fillAllStereoDescriptors(at, numAtoms, nCanonRank, nAtomNumberCanon, pCS) {
  let ret = 0;
  pCS.nLenLinearCTStereoCarb = 0;
  pCS.nLenLinearCTStereoDble = 0;
  for (let i = 0; !ret && i < numAtoms; i += 1) ret = fillSingleStereoDescriptors(at, nAtomNumberCanon[i], -1, nCanonRank, pCS, 0);
  for (let i = 0; !ret && i < numAtoms; i += 1) ret = fillSingleStereoDescriptors(at, nAtomNumberCanon[i], -1, nCanonRank, pCS, 1);
  return ret;
}

/** SetKnownStereoBondParities (ichicans.c). */
function setKnownStereoBondParities(at, numAtoms, nCanonRank, nRank, nAtomNumber) {
  let numSet = 0;
  for (let i1 = 0; i1 < numAtoms; i1 += 1) {
    if (!at[i1].parity || !at[i1].stereo_bond_neighbor[0]) continue;
    if (!PARITY_WELL_DEF(at[i1].parity)) continue;
    const nAtomRank1 = nRank[i1];
    const iMax1 = nAtomRank1 - 1;
    const numNeigh1 = at[i1].valence;
    for (let n1 = 0, i2; n1 < MAX_NUM_STEREO_BONDS && (i2 = at[i1].stereo_bond_neighbor[n1]); n1 += 1) {
      i2 -= 1;
      let n2;
      let m = 0;
      for (n2 = 0; n2 < MAX_NUM_STEREO_BONDS && (m = at[i2].stereo_bond_neighbor[n2]) && m - 1 !== i1; n2 += 1);
      if (m - 1 !== i1 || at[i1].stereo_bond_parity[n1] !== at[i2].stereo_bond_parity[n2]) return CT_STEREOCOUNT_ERR;
      if (i1 < i2) continue;
      if (PARITY_KNOWN(at[i1].stereo_bond_parity[n1]) || !PARITY_VAL(at[i1].stereo_bond_parity[n1])) continue;
      if (!PARITY_WELL_DEF(at[i1].parity) || !PARITY_WELL_DEF(at[i2].parity)) continue;
      if (PARITY_VAL(at[i1].stereo_bond_parity[n1]) !== AB_PARITY_CALC) continue;
      const cumuleneLen = BOND_CHAIN_LEN(at[i1].stereo_bond_parity[n1]);
      const nAtomRank2 = nRank[i2];
      const nAtom1NeighRank = nRank[at[i1].neighbor[at[i1].stereo_bond_ord[n1]]];
      const numNeigh2 = at[i2].valence;
      const nNeighRank1 = [0, 0, 0];
      const nNeighRank2 = [0, 0, 0];
      const nNeighCanonRank1 = [0, 0, 0];
      const nNeighCanonRank2 = [0, 0, 0];
      let k = at[i1].stereo_bond_ord[n1];
      let transI1 = 0;
      let j = 0;
      for (let i = 0; i < numNeigh1; i += 1) if (i !== k) nNeighRank1[j++] = nRank[at[i1].neighbor[i]];
      if (j === 2) {
        if (nNeighRank1[0] === nNeighRank1[1]) continue;
        transI1 = insertionsSortCount(nNeighRank1, 0, j, compAtRank);
      }
      k = at[i2].stereo_bond_ord[n2];
      let transI2 = 0;
      j = 0;
      for (let i = 0; i < numNeigh2; i += 1) if (i !== k) nNeighRank2[j++] = nRank[at[i2].neighbor[i]];
      if (j === 2) {
        if (nNeighRank2[0] === nNeighRank2[1]) continue;
        transI2 = insertionsSortCount(nNeighRank2, 0, j, compAtRank);
      }
      let prevTrans = -1;
      let transK1 = -2;
      let transK2;
      let transK = -4;
      let k1;
      for (let j1 = 0; j1 <= iMax1 && nAtomRank1 === nRank[k1 = nAtomNumber[iMax1 - j1]]; j1 += 1) {
        if (at[k1].valence !== numNeigh1) return CT_STEREOCOUNT_ERR;
        for (let m1 = 0; m1 < numNeigh1; m1 += 1) {
          let k2;
          if (nAtom1NeighRank !== nRank[k2 = at[k1].neighbor[m1]]) continue;
          let m2 = -1;
          let prev = k1;
          if (cumuleneLen) {
            let len;
            let next;
            for (len = 0, next = at[k1].neighbor[m1]; len < cumuleneLen; len += 1) {
              if (at[next].valence === 2 && !at[next].num_H) {
                const jj = at[next].neighbor[0] === prev ? 1 : 0;
                prev = next;
                next = at[next].neighbor[jj];
              } else {
                break;
              }
            }
            if (len !== cumuleneLen || nAtomRank2 !== nRank[next]) continue;
            k2 = next;
          }
          if (at[k2].valence !== numNeigh2) return CT_STEREOCOUNT_ERR;
          j = 0;
          for (let n = 0; n < numNeigh1; n += 1) {
            if (n !== m1) {
              const ii = at[k1].neighbor[n];
              for (let mm = 0; mm < numNeigh1 - 1; mm += 1) {
                if (nRank[ii] === nNeighRank1[mm]) {
                  nNeighCanonRank1[mm] = nCanonRank[ii];
                  j += 1;
                  break;
                }
              }
            }
          }
          if (j !== numNeigh1 - 1) return CT_STEREOCOUNT_ERR;
          transK1 = j === 2 ? insertionsSortCount(nNeighCanonRank1, 0, j, compAtRank) : 0;
          j = 0;
          for (let n = 0; n < numNeigh2; n += 1) {
            const ii = at[k2].neighbor[n];
            if (ii === prev) {
              m2 = n;
            } else {
              for (let mm = 0; mm < numNeigh2 - 1; mm += 1) {
                if (nRank[ii] === nNeighRank2[mm]) {
                  nNeighCanonRank2[mm] = nCanonRank[ii];
                  j += 1;
                  break;
                }
              }
            }
          }
          if (j !== numNeigh2 - 1 || m2 < 0) return CT_STEREOCOUNT_ERR;
          transK2 = j === 2 ? insertionsSortCount(nNeighCanonRank2, 0, j, compAtRank) : 0;
          transK = (transK1 + transK2) % 2;
          if (prevTrans < 0) prevTrans = transK;
          else if (prevTrans !== transK) break;
        }
        if (prevTrans >= 0 && prevTrans !== transK) break;
      }
      if (prevTrans === transK) {
        let parity = (at[i1].parity + at[i2].parity + prevTrans + transI1 + transI2 + numNeigh1 + numNeigh2 +
          at[i1].stereo_bond_ord[n1] + at[i2].stereo_bond_ord[n2]) % 2;
        const zProd = at[i1].stereo_bond_z_prod[n1];
        if (MIN_DOT_PROD > Math.abs(zProd)) parity = AB_PARITY_UNDF;
        else parity = zProd > 0 ? 2 - parity : 1 + parity;
        at[i1].stereo_bond_parity[n1] = ALL_BUT_PARITY(at[i1].stereo_bond_parity[n1]) | parity;
        at[i2].stereo_bond_parity[n2] = ALL_BUT_PARITY(at[i2].stereo_bond_parity[n2]) | parity;
        numSet += 1;
      }
    }
  }
  return numSet;
}

/** MarkKnownEqualStereoBondParities (ichicans.c). */
function markKnownEqualStereoBondParities(at, numAtoms, nRank, nAtomNumber) {
  let numSet = 0;
  for (let i1 = 0; i1 < numAtoms; i1 += 1) {
    if (!at[i1].parity || !at[i1].stereo_bond_neighbor[0]) continue;
    const nAtomRank1 = nRank[i1];
    const iMax1 = nAtomRank1 - 1;
    const numNeigh1 = at[i1].valence;
    for (let n1 = 0, i2; n1 < MAX_NUM_STEREO_BONDS && (i2 = at[i1].stereo_bond_neighbor[n1]); n1 += 1) {
      i2 -= 1;
      const nAtomRank2 = nRank[i2];
      if (nAtomRank2 < nAtomRank1 || (nAtomRank2 === nAtomRank1 && i1 < i2)) continue;
      let bDifferentParities = -1;
      if (at[i1].stereo_bond_parity[n1] & KNOWN_PARITIES_EQL) continue;
      let n2;
      let m = 0;
      for (n2 = 0; n2 < MAX_NUM_STEREO_BONDS && (m = at[i2].stereo_bond_neighbor[n2]) && m - 1 !== i1; n2 += 1);
      if (m - 1 !== i1 || at[i1].stereo_bond_parity[n1] !== at[i2].stereo_bond_parity[n2]) return CT_STEREOCOUNT_ERR;
      const stereoBondParity = PARITY_VAL(at[i1].stereo_bond_parity[n1]);
      const cumuleneLen = BOND_CHAIN_LEN(at[i1].stereo_bond_parity[n1]);
      const nAtom1NeighRank = nRank[at[i1].neighbor[at[i1].stereo_bond_ord[n1]]];
      const nAtom2NeighRank = nRank[at[i2].neighbor[at[i2].stereo_bond_ord[n2]]];
      const numNeigh2 = at[i2].valence;
      let k1;
      for (let j1 = 0; j1 <= iMax1 && nAtomRank1 === nRank[k1 = nAtomNumber[iMax1 - j1]]; j1 += 1) {
        if (at[k1].valence !== numNeigh1) return CT_STEREOCOUNT_ERR;
        if (!at[k1].bHasStereoOrEquToStereo) at[k1].bHasStereoOrEquToStereo = 1;
        for (let m1 = 0; m1 < numNeigh1; m1 += 1) {
          let k2;
          if (nAtom1NeighRank !== nRank[k2 = at[k1].neighbor[m1]]) continue;
          let m2 = -1;
          let prev = k1;
          if (cumuleneLen) {
            let len;
            let next;
            for (len = 0, next = at[k1].neighbor[m1]; len < cumuleneLen; len += 1) {
              if (at[next].valence === 2 && !at[next].num_H) {
                const jj = at[next].neighbor[0] === prev ? 1 : 0;
                prev = next;
                next = at[next].neighbor[jj];
              } else {
                break;
              }
            }
            if (len !== cumuleneLen || nAtomRank2 !== nRank[next]) continue;
            if (nAtom2NeighRank !== nRank[prev]) return CT_STEREOCOUNT_ERR;
            k2 = next;
          }
          if (at[k2].valence !== numNeigh2) return CT_STEREOCOUNT_ERR;
          for (let n = 0; n < numNeigh2; n += 1) {
            if (prev === at[k2].neighbor[n]) {
              m2 = n;
              break;
            }
          }
          if (m2 < 0) return CT_STEREOCOUNT_ERR;
          if (!at[k2].bHasStereoOrEquToStereo) at[k2].bHasStereoOrEquToStereo = 1;
          let s1;
          m = 0;
          for (s1 = 0; s1 < MAX_NUM_STEREO_BONDS && (m = at[k1].stereo_bond_neighbor[s1]) && m - 1 !== k2; s1 += 1);
          if (m - 1 !== k2) {
            bDifferentParities = 1;
            at[k1].bHasStereoOrEquToStereo = at[k2].bHasStereoOrEquToStereo = 2;
            continue;
          }
          let s2;
          m = 0;
          for (s2 = 0; s2 < MAX_NUM_STEREO_BONDS && (m = at[k2].stereo_bond_neighbor[s2]) && m - 1 !== k1; s2 += 1);
          if (m - 1 !== k1) return CT_STEREOCOUNT_ERR;
          if (at[k1].stereo_bond_parity[s1] !== at[k2].stereo_bond_parity[s2]) {
            bDifferentParities = 1;
            continue;
          }
          const stereoBondParity2 = PARITY_VAL(at[k1].stereo_bond_parity[s1]);
          if (stereoBondParity2 !== stereoBondParity) {
            bDifferentParities = 1;
            continue;
          }
          if (stereoBondParity2 === stereoBondParity && bDifferentParities < 0) bDifferentParities = 0;
        }
      }
      if (bDifferentParities === 0 && PARITY_KNOWN(stereoBondParity)) {
        for (let j1 = 0; j1 <= iMax1 && nAtomRank1 === nRank[k1 = nAtomNumber[iMax1 - j1]]; j1 += 1) {
          for (let s1 = 0, k2; s1 < MAX_NUM_STEREO_BONDS && (k2 = at[k1].stereo_bond_neighbor[s1]); s1 += 1) {
            k2 -= 1;
            if (nRank[k2] === nAtomRank2) {
              let s2;
              m = 0;
              for (s2 = 0; s2 < MAX_NUM_STEREO_BONDS && (m = at[k2].stereo_bond_neighbor[s2]) && m - 1 !== k1; s2 += 1);
              if (m - 1 !== k1) return CT_STEREOCOUNT_ERR;
              const b1 = !(at[k1].stereo_bond_parity[s1] & KNOWN_PARITIES_EQL);
              const b2 = !(at[k2].stereo_bond_parity[s2] & KNOWN_PARITIES_EQL);
              if (b1 && b2) {
                at[k1].stereo_bond_parity[s1] |= KNOWN_PARITIES_EQL;
                at[k2].stereo_bond_parity[s2] |= KNOWN_PARITIES_EQL;
                numSet += 1;
              } else if (b1 || b2) {
                return CT_STEREOCOUNT_ERR;
              }
            }
          }
        }
      }
    }
  }
  return numSet;
}

/** GetNextNeighborAndRank: the neighbour of cur (not prev) with the least canonical rank above *cr. */
function getNextNeighborAndRank(at, cur, prev, st, nCanonRank) {
  let cr1 = MAX_ATOMS + 1;
  let j1 = MAX_ATOMS + 1;
  for (let i = 0; i < at[cur].valence; i += 1) {
    const j = at[cur].neighbor[i];
    const crj = nCanonRank[j];
    if (j !== prev && cr1 > crj && crj > st.cr) {
      cr1 = crj;
      j1 = j;
    }
  }
  if (cr1 <= MAX_ATOMS) {
    st.cr = cr1;
    st.n = j1;
    return 1;
  }
  return 0;
}

function getAndCheckNextNeighbors(at, cur1, prev1, cur2, prev2, p1, p2, nVisited1, nVisited2, nRank, nCanonRank) {
  const s1 = { cr: p1.n > MAX_ATOMS ? 0 : nCanonRank[p1.n], n: p1.n };
  const s2 = { cr: p2.n > MAX_ATOMS ? 0 : nCanonRank[p2.n], n: p2.n };
  const ok1 = getNextNeighborAndRank(at, cur1, prev1, s1, nCanonRank);
  p1.n = s1.n;
  if (!ok1) return 0;
  const ok2 = getNextNeighborAndRank(at, cur2, prev2, s2, nCanonRank);
  p2.n = s2.n;
  if (!ok2 || nRank[p1.n] !== nRank[p2.n] || nVisited1[p1.n] !== nVisited2[p2.n]) return 0;
  let i1;
  let i2;
  let k1 = 0;
  let k2 = 0;
  for (i1 = 0; i1 < MAX_NUM_STEREO_BONDS && at[cur1].stereo_bond_neighbor[i1] &&
    !(k1 = at[cur1].neighbor[at[cur1].stereo_bond_ord[i1]] === p1.n ? 1 : 0); i1 += 1);
  for (i2 = 0; i2 < MAX_NUM_STEREO_BONDS && at[cur2].stereo_bond_neighbor[i2] &&
    !(k2 = at[cur2].neighbor[at[cur2].stereo_bond_ord[i2]] === p2.n ? 1 : 0); i2 += 1);
  if (k1 !== k2) return 0;
  if (k1 && (at[cur1].stereo_bond_parity[i1] !== at[cur2].stereo_bond_parity[i2] ||
    !PARITY_WELL_DEF(at[cur1].stereo_bond_parity[i1]))) return 0;
  return 1;
}

function pathsHaveIdenticalKnownParities(at, prev1, cur1, prev2, cur2, nVisited1, nVisited2, nRank, nCanonRank, nLength) {
  nLength += 1;
  nVisited1[cur1] = nLength;
  nVisited2[cur2] = nLength;
  if (at[cur1].stereo_atom_parity !== at[cur2].stereo_atom_parity ||
    (at[cur1].stereo_atom_parity && !PARITY_WELL_DEF(at[cur1].stereo_atom_parity))) return 0;
  if (at[cur1].valence !== at[cur2].valence) return 0;
  if (at[cur1].valence === 1) return nLength;
  const p1 = { n: MAX_ATOMS + 1 };
  const p2 = { n: MAX_ATOMS + 1 };
  for (let k = 1; k < at[cur1].valence; k += 1) {
    if (!getAndCheckNextNeighbors(at, cur1, prev1, cur2, prev2, p1, p2, nVisited1, nVisited2, nRank, nCanonRank)) return 0;
    if (!nVisited1[p1.n]) {
      if (!(nLength = pathsHaveIdenticalKnownParities(at, cur1, p1.n, cur2, p2.n, nVisited1, nVisited2, nRank, nCanonRank, nLength))) return 0;
    }
  }
  p1.n = MAX_ATOMS + 1;
  p2.n = MAX_ATOMS + 1;
  for (let k = 1; k < at[cur1].valence; k += 1) {
    if (!getAndCheckNextNeighbors(at, cur1, prev1, cur2, prev2, p1, p2, nVisited1, nVisited2, nRank, nCanonRank)) return 0;
  }
  return nLength;
}

function removeKnownNonStereoBondParities(at, numAtoms, nCanonRank, nRank, pCS) {
  let ret = 0;
  let nVisited = null;
  for (let i1 = 0; i1 < numAtoms; i1 += 1) {
    if (at[i1].valence !== 3 || !at[i1].stereo_bond_neighbor[0]) continue;
    for (let n1 = 0, s2; n1 < MAX_NUM_STEREO_BONDS && (s2 = at[i1].stereo_bond_neighbor[n1]); n1 += 1) {
      if (!PARITY_CALCULATE(at[i1].stereo_bond_parity[n1]) && PARITY_WELL_DEF(at[i1].stereo_bond_parity[n1])) continue;
      const opposite = s2 - 1;
      const m = at[i1].stereo_bond_ord[n1];
      const neigh = [];
      for (let j = 0; j < at[i1].valence; j += 1) if (j !== m) neigh.push(at[i1].neighbor[j]);
      if (neigh.length > 2) return CT_STEREOBOND_ERROR;
      if (neigh.length !== 2 || nRank[neigh[0]] !== nRank[neigh[1]]) continue;
      if (at[i1].nRingSystem === at[neigh[0]].nRingSystem) continue;
      if (!nVisited) nVisited = new Uint16Array(numAtoms);
      nVisited.fill(0);
      nVisited[i1] = 1;
      if (pathsHaveIdenticalKnownParities(at, i1, neigh[0], i1, neigh[1], nVisited, nVisited, nRank, nCanonRank, 1)) {
        if (!removeOneStereoBond(at, i1, n1)) return CT_STEREOBOND_ERROR;
        n1 -= 1;
        const r1 = Math.max(nCanonRank[i1], nCanonRank[opposite]);
        const r2 = Math.min(nCanonRank[i1], nCanonRank[opposite]);
        let found = false;
        for (let n = 0, mm = pCS.nLenLinearCTStereoDble - 1; n <= mm; n += 1) {
          const e = pCS.LinearCTStereoDble[n];
          if (e.at_num1 === r1 && e.at_num2 === r2) {
            ctRemoveAt(pCS.LinearCTStereoDble, n, pCS.nLenLinearCTStereoDble);
            pCS.nLenLinearCTStereoDble -= 1;
            found = true;
            break;
          }
        }
        if (!found) return CT_STEREOCOUNT_ERR;
        ret += 1;
      }
    }
  }
  return ret;
}

/** memmove of the entries after n one place down (values, not references). */
function ctRemoveAt(arr, n, len) {
  for (let q = n; q < len - 1; q += 1) Object.assign(arr[q], arr[q + 1]);
}

function setKnownStereoCenterParities(at, numAtoms, nCanonRank, nRank, nAtomNumber) {
  let numSet = 0;
  for (let i = 0; i < numAtoms; i += 1) {
    if (!at[i].parity || at[i].stereo_bond_neighbor[0]) continue;
    if (at[i].stereo_atom_parity !== AB_PARITY_CALC || !PARITY_WELL_DEF(at[i].parity)) continue;
    const numNeigh = at[i].valence;
    const nNeighRank = [];
    for (let j = 0; j < numNeigh; j += 1) nNeighRank.push(nRank[at[i].neighbor[j]]);
    const nAtomRank = nRank[i];
    let transI;
    if (numNeigh === 1) {
      at[i].stereo_atom_parity = at[i].parity;
      transI = 0;
    } else {
      transI = insertionsSortCount(nNeighRank, 0, numNeigh, compAtRank);
      let j;
      for (j = 1; j < numNeigh; j += 1) if (nNeighRank[j - 1] === nNeighRank[j]) break;
      if (j < numNeigh) continue;
    }
    let prevTrans = -1;
    let transK = 0;
    let k;
    for (let iMax = nAtomRank - 1, j1 = 0; j1 <= iMax && nAtomRank === nRank[k = nAtomNumber[iMax - j1]]; j1 += 1) {
      if (at[k].valence !== numNeigh) return CT_STEREOCOUNT_ERR;
      const nNeighCanonRank = [0, 0, 0, 0];
      let j = 0;
      for (let m = 0; m < numNeigh; m += 1) {
        for (let n = 0; n < numNeigh; n += 1) {
          if (nRank[at[k].neighbor[n]] === nNeighRank[m]) {
            nNeighCanonRank[m] = nCanonRank[at[k].neighbor[n]];
            j += 1;
            break;
          }
        }
      }
      if (j !== numNeigh) return CT_STEREOCOUNT_ERR;
      transK = insertionsSortCount(nNeighCanonRank, 0, numNeigh, compAtRank) % 2;
      if (prevTrans < 0) prevTrans = transK;
      else if (transK !== prevTrans) break;
    }
    if (transK === prevTrans) {
      at[i].stereo_atom_parity = 2 - (at[i].parity + transI + prevTrans) % 2;
      numSet += 1;
    }
  }
  return numSet;
}

function removeKnownNonStereoCenterParities(at, numAtoms, nCanonRank, nRank, pCS) {
  let ret = 0;
  let nVisited = null;
  for (let i = 0; i < numAtoms; i += 1) {
    if (!at[i].parity || at[i].stereo_bond_neighbor[0]) continue;
    if (!PARITY_CALCULATE(at[i].stereo_atom_parity) && PARITY_WELL_DEF(at[i].stereo_atom_parity)) continue;
    const numNeigh = at[i].valence;
    const nNeighRank = [];
    const nNeighOrd = [];
    for (let j = 0; j < numNeigh; j += 1) {
      nNeighRank.push(nRank[at[i].neighbor[j]]);
      nNeighOrd.push(j);
    }
    if (numNeigh === 1) continue;
    insertionsSortCount(nNeighOrd, 0, numNeigh, (a, b) => (nNeighRank[a] - nNeighRank[b]) || a - b);
    for (let j = 1, k = 1; k && j < numNeigh; j += 1) {
      if (at[i].nRingSystem !== at[at[i].neighbor[nNeighOrd[j]]].nRingSystem &&
        nNeighRank[nNeighOrd[j - 1]] === nNeighRank[nNeighOrd[j]]) {
        k = j;
        do {
          if (!nVisited) nVisited = new Uint16Array(numAtoms);
          nVisited.fill(0);
          nVisited[i] = 1;
          if (pathsHaveIdenticalKnownParities(at, i, at[i].neighbor[nNeighOrd[j - 1]], i, at[i].neighbor[nNeighOrd[k]],
            nVisited, nVisited, nRank, nCanonRank, 1)) {
            at[i].parity = 0;
            at[i].stereo_atom_parity = 0;
            at[i].final_parity = 0;
            for (let n = 0, m = pCS.nLenLinearCTStereoCarb - 1; n <= m; n += 1) {
              if (pCS.LinearCTStereoCarb[n].at_num === nCanonRank[i]) {
                ctRemoveAt(pCS.LinearCTStereoCarb, n, pCS.nLenLinearCTStereoCarb);
                pCS.nLenLinearCTStereoCarb -= 1;
                k = 0;
                break;
              }
            }
            if (k) return CT_STEREOCOUNT_ERR;
            ret += 1;
            break;
          }
        } while (++k < numNeigh && nNeighRank[nNeighOrd[j - 1]] === nNeighRank[nNeighOrd[k]]);
      }
    }
  }
  return ret;
}

function markKnownEqualStereoCenterParities(at, numAtoms, nRank, nAtomNumber) {
  let numCenters = 0;
  for (let i = 0; i < numAtoms; i += 1) {
    if (!at[i].parity || at[i].stereo_bond_neighbor[0]) continue;
    if (at[i].bHasStereoOrEquToStereo) continue;
    if (at[i].stereo_atom_parity & KNOWN_PARITIES_EQL) continue;
    const parity = PARITY_VAL(at[i].stereo_atom_parity);
    if (parity === AB_PARITY_NONE) continue;
    const nAtomRank = nRank[i];
    let bDifferentParities = -1;
    let k;
    for (let iMax = nAtomRank - 1, j1 = 0; j1 <= iMax && nAtomRank === nRank[k = nAtomNumber[iMax - j1]]; j1 += 1) {
      const parityK = PARITY_VAL(at[k].stereo_atom_parity);
      if (parityK !== parity) bDifferentParities = 1;
      else if (parityK === parity && bDifferentParities < 0) bDifferentParities = 0;
      if (!parityK) at[k].bHasStereoOrEquToStereo = 2;
      else if (!at[k].bHasStereoOrEquToStereo) at[k].bHasStereoOrEquToStereo = 1;
    }
    if (bDifferentParities === 0 && PARITY_KNOWN(parity)) {
      for (let iMax = nAtomRank - 1, j1 = 0; j1 <= iMax && nAtomRank === nRank[k = nAtomNumber[iMax - j1]]; j1 += 1) {
        at[k].stereo_atom_parity |= KNOWN_PARITIES_EQL;
        numCenters += 1;
      }
    }
  }
  return numCenters;
}

/** InvertStereo (ichicans.c), FIX_STEREOCOUNT_ERR defined. */
function invertStereo(at, numAtTg, nCanonRank, nAtomNumberCanon, pCS, bInvertLinearCTStereo) {
  let numChanges = 0;
  for (let i = 0; i < numAtTg; i += 1) nAtomNumberCanon[nCanonRank[i] - 1] = i;
  for (let i = 0; i < pCS.nLenLinearCTStereoCarb; i += 1) {
    const parity = pCS.LinearCTStereoCarb[i].parity;
    if (ATOM_PARITY_WELL_DEF(parity)) {
      const j = nAtomNumberCanon[pCS.LinearCTStereoCarb[i].at_num - 1];
      if (PARITY_WELL_DEF(at[j].parity)) at[j].parity ^= AB_INV_PARITY_BITS;
      else return CT_STEREOCOUNT_ERR;
      if (bInvertLinearCTStereo) pCS.LinearCTStereoCarb[i].parity = AB_PARITY_EVEN; // deliberately worse
      numChanges += 1;
      if (PARITY_WELL_DEF(at[j].stereo_atom_parity)) at[j].stereo_atom_parity ^= AB_INV_PARITY_BITS;
      if (PARITY_WELL_DEF(at[j].final_parity)) at[j].final_parity ^= AB_INV_PARITY_BITS;
    }
  }
  for (let i = 0; i < pCS.nLenLinearCTStereoDble; i += 1) {
    const parity = pCS.LinearCTStereoDble[i].parity;
    if (ATOM_PARITY_WELL_DEF(parity)) {
      const j1 = nAtomNumberCanon[pCS.LinearCTStereoDble[i].at_num1 - 1];
      const cumuleneLen = BOND_CHAIN_LEN(at[j1].stereo_bond_parity[0]);
      if (cumuleneLen % 2) {
        const j2 = nAtomNumberCanon[pCS.LinearCTStereoDble[i].at_num2 - 1];
        if (at[j1].stereo_bond_neighbor[1] || at[j2].stereo_bond_neighbor[1]) return CT_STEREOCOUNT_ERR;
        if (cumuleneLen !== BOND_CHAIN_LEN(at[j2].stereo_bond_parity[0]) || j1 + 1 !== at[j2].stereo_bond_neighbor[0] ||
          j2 + 1 !== at[j1].stereo_bond_neighbor[0]) return CT_STEREOCOUNT_ERR;
        if (PARITY_WELL_DEF(at[j1].parity) && PARITY_WELL_DEF(at[j2].parity)) {
          at[Math.min(j1, j2)].parity ^= AB_INV_PARITY_BITS;
        } else {
          return CT_STEREOCOUNT_ERR;
        }
        if (bInvertLinearCTStereo) pCS.LinearCTStereoDble[i].parity ^= AB_INV_PARITY_BITS;
        numChanges += 1;
        if (PARITY_WELL_DEF(at[j1].stereo_bond_parity[0])) at[j1].stereo_bond_parity[0] ^= AB_INV_PARITY_BITS;
        if (PARITY_WELL_DEF(at[j2].stereo_bond_parity[0])) at[j2].stereo_bond_parity[0] ^= AB_INV_PARITY_BITS;
      }
    }
  }
  return numChanges;
}

/** FillOutStereoParities (ichicans.c). */
function fillOutStereoParities(at, numAtoms, nCanonRank, nAtomNumberCanon, nRank, nAtomNumber, pCS, bIsotopic) {
  let ret = unmarkNonStereo(at, numAtoms, nRank, nAtomNumber, bIsotopic);
  if (ret < 0) return ret;
  ret = fillAllStereoDescriptors(at, numAtoms, nCanonRank, nAtomNumberCanon, pCS);
  if (!ret) ret = pCS.nLenLinearCTStereoCarb + pCS.nLenLinearCTStereoDble;
  if (ret < 0) return ret;
  let ret2 = setKnownStereoCenterParities(at, numAtoms, nCanonRank, nRank, nAtomNumber);
  if (ret2 >= 0) ret2 = markKnownEqualStereoCenterParities(at, numAtoms, nRank, nAtomNumber);
  if (ret2 >= 0) {
    ret2 = setKnownStereoBondParities(at, numAtoms, nCanonRank, nRank, nAtomNumber);
    if (ret2 >= 0) ret2 = markKnownEqualStereoBondParities(at, numAtoms, nRank, nAtomNumber);
  }
  if (ret2 >= 0) {
    do {
      ret2 = removeKnownNonStereoCenterParities(at, numAtoms, nCanonRank, nRank, pCS);
      if (ret2 >= 0) {
        const ret3 = removeKnownNonStereoBondParities(at, numAtoms, nCanonRank, nRank, pCS);
        ret2 = ret3 >= 0 ? ret2 + ret3 : ret3;
      }
    } while (ret2 > 0);
  }
  if (returnedError(ret2)) ret = ret2;
  return ret;
}

function getStereoNeighborPos(at, iAt1, iAt2) {
  for (let k1 = 0, s; k1 < MAX_NUM_STEREO_BONDS && (s = at[iAt1].stereo_bond_neighbor[k1]); k1 += 1) {
    if (s === iAt2 + 1) return k1;
  }
  return -1;
}

/** GetStereoBondParity (ichicans.c). */
function getStereoBondParity(at, i, n, nRank) {
  let k1;
  let k2;
  let s;
  if (!at[i].stereo_bond_neighbor[0]) return -1;
  for (k1 = 0; k1 < MAX_NUM_STEREO_BONDS && (s = at[i].stereo_bond_neighbor[k1]); k1 += 1) if (s - 1 === n) break;
  if (!(k1 < MAX_NUM_STEREO_BONDS && at[i].stereo_bond_neighbor[k1])) return -1;
  if (PARITY_KNOWN(at[i].stereo_bond_parity[k1])) return PARITY_VAL(at[i].stereo_bond_parity[k1]);
  for (k2 = 0; k2 < MAX_NUM_STEREO_BONDS && (s = at[n].stereo_bond_neighbor[k2]); k2 += 1) if (s - 1 === i) break;
  if (!(k2 < MAX_NUM_STEREO_BONDS && at[n].stereo_bond_neighbor[k2])) return -1;
  let parity;
  if (ATOM_PARITY_WELL_DEF(at[i].parity) && ATOM_PARITY_WELL_DEF(at[n].parity) &&
    MIN_DOT_PROD <= Math.abs(at[i].stereo_bond_z_prod[k1])) {
    const h1 = halfStereoBondParity(at, i, k1, nRank);
    const h2 = halfStereoBondParity(at, n, k2, nRank);
    if (!h1 || !h2) return 0;
    if (ATOM_PARITY_WELL_DEF(h1) && ATOM_PARITY_WELL_DEF(h2)) {
      parity = 2 - (h1 + h2 + (at[i].stereo_bond_z_prod[k1] < 0 ? 1 : 0)) % 2;
    } else {
      return CT_STEREOBOND_ERROR;
    }
  } else if (AB_PARITY_NONE !== (parity = Math.max(at[i].parity, at[n].parity))) {
    parity = AB_PARITY_UNDF;
  }
  return parity;
}

/** GetPermutationParity (ichicans.c). */
function getPermutationParity(a, nAvoidNeighbor, nCanonRank) {
  if (a.valence > MAX_NUM_STEREO_ATOM_NEIGH) return -1;
  const nNeighRank = [];
  for (let j = 0; j < a.valence; j += 1) if (a.neighbor[j] !== nAvoidNeighbor) nNeighRank.push(nCanonRank[a.neighbor[j]]);
  if (nNeighRank.length) {
    const p = insertionsSortCount(nNeighRank, 0, nNeighRank.length, compAtRank);
    return nNeighRank[0] ? 2 - p % 2 : 0;
  }
  return 2;
}

/** GetStereoCenterParity (ichicans.c). */
function getStereoCenterParity(at, i, nRank) {
  if (!at[i].parity) return 0;
  if (at[i].stereo_bond_neighbor[0]) return -1;
  if (ATOM_PARITY_WELL_DEF(at[i].parity)) {
    const numNeigh = at[i].valence;
    const ord = [];
    for (let k = 0; k < numNeigh; k += 1) {
      if (!nRank[at[i].neighbor[k]]) return 0;
      ord.push(k);
    }
    const numTrans = sortNeighOrdinals(ord, numNeigh, at[i].neighbor, nRank);
    return 2 - (at[i].parity + numTrans) % 2;
  }
  return at[i].parity;
}

/* ---------------------------------------------------- ichimap2.c */

const MAP_MODE_STD = 0;
const MAP_MODE_C2v = 1;
const MAP_MODE_C2 = 2;
const MAP_MODE_S4 = 3;
const CT_REMOVE_STEREO_ERR = CT_ERR_FIRST - 14;
const MAX_OTHER_NEIGH = 2;
const NEIGH_MODE_RING = 1;
const NEIGH_MODE_CHAIN = 2;
const CHECKING_STEREOCENTER = 1;
const CHECKING_STEREOBOND = 2;
const COMP_STEREO_SUCCESS = 1;
const NOT_WELL_DEF_UNKN = 2;
const NOT_WELL_DEF_UNDF = 4;
const PARITY_IMPOSSIBLE = 999;
const PARITY_ILL_DEF = (x) => 3 <= PARITY_VAL(x) && PARITY_VAL(x) <= 4;

/**
 * DifferentiateRanks2 with bUseAltSort = 1 (tsort with CompRank, then
 * SetNewRanksFromNeighLists with CompNeighListRanksOrd), as the stereo
 * mapping calls it.
 */
function differentiateRanks2Alt(numAtoms, neighList, nNumCurrRanks, currRank, prevRank, nAtomNumber) {
  let pnCurr = currRank;
  let pnPrev = prevRank;
  insertionsSort(nAtomNumber, 0, numAtoms, (a, b) => pnCurr[a] - pnCurr[b]);
  do {
    const t = pnCurr;
    pnCurr = pnPrev;
    pnPrev = t;
    sortNeighLists2(numAtoms, pnPrev, neighList, nAtomNumber);
    nNumCurrRanks = setNewRanksFromNeighLists(numAtoms, neighList, pnPrev, pnCurr, nAtomNumber);
  } while (!sameRanks(pnPrev, pnCurr, numAtoms));
  return nNumCurrRanks;
}

/** DifferentiateRanksBasic, bUseAltSort = 1 (tsort, CompRank / CompNeighListRanks). */
function differentiateRanksBasic(numAtoms, neighList, nNumCurrRanks, currRank, prevRank, nAtomNumber) {
  let pnCurr = currRank;
  let pnPrev = prevRank;
  insertionsSort(nAtomNumber, 0, numAtoms, (a, b) => pnCurr[a] - pnCurr[b]);
  let nNumPrevRanks;
  do {
    nNumPrevRanks = nNumCurrRanks;
    const t = pnCurr;
    pnCurr = pnPrev;
    pnPrev = t;
    sortNeighLists2(numAtoms, pnPrev, neighList, nAtomNumber);
    // SetNewRanksFromNeighLists with tsort and CompNeighListRanks (no index tie-break)
    const nRank = pnPrev;
    const nNewRank = pnCurr;
    insertionsSort(nAtomNumber, 0, numAtoms, (a, b) => compNeighListRanks(a, b, nRank, neighList));
    nNumCurrRanks = 1;
    if (numAtoms > 0) {
      let nCurrentRank = numAtoms;
      nNewRank[nAtomNumber[numAtoms - 1]] = nCurrentRank;
      for (let i = numAtoms - 1; i > 0; i -= 1) {
        if (compNeighListRanks(nAtomNumber[i - 1], nAtomNumber[i], nRank, neighList)) {
          nNumCurrRanks += 1;
          nCurrentRank = i;
        }
        nNewRank[nAtomNumber[i - 1]] = nCurrentRank;
      }
    }
  } while (nNumPrevRanks !== nNumCurrRanks || !sameRanks(pnPrev, pnCurr, numAtoms));
  if (pnCurr !== currRank) currRank.set(pnCurr.subarray(0, numAtoms));
  return nNumCurrRanks;
}

/**
 * The rank stack: an array of Uint16Array|null, used from an offset as the
 * library uses an AT_RANK** that it advances. stk.a[off] = ranks, stk.a[off+1]
 * = atom numbers, then the next level's pair.
 */
function numberOfTies(stk1, o1, stk2, o2, length, atNo1, atNo2, out) {
  const nRank1 = stk1[o1];
  const nAtomNumber1 = stk1[o1 + 1];
  const nRank2 = stk2[o2];
  const nAtomNumber2 = stk2[o2 + 1];
  out.bAddStack = 0;
  out.bMapped1 = 0;
  out.nNewRank = 0;
  const r = nRank1[atNo1];
  if (r !== nRank2[atNo2]) return CT_MAPCOUNT_ERR;
  const iMax = r - 1;
  let i1;
  let i2;
  for (i1 = 1; i1 <= iMax && r === nRank1[nAtomNumber1[iMax - i1]]; i1 += 1);
  for (i2 = 1; i2 <= iMax && r === nRank2[nAtomNumber2[iMax - i2]]; i2 += 1);
  if (i2 !== i1) return CT_MAPCOUNT_ERR;
  if (i1 > 1) {
    out.nNewRank = r - i1 + 1;
    for (let i = 0; i < 4; i += 1) {
      if (i < 2) {
        let a = stk1[o1 + 2 + i];
        out.bMapped1 += a && a[0] ? 1 : 0;
        if (!a) {
          a = new Uint16Array(length);
          stk1[o1 + 2 + i] = a;
        }
      } else {
        let a = stk2[o2 + i];
        if (!a) {
          a = new Uint16Array(length);
          stk2[o2 + i] = a;
        }
        a.set(i === 2 ? nRank2 : nAtomNumber2);
      }
    }
    out.bAddStack = 2;
  }
  return i1;
}

/** parity_of_mapped_half_bond (ichimap2.c). pEN: {num_to, to_at[4], from_at, rank, canon_rank} or null. */
function parityOfMappedHalfBond(fromAt, toAt, fromNeigh, toNeigh, at, pEN, nCanonRankFrom, nRankFrom, nRankTo) {
  const rTo = [0, 0, 0];
  const atNoTo = [0, 0, 0];
  const rCanonFrom = [0, 0, 0];
  const atNoFrom = [0, 0, 0];
  if (pEN) clearEN(pEN);
  if (nRankFrom[fromAt] !== nRankTo[toAt] || nRankFrom[fromNeigh] !== nRankTo[toNeigh] ||
    at[toAt].valence !== at[fromAt].valence) return 0;
  const parity = PARITY_VAL(at[toAt].parity);
  const numNeigh = at[toAt].valence;
  if (numNeigh > MAX_NUM_STEREO_BOND_NEIGH || numNeigh < MIN_NUM_STEREO_BOND_NEIGH) {
    if (numNeigh === 1 && at[toAt].stereo_bond_neighbor[0]) {
      if (PARITY_WELL_DEF(parity)) return 2 - parity % 2;
      return parity ? parity : AB_PARITY_UNDF;
    }
    return 0;
  }
  if (ATOM_PARITY_KNOWN(parity)) {
    if (!ATOM_PARITY_WELL_DEF(parity)) return parity;
  } else {
    return 0;
  }
  let toSbNeighOrd = -1;
  for (let i = 0, k; i < MAX_NUM_STEREO_BONDS && (k = at[toAt].stereo_bond_neighbor[i]); i += 1) {
    if (k === toNeigh + 1) {
      toSbNeighOrd = i;
      break;
    }
  }
  if (toSbNeighOrd < 0) return 0;
  toSbNeighOrd = at[toAt].stereo_bond_ord[toSbNeighOrd];
  const rSbNeigh = nRankTo[at[toAt].neighbor[toSbNeighOrd]];
  let j = 0;
  for (let i = 0; i < numNeigh; i += 1) {
    if (i !== toSbNeighOrd) {
      rTo[j] = nRankTo[atNoTo[j] = at[toAt].neighbor[i]];
      if (rSbNeigh === rTo[j]) return 0;
      j += 1;
    }
  }
  if (j + 1 !== numNeigh) return 0;
  if (j === 1) return 2 - (parity + 1 + toSbNeighOrd) % 2;
  if (j !== 2) return 0;
  if (rTo[0] === rTo[1]) {
    j = 0;
    let fromSbNeighOrd = -1;
    for (let i = 0; i < numNeigh; i += 1) {
      const k = at[fromAt].neighbor[i];
      const r = nRankFrom[k];
      if (r === rSbNeigh) {
        fromSbNeighOrd = i;
      } else if (r === rTo[0]) {
        rCanonFrom[j] = nCanonRankFrom[k];
        atNoFrom[j] = k;
        j += 1;
      } else {
        return 0;
      }
    }
    if (fromSbNeighOrd < 0 || j !== 2) return 0;
    if (pEN) {
      pEN.to_at[0] = atNoTo[0];
      pEN.to_at[1] = atNoTo[1];
      pEN.num_to = 2;
      pEN.rank = rTo[0];
      const i = rCanonFrom[1] < rCanonFrom[0] ? 1 : 0;
      pEN.from_at = atNoFrom[i];
      pEN.canon_rank = rCanonFrom[i];
    }
    return -rTo[0];
  }
  let fromSbNeighOrd = -1;
  for (let i = 0; i < numNeigh; i += 1) {
    const k = at[fromAt].neighbor[i];
    const r = nRankFrom[k];
    if (r === rSbNeigh) fromSbNeighOrd = i;
    else if (r === rTo[0]) rCanonFrom[0] = nCanonRankFrom[k];
    else if (r === rTo[1]) rCanonFrom[1] = nCanonRankFrom[k];
    else return 0;
  }
  if (!rCanonFrom[0] || !rCanonFrom[1] || fromSbNeighOrd < 0) return 0;
  return 2 - (parity + toSbNeighOrd + (rCanonFrom[1] < rCanonFrom[0] ? 1 : 0)) % 2;
}

function newEN() {
  return { num_to: 0, to_at: [0, 0, 0, 0], from_at: 0, rank: 0, canon_rank: 0 };
}
function clearEN(e) {
  e.num_to = 0;
  e.to_at[0] = e.to_at[1] = e.to_at[2] = e.to_at[3] = 0;
  e.from_at = 0;
  e.rank = 0;
  e.canon_rank = 0;
}

/** parity_of_mapped_atom2 (ichimap2.c). */
function parityOfMappedAtom2(fromAt, toAt, at, pEN, nCanonRankFrom, nRankFrom, nRankTo) {
  const numNeigh = at[toAt].valence;
  if (pEN) clearEN(pEN);
  if (nRankFrom[fromAt] !== nRankTo[toAt]) return 0;
  if (numNeigh > MAX_NUM_STEREO_ATOM_NEIGH || numNeigh < 2) {
    if (numNeigh === 1) return at[toAt].parity ? at[toAt].parity : AB_PARITY_UNDF;
    return 0;
  }
  const nNeighNumberTo = [];
  const nNeighNumberFrom = [];
  const nNeighRankTo = [];
  const nNeighRankFrom = [];
  const nNeighRankFromCanon = [];
  const nNeighRankToCanon = [0, 0, 0, 0];
  for (let i = 0; i < numNeigh; i += 1) {
    nNeighNumberTo.push(i);
    nNeighNumberFrom.push(i);
    nNeighRankTo.push(nRankTo[at[toAt].neighbor[i]]);
    const j = at[fromAt].neighbor[i];
    nNeighRankFrom.push(nRankFrom[j]);
    nNeighRankFromCanon.push(nCanonRankFrom[j]);
  }
  // CompNeighborsRanksCountEql (CT_NEIGH_INCREASE) counts equal comparisons
  let numEql = 0;
  insertionsSortCount(nNeighNumberFrom, 0, numNeigh, (a, b) => {
    const r = nNeighRankFrom[a] - nNeighRankFrom[b];
    if (!r) numEql += 1;
    return r;
  });
  if (numEql) {
    let rCanonFromMin = MAX_ATOMS + 1;
    let neighCanonFromMin = 0;
    let r = 0;
    let neigh1 = nNeighNumberFrom[0];
    let r1 = nNeighRankFrom[neigh1];
    for (let i = 1; i < numNeigh; i += 1) {
      const neigh2 = nNeighNumberFrom[i];
      const r2 = nNeighRankFrom[neigh2];
      if (r2 === r1) {
        if (r !== r2) {
          r = r2;
          let rc;
          if ((rc = nNeighRankFromCanon[neigh1]) < rCanonFromMin) {
            rCanonFromMin = rc;
            neighCanonFromMin = neigh1;
          }
        }
        let rc;
        if ((rc = nNeighRankFromCanon[neigh2]) < rCanonFromMin) {
          rCanonFromMin = rc;
          neighCanonFromMin = neigh2;
        }
      }
      r1 = r2;
      neigh1 = neigh2;
    }
    if (r) {
      r1 = nNeighRankFrom[neighCanonFromMin];
      let j = 0;
      if (pEN) {
        for (let i = 0; i < numNeigh; i += 1) if (r1 === nNeighRankTo[i]) pEN.to_at[j++] = at[toAt].neighbor[i];
        insertionsSortCount(pEN.to_at, 0, j, (a, b) => b - a); // CompRanksInvOrd
        pEN.num_to = j;
        pEN.from_at = at[fromAt].neighbor[neighCanonFromMin];
        pEN.rank = r1;
        pEN.canon_rank = rCanonFromMin;
      } else {
        for (let i = 0; i < numNeigh; i += 1) if (r1 === nNeighRankTo[i]) j += 1;
      }
      if (j <= 1 || !r1 || rCanonFromMin > MAX_ATOMS) return 0;
      return -r;
    }
    return 0;
  }
  if (!ATOM_PARITY_WELL_DEF(at[toAt].parity)) return at[toAt].parity;
  let numTransTo = insertionsSortCount(nNeighNumberTo, 0, numNeigh, (a, b) => nNeighRankTo[a] - nNeighRankTo[b]);
  for (let i = 0; i < numNeigh; i += 1) {
    const j = nNeighNumberTo[i];
    const k = nNeighNumberFrom[i];
    if (nNeighRankTo[j] !== nNeighRankFrom[k]) return 0;
    nNeighRankToCanon[j] = nNeighRankFromCanon[k];
  }
  numTransTo += insertionsSortCount(nNeighNumberTo, 0, numNeigh, (a, b) => nNeighRankToCanon[a] - nNeighRankToCanon[b]);
  return 2 - (numTransTo + at[toAt].parity) % 2;
}

/** ClearPreviousMappings: zero the first rank of every array on the stack from offset off. */
function clearPreviousMappings(stk, off) {
  let i;
  for (i = 0; stk[off + i]; i += 1) stk[off + i][0] = 0;
  return i;
}

/** map_an_atom2 (ichimap2.c). Returns the mapping rank; out.nNewNumMappedRanks, out.bAddStack. */
function mapAnAtom2(numAtoms, numMax, atNo1, atNo2, nTempRank, nNumMappedRanks, out, neighList, stk1, o1, stk2, o2) {
  const ties = { bAddStack: 0, bMapped1: 0, nNewRank: 0 };
  const nNumTies = numberOfTies(stk1, o1, stk2, o2, numMax, atNo1, atNo2, ties);
  out.bAddStack = ties.bAddStack;
  if (returnedError(nNumTies)) return nNumTies;
  let bAtFromHasAlreadyBeenMapped = ties.bMapped1;
  const nNewRank = ties.nNewRank;
  const nRank1 = stk1[o1];
  const nAtomNumber1 = stk1[o1 + 1];
  const nRank2 = stk2[o2];
  const nAtomNumber2 = stk2[o2 + 1];
  let nNewRank1 = null;
  if (nNumTies > 1) {
    nNewRank1 = stk1[o1 + 2];
    const nNewAtomNumber1 = stk1[o1 + 3];
    const nNewRank2 = stk2[o2 + 2];
    const nNewAtomNumber2 = stk2[o2 + 3];
    nNewRank2.set(nRank2);
    nNewAtomNumber2.set(nAtomNumber2);
    nNewRank2[atNo2] = nNewRank;
    const nNewNumRanks2 = differentiateRanks2Alt(numAtoms, neighList, nNumMappedRanks, nNewRank2, nTempRank, nNewAtomNumber2);
    let nNewNumRanks1;
    if (bAtFromHasAlreadyBeenMapped === 2 && nNewRank === nNewRank1[atNo1]) {
      for (let i = 0; i < numAtoms; i += 1) {
        if (nNewRank1[nNewAtomNumber1[i]] !== nNewRank2[nNewAtomNumber2[i]]) {
          bAtFromHasAlreadyBeenMapped = 0;
          break;
        }
      }
    } else {
      bAtFromHasAlreadyBeenMapped = 0;
    }
    if (bAtFromHasAlreadyBeenMapped !== 2) {
      for (let i = 0; stk1[o1 + 2 + i]; i += 1) stk1[o1 + 2 + i][0] = 0;
      nNewRank1.set(nRank1);
      nNewAtomNumber1.set(nAtomNumber1);
      nNewRank1[atNo1] = nNewRank;
      nNewNumRanks1 = differentiateRanks2Alt(numAtoms, neighList, nNumMappedRanks, nNewRank1, nTempRank, nNewAtomNumber1);
    } else {
      nNewNumRanks1 = nNewNumRanks2;
    }
    if (nNewNumRanks1 !== nNewNumRanks2) return CT_MAPCOUNT_ERR;
    out.nNewNumMappedRanks = nNewNumRanks2;
    for (let i = 0; i < numAtoms; i += 1) {
      if (nNewRank1[nNewAtomNumber1[i]] !== nNewRank2[nNewAtomNumber2[i]]) return CT_MAPCOUNT_ERR;
    }
  } else {
    out.nNewNumMappedRanks = nNumMappedRanks;
  }
  return nNewRank1 ? nNewRank1[atNo1] : nRank1[atNo1];
}

function mightChangeOtherAtomParity(at, numAtoms, atNo, nRank2, nRank1) {
  for (let i = 0; i < numAtoms; i += 1) {
    if (nRank2[i] !== nRank1[i]) {
      if (i !== atNo && at[i].bHasStereoOrEquToStereo && !(at[i].stereo_atom_parity & KNOWN_PARITIES_EQL) &&
        !at[i].stereo_bond_neighbor[0]) return 1;
      for (let j = 0; j < at[i].valence; j += 1) {
        const nb = at[i].neighbor[j];
        if (nb !== atNo && at[nb].bHasStereoOrEquToStereo && !(at[nb].stereo_atom_parity & KNOWN_PARITIES_EQL) &&
          !at[nb].stereo_bond_neighbor[0]) return 1;
      }
    }
  }
  return 0;
}

/** insertions_sort_NeighListBySymmAndCanonRank: descending by symm rank, then canonical rank. */
function sortNeighListBySymmAndCanonRank(list, nSymmRank, nCanonRank) {
  const num = list[0];
  for (let k = 1, pk = 1; k < num; k += 1, pk += 1) {
    let i = pk;
    let j = pk + 1;
    for (;;) {
      if (!(j > 1)) break;
      const diff = nSymmRank[list[i]] - nSymmRank[list[j]];
      if (!(diff < 0 || (!diff && nCanonRank[list[i]] < nCanonRank[list[j]]))) break;
      const t = list[i];
      list[i] = list[j];
      list[j] = t;
      j = i;
      i -= 1;
    }
  }
}
function sortNeighListsBySymmAndCanonRank(numAtoms, nl, nSymmRank, nCanonRank) {
  for (let i = 0; i < numAtoms; i += 1) sortNeighListBySymmAndCanonRank(nl[i], nSymmRank, nCanonRank);
}

/** CreateNeighList(num_atoms, num_atoms, sp_ATOM at, 0, NULL). */
function neighListFromAt(at, numAtoms) {
  const out = [];
  for (let i = 0; i < numAtoms; i += 1) {
    const list = new Uint16Array(1 + at[i].valence);
    list[0] = at[i].valence;
    for (let j = 0; j < at[i].valence; j += 1) list[1 + j] = at[i].neighbor[j];
    out.push(list);
  }
  return out;
}

function getMinNewRank(nAtomRank, nAtomNumb, nRank1) {
  let nRank2 = 0;
  let i;
  for (i = nRank1 - 1; i >= 0 && nRank1 === (nRank2 = nAtomRank[nAtomNumb[i]]); i -= 1);
  return i >= 0 ? nRank2 + 1 : 1;
}

/** BreakNeighborsTie (ichimap2.c), BREAK_ONE_MORE_SC_TIE = 1, BREAK_ALSO_NEIGH_TIE = 0. */
function breakNeighborsTie(at, numAtoms, numAtTg, ib, ia, neighNum, in1, in2, mode, stk1, o1, stk2, o2, nTempRank,
  neighList, nSymmRank, nCanonRank, nl1, nl2) {
  const n1 = neighNum[in1];
  const n2 = neighNum[in2];
  const otherNeigh = [0, 0];
  if ((mode === MAP_MODE_S4 && in1) || (mode !== MAP_MODE_STD && at[ia].valence !== MAX_NUM_STEREO_ATOM_NEIGH) ||
    (mode !== MAP_MODE_STD && nSymmRank[n1] !== nSymmRank[n2])) return 0;
  const r1a = stk1[o1];
  const a1a = stk1[o1 + 1];
  const r2a = stk2[o2];
  const a2a = stk2[o2 + 1];
  r1a.set(nSymmRank.subarray(0, numAtTg));
  insertionsSort(a1a, 0, numAtTg, (a, b) => (r1a[a] - r1a[b]) || a - b);
  let nNumDiffRanks = sortedEquInfoToRanks(r1a, r1a, a1a, numAtTg).nNumDiffRanks;
  let numOtherNeigh = 0;
  if (at[ia].valence <= MAX_NUM_STEREO_ATOM_NEIGH && mode) {
    for (let i = 0; i < at[ia].valence; i += 1) {
      if (i !== in1 && i !== in2) otherNeigh[numOtherNeigh++] = neighNum[i];
    }
  }
  if ((mode !== MAP_MODE_STD && nSymmRank[otherNeigh[0]] !== nSymmRank[otherNeigh[1]]) ||
    (mode === MAP_MODE_S4 && nSymmRank[n1] !== nSymmRank[otherNeigh[1]])) return 0;
  if (r1a[ia] !== nSymmRank[ia]) {
    r1a[ia] = nSymmRank[ia];
    nNumDiffRanks = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r1a, nTempRank, a1a);
  }
  if (ib < numAtoms) {
    const nRank1 = r1a[ib];
    const nRank2 = getMinNewRank(r1a, a1a, nRank1);
    if (nRank2 !== nRank1) {
      r1a[ib] = nRank2;
      nNumDiffRanks = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r1a, nTempRank, a1a);
    }
  }
  if (r1a[n1] !== r1a[n2]) return 0;
  let nRank1 = r1a[n1];
  let nRank2 = getMinNewRank(r1a, a1a, nRank1);
  r2a.set(r1a.subarray(0, numAtTg));
  a2a.set(a1a.subarray(0, numAtTg));
  r1a[n1] = nRank2;
  let nNumDiffRanks1 = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r1a, nTempRank, a1a);
  r2a[n2] = nRank2;
  let nNumDiffRanks2 = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r2a, nTempRank, a2a);
  if (nNumDiffRanks1 !== nNumDiffRanks2) return -1;
  const mapPair = (nn1, nn2) => {
    const nRank10 = r1a[nn1];
    const nRank20 = r2a[nn2];
    const m1 = getMinNewRank(r1a, a1a, nRank10);
    const m2 = getMinNewRank(r2a, a2a, nRank20);
    if (nRank10 === nRank20 && m1 === m2) {
      if (nRank10 !== m1) {
        r1a[nn1] = m1;
        nNumDiffRanks1 = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r1a, nTempRank, a1a);
        r2a[nn2] = m2;
        nNumDiffRanks2 = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r2a, nTempRank, a2a);
        if (nNumDiffRanks1 !== nNumDiffRanks2) return -1;
      }
      return 1;
    }
    return 0;
  };
  if (mode === MAP_MODE_C2v || mode === MAP_MODE_C2) {
    for (let i = 0; i <= 2; i += 1) {
      let nn1;
      let nn2;
      if (i === 0) {
        nn1 = n2;
        nn2 = n1;
      } else if (mode === MAP_MODE_C2v) {
        nn1 = otherNeigh[i - 1];
        nn2 = otherNeigh[i - 1];
      } else {
        nn1 = otherNeigh[i - 1];
        nn2 = otherNeigh[2 - i];
      }
      const r = mapPair(nn1, nn2);
      if (r <= 0) return r;
    }
  }
  if (mode === MAP_MODE_S4) {
    for (let i = 0; i <= 2; i += 1) {
      let nn1;
      let nn2;
      if (i === 0) {
        nn1 = n2;
        nn2 = otherNeigh[1 - in2 % 2];
      } else if (i === 1) {
        nn1 = otherNeigh[1 - in2 % 2];
        nn2 = otherNeigh[in2 % 2];
      } else {
        nn1 = otherNeigh[in2 % 2];
        nn2 = n1;
      }
      const r = mapPair(nn1, nn2);
      if (r <= 0) return r;
    }
  }
  if (ib >= numAtoms && at[ia].valence === MAX_NUM_STEREO_ATOM_NEIGH) {
    nRank1 = r1a[n2];
    let numEq = 0;
    for (let i = 0; i < at[ia].valence; i += 1) numEq += nRank1 === r1a[at[ia].neighbor[i]] ? 1 : 0;
    if (numEq === MAX_NUM_STEREO_ATOM_NEIGH - 1) {
      let i;
      for (i = nRank1 - 1; i >= 0 && nRank1 === (nRank2 = r1a[a1a[i]]); i -= 1);
      nRank2 = i >= 0 ? nRank2 + 1 : 1;
      nNumDiffRanks = nNumDiffRanks1;
      r1a[n2] = nRank2;
      nNumDiffRanks1 = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r1a, nTempRank, a1a);
      r2a[n1] = nRank2;
      nNumDiffRanks2 = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r2a, nTempRank, a2a);
    }
  }
  if (nNumDiffRanks1 !== nNumDiffRanks2) return -1;
  for (let i = 0; i < numAtTg; i += 1) if (r1a[a1a[i]] !== r2a[a2a[i]]) return -1;
  sortNeighListsBySymmAndCanonRank(numAtoms, nl1, r1a, nCanonRank);
  sortNeighListsBySymmAndCanonRank(numAtoms, nl2, r2a, nCanonRank);
  return nNumDiffRanks1 + 1;
}

/** CheckNextSymmNeighborsAndBonds (ichimap2.c), PROPAGATE_ILL_DEF_STEREO = 1. */
function checkNextSymmNeighborsAndBonds(at, cur1, cur2, n1, n2, nAvoid, nVisited1, nVisited2, nVisitOrd1, nVisitOrd2, nRank1, nRank2) {
  if (nRank1[n1] !== nRank2[n2]) return -1;
  switch ((!nVisited1[n1] ? 1 : 0) + (!nVisited2[n2] ? 1 : 0)) {
    case 0:
      if (nVisited1[n1] !== n2 + 1 || nVisited2[n2] !== n1 + 1) return -1;
      break;
    case 1:
      return -1;
    default:
      break;
  }
  if (nVisitOrd1[n1] !== nVisitOrd2[n2]) return -1;
  let i1;
  let i2;
  let k1 = 0;
  let k2 = 0;
  let s1 = 0;
  let s2 = 0;
  for (i1 = 0; i1 < MAX_NUM_STEREO_BONDS && (s1 = at[cur1].stereo_bond_neighbor[i1]) &&
    !(k1 = at[cur1].neighbor[at[cur1].stereo_bond_ord[i1]] === n1 ? 1 : 0); i1 += 1);
  for (i2 = 0; i2 < MAX_NUM_STEREO_BONDS && (s2 = at[cur2].stereo_bond_neighbor[i2]) &&
    !(k2 = at[cur2].neighbor[at[cur2].stereo_bond_ord[i2]] === n2 ? 1 : 0); i2 += 1);
  if (k1 !== k2) return 0;
  if (k1) {
    s1 -= 1;
    s2 -= 1;
    const b1 = (cur1 !== nAvoid[0] || s1 !== nAvoid[1]) && (cur1 !== nAvoid[1] || s1 !== nAvoid[0]);
    const b2 = (cur2 !== nAvoid[0] || s2 !== nAvoid[1]) && (cur2 !== nAvoid[1] || s2 !== nAvoid[0]);
    if (b1 !== b2) return 0;
    if (!b1 && !b2) return 1;
    if (at[cur1].stereo_bond_parity[i1] !== at[cur2].stereo_bond_parity[i2]) {
      if (PARITY_KNOWN(at[cur1].stereo_bond_parity[i1]) && PARITY_KNOWN(at[cur2].stereo_bond_parity[i2])) return 0;
    }
  }
  return 1;
}

/** CreateCheckSymmPaths (ichimap2.c); st = {nLength, bParitiesInverted}. */
function createCheckSymmPaths(at, prev1, cur1, prev2, cur2, nAvoid, nVisited1, nVisited2, nVisitOrd1, nVisitOrd2,
  nl1, nl2, nRank1, nRank2, nCanonRank, st, pInv, mode) {
  nVisited1[cur1] = cur2 + 1;
  nVisited2[cur2] = cur1 + 1;
  st.nLength += 1;
  nVisitOrd1[cur1] = st.nLength;
  nVisitOrd2[cur2] = st.nLength;
  if (PARITY_WELL_DEF(at[cur1].stereo_atom_parity) && PARITY_WELL_DEF(at[cur2].stereo_atom_parity)) {
    if (pInv.v < 0) pInv.v = (at[cur1].stereo_atom_parity + at[cur2].stereo_atom_parity) % 2;
    else if (pInv.v !== (at[cur1].stereo_atom_parity + at[cur2].stereo_atom_parity) % 2) return 0;
  } else if (PARITY_KNOWN(at[cur1].stereo_atom_parity) && PARITY_KNOWN(at[cur2].stereo_atom_parity) &&
    at[cur1].stereo_atom_parity !== at[cur2].stereo_atom_parity) {
    return 0;
  }
  if (cur1 !== cur2 && !at[cur1].stereo_bond_neighbor[0] && !at[cur2].stereo_bond_neighbor[0] &&
    PARITY_KNOWN(at[cur1].parity) !== PARITY_KNOWN(at[cur2].parity)) return 0;
  if (at[cur1].valence !== at[cur2].valence) return CT_REMOVE_STEREO_ERR;
  if (at[cur1].valence === 1) return 1;
  if (nl1[cur1][0] !== nl2[cur2][0] || nl1[cur1][0] !== at[cur1].valence) return CT_REMOVE_STEREO_ERR;
  const zero = { v: 0 };
  for (let k = 1, k1 = 1, k2 = 1; k < at[cur1].valence; k += 1, k1 += 1, k2 += 1) {
    let n1;
    let n2;
    if ((n1 = nl1[cur1][k1]) === prev1) n1 = nl1[cur1][++k1];
    if ((n2 = nl2[cur2][k2]) === prev2) n2 = nl2[cur2][++k2];
    let ret = checkNextSymmNeighborsAndBonds(at, cur1, cur2, n1, n2, nAvoid, nVisited1, nVisited2, nVisitOrd1, nVisitOrd2, nRank1, nRank2);
    if (ret <= 0) return ret;
    if (!nVisited1[n1]) {
      const inv = at[cur1].nRingSystem === at[n1].nRingSystem ? pInv : zero;
      ret = createCheckSymmPaths(at, cur1, n1, cur2, n2, nAvoid, nVisited1, nVisited2, nVisitOrd1, nVisitOrd2,
        nl1, nl2, nRank1, nRank2, nCanonRank, st, inv, mode);
      if (ret <= 0) return ret;
    }
  }
  return 1;
}

/** CalculatedPathsParitiesAreIdentical (ichimap2.c). */
function calculatedPathsParitiesAreIdentical(at, numAtoms, nSymmRank, nCanonRank, nAtomNumberCanon,
  nAtomNumberCanon1, nAtomNumberCanon2, nVisited1, nVisited2, prevSbNeigh, cur, next1, next2, nNeighMode,
  bParitiesInverted, mode, pCS, vABParityUnknown) {
  let nNumEqStereogenic = 0;
  let notWellDefParities = 0;
  let bCurRotated = 0;
  let nNumDiff = 0;
  let nNumInv = 0;
  const nCheckingMode = prevSbNeigh < numAtoms ? CHECKING_STEREOBOND : CHECKING_STEREOCENTER;
  const otherNeigh = [0, 0, 0, 0];
  if ((nNeighMode !== NEIGH_MODE_RING && bParitiesInverted !== 0) || Math.abs(bParitiesInverted) !== 1) bParitiesInverted = 0;
  if (bParitiesInverted) {
    let i11 = 0;
    let i22 = 0;
    for (let i = 0; i < numAtoms; i += 1) {
      i11 += !nVisited1[i] ? 1 : 0;
      i22 += !nVisited2[i] ? 1 : 0;
      nAtomNumberCanon1[i] = MAX_ATOMS + 1;
      nAtomNumberCanon2[i] = MAX_ATOMS + 1;
    }
    if (i11 || i22) {
      if (bParitiesInverted === 1) return 0;
      bParitiesInverted = 0;
    }
  } else {
    for (let i = 0; i < numAtoms; i += 1) {
      nAtomNumberCanon1[i] = MAX_ATOMS + 1;
      nAtomNumberCanon2[i] = MAX_ATOMS + 1;
    }
  }
  if ((bParitiesInverted > 0 && !(mode === MAP_MODE_C2v || mode === MAP_MODE_S4)) ||
    (bParitiesInverted === 0 && !(mode === MAP_MODE_C2 || mode === MAP_MODE_STD))) return 0;
  for (let i = 0; i < numAtoms; i += 1) {
    if (nVisited1[i]) {
      nVisited1[i] = nCanonRank[nVisited1[i] - 1];
      nAtomNumberCanon1[nVisited1[i] - 1] = i;
    }
    if (nVisited2[i]) {
      nVisited2[i] = nCanonRank[nVisited2[i] - 1];
      nAtomNumberCanon2[nVisited2[i] - 1] = i;
    }
  }
  if (nCheckingMode === CHECKING_STEREOBOND) {
    if (nVisited1[prevSbNeigh] || nVisited2[prevSbNeigh]) {
      if (nVisited1[prevSbNeigh] !== nVisited2[prevSbNeigh] || nCanonRank[prevSbNeigh] !== nVisited2[prevSbNeigh]) return 0;
      if (at[prevSbNeigh].valence + at[prevSbNeigh].num_H > 3) return 0;
      let i;
      let k = 0;
      for (i = 0; i < MAX_NUM_STEREO_BONDS && at[prevSbNeigh].stereo_bond_neighbor[i] &&
        !(k = at[prevSbNeigh].stereo_bond_neighbor[i] - 1 === cur ? 1 : 0); i += 1);
      if (!k) return -1;
      k = at[prevSbNeigh].stereo_bond_ord[i];
      let numOtherNeigh = 0;
      for (i = 0; i < at[prevSbNeigh].valence && numOtherNeigh <= MAX_OTHER_NEIGH; i += 1) {
        if (i !== k) otherNeigh[numOtherNeigh++] = at[prevSbNeigh].neighbor[i];
      }
      if (numOtherNeigh + at[prevSbNeigh].num_H > MAX_OTHER_NEIGH) return CT_STEREOCOUNT_ERR;
      for (i = 0; i < numOtherNeigh; i += 1) {
        k = otherNeigh[i];
        if (nVisited1[k] && nVisited1[k] !== nCanonRank[k]) return 0;
        if (nVisited2[k] && nVisited2[k] !== nCanonRank[k]) return 0;
      }
    }
  }
  if (nCheckingMode === CHECKING_STEREOCENTER) {
    let numOtherNeigh = 0;
    for (let i = 0; i < at[cur].valence && numOtherNeigh <= MAX_OTHER_NEIGH; i += 1) {
      const nb = at[cur].neighbor[i];
      if (nb !== next1 && nb !== next2) otherNeigh[numOtherNeigh++] = nb;
    }
    if (numOtherNeigh + at[cur].num_H > MAX_OTHER_NEIGH) return CT_STEREOCOUNT_ERR;
    if (bParitiesInverted && at[cur].valence === MAX_NUM_STEREO_ATOM_NEIGH) {
      const canonParity = getPermutationParity(at[cur], MAX_ATOMS + 1, nCanonRank);
      const p1 = getPermutationParity(at[cur], MAX_ATOMS + 1, nVisited1);
      const p2 = getPermutationParity(at[cur], MAX_ATOMS + 1, nVisited2);
      if (p1 !== p2) return 0;
      if (bParitiesInverted === 1 && p1 === canonParity) return 0;
      if (bParitiesInverted === -1) bParitiesInverted = p1 === canonParity ? 0 : 1;
    }
    if (!bParitiesInverted && !bCurRotated) {
      for (let i = 0; i < numOtherNeigh; i += 1) {
        const k = otherNeigh[i];
        if (nVisited1[k] && nVisited1[k] !== nCanonRank[k]) return 0;
        if (nVisited2[k] && nVisited2[k] !== nCanonRank[k]) return 0;
      }
    }
  }
  // other stereo centres
  for (let i = 0; i < pCS.nLenLinearCTStereoCarb; i += 1) {
    const r1 = pCS.LinearCTStereoCarb[i].at_num;
    const i01 = nAtomNumberCanon[r1 - 1];
    const i11 = nAtomNumberCanon1[r1 - 1];
    const i12 = nAtomNumberCanon2[r1 - 1];
    const s1 = i11 < numAtoms;
    const s2 = i12 < numAtoms;
    // C reads at[i11]/at[i12] here even when they are MAX_ATOMS+1 (out of bounds); the
    // value only matters when bParitiesInverted, in which case every atom was visited
    const bCurParityInv1 = bParitiesInverted && at[cur].nRingSystem === (s1 ? at[i11].nRingSystem : -1) &&
      at[cur].nRingSystem === (s2 ? at[i12].nRingSystem : -1);
    if (!s1 && !s2) continue;
    if (nCheckingMode === CHECKING_STEREOCENTER) {
      const c = (cur === i11 ? 1 : 0) + (cur === i12 ? 1 : 0);
      if (c === 2) continue;
      if (c === 1) return -1;
      if (cur === i01) return -1;
    }
    if (nNeighMode === NEIGH_MODE_RING) {
      if (i11 !== i12 && !bCurParityInv1) return -1;
      if (!at[i11].parity || !at[i12].parity) return 0;
    }
    if (nNeighMode === NEIGH_MODE_CHAIN) {
      if ((s1 ? 1 : 0) + (s2 ? 1 : 0) !== 1) return -1;
      if ((s1 && !at[i11].parity) || (s2 && !at[i12].parity)) return 0;
    }
    let parity = pCS.LinearCTStereoCarb[i].parity;
    if (nNeighMode === ((NEIGH_MODE_RING && i11 !== i01 && i12 !== i01) ? 1 : 0) || nNeighMode === NEIGH_MODE_CHAIN) {
      let parity1 = s1 ? getStereoCenterParity(at, i11, nVisited1) : PARITY_IMPOSSIBLE;
      let parity2 = s2 ? getStereoCenterParity(at, i12, nVisited2) : PARITY_IMPOSSIBLE;
      if (!ATOM_PARITY_KNOWN(parity1) && !ATOM_PARITY_KNOWN(parity2)) return -1;
      if (s1 && s2) {
        if (bCurParityInv1) {
          const p1o = getStereoCenterParity(at, i11, nCanonRank);
          const p2o = getStereoCenterParity(at, i12, nCanonRank);
          if (i11 === i12 || ((parity1 === p1o || parity2 === p2o || parity1 !== parity2) && ATOM_PARITY_WELL_DEF(parity1)) ||
            ((parity1 !== parity2 && !ATOM_PARITY_WELL_DEF(parity1)) || !ATOM_PARITY_WELL_DEF(parity2))) nNumDiff += 1;
        } else if (i11 !== i12 || parity1 !== parity2) {
          return -1;
        }
      }
      const parity12 = s1 ? parity1 : parity2;
      if (ATOM_PARITY_WELL_DEF(parity) && parity === parity12) {
        if (nCheckingMode === CHECKING_STEREOCENTER && nNeighMode === NEIGH_MODE_RING) {
          if (nSymmRank[cur] === nSymmRank[i01]) nNumEqStereogenic += 1;
        }
      } else if (ATOM_PARITY_WELL_DEF(parity) && ATOM_PARITY_WELL_DEF(parity12)) {
        if (!bCurParityInv1) nNumInv += 1;
      } else {
        parity1 = parity === vABParityUnknown ? NOT_WELL_DEF_UNKN : parity === AB_PARITY_UNDF ? NOT_WELL_DEF_UNDF : 0;
        parity2 = parity12 === vABParityUnknown ? NOT_WELL_DEF_UNKN : parity12 === AB_PARITY_UNDF ? NOT_WELL_DEF_UNDF : 0;
        if (parity1 | parity2) notWellDefParities |= parity1 | parity2;
        else return -1;
      }
    } else if (i11 === i01 && i12 === i01) {
      if (!s1 || !s2) return -1;
      parity = getPermutationParity(at[i01], MAX_ATOMS + 1, nCanonRank);
      const p1 = getPermutationParity(at[i01], MAX_ATOMS + 1, nVisited1);
      const p2 = getPermutationParity(at[i01], MAX_ATOMS + 1, nVisited2);
      if (parity !== p1 || parity !== p2) return 0;
    } else {
      return -1;
    }
  }
  if (bCurRotated || nNumDiff || nNumInv) return 0;
  // other stereo bonds
  for (let i = 0; i < pCS.nLenLinearCTStereoDble; i += 1) {
    const r1 = pCS.LinearCTStereoDble[i].at_num1;
    const r2 = pCS.LinearCTStereoDble[i].at_num2;
    const i01 = nAtomNumberCanon[r1 - 1];
    const i02 = nAtomNumberCanon[r2 - 1];
    const i11 = nAtomNumberCanon1[r1 - 1];
    const i12 = nAtomNumberCanon1[r2 - 1];
    const i21 = nAtomNumberCanon2[r1 - 1];
    const i22 = nAtomNumberCanon2[r2 - 1];
    const s1 = i11 < numAtoms && i12 < numAtoms;
    const s2 = i21 < numAtoms && i22 < numAtoms;
    if (!s1 && !s2) continue;
    if (nCheckingMode === CHECKING_STEREOBOND) {
      const c = (((i11 === cur && i12 === prevSbNeigh) || (i12 === cur && i11 === prevSbNeigh)) ? 1 : 0) +
        (((i21 === cur && i22 === prevSbNeigh) || (i22 === cur && i21 === prevSbNeigh)) ? 1 : 0);
      if (c === 2) continue;
      if (c === 1) return -1;
      if ((i01 === cur && i02 === prevSbNeigh) || (i02 === cur && i01 === prevSbNeigh)) return -1;
    }
    if (nNeighMode === NEIGH_MODE_RING) {
      if ((i11 !== i21 || i12 !== i22) && (i11 !== i22 || i12 !== i21)) return -1;
      if (getStereoNeighborPos(at, i11, i12) < 0) return 0;
    }
    if (nNeighMode === NEIGH_MODE_CHAIN) {
      if ((s1 ? 1 : 0) + (s2 ? 1 : 0) !== 1) return -1;
      if ((s1 && getStereoNeighborPos(at, i11, i12) < 0) || (s2 && getStereoNeighborPos(at, i21, i22) < 0)) return 0;
    }
    let parity = pCS.LinearCTStereoDble[i].parity;
    if ((nNeighMode === NEIGH_MODE_RING && (i11 !== i01 || i12 !== i02) && (i11 !== i02 || i12 !== i01)) ||
      nNeighMode === NEIGH_MODE_CHAIN) {
      let parity1 = s1 ? getStereoBondParity(at, i11, i12, nVisited1) : PARITY_IMPOSSIBLE;
      let parity2 = s2 ? getStereoBondParity(at, i21, i22, nVisited2) : PARITY_IMPOSSIBLE;
      if (!ATOM_PARITY_KNOWN(parity1) && !ATOM_PARITY_KNOWN(parity2)) return -1;
      if (s1 && s2 && (((i11 !== i21 || i12 !== i22) && (i11 !== i22 || i12 !== i21)) || parity1 !== parity2)) return -1;
      const parity12 = s1 ? parity1 : parity2;
      if (ATOM_PARITY_WELL_DEF(parity) && parity === parity12) {
        if (nCheckingMode === CHECKING_STEREOBOND && nNeighMode === NEIGH_MODE_RING) {
          if ((nSymmRank[cur] === nSymmRank[i01] && nSymmRank[prevSbNeigh] === nSymmRank[i02]) ||
            (nSymmRank[cur] === nSymmRank[i02] && nSymmRank[prevSbNeigh] === nSymmRank[i01])) nNumEqStereogenic += 1;
        }
      } else if (ATOM_PARITY_WELL_DEF(parity) && ATOM_PARITY_WELL_DEF(parity12)) {
        return 0;
      } else {
        parity1 = parity === vABParityUnknown ? NOT_WELL_DEF_UNKN : parity === AB_PARITY_UNDF ? NOT_WELL_DEF_UNDF : 0;
        parity2 = parity12 === vABParityUnknown ? NOT_WELL_DEF_UNKN : parity12 === AB_PARITY_UNDF ? NOT_WELL_DEF_UNDF : 0;
        if (parity1 | parity2) notWellDefParities |= parity1 | parity2;
        else return -1;
      }
    } else {
      if (!s1 || !s2) return -1;
      let n1 = MAX_ATOMS + 1;
      let n2 = MAX_ATOMS + 1;
      for (let j = 0; j < MAX_NUM_STEREO_BOND_NEIGH && at[i01].stereo_bond_neighbor[j]; j += 1) {
        if (at[i01].stereo_bond_neighbor[j] === i02 + 1) {
          n1 = at[i01].neighbor[at[i01].stereo_bond_ord[j]];
          break;
        }
      }
      for (let j = 0; j < MAX_NUM_STEREO_BOND_NEIGH && at[i02].stereo_bond_neighbor[j]; j += 1) {
        if (at[i02].stereo_bond_neighbor[j] === i01 + 1) {
          n2 = at[i02].neighbor[at[i02].stereo_bond_ord[j]];
          break;
        }
      }
      if (n1 > MAX_ATOMS || n2 > MAX_ATOMS) return CT_REMOVE_STEREO_ERR;
      parity = getPermutationParity(at[i01], n1, nCanonRank) + getPermutationParity(at[i02], n2, nCanonRank);
      const p1 = getPermutationParity(at[i01], n1, nVisited1) + getPermutationParity(at[i02], n2, nVisited1);
      const p2 = getPermutationParity(at[i01], n1, nVisited2) + getPermutationParity(at[i02], n2, nVisited2);
      if (parity % 2 !== p1 % 2 || p1 % 2 !== p2 % 2) return 0;
    }
  }
  if (nNumEqStereogenic > 0) return 0;
  notWellDefParities |= COMP_STEREO_SUCCESS;
  return notWellDefParities;
}

function findDbleEntry(pCS, nAtomRank1, nAtomRank2) {
  for (let n = 0; n < pCS.nLenLinearCTStereoDble; n += 1) {
    const e = pCS.LinearCTStereoDble[n];
    if (e.at_num1 === nAtomRank1 && e.at_num2 === nAtomRank2) return n;
  }
  return -1;
}
function findCarbEntry(pCS, nAtomRank1) {
  for (let n = 0; n < pCS.nLenLinearCTStereoCarb; n += 1) if (pCS.LinearCTStereoCarb[n].at_num === nAtomRank1) return n;
  return -1;
}

/** RemoveCalculatedNonStereoBondParities (ichimap2.c). w = the work arrays of AllocateForNonStereoRemoval. */
function removeCalculatedNonStereoBondParities(at, numAtoms, numAtTg, stk1, o1, stk2, o2, nTempRank, neighList,
  nCanonRank, nSymmRank, nAtomNumberCanon, w, pCS, vABParityUnknown) {
  let ret = 0;
  let retFailed = 0;
  let nNeighMode = NEIGH_MODE_CHAIN;
  let nNumEqRingNeigh = 0;
  const neigh = [0, 0, 0];
  for (;;) {
    for (let i1 = 0; i1 < numAtoms && !returnedError(retFailed); i1 += 1) {
      if (at[i1].valence !== 3 || !at[i1].stereo_bond_neighbor[0]) continue;
      for (let n1 = 0, s2; n1 < MAX_NUM_STEREO_BONDS && !returnedError(retFailed) && (s2 = at[i1].stereo_bond_neighbor[n1]); n1 += 1) {
        if (!PARITY_CALCULATE(at[i1].stereo_bond_parity[n1]) && PARITY_WELL_DEF(at[i1].stereo_bond_parity[n1])) continue;
        const opposite = s2 - 1;
        s2 = at[i1].neighbor[at[i1].stereo_bond_ord[n1]];
        let n = 0;
        for (let j = 1; j <= at[i1].valence; j += 1) if (w.nl[i1][j] !== s2) neigh[n++] = w.nl[i1][j];
        if (n !== 2) return CT_STEREOBOND_ERROR;
        if (nSymmRank[neigh[0]] !== nSymmRank[neigh[1]]) continue;
        const bRingNeigh = at[neigh[0]].nRingSystem === at[neigh[1]].nRingSystem;
        let nl01;
        let nl02;
        let nSymmRank1;
        let nSymmRank2;
        if (nNeighMode === NEIGH_MODE_CHAIN) {
          if (bRingNeigh) {
            nNumEqRingNeigh += 1;
            continue;
          }
          nl01 = w.nl;
          nl02 = w.nl;
          nSymmRank1 = nSymmRank;
          nSymmRank2 = nSymmRank;
        } else {
          if (!bRingNeigh) continue;
          const bSymmNeigh = breakNeighborsTie(at, numAtoms, numAtTg, opposite, i1, neigh, 0, 1, 0, stk1, o1, stk2, o2,
            nTempRank, neighList, nSymmRank, nCanonRank, w.nl1, w.nl2);
          if (bSymmNeigh <= 0) {
            if (retFailed > bSymmNeigh) retFailed = bSymmNeigh;
            continue;
          }
          nl01 = w.nl1;
          nl02 = w.nl2;
          nSymmRank1 = stk1[o1];
          nSymmRank2 = stk2[o2];
        }
        w.nVisited1.fill(0);
        w.nVisited2.fill(0);
        w.nAtomNumberCanon1.fill(0);
        w.nAtomNumberCanon2.fill(0);
        const st = { nLength: 1 };
        w.nVisited1[i1] = i1 + 1;
        w.nVisited2[i1] = i1 + 1;
        w.nAtomNumberCanon1[i1] = 1;
        w.nAtomNumberCanon2[i1] = 1;
        const nAvoid = [i1, opposite];
        const pInv = {
          v: (nNeighMode === NEIGH_MODE_RING && IS_ALLENE_CHAIN(at[i1].stereo_bond_parity[n1]) &&
            PARITY_CALCULATE(at[i1].stereo_bond_parity[n1]) && at[i1].nRingSystem === at[opposite].nRingSystem &&
            at[opposite].valence === MAX_NUM_STEREO_BONDS) ? -1 : 0,
        };
        const ret1 = createCheckSymmPaths(at, i1, neigh[0], i1, neigh[1], nAvoid, w.nVisited1, w.nVisited2,
          w.nAtomNumberCanon1, w.nAtomNumberCanon2, nl01, nl02, nSymmRank1, nSymmRank2, nCanonRank, st, pInv, 0);
        const ret2 = calculatedPathsParitiesAreIdentical(at, numAtoms, nSymmRank, nCanonRank, nAtomNumberCanon,
          w.nAtomNumberCanon1, w.nAtomNumberCanon2, w.nVisited1, w.nVisited2, opposite, i1, neigh[0], neigh[1],
          nNeighMode, pInv.v, 0, pCS, vABParityUnknown);
        if (ret1 > 0) {
          if (ret2 > 0) {
            const nAtomRank1 = Math.max(nCanonRank[i1], nCanonRank[opposite]);
            const nAtomRank2 = Math.min(nCanonRank[i1], nCanonRank[opposite]);
            if (ret2 & (NOT_WELL_DEF_UNKN | NOT_WELL_DEF_UNDF)) {
              const newParity = (ret2 & NOT_WELL_DEF_UNKN) ? vABParityUnknown : AB_PARITY_UNDF;
              if ((PARITY_ILL_DEF(at[i1].stereo_bond_parity[n1]) && PARITY_VAL(at[i1].stereo_bond_parity[n1]) > newParity) ||
                PARITY_CALCULATE(at[i1].stereo_bond_parity[n1])) {
                setOneStereoBondIllDefParity(at, i1, n1, newParity);
                const e = findDbleEntry(pCS, nAtomRank1, nAtomRank2);
                if (e < 0) return CT_STEREOCOUNT_ERR;
                pCS.LinearCTStereoDble[e].parity = newParity;
                ret += 1;
              }
            } else {
              if (!removeOneStereoBond(at, i1, n1)) return CT_STEREOBOND_ERROR;
              n1 -= 1;
              const e = findDbleEntry(pCS, nAtomRank1, nAtomRank2);
              if (e < 0) return CT_STEREOCOUNT_ERR;
              ctRemoveAt(pCS.LinearCTStereoDble, e, pCS.nLenLinearCTStereoDble);
              pCS.nLenLinearCTStereoDble -= 1;
              ret += 1;
            }
          } else {
            if (!retFailed) retFailed = ret1 < 0 ? ret1 : ret2 < 0 ? ret2 : 0;
            if (!returnedError(retFailed)) {
              if (returnedError(ret1)) retFailed = ret1;
              else if (returnedError(ret2)) retFailed = ret2;
            }
          }
        }
      }
    }
    if (nNeighMode === NEIGH_MODE_CHAIN && nNumEqRingNeigh && !returnedError(retFailed)) {
      nNeighMode = NEIGH_MODE_RING;
      continue;
    }
    break;
  }
  return returnedError(retFailed) ? retFailed : retFailed ? -(retFailed + 1) : ret;
}

/** RemoveCalculatedNonStereoCenterParities (ichimap2.c), CHECK_C2v_S4_SYMM = 0. */
function removeCalculatedNonStereoCenterParities(at, numAtoms, numAtTg, stk1, o1, stk2, o2, nTempRank, neighList,
  nCanonRank, nSymmRank, nAtomNumberCanon, w, pCS, vABParityUnknown) {
  let ret = 0;
  let retFailed = 0;
  let nNeighMode = NEIGH_MODE_CHAIN;
  let nNumEqRingNeigh = 0;
  const neigh = [0, 0, 0, 0];
  for (;;) {
    for (let i = 0; i < numAtoms && !returnedError(retFailed); i += 1) {
      if (!at[i].parity || at[i].stereo_bond_neighbor[0]) continue;
      if (at[i].valence > MAX_NUM_STEREO_ATOM_NEIGH) continue;
      if (!PARITY_CALCULATE(at[i].stereo_atom_parity) && !PARITY_ILL_DEF(at[i].stereo_atom_parity)) continue;
      for (let j = 0; j < at[i].valence; j += 1) neigh[j] = w.nl[i][j + 1];
      const maxMode = MAP_MODE_STD;
      for (let j = 0; j < at[i].valence && at[i].parity && !returnedError(retFailed); j += 1) {
        for (let k = j + 1; k < at[i].valence && at[i].parity && !returnedError(retFailed); k += 1) {
          for (let mode = 0; mode <= maxMode && at[i].parity && !returnedError(retFailed); mode += 1) {
            if (nSymmRank[neigh[j]] !== nSymmRank[neigh[k]]) continue;
            const bRingNeigh = at[neigh[j]].nRingSystem === at[neigh[k]].nRingSystem;
            let nl01;
            let nl02;
            let nSymmRank1;
            let nSymmRank2;
            if (nNeighMode === NEIGH_MODE_CHAIN) {
              if (bRingNeigh) {
                nNumEqRingNeigh += 1;
                continue;
              }
              nl01 = w.nl;
              nl02 = w.nl;
              nSymmRank1 = nSymmRank;
              nSymmRank2 = nSymmRank;
            } else {
              if (!bRingNeigh) continue;
              const bSymmNeigh = breakNeighborsTie(at, numAtoms, numAtTg, MAX_ATOMS + 1, i, neigh, j, k, mode, stk1, o1,
                stk2, o2, nTempRank, neighList, nSymmRank, nCanonRank, w.nl1, w.nl2);
              if (bSymmNeigh <= 0) {
                if (retFailed > bSymmNeigh) retFailed = bSymmNeigh;
                continue;
              }
              nl01 = w.nl1;
              nl02 = w.nl2;
              nSymmRank1 = stk1[o1];
              nSymmRank2 = stk2[o2];
            }
            w.nVisited1.fill(0);
            w.nVisited2.fill(0);
            w.nAtomNumberCanon1.fill(0);
            w.nAtomNumberCanon2.fill(0);
            const st = { nLength: 1 };
            w.nVisited1[i] = i + 1;
            w.nVisited2[i] = i + 1;
            w.nAtomNumberCanon1[i] = 1;
            w.nAtomNumberCanon2[i] = 1;
            const nAvoid = [i, MAX_ATOMS + 1];
            const pInv = { v: mode === MAP_MODE_C2v || mode === MAP_MODE_S4 ? -1 : 0 };
            const ret1 = createCheckSymmPaths(at, i, neigh[j], i, neigh[k], nAvoid, w.nVisited1, w.nVisited2,
              w.nAtomNumberCanon1, w.nAtomNumberCanon2, nl01, nl02, nSymmRank1, nSymmRank2, nCanonRank, st, pInv, mode);
            const ret2 = calculatedPathsParitiesAreIdentical(at, numAtoms, nSymmRank, nCanonRank, nAtomNumberCanon,
              w.nAtomNumberCanon1, w.nAtomNumberCanon2, w.nVisited1, w.nVisited2, MAX_ATOMS, i, neigh[j], neigh[k],
              nNeighMode, pInv.v, mode, pCS, vABParityUnknown);
            if (ret1 > 0) {
              if (ret2 > 0) {
                if (ret2 & (NOT_WELL_DEF_UNKN | NOT_WELL_DEF_UNDF)) {
                  const newParity = (ret2 & NOT_WELL_DEF_UNKN) ? vABParityUnknown : AB_PARITY_UNDF;
                  if ((PARITY_ILL_DEF(at[i].stereo_atom_parity) && PARITY_VAL(at[i].stereo_atom_parity) > newParity) ||
                    PARITY_CALCULATE(at[i].stereo_atom_parity)) {
                    at[i].stereo_atom_parity = (at[i].stereo_atom_parity ^ PARITY_VAL(at[i].stereo_atom_parity)) | PARITY_VAL(newParity);
                    at[i].parity = PARITY_VAL(newParity);
                    const e = findCarbEntry(pCS, nCanonRank[i]);
                    if (e < 0) return CT_STEREOCOUNT_ERR;
                    pCS.LinearCTStereoCarb[e].parity = PARITY_VAL(newParity);
                    ret += 1;
                  }
                } else {
                  if (at[i].stereo_atom_parity & KNOWN_PARITIES_EQL) {
                    const eqRank = pCS.nSymmRank[i];
                    for (let jj = 0; jj < numAtoms; jj += 1) {
                      if (pCS.nSymmRank[jj] === eqRank) at[jj].stereo_atom_parity &= ~KNOWN_PARITIES_EQL;
                    }
                  }
                  removeOneStereoCenter(at, i);
                  const e = findCarbEntry(pCS, nCanonRank[i]);
                  if (e < 0) return CT_STEREOCOUNT_ERR;
                  ctRemoveAt(pCS.LinearCTStereoCarb, e, pCS.nLenLinearCTStereoCarb);
                  pCS.nLenLinearCTStereoCarb -= 1;
                  ret += 1;
                }
              } else {
                if (!retFailed) {
                  if (ret1 < 0) retFailed = ret1;
                  else if (ret2 < 0) retFailed = ret2;
                }
                if (!returnedError(retFailed)) {
                  if (returnedError(ret1)) retFailed = ret1;
                  else if (returnedError(ret2)) retFailed = ret2;
                }
              }
            }
          }
        }
      }
    }
    if (nNeighMode === NEIGH_MODE_CHAIN && nNumEqRingNeigh && !returnedError(retFailed)) {
      nNeighMode = NEIGH_MODE_RING;
      continue;
    }
    break;
  }
  return returnedError(retFailed) ? retFailed : retFailed ? -(ret + 1) : ret;
}

/** RemoveCalculatedNonStereo (ichimap2.c). */
function removeCalculatedNonStereo(at, numAtoms, numAtTg, stk1, o1, stk2, o2, nTempRank, neighList, nSymmRank,
  nCanonRank, nAtomNumberCanon, pCS, vABParityUnknown) {
  const w = {
    nAtomNumberCanon1: new Uint16Array(numAtoms),
    nAtomNumberCanon2: new Uint16Array(numAtoms),
    nl: neighListFromAt(at, numAtoms),
    nl1: neighListFromAt(at, numAtoms),
    nl2: neighListFromAt(at, numAtoms),
    nVisited1: new Uint16Array(numAtoms),
    nVisited2: new Uint16Array(numAtoms),
  };
  sortNeighListsBySymmAndCanonRank(numAtoms, w.nl, nSymmRank, nCanonRank);
  sortNeighListsBySymmAndCanonRank(numAtoms, w.nl1, nSymmRank, nCanonRank);
  sortNeighListsBySymmAndCanonRank(numAtoms, w.nl2, nSymmRank, nCanonRank);
  let nTotRemoved = 0;
  let ret = 0;
  let ret1 = 0;
  let ret2 = 0;
  let nNumRemoved;
  do {
    nNumRemoved = 0;
    ret = removeCalculatedNonStereoBondParities(at, numAtoms, numAtTg, stk1, o1, stk2, o2, nTempRank, neighList,
      nCanonRank, nSymmRank, nAtomNumberCanon, w, pCS, vABParityUnknown);
    if (returnedError(ret)) return ret;
    if (ret < 0) {
      if (ret < ret1) ret1 = ret;
      ret = -(ret + 1);
    }
    nNumRemoved += ret;
    ret = removeCalculatedNonStereoCenterParities(at, numAtoms, numAtTg, stk1, o1, stk2, o2, nTempRank, neighList,
      nCanonRank, nSymmRank, nAtomNumberCanon, w, pCS, vABParityUnknown);
    if (returnedError(ret)) return ret;
    if (ret < 0) {
      if (ret < ret2) ret2 = ret;
      ret = -(ret + 1);
    }
    nNumRemoved += ret;
    nTotRemoved += nNumRemoved;
  } while (nNumRemoved);
  if (!returnedError(ret1) && !returnedError(ret2)) {
    ret = Math.min(ret1, ret2);
    ret = ret >= 0 ? nTotRemoved : -(1 + nTotRemoved);
  }
  return ret;
}

/* ---------------------------------------------------- ichimap1.c */

const STEREO_AT_MARK = 8;
const BEST_PARITY = 1; // CT_SMALLEST
const WORSE_PARITY = 2;

/** All_SC_Same (ichimap1.c). r1/r2 = the "from"/"to" rank stack levels {r: ranks, a: atom numbers}. */
function allSCSame(canonRank1, lv1, lv2, nAtomNumberCanonFrom, at) {
  const n1 = nAtomNumberCanonFrom[canonRank1 - 1];
  const r1 = lv1.r[n1];
  const iMax1 = r1;
  let bFound = 0;
  let stereoAtomParity = -1;
  let s1;
  for (let i1 = 1; i1 <= iMax1 && r1 === lv2.r[s1 = lv2.a[iMax1 - i1]]; i1 += 1) {
    if (at[s1].stereo_bond_neighbor[0]) {
      bFound = 0;
      break;
    } else if (i1 === 1) {
      stereoAtomParity = PARITY_VAL(at[s1].stereo_atom_parity);
      if (!ATOM_PARITY_KNOWN(stereoAtomParity)) {
        bFound = 0;
        break;
      }
    } else if (stereoAtomParity !== PARITY_VAL(at[s1].stereo_atom_parity)) {
      bFound = 0;
      break;
    }
    bFound += 1;
  }
  return bFound;
}

/** Next_SC_At_CanonRank2; st = {canon_rank1, canon_rank1_min, bFirstTime}. */
function nextSCAtCanonRank2(st, bAtomUsedForStereo, lv1, lv2, nAtomNumberCanonFrom, numAtoms) {
  let inp = st.canon_rank1;
  if (inp < st.canon_rank1_min) inp = st.canon_rank1_min;
  else if (inp < 1) inp = 1;
  else inp += 1;
  let cr1 = inp;
  let bFound = 0;
  while (cr1 <= numAtoms) {
    const n1 = nAtomNumberCanonFrom[cr1 - 1];
    const r1 = lv1.r[n1];
    const iMax1 = r1;
    let s1;
    for (let i1 = 1; i1 <= iMax1 && r1 === lv2.r[s1 = lv2.a[iMax1 - i1]]; i1 += 1) {
      if (bAtomUsedForStereo[s1] === STEREO_AT_MARK) {
        bFound = 1;
        break;
      }
    }
    if (bFound) {
      if (st.bFirstTime) {
        st.canon_rank1_min = cr1;
        st.bFirstTime = 0;
      }
      break;
    }
    cr1 += 1;
  }
  if (bFound) {
    st.canon_rank1 = cr1;
    return 1;
  }
  return 0;
}

function compareLinCtStereoDble(d1, len1, d2, len2) {
  let ret = 0;
  if (d1 && d2) {
    const num = Math.min(len1, len2);
    for (let i = 0; i < num; i += 1) {
      if ((ret = d1[i].at_num1 - d2[i].at_num1)) break;
      if ((ret = d1[i].at_num2 - d2[i].at_num2)) break;
      if ((ret = d1[i].parity - d2[i].parity)) break;
    }
    if (!ret) ret = len1 - len2;
  } else if (d1 && len1 > 0) {
    ret = 1;
  } else if (d2 && len2 > 0) {
    ret = -1;
  }
  return ret;
}

function compareLinCtStereoCarb(c1, len1, c2, len2) {
  let ret = 0;
  if (c1 && c2) {
    const num = Math.min(len1, len2);
    for (let i = 0; i < num; i += 1) {
      if ((ret = c1[i].at_num - c2[i].at_num)) break;
      if ((ret = c1[i].parity - c2[i].parity)) break;
    }
    if (!ret) ret = len1 - len2;
  } else if (c1 && len1 > 0) {
    ret = 1;
  } else if (c2 && len2 > 0) {
    ret = -1;
  }
  return ret;
}

function compareLinCtStereo(d1, ld1, c1, lc1, d2, ld2, c2, lc2) {
  let ret = compareLinCtStereoDble(d1, ld1, d2, ld2);
  if (!ret) ret = compareLinCtStereoCarb(c1, lc1, c2, lc2);
  return ret;
}

function compareLinCtStereoAtomToValues(e, atRankCanon1, parity) {
  if (e.at_num > atRankCanon1) return 1;
  if (e.at_num !== atRankCanon1) return -1;
  if (e.parity > parity) return 1;
  if (e.parity !== parity) return -1;
  return 0;
}

function compareLinCtStereoDoubleToValues(e, r1, r2, bondParity) {
  if (e.at_num1 > r1) return 1;
  if (e.at_num1 !== r1) return -1;
  if (e.at_num2 > r2) return 1;
  if (e.at_num2 !== r2) return -1;
  if (e.parity > bondParity) return 1;
  if (e.parity !== bondParity) return -1;
  return 0;
}

/** bUniqueAtNbrFromMappingRank: the atom with this mapping rank if it is not tied. */
function uniqueAtNbrFromMappingRank(lv, nAtRank) {
  const r = nAtRank - 1;
  const i = lv.a[r];
  if (nAtRank === lv.r[i] && (!r || nAtRank !== lv.r[lv.a[r - 1]])) return i;
  return -1;
}

/** All_SB_Same (ichimap1.c). */
function allSBSame(canonRank1, canonRank2, lv1, lv2, nAtomNumberCanonFrom, at) {
  let n1 = nAtomNumberCanonFrom[canonRank1 - 1];
  const n2 = nAtomNumberCanonFrom[canonRank2 - 1];
  const r1 = lv1.r[n1];
  const r2 = lv1.r[n2];
  const iMax1 = r1;
  let s1 = 0;
  let s2 = 0;
  let k1 = 0;
  let bNotFound = 1;
  for (let i1 = 1; i1 <= iMax1 && r1 === lv2.r[s1 = lv2.a[iMax1 - i1]]; i1 += 1) {
    bNotFound = 1;
    for (k1 = 0, s2 = 0; k1 < MAX_NUM_STEREO_BONDS && (s2 = at[s1].stereo_bond_neighbor[k1]) &&
      (bNotFound = r2 !== lv2.r[--s2] ? 1 : 0); k1 += 1);
    if (!bNotFound) break;
  }
  if (bNotFound) return -1;
  let k2;
  let m = 0;
  for (k2 = 0; k2 < MAX_NUM_STEREO_BONDS && (m = at[s2].stereo_bond_neighbor[k2]) && m - 1 !== s1; k2 += 1);
  if (m - 1 !== s1) return -1;
  const stereoBondParity = at[s1].stereo_bond_parity[k1];
  if (!PARITY_KNOWN(stereoBondParity)) return 0;
  const cumuleneLen = BOND_CHAIN_LEN(stereoBondParity);
  const rNeigh1 = lv2.r[at[s1].neighbor[at[s1].stereo_bond_ord[k1]]];
  const rNeigh2 = lv2.r[at[s2].neighbor[at[s2].stereo_bond_ord[k2]]];
  let numEqual = 0;
  let i1;
  for (let ss1 = 1; ss1 <= iMax1 && r1 === lv2.r[i1 = lv2.a[iMax1 - ss1]]; ss1 += 1) {
    for (let k = 0; k < at[i1].valence; k += 1) {
      n1 = at[i1].neighbor[k];
      if (rNeigh1 !== lv2.r[n1]) continue;
      let i2;
      if (cumuleneLen) {
        let prev = i1;
        let len;
        let next = n1;
        for (len = 0; len < cumuleneLen; len += 1) {
          if (at[next].valence === 2 && !at[next].num_H) {
            const j = at[next].neighbor[0] === prev ? 1 : 0;
            prev = next;
            next = at[next].neighbor[j];
          } else {
            break;
          }
        }
        if (len !== cumuleneLen || r2 !== lv2.r[next] || rNeigh2 !== lv2.r[prev]) continue;
        i2 = next;
      } else {
        i2 = n1;
      }
      let kk1;
      for (kk1 = 0; kk1 < MAX_NUM_STEREO_BONDS && (m = at[i1].stereo_bond_neighbor[kk1]) && m - 1 !== i2; kk1 += 1);
      if (m - 1 !== i2) return 0;
      let kk2;
      for (kk2 = 0; kk2 < MAX_NUM_STEREO_BONDS && (m = at[i2].stereo_bond_neighbor[kk2]) && m - 1 !== i1; kk2 += 1);
      if (m - 1 !== i1) return 0;
      if (at[i1].stereo_bond_parity[kk1] !== at[i2].stereo_bond_parity[kk2]) return -1;
      if (stereoBondParity !== at[i1].stereo_bond_parity[kk1]) return 0;
      numEqual += 1;
    }
  }
  return numEqual;
}

/** Next_SB_At_CanonRanks2; st = {canon_rank1, canon_rank2, canon_rank1_min, canon_rank2_min, bFirstTime}. */
function nextSBAtCanonRanks2(st, bAtomUsedForStereo, lv1, lv2, nCanonRankFrom, nAtomNumberCanonFrom, at, numAtoms, bAllene) {
  let inp1 = st.canon_rank1;
  let inp2 = st.canon_rank2;
  if (inp1 < st.canon_rank1_min || (inp1 === st.canon_rank1_min && inp2 < st.canon_rank2_min)) {
    inp1 = st.canon_rank1_min;
    inp2 = st.canon_rank2_min;
  } else if (inp1 < 2) {
    inp1 = 2;
    inp2 = 0;
  }
  let cr1 = inp1;
  let cr2 = numAtoms;
  while (cr1 <= numAtoms) {
    cr2 = cr1;
    const n1 = nAtomNumberCanonFrom[cr1 - 1];
    const r1 = lv1.r[n1];
    const iMax1 = r1;
    let s1;
    for (let i1 = 1; i1 <= iMax1 && r1 === lv2.r[s1 = lv2.a[iMax1 - i1]]; i1 += 1) {
      if (bAtomUsedForStereo[s1] && bAtomUsedForStereo[s1] < STEREO_AT_MARK) {
        for (let k = 0, s2; k < MAX_NUM_STEREO_BONDS && (s2 = at[s1].stereo_bond_neighbor[k]); k += 1) {
          if (bAtomUsedForStereo[--s2]) {
            const cumuleneLen = BOND_CHAIN_LEN(at[s1].stereo_bond_parity[k]);
            if ((cumuleneLen % 2 && !bAllene) || (!(cumuleneLen % 2) && bAllene)) continue;
            const r2 = lv2.r[s2];
            const iMax2 = r2;
            let n2;
            for (let i2 = 1; i2 <= iMax2 && r2 === lv1.r[n2 = lv1.a[iMax2 - i2]]; i2 += 1) {
              let m;
              if (cumuleneLen) {
                for (m = 0; m < at[n1].valence; m += 1) {
                  let prev = n1;
                  let len;
                  let next = at[n1].neighbor[m];
                  for (len = 0; len < cumuleneLen; len += 1) {
                    if (at[next].valence === 2 && !at[next].num_H) {
                      const j = at[next].neighbor[0] === prev ? 1 : 0;
                      prev = next;
                      next = at[next].neighbor[j];
                    } else {
                      break;
                    }
                  }
                  if (len === cumuleneLen && n2 === next) break;
                }
              } else {
                for (m = 0; m < at[n1].valence && n2 !== at[n1].neighbor[m]; m += 1);
              }
              if (m < at[n1].valence && nCanonRankFrom[n2] < cr2 && nCanonRankFrom[n2] > inp2) cr2 = nCanonRankFrom[n2];
            }
          }
        }
      }
    }
    if (cr2 >= cr1) {
      cr1 += 1;
      inp2 = 0;
    } else {
      if (st.bFirstTime) {
        st.canon_rank1_min = cr1;
        st.canon_rank2_min = cr2;
        st.bFirstTime = 0;
      }
      break;
    }
  }
  if (cr1 > cr2 && cr1 <= numAtoms) {
    st.canon_rank1 = cr1;
    st.canon_rank2 = cr2;
    return 1;
  }
  return 0;
}

/** NextStereoParity2Test (ichimap1.c); p = {stereo_bond_parity, sb_parity_calc}. */
function nextStereoParity2Test(p, nNumBest, nNumWorse, nNumUnkn, nNumUndf, nNumCalc, vABParityUnknown) {
  for (;;) {
    switch (p.stereo_bond_parity) {
      case BEST_PARITY:
        switch (p.sb_parity_calc) {
          case 0:
            p.stereo_bond_parity = WORSE_PARITY;
            if (!nNumWorse) continue;
            break;
          case BEST_PARITY:
            p.sb_parity_calc = WORSE_PARITY;
            if (!nNumBest) continue;
            break;
          case WORSE_PARITY:
            p.stereo_bond_parity = WORSE_PARITY;
            if (!nNumCalc) continue;
            break;
          default:
            break;
        }
        break;
      case WORSE_PARITY:
        switch (p.sb_parity_calc) {
          case 0:
            p.stereo_bond_parity = vABParityUnknown;
            if (!nNumUnkn) continue;
            break;
          case BEST_PARITY:
            return CT_STEREOCOUNT_ERR;
          case WORSE_PARITY:
            p.sb_parity_calc = 0;
            if (!nNumWorse) continue;
            break;
          default:
            break;
        }
        break;
      case AB_PARITY_UNKN:
        if (p.sb_parity_calc) return CT_STEREOCOUNT_ERR;
        p.stereo_bond_parity = AB_PARITY_UNDF;
        if (!nNumUndf) return 1;
        break;
      case AB_PARITY_UNDF:
        if (p.sb_parity_calc) return CT_STEREOCOUNT_ERR;
        return 1;
      default:
        break;
    }
    return 0;
  }
}

function setUseAtomForStereo(bAtomUsedForStereo, at, numAtoms) {
  bAtomUsedForStereo.fill(0, 0, numAtoms);
  for (let i = 0; i < numAtoms; i += 1) {
    if (at[i].parity) {
      let k;
      for (k = 0; k < MAX_NUM_STEREO_BONDS && at[i].stereo_bond_neighbor[k]; k += 1);
      bAtomUsedForStereo[i] = k ? k : STEREO_AT_MARK;
    }
  }
}

/* CUR_TREE (ichimap1.c): segments <rank><atom>...<atom><length>. */
function curTreeAlloc(ct, numAtoms) {
  if (ct.tree && ct.max_len > 0 && !(ct.max_len % numAtoms)) {
    ct.cur_len = 0;
    ct.incr_len = numAtoms;
    ct.tree.fill(0);
    return 0;
  }
  ct.tree = new Uint16Array(numAtoms);
  ct.incr_len = ct.max_len = numAtoms;
  ct.cur_len = 0;
  return 0;
}
function curTreeReAlloc(ct) {
  if (ct.tree && ct.max_len > 0 && ct.incr_len > 0) {
    const t = new Uint16Array(ct.max_len + ct.incr_len);
    t.set(ct.tree.subarray(0, ct.cur_len));
    ct.tree = t;
    ct.max_len += ct.incr_len;
    return 0;
  }
  return -1;
}
function curTreeAddRank(ct, rank) {
  if (!ct) return -1;
  if (ct.cur_len + 2 > ct.max_len && curTreeReAlloc(ct)) return -1;
  ct.tree[ct.cur_len++] = rank;
  ct.tree[ct.cur_len++] = 1;
  return 0;
}
function curTreeIsLastRank(ct, rank) {
  if (ct && ct.cur_len > 0) {
    let rankPos = ct.cur_len - 1;
    rankPos -= ct.tree[rankPos];
    if (rankPos >= 0) return rank === ct.tree[rankPos] ? 1 : 0;
  }
  return 0;
}
function curTreeRemoveLastRank(ct) {
  if (ct && ct.cur_len > 0) {
    ct.cur_len -= ct.tree[ct.cur_len - 1] + 1;
    if (ct.cur_len >= 0) return 0;
  }
  return -1;
}
function curTreeRemoveLastRankIfNoAtoms(ct) {
  if (ct && ct.tree && ct.cur_len >= 2) {
    if (ct.tree[ct.cur_len - 1] === 1) return curTreeRemoveLastRank(ct);
    return 1;
  }
  return -1;
}
function curTreeAddAtom(ct, atNo) {
  if (!ct) return -1;
  if (ct.cur_len + 1 > ct.max_len && curTreeReAlloc(ct)) return -1;
  if (ct.cur_len > 0) {
    const newLen = (ct.tree[--ct.cur_len] + 1) & 0xffff;
    ct.tree[ct.cur_len++] = atNo;
    ct.tree[ct.cur_len++] = newLen;
    return 0;
  }
  return -1;
}
function curTreeKeepLastAtomsOnly(ct, tpos, shift) {
  let curLengthPos;
  if (ct && ct.tree && (curLengthPos = ct.cur_len - shift) > tpos) {
    const segLen = ct.tree[curLengthPos];
    if (segLen > 2) {
      ct.cur_len -= segLen - 2;
      ct.tree.copyWithin(curLengthPos - segLen + 1, curLengthPos - 1, curLengthPos - 1 + shift + 1);
      ct.tree[ct.cur_len - shift] = 2;
      shift += 3;
    } else {
      shift += segLen + 1;
    }
    curTreeKeepLastAtomsOnly(ct, tpos, shift);
  }
}
function curTreeRemoveIfLastAtom(ct, atNo) {
  if (ct && ct.tree && ct.cur_len > 2) {
    const len = ct.tree[ct.cur_len - 1];
    if (len >= 2 && ct.tree[ct.cur_len - 2] === atNo) {
      ct.tree[--ct.cur_len - 1] = len - 1;
      return 0;
    }
    return 1;
  }
  return -1;
}
const curTreeGetPos = (ct) => (ct ? ct.cur_len : -1);
function curTreeSetPos(ct, len) {
  if (ct) {
    ct.cur_len = len;
    return 0;
  }
  return -1;
}
function curTreeIsLastAtomEqu(ct, atNo, nSymmStereo) {
  if (ct && ct.tree && nSymmStereo && ct.cur_len > 1) {
    const nEq = nSymmStereo[atNo];
    const end = ct.cur_len - 1;
    for (let len = ct.tree[end] - 1; len > 0; len -= 1) {
      if (nSymmStereo[ct.tree[end - len]] === nEq) return 1;
    }
    return 0;
  }
  return -1;
}

/* ---------------------------------------------------- ichimap4.c */

const SB_DEPTH = 6;
const lvOf = (s, o) => ({ r: s[o], a: s[o + 1] });
const copyDble = (to, from) => {
  to.at_num1 = from.at_num1;
  to.at_num2 = from.at_num2;
  to.parity = from.parity;
};
const copyCarb = (to, from) => {
  to.at_num = from.at_num;
  to.parity = from.parity;
};

/** BreakAllTies (ichisort.c). */
function breakAllTies(numAtoms, numMax, stk, o, neighList, nTempRank) {
  const nPrevRank = stk[o];
  const nPrevAtomNumber = stk[o + 1];
  if (!stk[o + 2]) stk[o + 2] = new Uint16Array(numMax);
  if (!stk[o + 3]) stk[o + 3] = new Uint16Array(numMax);
  const nNewRank = stk[o + 2];
  const nNewAtomNumber = stk[o + 3];
  let nNumRanks = 1;
  let nRet = 0;
  nNewAtomNumber.set(nPrevAtomNumber.subarray(0, numAtoms));
  nNewRank.set(nPrevRank.subarray(0, numAtoms));
  for (let i = 1; i < numAtoms; i += 1) {
    if (nNewRank[nNewAtomNumber[i - 1]] === nNewRank[nNewAtomNumber[i]]) {
      nNewRank[nNewAtomNumber[i - 1]] = i;
      nNumRanks = differentiateRanks2Alt(numAtoms, neighList, nNumRanks, nNewRank, nTempRank, nNewAtomNumber);
      nRet += 1;
    }
  }
  return nRet;
}

/** The arguments map_stereo_bonds4 / map_stereo_atoms4 pass down unchanged. */
function mapCtx(at, numAtoms, numAtTg, numMax, nCanonRankFrom, nAtomNumberCanonFrom, nCanonRankTo, nSymmRank,
  nTempRank, nSymmStereo, neighList, pCS, curTree, vABParityUnknown) {
  return { at, numAtoms, numAtTg, numMax, nCanonRankFrom, nAtomNumberCanonFrom, nCanonRankTo, nSymmRank,
    nTempRank, nSymmStereo, neighList, pCS, curTree, vABParityUnknown };
}

/** map_stereo_bonds4 (ichimap4.c). */
function mapStereoBonds4(X, bAllene, s1, o1, s2, o2, nNumMappedRanksInput, nNumMappedBonds) {
  const { at, numAtoms, numAtTg, numMax, nCanonRankFrom, nAtomNumberCanonFrom, nSymmStereo, neighList, pCS } = X;
  const ct = X.curTree;
  let nTotSuccess = 0;
  const prevBond = { at_num1: 0, at_num2: 0, parity: 0 };
  let tpos1 = curTreeGetPos(ct);
  for (;;) { // total_restart:
    if (!nNumMappedBonds) {
      pCS.bRankUsedForStereo.fill(0, 0, numAtoms);
      setUseAtomForStereo(pCS.bAtomUsedForStereo, at, numAtoms);
      if (pCS.bFirstCT && nSymmStereo && !pCS.bKeepSymmRank) for (let i = 0; i < numAtTg; i += 1) nSymmStereo[i] = i;
      if (pCS.bFirstCT) curTreeSetPos(ct, tpos1 = 0);
    }
    if (nNumMappedBonds < pCS.nLenLinearCTStereoDble) {
      const LCT = pCS.LinearCTStereoDble;
      copyDble(prevBond, LCT[nNumMappedBonds]);
      const prevBond2 = { at_num1: 0, at_num2: 0, parity: 0 };
      const st = { canon_rank1: 0, canon_rank2: 0, canon_rank1_min: 0, canon_rank2_min: 0, bFirstTime: 1 };
      if (nNumMappedBonds) {
        st.canon_rank1 = LCT[nNumMappedBonds - 1].at_num1;
        st.canon_rank2 = LCT[nNumMappedBonds - 1].at_num2;
      }
      const nStackPtr = new Array(SB_DEPTH + 1).fill(0);
      const nNumMappedRanks = new Array(SB_DEPTH + 1).fill(0);
      let nNumChoices = 0;
      let nNumUnkn = 0;
      let nNumUndf = 0;
      let nNumBest = 0;
      let nNumWorse = 0;
      let nNumCalc = 0;
      let pass = 0;
      let prevStereoBondParity = 0;
      let stereoBondParity = 0;
      let sbParityCalc = 0;
      let atFrom1 = 0;
      let atFrom2 = 0;
      let atRank1 = 0;
      let iMax = 0;
      let label = "bypass";
      let restart = false;
      for (;;) {
        if (label === "next_canon_ranks") {
          if ((!pCS.bStereoIsBetter && st.canon_rank1 > LCT[nNumMappedBonds].at_num1) ||
            (st.canon_rank1 === LCT[nNumMappedBonds].at_num1 && st.canon_rank2 >= LCT[nNumMappedBonds].at_num2)) {
            if (!nTotSuccess) copyDble(LCT[nNumMappedBonds], prevBond);
            curTreeSetPos(ct, tpos1);
            return nTotSuccess;
          }
          label = "bypass";
        }
        if (label === "bypass") {
          curTreeSetPos(ct, tpos1);
          let ret1 = nextSBAtCanonRanks2(st, pCS.bAtomUsedForStereo, lvOf(s1, o1), lvOf(s2, o2), nCanonRankFrom,
            nAtomNumberCanonFrom, at, numAtoms, bAllene);
          if (!ret1) {
            if (!bAllene && st.bFirstTime) {
              const sa = { canon_rank1: 0, canon_rank2: 0, canon_rank1_min: 0, canon_rank2_min: 0, bFirstTime: st.bFirstTime };
              ret1 = nextSBAtCanonRanks2(sa, pCS.bAtomUsedForStereo, lvOf(s1, o1), lvOf(s2, o2), nCanonRankFrom,
                nAtomNumberCanonFrom, at, numAtoms, 1);
              st.bFirstTime = sa.bFirstTime;
              if (ret1) {
                st.canon_rank1 = sa.canon_rank1;
                st.canon_rank2 = sa.canon_rank2;
                st.canon_rank1_min = sa.canon_rank1_min;
                st.canon_rank2_min = sa.canon_rank2_min;
                bAllene = 1;
              }
            }
          }
          if (!ret1 || (!pCS.bStereoIsBetter && (st.canon_rank1 > LCT[nNumMappedBonds].at_num1 ||
            (st.canon_rank1 === LCT[nNumMappedBonds].at_num1 && st.canon_rank2 > LCT[nNumMappedBonds].at_num2)))) {
            if (!nTotSuccess) copyDble(LCT[nNumMappedBonds], prevBond);
            return nTotSuccess;
          }
          nNumChoices = nNumUnkn = nNumUndf = nNumBest = nNumWorse = nNumCalc = 0;
          pass = 0;
          prevStereoBondParity = 0;
          atFrom1 = nAtomNumberCanonFrom[st.canon_rank1 - 1];
          atFrom2 = nAtomNumberCanonFrom[st.canon_rank2 - 1];
          atRank1 = s1[o1][atFrom1];
          const atRank2 = s1[o1][atFrom2];
          iMax = atRank1 - 1;
          if (atRank1 !== s2[o2][s2[o2 + 1][atRank1 - 1]] || atRank2 !== s2[o2][s2[o2 + 1][atRank2 - 1]]) return CT_STEREOCOUNT_ERR;
          let atTo1;
          for (let j1 = 0; j1 <= iMax && atRank1 === s2[o2][atTo1 = s2[o2 + 1][iMax - j1]]; j1 += 1) {
            if (!at[atTo1].stereo_bond_neighbor[0]) continue;
            for (let j2 = 0, atTo2; j2 < MAX_NUM_STEREO_BONDS && (atTo2 = at[atTo1].stereo_bond_neighbor[j2]); j2 += 1) {
              atTo2 -= 1;
              if (s1[o1][atFrom2] !== s2[o2][atTo2]) continue;
              stereoBondParity = PARITY_VAL(at[atTo1].stereo_bond_parity[j2]);
              let i = 0;
              switch (stereoBondParity) {
                case AB_PARITY_UNDF: nNumUndf += 1; break;
                case AB_PARITY_UNKN: nNumUnkn += 1; break;
                case BEST_PARITY: nNumBest += 1; break;
                case WORSE_PARITY: nNumWorse += 1; break;
                case AB_PARITY_CALC: nNumCalc += 1; break;
                case AB_PARITY_NONE: i += 1; break;
                default: break;
              }
              nNumChoices += !i ? 1 : 0;
            }
          }
          if (nNumChoices !== nNumCalc + nNumUndf + nNumUnkn + nNumBest + nNumWorse) return CT_STEREOCOUNT_ERR;
          if (!nNumChoices) {
            label = "next_canon_ranks";
            continue;
          }
          sbParityCalc = nNumCalc > 0 ? BEST_PARITY : 0;
          label = "repeat_all";
        }
        // repeat_all:
        if (!nNumMappedBonds) pCS.bStereoIsBetter = 0;
        if (!pass++) {
          if (sbParityCalc) stereoBondParity = BEST_PARITY;
          else stereoBondParity = nNumBest ? BEST_PARITY : nNumWorse ? WORSE_PARITY : nNumUnkn ? AB_PARITY_UNKN : nNumUndf ? AB_PARITY_UNDF : AB_PARITY_NONE;
        } else {
          prevStereoBondParity = stereoBondParity;
          const p = { stereo_bond_parity: stereoBondParity, sb_parity_calc: sbParityCalc };
          const r = nextStereoParity2Test(p, nNumBest, nNumWorse, nNumUnkn, nNumUndf, nNumCalc, X.vABParityUnknown);
          stereoBondParity = p.stereo_bond_parity;
          sbParityCalc = p.sb_parity_calc;
          if (r === 1) {
            label = "next_canon_ranks";
            continue;
          }
          if (r !== 0) return r;
        }
        if (stereoBondParity === AB_PARITY_NONE) return CT_STEREOCOUNT_ERR;
        if (!pCS.bStereoIsBetter) {
          const c = compareLinCtStereoDoubleToValues(nTotSuccess ? LCT[nNumMappedBonds] : prevBond,
            st.canon_rank1, st.canon_rank2, stereoBondParity);
          if (c < 0) {
            if (!nTotSuccess) copyDble(LCT[nNumMappedBonds], prevBond);
            curTreeSetPos(ct, tpos1);
            return nTotSuccess;
          }
        }
        let bAllParitiesIdentical = 0;
        let lastMappedTo1 = -1;
        let bStereoIsBetterWasSetHere = 0;
        const atRankCanon1 = st.canon_rank1;
        const atRankCanon2 = st.canon_rank2;
        if (!nNumMappedBonds && prevStereoBondParity !== stereoBondParity) pCS.bStereoIsBetter = 0;
        if (prevStereoBondParity !== stereoBondParity) curTreeSetPos(ct, tpos1);
        let atTo1;
        loopJ1: for (let j1 = 0; j1 <= iMax && atRank1 === s2[o2][atTo1 = s2[o2 + 1][iMax - j1]]; j1 += 1) {
          let nNumAtTo1Success = 0;
          if (!at[atTo1].stereo_bond_neighbor[0]) continue;
          if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon1) === 1 &&
            curTreeIsLastAtomEqu(ct, atTo1, nSymmStereo) === 1) continue;
          let bAllParitiesIdentical2 = 0;
          let atRankCanonN1 = 0;
          for (let j2 = 0, atTo2; j2 < MAX_NUM_STEREO_BONDS && (atTo2 = at[atTo1].stereo_bond_neighbor[j2]); j2 += 1) {
            const EN1 = [newEN(), newEN()];
            const EN2 = [newEN(), newEN()];
            atTo2 -= 1;
            if (s1[o1][atFrom2] !== s2[o2][atTo2]) continue;
            if (PARITY_KNOWN(at[atTo1].stereo_bond_parity[j2])) {
              if (stereoBondParity === sbParityCalc) continue;
              if (stereoBondParity !== PARITY_VAL(at[atTo1].stereo_bond_parity[j2])) continue;
            } else if (PARITY_CALCULATE(at[atTo1].stereo_bond_parity[j2])) {
              if (stereoBondParity !== sbParityCalc) continue;
            } else {
              return CT_STEREOCOUNT_ERR;
            }
            let istk = 0;
            nStackPtr[0] = 0;
            nNumMappedRanks[0] = nNumMappedRanksInput;
            const mo = { bAddStack: 0, nNewNumMappedRanks: 0 };
            bAllParitiesIdentical = (at[atTo1].stereo_bond_parity[j2] & KNOWN_PARITIES_EQL) &&
              PARITY_KNOWN(at[atTo1].stereo_bond_parity[j2]) ? 1 : 0;
            if (!bAllParitiesIdentical && !nNumCalc &&
              ((!nNumUndf ? 1 : 0) + (!nNumUnkn ? 1 : 0) + (!nNumBest ? 1 : 0) + (!nNumWorse ? 1 : 0)) === 3) {
              bAllParitiesIdentical = allSBSame(atRankCanon1, atRankCanon2, lvOf(s1, o1), lvOf(s2, o2), nAtomNumberCanonFrom, at);
              if (bAllParitiesIdentical < 0) return CT_STEREOCOUNT_ERR;
            }
            if (!bAllParitiesIdentical) {
              if (lastMappedTo1 !== atTo1) {
                const ret1 = mapAnAtom2(numAtTg, numMax, atFrom1, atTo1, X.nTempRank, nNumMappedRanks[istk], mo,
                  neighList, s1, o1 + nStackPtr[istk], s2, o2 + nStackPtr[istk]);
                if (returnedError(ret1)) return ret1;
                nNumMappedRanks[istk + 1] = mo.nNewNumMappedRanks;
                nStackPtr[istk + 1] = nStackPtr[istk] + mo.bAddStack;
                lastMappedTo1 = atTo1;
                if (mo.bAddStack) {
                  if (tpos1 === curTreeGetPos(ct) || curTreeIsLastRank(ct, atRankCanon1) === 0) curTreeAddRank(ct, atRankCanon1);
                  curTreeAddAtom(ct, atTo1);
                }
              }
              istk += 1;
              if (s1[o1 + nStackPtr[istk]][atFrom2] !== s2[o2 + nStackPtr[istk]][atTo2]) {
                if (sbParityCalc !== stereoBondParity) {
                  nNumChoices -= 1;
                  nNumUndf -= stereoBondParity === AB_PARITY_UNDF ? 1 : 0;
                  nNumUnkn -= stereoBondParity === AB_PARITY_UNKN ? 1 : 0;
                  nNumBest -= stereoBondParity === BEST_PARITY ? 1 : 0;
                  nNumWorse -= stereoBondParity === WORSE_PARITY ? 1 : 0;
                } else if (sbParityCalc === BEST_PARITY) {
                  nNumChoices -= 1;
                  nNumCalc -= 1;
                }
                continue;
              }
              if (nStackPtr[istk] > nStackPtr[istk - 1]) {
                bAllParitiesIdentical2 = allSBSame(atRankCanon1, atRankCanon2, lvOf(s1, o1 + nStackPtr[istk]),
                  lvOf(s2, o2 + nStackPtr[istk]), nAtomNumberCanonFrom, at);
                if (bAllParitiesIdentical2 < 0) return CT_STEREOBOND_ERROR;
              } else {
                bAllParitiesIdentical2 = 0;
              }
              if (bAllParitiesIdentical2) {
                clearPreviousMappings(s1, o1 + nStackPtr[istk] + 2);
              } else {
                if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon2) === 1 &&
                  curTreeIsLastAtomEqu(ct, atTo2, nSymmStereo) === 1) continue;
                const ret2 = mapAnAtom2(numAtTg, numMax, atFrom2, atTo2, X.nTempRank, nNumMappedRanks[istk], mo,
                  neighList, s1, o1 + nStackPtr[istk], s2, o2 + nStackPtr[istk]);
                if (returnedError(ret2)) return ret2;
                nNumMappedRanks[istk + 1] = mo.nNewNumMappedRanks;
                nStackPtr[istk + 1] = nStackPtr[istk] + mo.bAddStack;
                istk += 1;
                if (mo.bAddStack) {
                  if (tpos1 === curTreeGetPos(ct) || curTreeIsLastRank(ct, atRankCanon2) === 0) curTreeAddRank(ct, atRankCanon2);
                  curTreeAddAtom(ct, atTo2);
                }
              }
            } else {
              clearPreviousMappings(s1, o1 + 2);
            }
            if (stereoBondParity !== sbParityCalc) {
              // known bond parity: do not map the neighbours
              const bondParity = stereoBondParity;
              const c = compareLinCtStereoDoubleToValues(LCT[nNumMappedBonds], atRankCanon1, atRankCanon2, bondParity);
              if (c < 0 && !pCS.bStereoIsBetter) {
                if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon2) === 1) {
                  curTreeRemoveIfLastAtom(ct, atTo2);
                  curTreeRemoveLastRankIfNoAtoms(ct);
                }
                continue;
              }
              if (c > 0 && !pCS.bStereoIsBetter) {
                pCS.bStereoIsBetter = bStereoIsBetterWasSetHere = 1;
                copyDble(prevBond2, LCT[nNumMappedBonds]);
              }
              LCT[nNumMappedBonds].at_num1 = atRankCanon1;
              LCT[nNumMappedBonds].at_num2 = atRankCanon2;
              LCT[nNumMappedBonds].parity = bondParity;
              pCS.bRankUsedForStereo[atFrom1] += 1;
              pCS.bRankUsedForStereo[atFrom2] += 1;
              if (!bAllParitiesIdentical) {
                pCS.bAtomUsedForStereo[atTo1] -= 1;
                pCS.bAtomUsedForStereo[atTo2] -= 1;
              }
              const ret2 = mapStereoBonds4(X, bAllene, s1, o1 + nStackPtr[istk], s2, o2 + nStackPtr[istk],
                nNumMappedRanks[istk], nNumMappedBonds + 1);
              if (!bAllParitiesIdentical) {
                pCS.bAtomUsedForStereo[atTo1] += 1;
                pCS.bAtomUsedForStereo[atTo2] += 1;
              }
              pCS.bRankUsedForStereo[atFrom1] -= 1;
              pCS.bRankUsedForStereo[atFrom2] -= 1;
              if (ret2 === 4) {
                if (nNumMappedBonds) return ret2;
                pCS.bFirstCT = 1;
                restart = true;
                break loopJ1;
              }
              if (returnedError(ret2)) return ret2;
              if (ret2 > 0) {
                nTotSuccess |= 1;
                nNumAtTo1Success += 1;
                if (bStereoIsBetterWasSetHere || (ret2 & 2)) {
                  curTreeKeepLastAtomsOnly(ct, tpos1, 1);
                  nTotSuccess |= 2;
                }
              } else {
                if (bStereoIsBetterWasSetHere) {
                  pCS.bStereoIsBetter = 0;
                  copyDble(LCT[nNumMappedBonds], prevBond2);
                }
                if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon2) === 1) {
                  curTreeRemoveIfLastAtom(ct, atTo2);
                  curTreeRemoveLastRankIfNoAtoms(ct);
                }
              }
              bStereoIsBetterWasSetHere = 0;
              if (bAllParitiesIdentical || bAllParitiesIdentical2) break;
              continue;
            }
            // parity to be calculated: may need to map the stereo bond neighbours
            let parity1 = parityOfMappedHalfBond(atFrom1, atTo1, atFrom2, atTo2, at, EN1[0], nCanonRankFrom,
              s1[o1 + nStackPtr[istk]], s2[o2 + nStackPtr[istk]]);
            if (!parity1) return CT_STEREOCOUNT_ERR;
            const num1 = parity1 > 0 ? 1 : 2;
            atRankCanonN1 = 0;
            let atToN1 = 0;
            for (let i = 0; i < num1; i += 1) {
              let atNoN1NumSuccess = 0;
              let istk2 = istk;
              if (num1 === 2) {
                atRankCanonN1 = nCanonRankFrom[EN1[0].from_at];
                const atFromN1 = EN1[0].from_at;
                atToN1 = EN1[0].to_at[i];
                if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanonN1) === 1 &&
                  curTreeIsLastAtomEqu(ct, atToN1, nSymmStereo) === 1) continue;
                const r1 = mapAnAtom2(numAtTg, numMax, atFromN1, atToN1, X.nTempRank, nNumMappedRanks[istk2], mo,
                  neighList, s1, o1 + nStackPtr[istk2], s2, o2 + nStackPtr[istk2]);
                if (returnedError(r1)) return r1;
                nNumMappedRanks[istk2 + 1] = mo.nNewNumMappedRanks;
                nStackPtr[istk2 + 1] = nStackPtr[istk2] + mo.bAddStack;
                istk2 += 1;
                if (istk2 >= SB_DEPTH) return CT_OVERFLOW;
                if (mo.bAddStack) {
                  if (tpos1 === curTreeGetPos(ct) || curTreeIsLastRank(ct, atRankCanonN1) === 0) curTreeAddRank(ct, atRankCanonN1);
                  curTreeAddAtom(ct, atToN1);
                }
                parity1 = parityOfMappedHalfBond(atFrom1, atTo1, atFrom2, atTo2, at, EN1[1], nCanonRankFrom,
                  s1[o1 + nStackPtr[istk2]], s2[o2 + nStackPtr[istk2]]);
                if (parity1 <= 0) return CT_STEREOCOUNT_ERR;
              } else {
                nNumMappedRanks[istk2 + 1] = nNumMappedRanks[istk2];
                nStackPtr[istk2 + 1] = nStackPtr[istk2];
                istk2 += 1;
              }
              let parity2 = parityOfMappedHalfBond(atFrom2, atTo2, atFrom1, atTo1, at, EN2[0], nCanonRankFrom,
                s1[o1 + nStackPtr[istk2]], s2[o2 + nStackPtr[istk2]]);
              if (!parity2) return CT_STEREOCOUNT_ERR;
              const num2 = parity2 > 0 ? 1 : 2;
              let atRankCanonN2 = 0;
              for (let j = 0; j < num2; j += 1) {
                let atToN2 = 0;
                let istk3 = istk2;
                if (num2 === 2) {
                  atRankCanonN2 = nCanonRankFrom[EN2[0].from_at];
                  const atFromN2 = EN2[0].from_at;
                  atToN2 = EN2[0].to_at[j];
                  if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanonN2) === 1 &&
                    curTreeIsLastAtomEqu(ct, atToN2, nSymmStereo) === 1) continue;
                  const r1 = mapAnAtom2(numAtTg, numMax, atFromN2, atToN2, X.nTempRank, nNumMappedRanks[istk3], mo,
                    neighList, s1, o1 + nStackPtr[istk3], s2, o2 + nStackPtr[istk3]);
                  if (returnedError(r1)) return r1;
                  nNumMappedRanks[istk3 + 1] = mo.nNewNumMappedRanks;
                  nStackPtr[istk3 + 1] = nStackPtr[istk3] + mo.bAddStack;
                  istk3 += 1;
                  if (mo.bAddStack) {
                    if (tpos1 === curTreeGetPos(ct) || curTreeIsLastRank(ct, atRankCanonN2) === 0) curTreeAddRank(ct, atRankCanonN2);
                    curTreeAddAtom(ct, atToN2);
                  }
                  parity2 = parityOfMappedHalfBond(atFrom2, atTo2, atFrom1, atTo1, at, EN2[1], nCanonRankFrom,
                    s1[o1 + nStackPtr[istk3]], s2[o2 + nStackPtr[istk3]]);
                  if (parity2 <= 0) return CT_STEREOCOUNT_ERR;
                } else {
                  nNumMappedRanks[istk3 + 1] = nNumMappedRanks[istk3];
                  nStackPtr[istk3 + 1] = nStackPtr[istk3];
                  istk3 += 1;
                }
                if (parity1 <= 0 || parity2 <= 0) return CT_STEREOCOUNT_ERR;
                let bondParity;
                if (ATOM_PARITY_WELL_DEF(parity1) && ATOM_PARITY_WELL_DEF(parity2)) bondParity = 2 - (parity1 + parity2) % 2;
                else bondParity = Math.max(parity1, parity2);
                if (ATOM_PARITY_WELL_DEF(bondParity) && at[atTo1].stereo_bond_z_prod[j2] < 0) bondParity = 2 - (bondParity + 1) % 2;
                const c = compareLinCtStereoDoubleToValues(LCT[nNumMappedBonds], atRankCanon1, atRankCanon2, bondParity);
                if (sbParityCalc !== bondParity || (c < 0 && !pCS.bStereoIsBetter)) {
                  if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanonN2) === 1) {
                    curTreeRemoveIfLastAtom(ct, atToN2);
                    curTreeRemoveLastRankIfNoAtoms(ct);
                  }
                  continue;
                }
                if (c > 0 && !pCS.bStereoIsBetter) {
                  pCS.bStereoIsBetter = bStereoIsBetterWasSetHere = 1;
                  copyDble(prevBond2, LCT[nNumMappedBonds]);
                }
                LCT[nNumMappedBonds].at_num1 = atRankCanon1;
                LCT[nNumMappedBonds].at_num2 = atRankCanon2;
                LCT[nNumMappedBonds].parity = bondParity;
                pCS.bRankUsedForStereo[atFrom1] += 1;
                pCS.bRankUsedForStereo[atFrom2] += 1;
                pCS.bAtomUsedForStereo[atTo1] -= 1;
                pCS.bAtomUsedForStereo[atTo2] -= 1;
                const ret2 = mapStereoBonds4(X, bAllene, s1, o1 + nStackPtr[istk3], s2, o2 + nStackPtr[istk3],
                  nNumMappedRanks[istk3], nNumMappedBonds + 1);
                pCS.bRankUsedForStereo[atFrom1] -= 1;
                pCS.bRankUsedForStereo[atFrom2] -= 1;
                pCS.bAtomUsedForStereo[atTo1] += 1;
                pCS.bAtomUsedForStereo[atTo2] += 1;
                if (ret2 === 4) {
                  if (nNumMappedBonds) return ret2;
                  pCS.bFirstCT = 1;
                  restart = true;
                  break loopJ1;
                }
                if (returnedError(ret2)) return ret2;
                if (ret2 > 0) {
                  nTotSuccess |= 1;
                  nNumAtTo1Success += 1;
                  if (bStereoIsBetterWasSetHere || (ret2 & 2)) {
                    curTreeKeepLastAtomsOnly(ct, tpos1, 1);
                    nTotSuccess |= 2;
                  }
                  atNoN1NumSuccess += 1;
                } else {
                  if (bStereoIsBetterWasSetHere) {
                    pCS.bStereoIsBetter = 0;
                    copyDble(LCT[nNumMappedBonds], prevBond2);
                  }
                  if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanonN2) === 1) {
                    curTreeRemoveIfLastAtom(ct, atToN2);
                    curTreeRemoveLastRankIfNoAtoms(ct);
                  }
                }
                bStereoIsBetterWasSetHere = 0;
              }
              if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanonN2) === 1) curTreeRemoveLastRank(ct);
              if (!atNoN1NumSuccess && tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanonN1) === 1) {
                curTreeRemoveIfLastAtom(ct, atToN1);
              }
            }
            if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanonN1) === 1) curTreeRemoveLastRank(ct);
          }
          if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon2) === 1) curTreeRemoveLastRank(ct);
          if (!nNumAtTo1Success) {
            if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon1) === 1) {
              curTreeRemoveIfLastAtom(ct, atTo1);
              curTreeRemoveLastRankIfNoAtoms(ct);
            }
          }
          if (bAllParitiesIdentical) break;
        }
        if (restart) break;
        if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon1) === 1) {
          curTreeRemoveLastRank(ct);
        } else if (tpos1 !== curTreeGetPos(ct)) {
          return CT_STEREOCOUNT_ERR;
        }
        if (!nTotSuccess || stereoBondParity === sbParityCalc) {
          label = "repeat_all";
          continue;
        }
        break;
      }
      if (restart) continue; // goto total_restart
    } else {
      if (!nNumMappedBonds) pCS.bStereoIsBetter = 0;
      if (nNumMappedBonds < pCS.nLenLinearCTStereoDble) copyDble(prevBond, pCS.LinearCTStereoDble[nNumMappedBonds]);
      const ret = mapStereoAtoms4(X, s1, o1, s2, o2, nNumMappedRanksInput, 0);
      if (ret === 4) {
        if (nNumMappedBonds) return ret;
        pCS.bFirstCT = 1;
        continue; // goto total_restart
      }
      if (returnedError(ret)) return ret;
      if (ret > 0) {
        nTotSuccess |= 1;
        if (ret & 2) {
          curTreeKeepLastAtomsOnly(ct, tpos1, 1);
          nTotSuccess |= 2;
        }
      }
    }
    break;
  }
  if (!nTotSuccess && pCS.nLenLinearCTStereoDble && nNumMappedBonds < pCS.nLenLinearCTStereoDble) {
    copyDble(pCS.LinearCTStereoDble[nNumMappedBonds], prevBond);
  }
  return nTotSuccess;
}

/** map_stereo_atoms4 (ichimap4.c). */
function mapStereoAtoms4(X, s1, o1, s2, o2, nNumMappedRanksInput, nNumMappedAtoms) {
  const { at, numAtoms, numAtTg, numMax, nCanonRankFrom, nAtomNumberCanonFrom, nSymmStereo, neighList, pCS } = X;
  const ct = X.curTree;
  let nTotSuccess = 0;
  const prevAtom = { at_num: 0, parity: 0 };
  const tpos1 = curTreeGetPos(ct);
  if (nNumMappedAtoms < pCS.nLenLinearCTStereoCarb) {
    const LCT = pCS.LinearCTStereoCarb;
    const EN = [newEN(), newEN(), newEN(), newEN(), newEN(), newEN()];
    const nStackPtr = [0, 0, 0, 0, 0, 0];
    const nMappedRanks = [0, 0, 0, 0, 0, 0];
    const jj = [0, 0, 0, 0, 0, 0];
    const cr = [0, 0, 0, 0, 0, 0];
    const atTo = [0, 0, 0, 0, 0, 0];
    const prevAtom2 = { at_num: 0, parity: 0 };
    copyCarb(prevAtom, LCT[nNumMappedAtoms]);
    const st = { canon_rank1: nNumMappedAtoms ? LCT[nNumMappedAtoms - 1].at_num : 0, canon_rank1_min: 0, bFirstTime: 1 };
    let nNumChoices = 0;
    let nNumUnkn = 0;
    let nNumUndf = 0;
    let nNumBest = 0;
    let nNumWorse = 0;
    let nNumCalc = 0;
    let pass = 0;
    let stereoCenterParity = 0;
    let sbParityCalc = 0;
    let atFrom1 = 0;
    let atRank1 = 0;
    let iMax = 0;
    let label = "bypass";
    for (;;) {
      if (label === "next_canon_rank") {
        if (!pCS.bStereoIsBetter && st.canon_rank1 >= LCT[nNumMappedAtoms].at_num) {
          if (!nTotSuccess) copyCarb(LCT[nNumMappedAtoms], prevAtom);
          curTreeSetPos(ct, tpos1);
          return nTotSuccess;
        }
        label = "bypass";
      }
      if (label === "bypass") {
        curTreeSetPos(ct, tpos1);
        if (!nextSCAtCanonRank2(st, pCS.bAtomUsedForStereo, lvOf(s1, o1), lvOf(s2, o2), nAtomNumberCanonFrom, numAtoms) ||
          (!pCS.bStereoIsBetter && st.canon_rank1 > LCT[nNumMappedAtoms].at_num)) {
          if (!nTotSuccess) copyCarb(LCT[nNumMappedAtoms], prevAtom);
          return nTotSuccess;
        }
        nNumChoices = nNumUnkn = nNumUndf = nNumBest = nNumWorse = nNumCalc = 0;
        pass = 0;
        atFrom1 = nAtomNumberCanonFrom[st.canon_rank1 - 1];
        atRank1 = s1[o1][atFrom1];
        iMax = atRank1 - 1;
        if (atRank1 !== s2[o2][s2[o2 + 1][atRank1 - 1]]) return CT_STEREOCOUNT_ERR;
        let atTo1;
        for (let j1 = 0; j1 <= iMax && atRank1 === s2[o2][atTo1 = s2[o2 + 1][iMax - j1]]; j1 += 1) {
          if (!at[atTo1].stereo_bond_neighbor[0] && pCS.bAtomUsedForStereo[atTo1] === STEREO_AT_MARK) {
            let noChoice = 0;
            stereoCenterParity = PARITY_VAL(at[atTo1].stereo_atom_parity);
            switch (stereoCenterParity) {
              case AB_PARITY_UNDF: nNumUndf += 1; break;
              case AB_PARITY_UNKN: nNumUnkn += 1; break;
              case BEST_PARITY: nNumBest += 1; break;
              case WORSE_PARITY: nNumWorse += 1; break;
              case AB_PARITY_CALC: nNumCalc += 1; break;
              case AB_PARITY_NONE: noChoice += 1; break;
              default: break;
            }
            nNumChoices += !noChoice ? 1 : 0;
          }
        }
        if (nNumChoices !== nNumCalc + nNumUndf + nNumUnkn + nNumBest + nNumWorse) return CT_STEREOCOUNT_ERR;
        if (!nNumChoices) {
          label = "next_canon_rank";
          continue;
        }
        sbParityCalc = nNumCalc > 0 ? BEST_PARITY : 0;
        label = "repeat_all";
      }
      // repeat_all:
      if (!pass++) {
        if (sbParityCalc) stereoCenterParity = BEST_PARITY;
        else stereoCenterParity = nNumBest ? BEST_PARITY : nNumWorse ? WORSE_PARITY : nNumUnkn ? AB_PARITY_UNKN : nNumUndf ? AB_PARITY_UNDF : AB_PARITY_NONE;
      } else {
        const p = { stereo_bond_parity: stereoCenterParity, sb_parity_calc: sbParityCalc };
        const r = nextStereoParity2Test(p, nNumBest, nNumWorse, nNumUnkn, nNumUndf, nNumCalc, X.vABParityUnknown);
        stereoCenterParity = p.stereo_bond_parity;
        sbParityCalc = p.sb_parity_calc;
        if (r === 1) {
          label = "next_canon_rank";
          continue;
        }
        if (r !== 0) return r;
      }
      if (stereoCenterParity === AB_PARITY_NONE) return CT_STEREOCOUNT_ERR;
      const atRankCanon1 = st.canon_rank1;
      if (!pCS.bStereoIsBetter) {
        const c = compareLinCtStereoAtomToValues(nTotSuccess ? LCT[nNumMappedAtoms] : prevAtom, atRankCanon1, stereoCenterParity);
        if (c < 0) {
          if (!nTotSuccess) copyCarb(LCT[nNumMappedAtoms], prevAtom);
          curTreeSetPos(ct, tpos1);
          return nTotSuccess;
        }
      }
      let bStereoIsBetterWasSetHere = 0;
      curTreeSetPos(ct, tpos1);
      let atTo1;
      for (let j1 = 0; j1 <= iMax && atRank1 === s2[o2][atTo1 = s2[o2 + 1][iMax - j1]]; j1 += 1) {
        let nNumAtTo1Success = 0;
        if (!at[atTo1].stereo_atom_parity || at[atTo1].stereo_bond_neighbor[0] ||
          pCS.bAtomUsedForStereo[atTo1] !== STEREO_AT_MARK) continue;
        if (PARITY_KNOWN(at[atTo1].stereo_atom_parity)) {
          if (stereoCenterParity === sbParityCalc) continue;
          if (stereoCenterParity !== PARITY_VAL(at[atTo1].stereo_atom_parity)) continue;
        } else if (PARITY_CALCULATE(at[atTo1].stereo_atom_parity)) {
          if (stereoCenterParity !== sbParityCalc) continue;
        } else {
          return CT_STEREOCOUNT_ERR;
        }
        let bAllParitiesIdentical = (at[atTo1].stereo_atom_parity & KNOWN_PARITIES_EQL) && PARITY_KNOWN(at[atTo1].stereo_atom_parity) ? 1 : 0;
        if (!bAllParitiesIdentical && !nNumCalc &&
          ((!nNumUndf ? 1 : 0) + (!nNumUnkn ? 1 : 0) + (!nNumBest ? 1 : 0) + (!nNumWorse ? 1 : 0)) === 3) {
          bAllParitiesIdentical = allSCSame(atRankCanon1, lvOf(s1, o1), lvOf(s2, o2), nAtomNumberCanonFrom, at);
          if (bAllParitiesIdentical < 0) return CT_STEREOCOUNT_ERR;
        }
        if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon1) === 1 &&
          curTreeIsLastAtomEqu(ct, atTo1, nSymmStereo) === 1) continue;
        let istk = 0;
        nStackPtr[istk] = 0;
        nMappedRanks[istk] = nNumMappedRanksInput;
        const mo = { bAddStack: 0, nNewNumMappedRanks: 0 };
        if (!bAllParitiesIdentical) {
          const ret1 = mapAnAtom2(numAtTg, numMax, atFrom1, atTo1, X.nTempRank, nMappedRanks[istk], mo, neighList,
            s1, o1 + nStackPtr[istk], s2, o2 + nStackPtr[istk]);
          if (returnedError(ret1)) return ret1;
          nMappedRanks[istk + 1] = mo.nNewNumMappedRanks;
          nStackPtr[istk + 1] = nStackPtr[istk] + mo.bAddStack;
          istk += 1;
        } else {
          clearPreviousMappings(s1, o1 + 2);
        }
        let parity1;
        if (stereoCenterParity === sbParityCalc) {
          parity1 = parityOfMappedAtom2(atFrom1, atTo1, at, EN[istk], nCanonRankFrom, s1[o1 + nStackPtr[istk]], s2[o2 + nStackPtr[istk]]);
          if (!parity1) return CT_STEREOCOUNT_ERR;
          if (!EN[istk].num_to && parity1 !== sbParityCalc) continue;
        } else {
          parity1 = stereoCenterParity;
          EN[istk].num_to = 0;
        }
        const bAddStack0 = mo.bAddStack;
        const runOne = (sLv, oLv, mrLv) => {
          // the shared tail: accept parity1 at this mapping and recurse
          pCS.bRankUsedForStereo[atFrom1] = 3;
          return mapStereoAtoms4(X, s1, o1 + sLv, s2, o2 + sLv, mrLv, nNumMappedAtoms + 1);
        };
        if ((stereoCenterParity === sbParityCalc && !EN[istk].num_to) || stereoCenterParity !== sbParityCalc) {
          const c = compareLinCtStereoAtomToValues(LCT[nNumMappedAtoms], atRankCanon1, parity1);
          if (c < 0 && !pCS.bStereoIsBetter) continue;
          if (bAddStack0) {
            if (tpos1 === curTreeGetPos(ct) || curTreeIsLastRank(ct, atRankCanon1) === 0) curTreeAddRank(ct, atRankCanon1);
            curTreeAddAtom(ct, atTo1);
          }
          if (c > 0 && !pCS.bStereoIsBetter) {
            pCS.bStereoIsBetter = bStereoIsBetterWasSetHere = 1;
            copyCarb(prevAtom2, LCT[nNumMappedAtoms]);
          }
          LCT[nNumMappedAtoms].parity = parity1;
          LCT[nNumMappedAtoms].at_num = atRankCanon1;
          if (!bAllParitiesIdentical) pCS.bAtomUsedForStereo[atTo1] -= STEREO_AT_MARK;
          const ret = runOne(nStackPtr[istk], 0, nMappedRanks[istk]);
          pCS.bRankUsedForStereo[atFrom1] = 0;
          if (!bAllParitiesIdentical) pCS.bAtomUsedForStereo[atTo1] += STEREO_AT_MARK;
          if (ret === 4) return ret;
          if (returnedError(ret)) return ret;
          if (ret > 0) {
            nTotSuccess |= 1;
            nNumAtTo1Success += 1;
            if (bStereoIsBetterWasSetHere || (ret & 2)) {
              curTreeKeepLastAtomsOnly(ct, tpos1, 1);
              nTotSuccess |= 2;
            }
          } else {
            if (bStereoIsBetterWasSetHere) {
              pCS.bStereoIsBetter = 0;
              copyCarb(LCT[nNumMappedAtoms], prevAtom2);
            }
            if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon1) === 1) {
              curTreeRemoveIfLastAtom(ct, atTo1);
              curTreeRemoveLastRankIfNoAtoms(ct);
            }
          }
          bStereoIsBetterWasSetHere = 0;
          if (bAllParitiesIdentical) break;
          continue;
        }
        // need to map the neighbours to define the parity
        if (stereoCenterParity !== sbParityCalc) return CT_STEREOCOUNT_ERR;
        if (!parity1) return CT_STEREOCOUNT_ERR;
        if (bAddStack0) {
          if (tpos1 === curTreeGetPos(ct) || curTreeIsLastRank(ct, atRankCanon1) === 0) curTreeAddRank(ct, atRankCanon1);
          curTreeAddAtom(ct, atTo1);
        }
        let lvl = 0;
        const base = istk; // nSP = &nStackPtr[istk], nMR = &nMappedRanks[istk], pEN = &EN[istk]
        const nSP = (l) => nStackPtr[base + l];
        const pEN = (l) => EN[base + l];
        let bLastLvlFailed = 0;
        let lab = "next_lvl";
        for (;;) {
          if (lab === "next_lvl") {
            if (pEN(lvl).num_to) {
              jj[lvl] = 0;
              lab = "next_j";
            } else {
              cr[lvl] = 0;
              lab = "done";
            }
            continue;
          }
          if (lab === "next_j") {
            cr[lvl] = nCanonRankFrom[pEN(lvl).from_at];
            atTo[lvl] = pEN(lvl).to_at[jj[lvl]];
            if (jj[lvl] && tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, cr[lvl]) === 1 &&
              curTreeIsLastAtomEqu(ct, atTo[lvl], nSymmStereo) === 1) {
              lvl += 1;
              bLastLvlFailed = 0;
              lab = "backup";
              continue;
            }
            const ret2 = mapAnAtom2(numAtTg, numMax, pEN(lvl).from_at, pEN(lvl).to_at[jj[lvl]], X.nTempRank,
              nMappedRanks[base + lvl], mo, neighList, s1, o1 + nSP(lvl), s2, o2 + nSP(lvl));
            if (returnedError(ret2)) return ret2;
            nMappedRanks[base + lvl + 1] = mo.nNewNumMappedRanks;
            if (mo.bAddStack) {
              if (tpos1 === curTreeGetPos(ct) || curTreeIsLastRank(ct, cr[lvl]) === 0) curTreeAddRank(ct, cr[lvl]);
              curTreeAddAtom(ct, atTo[lvl]);
            }
            nStackPtr[base + lvl + 1] = nSP(lvl) + mo.bAddStack;
            lvl += 1;
            parity1 = parityOfMappedAtom2(atFrom1, atTo1, at, pEN(lvl), nCanonRankFrom, s1[o1 + nSP(lvl)], s2[o2 + nSP(lvl)]);
            if (!parity1) return CT_STEREOCOUNT_ERR;
            if (parity1 < 0) {
              lab = "next_lvl";
              continue;
            }
            const c = compareLinCtStereoAtomToValues(LCT[nNumMappedAtoms], atRankCanon1, parity1);
            if (sbParityCalc !== parity1 || (c < 0 && !pCS.bStereoIsBetter)) {
              bLastLvlFailed = 1;
            } else {
              if (c > 0 && !pCS.bStereoIsBetter) {
                pCS.bStereoIsBetter = bStereoIsBetterWasSetHere = 1;
                copyCarb(prevAtom2, LCT[nNumMappedAtoms]);
              }
              LCT[nNumMappedAtoms].parity = parity1;
              LCT[nNumMappedAtoms].at_num = atRankCanon1;
              pCS.bAtomUsedForStereo[atTo1] -= STEREO_AT_MARK;
              const ret = runOne(nSP(lvl), 0, nMappedRanks[base + lvl]);
              pCS.bRankUsedForStereo[atFrom1] = 0;
              pCS.bAtomUsedForStereo[atTo1] += STEREO_AT_MARK;
              if (ret === 4) return ret;
              if (returnedError(ret)) return ret;
              if (ret > 0) {
                nTotSuccess |= 1;
                nNumAtTo1Success += 1;
                if (bStereoIsBetterWasSetHere || (ret & 2)) {
                  curTreeKeepLastAtomsOnly(ct, tpos1, 1);
                  nTotSuccess |= 2;
                }
              } else {
                if (bStereoIsBetterWasSetHere) {
                  pCS.bStereoIsBetter = 0;
                  copyCarb(LCT[nNumMappedAtoms], prevAtom2);
                }
                bLastLvlFailed = 1;
              }
              bStereoIsBetterWasSetHere = 0;
              if (!nSymmStereo && !mightChangeOtherAtomParity(at, numAtoms, atTo1, s2[o2 + nSP(lvl)], s2[o2 + nStackPtr[istk]])) {
                lab = "done";
                continue;
              }
            }
            lab = "backup";
            continue;
          }
          if (lab === "backup") {
            let jumped = false;
            while (lvl-- > 0) {
              jj[lvl] += 1;
              if (jj[lvl] < pEN(lvl).num_to) {
                if (bLastLvlFailed) {
                  if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, cr[lvl]) === 1) {
                    curTreeRemoveIfLastAtom(ct, atTo[lvl]);
                    curTreeRemoveLastRankIfNoAtoms(ct);
                  }
                  bLastLvlFailed = 0;
                }
                jumped = true;
                break;
              }
              if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, cr[lvl]) === 1) curTreeRemoveLastRank(ct);
            }
            lab = jumped ? "next_j" : "done";
            continue;
          }
          break; // done
        }
        if (!nNumAtTo1Success) {
          if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon1) === 1) {
            curTreeRemoveIfLastAtom(ct, atTo1);
            curTreeRemoveLastRankIfNoAtoms(ct);
          }
        }
      }
      if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon1) === 1) {
        curTreeRemoveLastRank(ct);
      } else if (tpos1 !== curTreeGetPos(ct)) {
        return CT_STEREOCOUNT_ERR;
      }
      if (!nTotSuccess || stereoCenterParity === sbParityCalc) {
        label = "repeat_all";
        continue;
      }
      break;
    }
  } else {
    // all stereogenic atoms and bonds have been mapped
    if (pCS.bStereoIsBetter || pCS.bFirstCT) {
      let ret = breakAllTies(numAtTg, numMax, s1, o1, neighList, X.nTempRank);
      if (returnedError(ret)) return ret;
      ret = breakAllTies(numAtTg, numMax, s2, o2, neighList, X.nTempRank);
      if (returnedError(ret)) return ret;
      const r1 = s1[o1 + 2];
      const a1 = s1[o1 + 3];
      const r2 = s2[o2 + 2];
      const a2 = s2[o2 + 3];
      pCS.nPrevAtomNumber.fill(0, 0, numAtTg);
      for (let i1 = 0; i1 < numAtTg; i1 += 1) {
        const n1 = a1[i1];
        const rc = nCanonRankFrom[n1];
        const n2 = a2[i1];
        X.nCanonRankTo[n2] = rc;
        pCS.nPrevAtomNumber[rc - 1] = n2;
        nSymmStereo[i1] = i1;
        if (r1[n1] !== r2[n2] || X.nSymmRank[n1] !== X.nSymmRank[n2]) return CT_STEREO_CANON_ERR;
      }
      pCS.bStereoIsBetter = 0;
      nTotSuccess = 1;
      pCS.bFirstCT = 0;
      let i1 = removeCalculatedNonStereo(at, numAtoms, numAtTg, s1, o1 + 2, s2, o2 + 2, X.nTempRank, neighList,
        X.nSymmRank, X.nCanonRankTo, pCS.nPrevAtomNumber, pCS, X.vABParityUnknown);
      if (returnedError(i1)) return i1;
      if (i1 < 0) i1 = -(1 + i1);
      if (i1 > 0) return 4;
    } else if (nSymmStereo) {
      let numChanges = 0;
      const lv1 = lvOf(s1, o1);
      const lv2 = lvOf(s2, o2);
      for (let r = 1; r <= numAtTg; r += 1) {
        const n1 = uniqueAtNbrFromMappingRank(lv1, r);
        if (n1 >= 0) {
          const n2 = uniqueAtNbrFromMappingRank(lv2, r);
          if (n2 >= 0) {
            const crr = nCanonRankFrom[n1] - 1;
            numChanges += join2Mcrs(nSymmStereo, pCS.nPrevAtomNumber[crr], n2);
          } else {
            return CT_MAPCOUNT_ERR;
          }
        }
      }
      if (numChanges) for (let r = numAtTg - 1; r; r -= 1) getMcr(nSymmStereo, r);
      nTotSuccess = 1;
    } else {
      nTotSuccess = 1;
    }
  }
  if (!nTotSuccess && nNumMappedAtoms < pCS.nLenLinearCTStereoCarb) {
    copyCarb(pCS.LinearCTStereoCarb[nNumMappedAtoms], prevAtom);
    curTreeSetPos(ct, tpos1);
  }
  return nTotSuccess;
}

/* ---------------------------------------------------- ichister.c (0D) */

const EL_N = 7;
const EL_O = 8;
const EL_S = 16;
const EL_SE = 34;
const EL_TE = 52;
function getEndpointValence(z) {
  if (z === EL_O || z === EL_S || z === EL_SE || z === EL_TE) return 2;
  if (z === EL_N) return 3;
  return 0;
}

/** Ring systems (MarkRingSystemsInp): 2-edge-connected components; only equality and size are read. */
function markRingSystems(at) {
  const n = at.length;
  const dfs = new Int32Array(n);
  const low = new Int32Array(n);
  const isBridge = new Set();
  let counter = 0;
  for (let s = 0; s < n; s += 1) {
    if (dfs[s]) continue;
    const stack = [[s, -1, 0]];
    dfs[s] = low[s] = ++counter;
    while (stack.length) {
      const top = stack[stack.length - 1];
      const [u, parent] = top;
      if (top[2] < at[u].valence) {
        const v = at[u].neighbor[top[2]++];
        if (!dfs[v]) {
          dfs[v] = low[v] = ++counter;
          stack.push([v, u, 0]);
        } else if (v !== parent) {
          low[u] = Math.min(low[u], dfs[v]);
        }
      } else {
        stack.pop();
        if (parent >= 0) {
          low[parent] = Math.min(low[parent], low[u]);
          if (low[u] > dfs[parent]) isBridge.add(`${Math.min(u, parent)}-${Math.max(u, parent)}`);
        }
      }
    }
  }
  const sys = new Int32Array(n);
  let numSys = 0;
  for (let s = 0; s < n; s += 1) {
    if (sys[s]) continue;
    numSys += 1;
    const queue = [s];
    sys[s] = numSys;
    while (queue.length) {
      const u = queue.pop();
      for (let j = 0; j < at[u].valence; j += 1) {
        const v = at[u].neighbor[j];
        if (!sys[v] && !isBridge.has(`${Math.min(u, v)}-${Math.max(u, v)}`)) {
          sys[v] = numSys;
          queue.push(v);
        }
      }
    }
  }
  const size = new Int32Array(numSys + 1);
  for (let i = 0; i < n; i += 1) size[sys[i]] += 1;
  for (let i = 0; i < n; i += 1) {
    at[i].nRingSystem = sys[i];
    at[i].nNumAtInRingSystem = size[sys[i]];
  }
}

/** is_bond_in_Nmax_memb_ring with GetMinRingSize (ichiring.c), FIFO queue. */
function isBondInNmaxMembRing(at, atNo, neighOrd, nMaxRingSize) {
  if (nMaxRingSize < 3) return 0;
  const n = at.length;
  const nAtomLevel = new Int32Array(n);
  const cSource = new Int8Array(n);
  const q = [];
  let head = 0;
  nAtomLevel[atNo] = 1;
  cSource[atNo] = -1;
  for (let i = 0; i < at[atNo].valence; i += 1) {
    const nb = at[atNo].neighbor[i];
    nAtomLevel[nb] = 2;
    cSource[nb] = 1 + (i === neighOrd ? 1 : 0);
    q.push(nb);
  }
  let nMinRingSize = MAX_ATOMS + 1;
  for (;;) {
    const qLen = q.length - head;
    if (!qLen) break;
    for (let i = 0; i < qLen; i += 1) {
      const a = q[head++];
      const nCurLevel = nAtomLevel[a] + 1;
      if (2 * nCurLevel > nMaxRingSize + 4) {
        if (nMinRingSize < MAX_ATOMS + 1) return nMinRingSize >= nMaxRingSize ? 0 : nMinRingSize;
        return 0;
      }
      for (let j = 0; j < at[a].valence; j += 1) {
        const next = at[a].neighbor[j];
        if (!nAtomLevel[next]) {
          q.push(next);
          nAtomLevel[next] = nCurLevel;
          cSource[next] = cSource[a];
        } else if (nAtomLevel[next] + 1 >= nCurLevel && cSource[next] !== cSource[a]) {
          if (cSource[next] === -1) return -1;
          const nRingSize = nAtomLevel[next] + nCurLevel - 2;
          if (nRingSize < nMinRingSize) nMinRingSize = nRingSize;
        }
      }
    }
  }
  if (nMinRingSize < MAX_ATOMS + 1) return nMinRingSize >= nMaxRingSize ? 0 : nMinRingSize;
  return 0;
}

function isAtomIn3MembRing(at, atNo) {
  if (at[atNo].nNumAtInRingSystem < 3) return 0;
  for (let i = 0; i < at[atNo].valence; i += 1) {
    const nb = at[atNo].neighbor[i];
    if (at[atNo].nRingSystem !== at[nb].nRingSystem) continue;
    for (let j = 0; j < at[nb].valence; j += 1) {
      const nn = at[nb].neighbor[j];
      if (nn === atNo) continue;
      for (let k = 0; k < at[atNo].valence; k += 1) if (at[atNo].neighbor[k] === nn) return 1;
    }
  }
  return 0;
}

function bInpAtomHasRequirdNeigh(at, cur, requirdNeighType, numDbleBonds, bStereoAtZz) {
  if (at[cur].endpoint) return 0;
  if ((1 & requirdNeighType) && at[cur].num_H) return 0;
  if (2 & requirdNeighType) {
    for (let i = 0; i < at[cur].valence; i += 1) {
      const ni = at[cur].neighbor[i];
      if (at[ni].valence !== 1 || !getEndpointValence(at[ni].el_number)) continue;
      for (let j = i + 1; j < at[cur].valence; j += 1) {
        const nj = at[cur].neighbor[j];
        if (at[nj].valence !== 1 || at[ni].el_number !== at[nj].el_number || !getEndpointValence(at[nj].el_number)) continue;
        if (at[ni].num_H !== at[nj].num_H && at[ni].elname !== "C") return 0;
      }
    }
  }
  if (!bStereoAtZz) {
    for (let i = 0; i < at[cur].valence; i += 1) {
      const e = at[at[cur].neighbor[i]].elname;
      if (e === "Zz" || e === "Zy") return 0;
    }
  }
  let num1s = 0;
  let numMult = 0;
  let numOther = 0;
  for (let i = 0; i < at[cur].valence; i += 1) {
    switch (at[cur].bond_type[i] & ~BOND_MARK_ALL) {
      case BOND_SINGLE: num1s += 1; break;
      case BOND_DOUBLE: case BOND_ALTERN: case BOND_TAUTOM: case BOND_ALT12NS: numMult += 1; break;
      default: numOther += 1; break;
    }
  }
  if (numOther) return 0;
  if ((numDbleBonds && numDbleBonds > numMult) || (!numDbleBonds && at[cur].valence !== num1s)) return 0;
  return 1;
}

// bCanInpAtomBeAStereoCenter's table (NEW_STEREOCENTER_CHECK)
const SC_ELEM = ["C", "Si", "Ge", "Sn", "As", "B", "S", "S", "S", "S", "Se", "Se", "Se", "Se", "N", "N", "N", "P", "P", "P", "As"];
const SC_CHARGE = [0, 0, 0, 0, 1, -1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0];
const SC_NUMBONDSANDH = [4, 4, 4, 4, 4, 4, 3, 4, 3, 4, 3, 4, 3, 4, 4, 4, 3, 4, 4, 3, 3];
const SC_CHEMVALENCEH = [4, 4, 4, 4, 4, 4, 4, 6, 3, 5, 4, 6, 3, 5, 5, 4, 3, 4, 5, 3, 3];
const SC_HAS3MEMBRING = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];
const SC_REQUIRDNEIGH = [0, 0, 0, 0, 3, 0, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 3, 3, 2, 2];
const PHOSPHINE_STEREO = 19;
const ARSINE_STEREO = 20;

function bCanInpAtomBeAStereoCenter(at, cur, bPointedEdgeStereo, bStereoAtZz) {
  const a = at[cur];
  let ret = 0;
  let i;
  for (i = 0; i < SC_ELEM.length; i += 1) {
    if (a.elname === SC_ELEM[i] && a.charge === SC_CHARGE[i] && (!a.radical || a.radical === 1) &&
      a.valence + a.num_H === SC_NUMBONDSANDH[i] && a.chem_bonds_valence + a.num_H === SC_CHEMVALENCEH[i] &&
      (SC_HAS3MEMBRING[i] ? isAtomIn3MembRing(at, cur) : 1) &&
      bInpAtomHasRequirdNeigh(at, cur, SC_REQUIRDNEIGH[i], SC_CHEMVALENCEH[i] - SC_NUMBONDSANDH[i], bStereoAtZz)) {
      ret = SC_NUMBONDSANDH[i];
      break;
    }
  }
  if (i === PHOSPHINE_STEREO && !(bPointedEdgeStereo & PES_BIT_PHOSPHINE_STEREO)) ret = 0;
  if (i === ARSINE_STEREO && !(bPointedEdgeStereo & PES_BIT_ARSINE_STEREO)) ret = 0;
  return ret;
}

const elIn = (e, list, q, qs) => {
  for (let i = 0; i < list.length; i += 1) if (e === list[i] && q === qs[i]) return true;
  return false;
};
const radOk = (r) => !r || r === 1;
const bAtomHasValence3 = (a) => elIn(a.elname, ["N"], a.charge, [0]) && radOk(a.radical);
const bCanAtomHaveAStereoBond = (a) => elIn(a.elname, ["C", "Si", "Ge", "N", "N"], a.charge, [0, 0, 0, 0, 1]) && radOk(a.radical);
const bCanAtomBeMiddleAllene = (a) => elIn(a.elname, ["C", "Si", "Ge"], a.charge, [0, 0, 0]) && radOk(a.radical);
const bCanAtomBeTerminalAllene = bCanAtomBeMiddleAllene;

function bIsSuitableHeteroInpAtom(a) {
  let val;
  if (a.charge === 0 && radOk(a.radical) && (val = getEndpointValence(a.el_number)) > 0) {
    const numH = a.num_H;
    if (val === a.chem_bonds_valence + numH) {
      if (val === 2) {
        if (!numH && a.valence === 1) return 0;
      } else if (val === 3) {
        if ((a.valence === 1 && numH === 1) || (a.valence === 2 && numH === 0)) return 1;
      }
    }
  }
  return -1;
}

function bIsOxide(at, cur) {
  const a = at[cur];
  for (let i = 0; i < a.valence; i += 1) {
    const bt = (a.bond_type[i] &= ~BOND_MARK_ALL);
    const an = at[a.neighbor[i]];
    if (bt === BOND_DOUBLE) {
      if (an.valence === 1 && !an.charge && !an.num_H && !an.radical && getEndpointValence(an.el_number) === 2) return 1;
    } else if (bt === BOND_TAUTOM || bt === BOND_ALT12NS) {
      if (an.valence === 1 && getEndpointValence(an.el_number) === 2) return 1;
    }
  }
  return 0;
}

/** get_allowed_stereo_bond_type with ALLOW_TAUT_ATTACHMENTS 1, EXCL_ALL_AROM 0, ADD_6MEMB_AROM 1. */
function getAllowedStereoBondType(bondType) {
  const bt = bondType & ~BOND_MARK_ALL;
  if (bt === BOND_ALTERN) return BOND_ALTERN;
  if (bt === BOND_DOUBLE || bt === BOND_SINGLE) return bt;
  if (bt === BOND_TAUTOM) return BOND_TAUTOM;
  return 0;
}

/** GetStereocenter0DParity (ichister.c). */
function getStereocenter0DParity(at, cur, j1, nSbNeighOrigAtNumb, nFlag) {
  let parity = AB_PARITY_NONE;
  if (at[cur].p_parity && (j1 === MAX_NUM_STEREO_ATOM_NEIGH - 1 || j1 === MAX_NUM_STEREO_ATOM_NEIGH)) {
    const inp = [];
    for (let i = 0; i < MAX_NUM_STEREO_ATOM_NEIGH; i += 1) {
      inp.push(at[cur].p_orig_at_num[i] === at[cur].orig_at_number ? 0 : at[cur].p_orig_at_num[i]);
    }
    const nb = nSbNeighOrigAtNumb.slice(0, j1);
    const numTransInp = insertionsSortCount(inp, 0, MAX_NUM_STEREO_ATOM_NEIGH, compAtRank);
    const numTransNeigh = insertionsSortCount(nb, 0, j1, compAtRank);
    let same = true;
    for (let i = 0; i < j1; i += 1) if (inp[MAX_NUM_STEREO_ATOM_NEIGH - j1 + i] !== nb[i]) same = false;
    if (same) {
      if (ATOM_PARITY_WELL_DEF(at[cur].p_parity)) parity = 2 - (numTransInp + numTransNeigh + at[cur].p_parity) % 2;
      else parity = at[cur].p_parity;
      at[cur].bUsed0DParity |= nFlag;
    }
  }
  return parity;
}

/**
 * set_stereo_atom_parity with every coordinate zero and no removed explicit
 * hydrogens: the geometry is always too short, so the 0D parity decides.
 */
function setStereoAtomParity0D(out, at, cur, bPointedEdgeStereo, vABParityUnknown, bStereoAtZz) {
  out[cur].parity = out[cur].parity2 = out[cur].stereo_atom_parity = out[cur].stereo_atom_parity2 = AB_PARITY_NONE;
  let parity = AB_PARITY_NONE;
  const a = at[cur];
  exit: {
    const nMustHaveNumNeigh = bCanInpAtomBeAStereoCenter(at, cur, bPointedEdgeStereo, bStereoAtZz);
    if (!nMustHaveNumNeigh || a.num_H > NUM_H_ISOTOPES) break exit;
    let totNumIsoH = 0;
    for (let j = 0; j < NUM_H_ISOTOPES; j += 1) {
      if (a.num_iso_H[j] > 1) break exit;
      totNumIsoH += a.num_iso_H[j];
    }
    if (a.cFlags & 1) totNumIsoH = 0; // AT_FLAG_ISO_H_POINT
    if (a.num_H - totNumIsoH > 1) break exit;
    // removed explicit H first, then the neighbours (j1 explicit attachments)
    const nSbNeighOrigAtNumb = [];
    for (const h of at.removedH) if (h.neighbor === cur) nSbNeighOrigAtNumb.push(h.orig_at_number);
    const numExplicitH = nSbNeighOrigAtNumb.length;
    for (let j = 0; j < a.valence; j += 1) nSbNeighOrigAtNumb.push(at[a.neighbor[j]].orig_at_number);
    const j1 = Math.min(nSbNeighOrigAtNumb.length, MAX_NUM_STEREO_ATOM_NEIGH);
    if (MAX_NUM_STEREO_ATOM_NEIGH !== a.valence + numExplicitH && MAX_NUM_STEREO_ATOM_NEIGH - 1 !== a.valence + numExplicitH) {
      if (nMustHaveNumNeigh === a.valence + a.num_H && a.num_H > 1) {
        parity = parity === vABParityUnknown ? -vABParityUnknown : -AB_PARITY_UNDF;
      } else {
        parity = AB_PARITY_NONE;
      }
      break exit;
    }
    // the first bond has zero length: use the 0D parity
    if (j1 > 0) {
      parity = getStereocenter0DParity(at, cur, j1, nSbNeighOrigAtNumb, FlagSC_0D);
      if (parity === AB_PARITY_NONE) parity = AB_PARITY_UNDF;
    }
  }
  if (!(a.num_H > 1 || parity <= 0)) out[cur].parity = parity;
  if (parity === -AB_PARITY_UNDF || parity === -vABParityUnknown) parity = -parity;
  if (parity < 0) parity = AB_PARITY_NONE;
  out[cur].parity2 = parity;
  parity = PARITY_VAL(out[cur].parity);
  out[cur].stereo_atom_parity = ATOM_PARITY_WELL_DEF(parity) ? AB_PARITY_CALC : parity;
  parity = PARITY_VAL(out[cur].parity2);
  out[cur].stereo_atom_parity2 = ATOM_PARITY_WELL_DEF(parity) ? AB_PARITY_CALC : parity;
  return out[cur].parity2;
}

/** GetHalfStereobond0DParity (ichister.c). */
function getHalfStereobond0DParity(at, cur, nSbNeighOrigAtNumb, nNumExplictAttachments, bondParity, nFlag) {
  let lastParity = 0;
  const a = at[cur];
  for (let m = 0; m < MAX_NUM_STEREO_BONDS && a.sb_parity[m]; m += 1) {
    let icur2nxt = -1;
    let icur2neigh = -1;
    let curParity = 0;
    let nxt;
    let nNextSbAtOrigNumb;
    if (a.sb_ord[m] >= 0 && a.sb_ord[m] < a.valence && (nxt = a.neighbor[a.sb_ord[m]]) >= 0 &&
      at[nxt].valence <= MAX_NUM_STEREO_BONDS && (nNextSbAtOrigNumb = at[nxt].orig_at_number)) {
      for (let i = 0; i < nNumExplictAttachments; i += 1) {
        if (a.sn_orig_at_num[m] === nSbNeighOrigAtNumb[i]) icur2neigh = i;
        else if (nNextSbAtOrigNumb === nSbNeighOrigAtNumb[i]) icur2nxt = i;
      }
      if (icur2neigh >= 0 && icur2nxt >= 0) {
        if (ATOM_PARITY_WELL_DEF(a.sb_parity[m])) {
          const curOrderParity = (icur2nxt + icur2neigh + (icur2nxt > icur2neigh ? 1 : 0) - 1) % 2;
          curParity = 2 - (curOrderParity + a.sb_parity[m]) % 2;
        } else {
          curParity = a.sb_parity[m];
        }
      }
    } else {
      continue;
    }
    if (!lastParity) {
      lastParity = curParity;
    } else if (lastParity !== curParity && curParity) {
      if (ATOM_PARITY_WELL_DEF(lastParity)) {
        if (ATOM_PARITY_WELL_DEF(curParity)) {
          lastParity = 0;
          break;
        }
      } else if (ATOM_PARITY_WELL_DEF(curParity)) {
        lastParity = curParity;
      } else {
        lastParity = Math.min(curParity, lastParity);
      }
    }
  }
  if (lastParity) {
    bondParity = lastParity;
    a.bUsed0DParity |= nFlag;
  }
  return bondParity;
}

/** half_stereo_bond_parity with zero coordinates and no removed explicit H. */
function halfStereoBondParity0D(at, cur, zDir) {
  const a = at[cur];
  let bondParity = AB_PARITY_UNDF;
  if (zDir && !zDir[0] && !zDir[1] && !zDir[2]) zDir[2] = 100;
  const numH = a.num_H;
  if (numH > NUM_H_ISOTOPES) return 0;
  if (MAX_NUM_STEREO_BOND_NEIGH < a.valence + numH || MIN_NUM_STEREO_BOND_NEIGH > a.valence + numH) return 0;
  if (!bCanAtomHaveAStereoBond(a)) return 0;
  let numNH = numH;
  if (!(a.cFlags & 1)) {
    for (let j = 0; j < NUM_H_ISOTOPES; j += 1) {
      if (a.num_iso_H[j] > 1) return AB_PARITY_IISO;
      numNH -= a.num_iso_H[j];
    }
  }
  if (numNH > 1) return AB_PARITY_IISO;
  if (numNH < 0) return CT_ISO_H_ERR;
  const removed = at.removedH.filter((h) => h.neighbor === cur);
  const numEH = removed.length;
  exit: {
    if (at.removedH.length) {
      if (numEH > 1) return CT_ISO_H_ERR; // two non-isotopic explicit H
      if (numH - numEH > 1) {
        bondParity = -AB_PARITY_UNDF;
        break exit;
      }
    }
    if (a.valence + numEH < MIN_NUM_STEREO_BOND_NEIGH) return numH === 1 ? AB_PARITY_UNDF : -AB_PARITY_UNDF;
    const bValence3 = bAtomHasValence3(a);
    const numIsoH0 = numEH; // explicit non-isotopic H
    if (a.valence + numEH === MIN_NUM_STEREO_BOND_NEIGH && !bValence3 && !((numNH === 1 && !numIsoH0) || (numH === 1 && !numEH))) break exit;
    const nNumExplictAttachments = a.valence + numEH;
    const nSbNeighOrigAtNumb = removed.map((h) => h.orig_at_number);
    for (let j = 0; j < a.valence; j += 1) nSbNeighOrigAtNumb.push(at[a.neighbor[j]].orig_at_number);
    if (nNumExplictAttachments === 2) nSbNeighOrigAtNumb.push(0);
    // every bond has zero length
    if (a.sb_parity[0]) {
      bondParity = getHalfStereobond0DParity(at, cur, nSbNeighOrigAtNumb, nNumExplictAttachments, bondParity, FlagSB_0D);
    }
  }
  if (numH > 1 && bondParity > 0 && !(bondParity & AB_PARITY_0D)) bondParity = -bondParity;
  return bondParity;
}

/** FixSb0DParities (ichister.c); p = {p1, p2}. */
function fixSb0DParities(at, chainLength, at1, iNext1, zDir1, at2, iNext2, zDir2, p) {
  let parity1 = AB_PARITY_NONE;
  let parity2 = AB_PARITY_NONE;
  let j1 = -1;
  let j2 = -1;
  const paritySign = p.p1 < 0 || p.p2 < 0 ? -1 : 1;
  let abs1 = Math.abs(p.p1);
  let abs2 = Math.abs(p.p2);
  for (let k = 0; k < MAX_NUM_STEREO_BONDS && at[at1].sb_parity[k]; k += 1) {
    if (at[at1].sb_ord[k] === iNext1) {
      parity1 = at[at1].sb_parity[k];
      j1 = k;
    }
  }
  for (let k = 0; k < MAX_NUM_STEREO_BONDS && at[at2].sb_parity[k]; k += 1) {
    if (at[at2].sb_ord[k] === iNext2) {
      parity2 = at[at2].sb_parity[k];
      j2 = k;
    }
  }
  const mix = (absP, par) => (ATOM_PARITY_WELL_DEF(par) ? absP : ATOM_PARITY_WELL_DEF(absP) ? par : Math.min(absP, par));
  switch ((j1 >= 0 ? 1 : 0) + 2 * (j2 >= 0 ? 1 : 0)) {
    case 0:
      p.p1 = p.p2 = paritySign * AB_PARITY_UNDF;
      return 0;
    case 1:
    case 2:
      p.p1 = p.p2 = AB_PARITY_NONE;
      return -1;
    default: {
      const sw = (!(ATOM_PARITY_WELL_DEF(abs1) && ATOM_PARITY_WELL_DEF(parity1)) ? 1 : 0) +
        2 * (!(ATOM_PARITY_WELL_DEF(abs2) && ATOM_PARITY_WELL_DEF(parity2)) ? 1 : 0);
      if (sw === 1) {
        p.p1 = paritySign * mix(abs1, parity1);
        p.p2 = paritySign * abs2;
        return -1;
      }
      if (sw === 2) {
        p.p1 = paritySign * abs1;
        p.p2 = paritySign * mix(abs2, parity2);
        return -1;
      }
      if (sw === 3) {
        abs1 = mix(abs1, parity1);
        abs2 = mix(abs2, parity2);
        p.p1 = p.p2 = paritySign * Math.min(abs1, abs2);
        return -1;
      }
    }
  }
  p.p1 = paritySign * abs1;
  p.p2 = paritySign * abs2;
  if (chainLength % 2) {
    const w1 = (at[at1].bUsed0DParity & FlagSB_0D) !== 0;
    const w2 = (at[at2].bUsed0DParity & FlagSB_0D) !== 0;
    // with zero coordinates |r12| is below MIN_BOND_LEN whenever only one z_dir is wrong
    if (w1 || w2) {
      zDir1[0] = 100;
      zDir1[1] = zDir1[2] = 0;
      zDir2[0] = zDir2[1] = 0;
      zDir2[2] = 100;
    }
  }
  return 0;
}

const dotProdChar3 = (a, b) => {
  let prod = Math.trunc((a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / 100);
  if (prod > 100) prod = 100;
  else if (prod < -100) prod = -100;
  return prod;
};

/** triple_prod_char with zero coordinates (0D allene). */
function tripleProdChar0D(at, at1, at2, zDir1, zDir2) {
  const p0 = [zDir1[0], zDir1[1], zDir1[2]];
  const p2 = [zDir2[0], zDir2[1], zDir2[2]];
  let p1 = [0, 0, 0];
  if (at[at1].bUsed0DParity || at[at2].bUsed0DParity) p1 = [0, 1, 0];
  else return 0;
  const norm = (v) => {
    const l = Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    return l < 1e-6 ? null : [v[0] / l, v[1] / l, v[2] / l];
  };
  const a = norm(p0);
  const b = norm(p1);
  const c = norm(p2);
  if (!a || !b || !c) return 0;
  const ab = [a[1] * b[2] - a[2] * b[1], -(a[0] * b[2] - a[2] * b[0]), a[0] * b[1] - a[1] * b[0]];
  const len = 100 * (ab[0] * c[0] + ab[1] * c[1] + ab[2] * c[2]);
  return len >= 0 ? Math.floor(len + 0.5) : -Math.floor(0.5 - len);
}

function halfStereoBondAction(nParity, bUnknown, bIsotopic, vABParityUnknown) {
  const NEG = 0x10;
  const UNK = 0x20;
  if (nParity === AB_PARITY_NONE) return AB_PARITY_NONE;
  if (nParity === vABParityUnknown) nParity = AB_PARITY_ODD | UNK;
  if (nParity === -vABParityUnknown) nParity = AB_PARITY_ODD | UNK | NEG;
  if (nParity < 0) nParity = (nParity === -AB_PARITY_EVEN ? AB_PARITY_ODD : -nParity) | NEG;
  else if (nParity === AB_PARITY_EVEN) nParity = AB_PARITY_ODD;
  if (bUnknown) nParity |= UNK;
  if (bIsotopic) {
    switch (nParity) {
      case AB_PARITY_ODD: case AB_PARITY_ODD | NEG: return AB_PARITY_CALC;
      case AB_PARITY_ODD | UNK: case AB_PARITY_UNDF | UNK: case AB_PARITY_ODD | UNK | NEG: case AB_PARITY_UNDF | UNK | NEG:
        return vABParityUnknown;
      case AB_PARITY_IISO: case AB_PARITY_IISO | UNK: return AB_PARITY_NONE;
      case AB_PARITY_UNDF: case AB_PARITY_UNDF | NEG: return AB_PARITY_UNDF;
      default: return -1;
    }
  }
  switch (nParity) {
    case AB_PARITY_ODD: return AB_PARITY_CALC;
    case AB_PARITY_ODD | UNK: case AB_PARITY_UNDF | UNK: return vABParityUnknown;
    case AB_PARITY_UNDF: return AB_PARITY_UNDF;
    case AB_PARITY_ODD | UNK | NEG: case AB_PARITY_ODD | NEG: case AB_PARITY_IISO: case AB_PARITY_IISO | UNK:
    case AB_PARITY_UNDF | NEG: case AB_PARITY_UNDF | UNK | NEG:
      return AB_PARITY_NONE;
    default: return -1;
  }
}

function saveAStereoBond(zProd, resultAction, at1, ord1, o1, sfx, at2, ord2, o2) {
  const nb1 = o1[`stereo_bond_neighbor${sfx}`];
  const nb2 = o2[`stereo_bond_neighbor${sfx}`];
  let i1;
  let i2;
  for (i1 = 0; i1 < MAX_NUM_STEREO_BONDS && nb1[i1]; i1 += 1);
  for (i2 = 0; i2 < MAX_NUM_STEREO_BONDS && nb2[i2]; i2 += 1);
  if (i1 === MAX_NUM_STEREO_BONDS || i2 === MAX_NUM_STEREO_BONDS) return 0;
  o1[`stereo_bond_parity${sfx}`][i1] = o2[`stereo_bond_parity${sfx}`][i2] = resultAction;
  nb1[i1] = at2 + 1;
  o1[`stereo_bond_ord${sfx}`][i1] = ord1;
  nb2[i2] = at1 + 1;
  o2[`stereo_bond_ord${sfx}`][i2] = ord2;
  o1[`stereo_bond_z_prod${sfx}`][i1] = o2[`stereo_bond_z_prod${sfx}`][i2] = sChar(zProd);
  return 1;
}

/** set_stereo_bonds_parity (ichister.c), zero coordinates. */
function setStereoBondsParity(out, at, at1, nMode, minSbRingSize, vABParityUnknown) {
  const a1 = at[at1];
  if (MAX_NUM_STEREO_BOND_NEIGH < a1.valence + a1.num_H || MIN_NUM_STEREO_BOND_NEIGH > a1.valence + a1.num_H) return 0;
  if (!bCanAtomHaveAStereoBond(a1)) return 0;
  if (a1.c_point) return 0;
  if (!a1.num_H && a1.valence === 2 && getAllowedStereoBondType(a1.bond_type[0]) === BOND_DOUBLE &&
    getAllowedStereoBondType(a1.bond_type[1]) === BOND_DOUBLE) return 0;
  let num2s1 = 0;
  let numAlt1 = 0;
  let chainLength = 0;
  let numChains = 0;
  let numWrongBonds1 = 0;
  const num2sHetero = [0, 0];
  let typeN = 0;
  if (a1.num_H === 0 && a1.charge === 0 && a1.radical === 0 && getEndpointValence(a1.el_number) === 3) {
    if (a1.valence === 2 && a1.chem_bonds_valence === 3) typeN = 1;
    else if (a1.valence === 3 && a1.chem_bonds_valence === 5) typeN = 2;
  }
  const allAt2 = [];
  const allPos1 = [];
  const allPos2 = [];
  const allUnkn = [];
  let numStereoBonds = 0;
  for (let iNext1 = 0; iNext1 < a1.valence; iNext1 += 1) {
    let nUnknown = a1.bond_stereo[iNext1] === STEREO_DBLE_EITHER ? 1 : 0;
    let bondType = getAllowedStereoBondType(a1.bond_type[iNext1]);
    let at2 = -1;
    let nextAt2 = 0;
    if (bondType === BOND_ALTERN || bondType === BOND_DOUBLE) {
      at2 = a1.neighbor[iNext1];
      nextAt2 = at1;
    }
    let curChainLength = 0;
    if (bondType === BOND_ALTERN) {
      numAlt1 += 1;
      if (a1.nRingSystem !== at[at2].nRingSystem) continue;
      if ((nMode & CMODE_NO_ALT_SBONDS) || !bCanAtomHaveAStereoBond(at[at2])) continue;
    } else if (bondType === BOND_DOUBLE) {
      num2s1 += 1;
      if (bCanAtomBeTerminalAllene(a1)) {
        let bAllene;
        while ((bAllene = !at[at2].num_H && at[at2].valence === 2 &&
          getAllowedStereoBondType(at[at2].bond_type[0]) === BOND_DOUBLE &&
          getAllowedStereoBondType(at[at2].bond_type[1]) === BOND_DOUBLE) && bCanAtomBeMiddleAllene(at[at2])) {
          const k = at[at2].neighbor[0] === nextAt2 ? 1 : 0;
          nextAt2 = at2;
          nUnknown += at[at2].bond_stereo[k] === STEREO_DBLE_EITHER ? 1 : 0;
          at2 = at[at2].neighbor[k];
          curChainLength += 1;
        }
        if (curChainLength) {
          numChains += 1;
          if (bAllene || !bCanAtomBeTerminalAllene(at[at2])) continue;
          chainLength = curChainLength;
        }
      }
      let n2sh;
      if (!curChainLength && (n2sh = bIsSuitableHeteroInpAtom(at[at2])) >= 0) num2sHetero[n2sh] += 1;
      if (!curChainLength && !bCanAtomHaveAStereoBond(at[at2])) continue;
    } else if (bondType === BOND_SINGLE || bondType === BOND_TAUTOM) {
      continue;
    } else {
      numWrongBonds1 += 1;
      continue;
    }
    let bFound = at2 >= 0 && at1 > at2;
    let iNext2 = -1;
    if (bFound) {
      const a2 = at[at2];
      if (MAX_NUM_STEREO_BOND_NEIGH < a2.valence + a2.num_H || MIN_NUM_STEREO_BOND_NEIGH > a2.valence + a2.num_H) continue;
      let num2s2 = 0;
      let numAlt2 = 0;
      const num2sHeteroNext = [0, 0];
      let typeNNext = 0;
      if (a2.num_H === 0 && a2.charge === 0 && a2.radical === 0 && getEndpointValence(a2.el_number) === 3) {
        if (a2.valence === 2 && a2.chem_bonds_valence === 3) typeNNext = 1;
        else if (a2.valence === 3 && a2.chem_bonds_valence === 5) typeNNext = 2;
      }
      let numWrongBonds2 = 0;
      for (let j = 0; j < a2.valence; j += 1) {
        bondType = getAllowedStereoBondType(a2.bond_type[j]);
        if (!bondType) {
          numWrongBonds2 += 1;
          continue;
        }
        if (bondType === BOND_DOUBLE) {
          num2s2 += 1;
          const n2sh = bIsSuitableHeteroInpAtom(at[a2.neighbor[j]]);
          if (n2sh >= 0) num2sHeteroNext[n2sh] += 1;
        } else {
          numAlt2 += bondType === BOND_ALTERN ? 1 : 0;
        }
        if (a2.neighbor[j] === nextAt2) iNext2 = j;
      }
      if (numWrongBonds2 > 1 || (numWrongBonds2 && a2.valence <= 2) ||
        (numAlt2 > 0 ? 1 : 0) + (num2s2 > 0 ? 1 : 0) !== 1 || iNext2 < 0) {
        bFound = false;
      } else if (a2.c_point) {
        bFound = false;
      } else if (num2s2 > 2) {
        bFound = false;
      } else if ((typeN | typeNNext) === 3 && ((typeN === 2 && !bIsOxide(at, at1)) || (typeNNext === 2 && !bIsOxide(at, at2)))) {
        bFound = false;
      } else if (num2s2 === 2) {
        if (!(!chainLength && (num2sHeteroNext[0] | num2sHeteroNext[1]) === 1 && a2.valence + a2.num_H === 3 &&
          a2.chem_bonds_valence + a2.num_H === 5 && getEndpointValence(a2.el_number) === 3 && (!typeN || bIsOxide(at, at2)))) {
          bFound = false;
        }
      }
      if (chainLength && numAlt2) return 0;
    }
    if (bFound) {
      allPos1.push(iNext1);
      allPos2.push(iNext2);
      allAt2.push(at2);
      allUnkn.push(nUnknown);
      numStereoBonds += 1;
    }
  }
  if (numChains > 1) return 0;
  if (numWrongBonds1 > 1 || (numWrongBonds1 && a1.valence <= 2)) return 0;
  if (chainLength && (numStereoBonds !== 1 || numAlt1 || chainLength > MAX_CUMULENE_LEN)) return 0;
  if ((numAlt1 > 0 ? 1 : 0) + (num2s1 > 0 ? 1 : 0) !== 1 || !numStereoBonds) return 0;
  if (num2s1 > 1) {
    if (!(num2s1 === 2 && typeN === 2 && (num2sHetero[0] | num2sHetero[1]) === 1 && a1.valence + a1.num_H === 3 &&
      a1.chem_bonds_valence + a1.num_H === 5 && getEndpointValence(a1.el_number) === 3)) return 0;
  }
  let numStoredIsotopic = 0;
  let stop = 0;
  for (let k = 0; k < numStereoBonds; k += 1) {
    const zDir1 = [0, 0, 0];
    const zDir2 = [0, 0, 0];
    const chainLenBits = MAKE_BITS_CUMULENE_LEN(chainLength);
    const at2 = allAt2[k];
    const iNext1 = allPos1[k];
    if (a1.nRingSystem === at[at2].nRingSystem) {
      const j = isBondInNmaxMembRing(at, at1, iNext1, minSbRingSize);
      if (j > 0) continue;
      if (j < 0) return CT_STEREOBOND_ERROR;
    }
    const iNext2 = allPos2[k];
    const nUnknown = allUnkn[k];
    let curParity = halfStereoBondParity0D(at, at1, zDir1);
    let nextParity = halfStereoBondParity0D(at, at2, zDir2);
    if (returnedError(curParity) || returnedError(nextParity)) return CT_CALC_STEREO_ERR;
    if ((at[at1].bUsed0DParity & FlagSB_0D) || (at[at2].bUsed0DParity & FlagSB_0D)) {
      const p = { p1: curParity, p2: nextParity };
      fixSb0DParities(at, chainLength, at1, iNext1, zDir1, at2, iNext2, zDir2, p);
      curParity = p.p1;
      nextParity = p.p2;
    }
    if (curParity === AB_PARITY_NONE || Math.abs(curParity) === AB_PARITY_IISO) continue;
    if (nextParity === AB_PARITY_NONE || Math.abs(nextParity) === AB_PARITY_IISO) continue;
    let curAction = halfStereoBondAction(curParity, nUnknown, 0, vABParityUnknown);
    let nextAction = halfStereoBondAction(nextParity, nUnknown, 0, vABParityUnknown);
    let resultAction = Math.min(curAction, nextAction);
    if (resultAction === -1) stop = 1;
    const absCur = Math.abs(curParity);
    const absNext = Math.abs(nextParity);
    const curDef = ATOM_PARITY_WELL_DEF(absCur);
    const nextDef = ATOM_PARITY_WELL_DEF(absNext);
    let dotProdZ;
    if (curDef && nextDef) {
      dotProdZ = chainLenBits && BOND_CHAIN_LEN(chainLenBits) % 2 ? tripleProdChar0D(at, at1, at2, zDir1, zDir2) : dotProdChar3(zDir1, zDir2);
      if (Math.abs(dotProdZ) < MIN_DOT_PROD) resultAction = Math.min(resultAction, AB_PARITY_UNDF);
    } else {
      dotProdZ = 0;
    }
    const o1 = out[at1];
    const o2 = out[at2];
    if (resultAction !== AB_PARITY_NONE && resultAction !== -1) {
      if (curParity > 0 && nextParity > 0) {
        if (saveAStereoBond(dotProdZ, resultAction | chainLenBits, at1, iNext1, o1, "", at2, iNext2, o2)) {
          if (!o1.parity || (curDef && !ATOM_PARITY_WELL_DEF(Math.abs(o1.parity)))) {
            o1.parity = curParity;
            o1.z_dir = zDir1.slice();
          }
          if (!o2.parity || (nextDef && !ATOM_PARITY_WELL_DEF(Math.abs(o2.parity)))) {
            o2.parity = nextParity;
            o2.z_dir = zDir2.slice();
          }
        }
      }
    }
    curAction = halfStereoBondAction(curParity, nUnknown, 1, vABParityUnknown);
    nextAction = halfStereoBondAction(nextParity, nUnknown, 1, vABParityUnknown);
    resultAction = Math.min(curAction, nextAction);
    if (resultAction !== AB_PARITY_NONE && resultAction !== -1) {
      if (absCur > 0 && absNext > 0) {
        if (saveAStereoBond(dotProdZ, resultAction | chainLenBits, at1, iNext1, o1, "2", at2, iNext2, o2)) {
          if (!o1.parity2 || (curDef && !ATOM_PARITY_WELL_DEF(Math.abs(o1.parity2)))) {
            o1.parity2 = absCur;
            if (!o1.parity) o1.z_dir = zDir1.slice();
          }
          if (!o2.parity2 || (nextDef && !ATOM_PARITY_WELL_DEF(Math.abs(o2.parity2)))) {
            o2.parity2 = absNext;
            if (!o2.parity) o2.z_dir = zDir2.slice();
          }
          numStoredIsotopic += 1;
        }
      }
    } else if (resultAction === -1) {
      stop = 1;
    }
  }
  if (stop) return CT_CALC_STEREO_ERR;
  return numStoredIsotopic;
}

/** set_stereo_parity's main loop. */
function setStereoParity(out, at, nMode, bPointedEdgeStereo, vABParityUnknown, bStereoAtZz, minSbRingSize) {
  for (const o of out) {
    o.parity = o.parity2 = 0;
    o.stereo_bond_neighbor.fill(0);
    o.stereo_bond_neighbor2.fill(0);
    o.stereo_bond_ord.fill(0);
    o.stereo_bond_ord2.fill(0);
    o.stereo_bond_z_prod.fill(0);
    o.stereo_bond_z_prod2.fill(0);
    o.stereo_bond_parity.fill(0);
    o.stereo_bond_parity2.fill(0);
  }
  for (let i = 0; i < at.length; i += 1) {
    const isStereo = setStereoAtomParity0D(out, at, i, bPointedEdgeStereo, vABParityUnknown, bStereoAtZz);
    if (!isStereo) {
      const r = setStereoBondsParity(out, at, i, nMode, minSbRingSize, vABParityUnknown);
      if (returnedError(r)) throw new Error(`inchi-canon: stereo bond perception error ${r}`);
    }
  }
}

/* ------------------------------------------- input, Canon_INChI3, output */

const PARITY_CHAR = ["", "-", "+", "u", "?"];
const VAB_PARITY_UNKNOWN = AB_PARITY_UNDF; // standard InChI: unknown is written as undefined
const STD_PES = 15; // bPointedEdgeStereo in a standard InChI: point-edge, phosphine, arsine, sp3 fix

/** The inp_ATOM fields the perception reads, from the comp. */
function inpAtomsFromComp(comp) {
  const at = comp.atoms.map((a, i) => {
    const sym = ELEMENT_SYMBOLS[a.z - 1] ?? "?";
    const bondType = a.bondTypes ? a.bondTypes.slice() : null;
    if (!bondType || bondType.length !== a.neighbors.length) {
      throw new Error(`inchi-canon: stereo needs atoms[${i}].bondTypes, one library bond type per neighbour`);
    }
    let cbv = a.chemBondsValence;
    if (cbv === undefined) {
      cbv = 0;
      for (const t of bondType) cbv += t;
    }
    return {
      elname: sym[0] + sym.slice(1).toLowerCase(),
      el_number: a.z,
      neighbor: a.neighbors.slice(),
      valence: a.neighbors.length,
      bond_type: bondType,
      bond_stereo: new Array(a.neighbors.length).fill(0),
      chem_bonds_valence: cbv,
      num_H: a.hTotal ?? (a.numH | 0),
      num_iso_H: [0, 0, 0],
      charge: a.charge | 0,
      radical: a.radical | 0,
      endpoint: (a.inpEndpoint ?? a.endpoint) | 0, // perception runs before charge-only t-groups are dropped
      c_point: a.cPoint | 0,
      cFlags: 0,
      orig_at_number: (a.origIndex ?? i) + 1,
      p_parity: 0,
      p_orig_at_num: [0, 0, 0, 0],
      sb_parity: [0, 0, 0],
      sb_ord: [0, 0, 0],
      sn_ord: [0, 0, 0],
      sn_orig_at_num: [0, 0, 0],
      bUsed0DParity: 0,
      nRingSystem: 0,
      nNumAtInRingSystem: 0,
    };
  });
  markRingSystems(at);
  // removed explicit terminal H (at_removed_H): only their neighbour and number are read
  at.removedH = (comp.removedH ?? []).map((h) => ({ neighbor: h.neighbor, orig_at_number: h.origIndex + 1, iso_atw_diff: 0 }));
  return at;
}

const PARITY_OF = { odd: AB_PARITY_ODD, even: AB_PARITY_EVEN, unknown: 3, undefined: 4 };

/** Extract0DParities (readinch.c) for tetrahedral and double-bond stereo0D, as RDKit passes them. */
function ingestStereo0D(at, stereo0D) {
  const n = at.length;
  const rem = at.removedH;
  const origOf = (k) => (k < n ? at[k].orig_at_number : rem[k - n].orig_at_number);
  const isNeighbor = (a, k) => (k < n ? at[a].neighbor.includes(k) : rem[k - n].neighbor === a);
  const total = n + rem.length;
  for (const s of stereo0D) {
    const inParity = PARITY_OF[s.parity];
    if (!inParity) continue;
    const nb = s.neighbor;
    if (s.type === "t") {
      const a2 = s.central;
      let j;
      let kPrev = -1;
      for (j = 0; j < 4; j += 1) {
        const k = nb[j];
        if (k < 0 || k >= total || kPrev === k) break;
        if (k !== a2 && !isNeighbor(a2, k)) break;
        kPrev = k;
      }
      if (j !== 4) continue;
      let p;
      if (inParity === AB_PARITY_ODD) p = AB_PARITY_ODD;
      else if (inParity === AB_PARITY_EVEN) p = AB_PARITY_EVEN;
      else if (inParity === 4) p = AB_PARITY_UNDF;
      else p = VAB_PARITY_UNKNOWN;
      at[a2].p_parity = p;
      for (let q = 0; q < 4; q += 1) at[a2].p_orig_at_num[q] = origOf(nb[q]);
    } else if (s.type === "b") {
      let j;
      let kPrev = -1;
      for (j = 0; j < 4; j += 1) {
        const k = nb[j];
        if (k < 0 || k >= total || kPrev === k) break;
        kPrev = k;
      }
      if (j !== 4) continue;
      const [i1n, i1, i2, i2n] = nb;
      if (i1 >= n || i2 >= n) continue;
      // sn_ord is -1 for a removed explicit H; only sn_orig_at_num is read
      const q1 = i1n < n ? at[i1].neighbor.indexOf(i1n) : (isNeighbor(i1, i1n) ? -1 : -2);
      const q2 = i2n < n ? at[i2].neighbor.indexOf(i2n) : (isNeighbor(i2, i2n) ? -1 : -2);
      const p1 = at[i1].neighbor.indexOf(i2);
      const p2 = at[i2].neighbor.indexOf(i1);
      if (q1 < -1 || q2 < -1 || (q1 === -1 && i1n < n) || (q2 === -1 && i2n < n)) continue;
      if (p1 < 0 || p2 < 0) {
        throw new Error("inchi-canon: 0D stereo across a cumulene is not implemented");
      }
      let j1;
      let j2;
      for (j1 = 0; j1 < MAX_NUM_STEREO_BONDS && at[i1].sb_parity[j1]; j1 += 1);
      for (j2 = 0; j2 < MAX_NUM_STEREO_BONDS && at[i2].sb_parity[j2]; j2 += 1);
      if (j1 >= MAX_NUM_STEREO_BONDS || j2 >= MAX_NUM_STEREO_BONDS) continue;
      if (inParity === AB_PARITY_ODD) {
        at[i1].sb_parity[j1] = AB_PARITY_ODD;
        at[i2].sb_parity[j2] = AB_PARITY_EVEN;
      } else if (inParity === AB_PARITY_EVEN) {
        at[i1].sb_parity[j1] = AB_PARITY_ODD;
        at[i2].sb_parity[j2] = AB_PARITY_ODD;
      } else if (inParity === 4) {
        at[i1].sb_parity[j1] = at[i2].sb_parity[j2] = AB_PARITY_UNDF;
      } else {
        at[i1].sb_parity[j1] = at[i2].sb_parity[j2] = VAB_PARITY_UNKNOWN;
      }
      at[i1].sb_ord[j1] = p1;
      at[i1].sn_ord[j1] = q1;
      at[i1].sn_orig_at_num[j1] = origOf(i1n);
      at[i2].sb_ord[j2] = p2;
      at[i2].sn_ord[j2] = q2;
      at[i2].sn_orig_at_num[j2] = origOf(i2n);
    }
  }
  // FixUnkn0DStereoBonds
  for (const a of at) {
    for (let m = 0; m < MAX_NUM_STEREO_BONDS && a.sb_parity[m]; m += 1) {
      if (a.sb_parity[m] === AB_PARITY_UNKN) a.bond_stereo[a.sb_ord[m]] = STEREO_DBLE_EITHER;
    }
  }
}

function newSpAtom(a, endpoint) {
  return {
    neighbor: a.neighbor,
    valence: a.valence,
    num_H: a.num_H,
    num_iso_H: [0, 0, 0],
    endpoint,
    nRingSystem: a.nRingSystem,
    el_number: a.el_number,
    orig_at_number: a.orig_at_number,
    parity: 0,
    parity2: 0,
    stereo_atom_parity: 0,
    stereo_atom_parity2: 0,
    final_parity: 0,
    final_parity2: 0,
    bHasStereoOrEquToStereo: 0,
    bHasStereoOrEquToStereo2: 0,
    bAmbiguousStereo: 0,
    z_dir: [0, 0, 0],
    stereo_bond_neighbor: [0, 0, 0],
    stereo_bond_neighbor2: [0, 0, 0],
    stereo_bond_ord: [0, 0, 0],
    stereo_bond_ord2: [0, 0, 0],
    stereo_bond_z_prod: [0, 0, 0],
    stereo_bond_z_prod2: [0, 0, 0],
    stereo_bond_parity: [0, 0, 0],
    stereo_bond_parity2: [0, 0, 0],
  };
}

function newCtStereo(numAtoms) {
  const carb = [];
  const dble = [];
  for (let i = 0; i <= numAtoms; i += 1) carb.push({ at_num: 0, parity: 0 });
  for (let i = 0; i <= 3 * numAtoms; i += 1) dble.push({ at_num1: 0, at_num2: 0, parity: 0 });
  return { carb, dble };
}

/**
 * Perception, then Canon_INChI3's non-isotopic stereo canonicalization (VI-A
 * and VI-B), then the INChI_Stereo content: the stereo-tie-broken rank and
 * the /t, /b, /m, /s content.
 */
function stereoNumbering(comp, c) {
  const { numAtoms, numAtTg } = c;
  const inp = inpAtomsFromComp(comp);
  ingestStereo0D(inp, comp.stereo0D);
  const at = inp.map((a, i) => newSpAtom(a, comp.atoms[i].endpoint | 0));
  setStereoParity(at, inp, 0, STD_PES, VAB_PARITY_UNKNOWN, 0, MIN_SB_RING_SIZE);
  if (comp.debugPerception) comp.debugPerception(at, inp);
  const noStereo = { stereoCentres: [], stereoBonds: [], inverted: false, absolute: false };
  let anyStereo = false;
  for (const a of at) if (a.parity || a.stereo_bond_neighbor[0]) anyStereo = true;
  if (numAtoms <= 1 || !anyStereo) return noStereo;

  const vAB = VAB_PARITY_UNKNOWN;
  const numMax = numAtTg;
  const nAtomNumber = Uint16Array.from(c.nAtomNumberCanon.subarray(0, numMax));
  const nRank = Uint16Array.from(c.nCanonRank.subarray(0, numMax));
  const nSymmRank = Uint16Array.from(c.nSymmRank.subarray(0, numMax));
  const nTempRank = new Uint16Array(numMax);
  const nNumCurrRanks = (() => {
    fixCanonEquivalenceInfo(numAtTg, nSymmRank, nRank, nTempRank, nAtomNumber);
    let k = 0;
    for (let i = 0; i < numAtTg; i += 1) if (i === 0 || nRank[nAtomNumber[i]] !== nRank[nAtomNumber[i - 1]]) k += 1;
    return k;
  })();
  const nonInv = newCtStereo(numAtoms);
  const inv = newCtStereo(numAtoms);
  const pCS = {
    LinearCTStereoCarb: nonInv.carb,
    LinearCTStereoDble: nonInv.dble,
    nLenLinearCTStereoCarb: 0,
    nLenLinearCTStereoDble: 0,
    nMaxLenLinearCTStereoCarb: nonInv.carb.length,
    nMaxLenLinearCTStereoDble: nonInv.dble.length,
    bRankUsedForStereo: new Int8Array(numAtoms),
    bAtomUsedForStereo: new Int8Array(numAtoms),
    nPrevAtomNumber: Uint16Array.from(c.nAtomNumberCanon.subarray(0, numMax)),
    nSymmRank: Uint16Array.from(c.nSymmRank.subarray(0, numMax)),
    bFirstCT: 1,
    bKeepSymmRank: 0,
    bStereoIsBetter: 0,
  };
  const nCanonRankFrom = c.nCanonRank;
  const nAtomNumberCanonFrom = c.nAtomNumberCanon;
  let ret = fillOutStereoParities(at, numAtoms, nCanonRankFrom, nAtomNumberCanonFrom, nRank, nAtomNumber, pCS, 0);
  if (returnedError(ret) || ret < 0) throw new Error(`inchi-canon: FillOutStereoParities ${ret}`);
  const nCanonRankStereo = new Uint16Array(numMax);
  const nSymmStereo = new Uint16Array(numMax + 1);
  const curTree = { tree: null, max_len: 0, cur_len: 0, incr_len: 0 };
  curTreeAlloc(curTree, numAtTg);
  const stk1 = [nRank, nAtomNumber];
  const stk2 = [nRank, nAtomNumber];
  const zeroStacks = () => {
    for (let n = 2; stk1[n]; n += 1) stk1[n][0] = 0;
    for (let n = 2; stk2[n]; n += 1) stk2[n][0] = 0;
  };
  zeroStacks();
  pCS.bKeepSymmRank = 0;
  pCS.bFirstCT = 1;
  const X = mapCtx(at, numAtoms, numAtTg, numMax, nCanonRankFrom, nAtomNumberCanonFrom, nCanonRankStereo, nSymmRank,
    nTempRank, nSymmStereo, c.neighList, pCS, curTree, vAB);
  ret = mapStereoBonds4(X, 0, stk1, 0, stk2, 0, nNumCurrRanks, 0);
  if (returnedError(ret) || !ret) throw new Error(`inchi-canon: map_stereo_bonds4 ${ret}`);
  const lenDble = pCS.nLenLinearCTStereoDble;
  const lenCarb = pCS.nLenLinearCTStereoCarb;

  // VI-B: inverted stereo
  for (let i = 0; i < lenDble; i += 1) copyDble(inv.dble[i], nonInv.dble[i]);
  for (let i = 0; i < lenCarb; i += 1) copyCarb(inv.carb[i], nonInv.carb[i]);
  pCS.LinearCTStereoDble = inv.dble;
  pCS.LinearCTStereoCarb = inv.carb;
  const nCanonRankStereoInv = Uint16Array.from(nCanonRankStereo);
  let lenDbleInv = lenDble;
  let lenCarbInv = lenCarb;
  ret = invertStereo(at, numAtTg, nCanonRankStereo, nTempRank, pCS, 1);
  if (returnedError(ret)) throw new Error(`inchi-canon: InvertStereo ${ret}`);
  let bCmpStereo = 0;
  if (ret > 0) {
    zeroStacks();
    pCS.bKeepSymmRank = 0;
    pCS.bFirstCT = 1;
    curTreeSetPos(curTree, 0);
    const Xi = { ...X, nCanonRankTo: nCanonRankStereoInv };
    ret = mapStereoBonds4(Xi, 0, stk1, 0, stk2, 0, nNumCurrRanks, 0);
    if (returnedError(ret) || !ret) throw new Error(`inchi-canon: map_stereo_bonds4 (inverted) ${ret}`);
    lenDbleInv = pCS.nLenLinearCTStereoDble;
    lenCarbInv = pCS.nLenLinearCTStereoCarb;
    pCS.LinearCTStereoDble = nonInv.dble;
    pCS.LinearCTStereoCarb = nonInv.carb;
    pCS.nLenLinearCTStereoDble = lenDble;
    pCS.nLenLinearCTStereoCarb = lenCarb;
    if (lenDbleInv !== lenDble || lenCarbInv !== lenCarb) throw new Error("inchi-canon: CT_CALC_STEREO_ERR");
    ret = invertStereo(at, numAtTg, nCanonRankStereo, nTempRank, pCS, 0);
    if (returnedError(ret)) throw new Error(`inchi-canon: InvertStereo back ${ret}`);
    bCmpStereo = 2 + compareLinCtStereo(inv.dble, lenDbleInv, inv.carb, lenCarbInv, nonInv.dble, lenDble, nonInv.carb, lenCarb);
  } else {
    pCS.LinearCTStereoDble = nonInv.dble;
    pCS.LinearCTStereoCarb = nonInv.carb;
    pCS.nLenLinearCTStereoDble = lenDble;
    pCS.nLenLinearCTStereoCarb = lenCarb;
  }
  if (comp.debugCanon) comp.debugCanon({ nCanonRankStereo, nCanonRankStereoInv, nonInv, inv, lenDble, lenCarb, lenDbleInv, lenCarbInv, bCmpStereo });

  // CopyLinearCTStereoToINChIStereo
  const ordOf = (rankArr) => {
    const ord = new Array(numAtTg);
    for (let i = 0; i < numAtTg; i += 1) ord[rankArr[i] - 1] = i;
    return ord;
  };
  const pCanonOrd = ordOf(nCanonRankStereo);
  const pCanonOrdInv = ordOf(nCanonRankStereoInv);
  const S = { nNumber: [], t_parity: [], nNumberInv: [], t_parityInv: [], bonds: [] };
  for (let i = 0; i < lenCarb; i += 1) {
    S.nNumber.push(nonInv.carb[i].at_num);
    S.t_parity.push(nonInv.carb[i].parity);
    S.nNumberInv.push(inv.carb[i].at_num);
    S.t_parityInv.push(inv.carb[i].parity);
  }
  let nCenters = lenCarb;
  let nCentersInv = lenCarb;
  const copy2 = (e, ord, rankArr, isInv) => {
    let j = ord[e.at_num1 - 1];
    let cumuleneLen = BOND_CHAIN_LEN(at[j].stereo_bond_parity[0]);
    let nextJ = 0;
    if (cumuleneLen % 2 && !at[j].stereo_bond_neighbor[1]) {
      nextJ = at[j].neighbor[at[j].stereo_bond_ord[0]];
      for (cumuleneLen = (cumuleneLen - 1) / 2; cumuleneLen && at[nextJ].valence === 2; cumuleneLen -= 1) {
        const nn = j === at[nextJ].neighbor[0] ? 1 : 0;
        j = nextJ;
        nextJ = at[nextJ].neighbor[nn];
      }
    } else {
      cumuleneLen = -1;
    }
    if (!cumuleneLen) {
      const num = isInv ? S.nNumberInv : S.nNumber;
      const par = isInv ? S.t_parityInv : S.t_parity;
      const atNum = rankArr[nextJ];
      const count = isInv ? nCentersInv : nCenters;
      let q;
      for (q = 0; q < count && S.nNumber[q] < atNum; q += 1); // sic: positions by nNumber even for Inv
      num.splice(q, 0, atNum);
      par.splice(q, 0, e.parity);
      if (isInv) nCentersInv += 1;
      else nCenters += 1;
      return 1;
    }
    if (!isInv) S.bonds.push({ at_num1: e.at_num1, at_num2: e.at_num2, parity: e.parity });
    return 0;
  };
  for (let i = 0; i < lenDble; i += 1) {
    const bA = copy2(nonInv.dble[i], pCanonOrd, nCanonRankStereo, false);
    const bAI = copy2(inv.dble[i], pCanonOrdInv, nCanonRankStereoInv, true);
    if (bA !== bAI || (!bA && compareLinCtStereoDble([nonInv.dble[i]], 1, [inv.dble[i]], 1))) {
      throw new Error("inchi-canon: double bond stereo differs between absolute and inverted");
    }
  }
  if (nCentersInv !== nCenters) throw new Error("inchi-canon: different number of stereo centres in Abs and Inv");
  let diff = 0;
  for (let i = 0; i < nCenters; i += 1) {
    if (S.nNumberInv[i] !== S.nNumber[i]) {
      diff = S.nNumberInv[i] > S.nNumber[i] ? 2 : -2;
      break;
    }
    if (S.t_parityInv[i] !== S.t_parity[i]) {
      diff = S.t_parityInv[i] > S.t_parity[i] ? 1 : -1;
      break;
    }
  }
  const nCompInv2Abs = diff > 0 ? 1 : diff < 0 ? -1 : 0;
  let nNumber = S.nNumber;
  let tParity = S.t_parity;
  let finalRank = nCanonRankStereo;
  if (nCompInv2Abs === -1) {
    nNumber = S.nNumberInv;
    tParity = S.t_parityInv;
    finalRank = nCanonRankStereoInv;
  }
  // UnmarkAllUndefinedUnknownStereo (standard: REQ_MODE_SC_IGN_ALL_UU | REQ_MODE_SB_IGN_ALL_UU)
  if (!nCompInv2Abs && nCenters > 0 && tParity.slice(0, nCenters).every((p) => !ATOM_PARITY_WELL_DEF(p))) nCenters = 0;
  let bonds = S.bonds;
  if (bonds.length && bonds.every((b) => !ATOM_PARITY_WELL_DEF(b.parity))) bonds = [];
  const ordFinal = ordOf(finalRank);
  return {
    rank: Array.from(finalRank.subarray(0, numAtoms)),
    tgroupRank: Array.from({ length: numAtTg - numAtoms }, (_, g) => finalRank[numAtoms + g] - numAtoms),
    stereoCentres: nNumber.slice(0, nCenters).map((r, i) => ({ atom: ordFinal[r - 1], rank: r, parity: PARITY_CHAR[tParity[i]] })),
    stereoBonds: bonds.map((b) => ({ a: ordFinal[b.at_num1 - 1], b: ordFinal[b.at_num2 - 1], rankA: b.at_num1, rankB: b.at_num2, parity: PARITY_CHAR[b.parity] })),
    inverted: nCenters > 0 && nCompInv2Abs === -1,
    absolute: nCenters > 0 && nCompInv2Abs !== 0,
    compInv2Abs: nCompInv2Abs,
  };
}


/* ===================================================================== */
/*                       ORDER OF THE COMPONENTS                          */
/* ===================================================================== */

const STEREO_PARITY = { "-": 1, "+": 2, u: 3, "?": 4 };

/** GetElementAndCount (ichimake.c) over a parsed formula: [symbol, count] pairs, "C" read as "A". */
function hillTerms(atoms, numH) {
  const counts = new Map();
  for (const a of atoms) counts.set(a, (counts.get(a) ?? 0) + 1);
  const terms = [];
  const hasC = counts.has("C");
  if (hasC) {
    terms.push(["C", counts.get("C")]);
    if (numH) terms.push(["H", numH]);
  }
  const others = [...counts.keys()].filter((e) => e !== "C").sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
  let hDone = hasC || !numH;
  for (const e of others) {
    if (!hDone && "H" < e) {
      terms.push(["H", numH]);
      hDone = true;
    }
    terms.push([e, counts.get(e)]);
  }
  if (!hDone) terms.push(["H", numH]);
  return terms.map(([e, n]) => [e === "C" ? "A" : e, n]);
}

/** CompareHillFormulasNoH (ichimake.c): returns [ret, numH1, numH2]. */
function compareHillFormulasNoH(t1, t2) {
  let numH1 = 0;
  let numH2 = 0;
  let i1 = 0;
  let i2 = 0;
  const END = ["Zzz", 99999];
  for (;;) {
    let e1 = i1 < t1.length ? t1[i1++] : END;
    if (e1 !== END && e1[0] === "H") {
      numH1 += e1[1];
      e1 = i1 < t1.length ? t1[i1++] : END;
    }
    let e2 = i2 < t2.length ? t2[i2++] : END;
    if (e2 !== END && e2[0] === "H") {
      numH2 += e2[1];
      e2 = i2 < t2.length ? t2[i2++] : END;
    }
    if (e1[0] !== e2[0]) return [e1[0] < e2[0] ? -1 : 1, numH1, numH2];
    if (e2[1] - e1[1]) return [e2[1] - e1[1], numH1, numH2];
    if (e1 === END || e2 === END) return [0, numH1, numH2];
  }
}

/** The INChI fields CompINChI2 reads, from a component as parseInchi would return it. */
function inchiSortKey(c) {
  const n = c.atoms.length;
  const z = c.atoms.map((sym) => ELEMENT_SYMBOLS.indexOf(sym.toUpperCase()) + 1);
  const nb = Array.from({ length: n }, () => []);
  for (const [a, b] of c.bonds) {
    nb[a].push(b);
    nb[b].push(a);
  }
  const ct = [];
  for (let r = 0; r < n; r += 1) {
    ct.push(r + 1);
    nb[r].filter((x) => x < r).sort((x, y) => x - y).forEach((x) => ct.push(x + 1));
  }
  const taut = [];
  if (c.groups.length) {
    taut.push(c.groups.length);
    for (const g of c.groups) {
      taut.push(g.endpoints.length + 2, g.hydrogens, g.minus);
      [...g.endpoints].sort((x, y) => x - y).forEach((e) => taut.push(e + 1));
    }
  }
  let numH = 0;
  for (const h of c.fixedH) numH += h;
  for (const g of c.groups) numH += g.hydrogens;
  const centres = c.stereoCentres ?? [];
  const bonds = c.stereoBonds ?? [];
  return {
    n,
    z,
    ct,
    numHPerAtom: c.fixedH,
    taut,
    hill: hillTerms(c.atoms, numH),
    stereo: {
      nNumber: centres.map((t) => t.atom + 1),
      t_parity: centres.map((t) => STEREO_PARITY[t.parity]),
      nBondAtom1: bonds.map((b) => Math.max(b.a, b.b) + 1),
      nBondAtom2: bonds.map((b) => Math.min(b.a, b.b) + 1),
      b_parity: bonds.map((b) => STEREO_PARITY[b.parity]),
      nCompInv2Abs: c.compInv2Abs ?? (c.inverted ? -1 : 0),
    },
    charge: c.charge | 0,
  };
}

/** CompareInchiStereo (ichimake.c), no relative/racemic flags. */
function compareInchiStereo(s1, s2) {
  let num = Math.min(s2.b_parity.length, s1.b_parity.length);
  for (let i = 0; i < num; i += 1) {
    let ret;
    if ((ret = s2.nBondAtom1[i] - s1.nBondAtom1[i])) return ret;
    if ((ret = s2.nBondAtom2[i] - s1.nBondAtom2[i])) return ret;
    if ((ret = s2.b_parity[i] - s1.b_parity[i])) return ret;
  }
  let ret = s2.b_parity.length - s1.b_parity.length;
  if (ret) return ret;
  num = Math.min(s2.nNumber.length, s1.nNumber.length);
  for (let i = 0; i < num; i += 1) {
    if ((ret = s2.nNumber[i] - s1.nNumber[i])) return ret;
    if ((ret = s2.t_parity[i] - s1.t_parity[i])) return ret;
  }
  if ((ret = s2.nNumber.length - s1.nNumber.length)) return ret;
  return (s2.nCompInv2Abs < 0 ? 1 : 0) - (s1.nCompInv2Abs < 0 ? 1 : 0);
}

/** CompINChI2 (ichimake.c) for a standard InChI: one (mobile-H) INChI per component, no isotopes. */
function compINChI2(i1, i2) {
  let [ret, numH1, numH2] = compareHillFormulasNoH(i1.hill, i2.hill);
  if (ret) return ret;
  if ((ret = i2.n - i1.n)) return ret;
  for (let i = 0; i < i1.n; i += 1) if ((ret = i2.z[i] - i1.z[i])) return ret;
  if ((ret = i2.ct.length - i1.ct.length)) return ret;
  for (let i = 0; i < i2.ct.length; i += 1) if ((ret = i2.ct[i] - i1.ct[i])) return ret;
  if ((ret = numH2 - numH1)) return ret;
  for (let i = 0; i < i1.n; i += 1) {
    const h1 = i1.numHPerAtom[i];
    const h2 = i2.numHPerAtom[i];
    if (h2 !== h1) return !h2 ? 1 : !h1 ? -1 : h2 - h1;
  }
  // CompareTautNonIsoPartOfINChI
  if ((ret = i2.taut.length - i1.taut.length)) return ret;
  for (let i = 0; i < i1.taut.length; i += 1) if ((ret = i2.taut[i] - i1.taut[i])) return ret;
  if ((ret = compareInchiStereo(i1.stereo, i2.stereo))) return ret;
  // isotopic parts: none
  if (i2.charge && i1.charge) return i1.charge - i2.charge;
  return (i1.charge ? 1 : 0) - (i2.charge ? 1 : 0);
}

/**
 * The order in which a standard InChI writes its components (CompINChITaut2:
 * CompINChI2 for the mobile-H layers, then for the fixed-H ones - the same
 * INChI in a standard InChI - then the input component order), for
 * components given as parseInchi returns them (atoms, bonds, fixedH, groups,
 * charge, stereoBonds, stereoCentres) plus `compInv2Abs` (or `inverted`).
 * `components` must be in the library's input component order. Returns the
 * indices of `components` in InChI order. Isotopic layers and deleted (bare
 * proton) components are not handled.
 */
export function orderComponents(components) {
  const keys = components.map(inchiSortKey);
  const idx = components.map((_, i) => i);
  idx.sort((a, b) => compINChI2(keys[a], keys[b]) || compINChI2(keys[a], keys[b]) || a - b);
  return idx;
}
