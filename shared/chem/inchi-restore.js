/**
 * The InChI library's structure restoration (InChI -> molecule), ported:
 * ichirvr1.c, ichirvr2.c and ichirvr4.c of InChI 1.07.3 (MIT licence).
 *
 * 🔴 NOT THE InChI LIBRARY, WHICH IS AN ORACLE HERE (docs/SMILES.md). RDKit's
 * `MolFromInchi` takes its molecule from the library's GetStructFromINCHI,
 * whose atoms arrive in InChI's canonical order with no bond order, no
 * charge and no position for the mobile hydrogens; the library rebuilds all
 * three with a balanced network search over a network it builds for the
 * purpose (shared/chem/inchi-bns.js): one vertex per atom whose capacity is
 * its free valence, one per mobile-hydrogen group, and for every atom that
 * may carry a charge a small "ChargeStruct" gadget (cnList below) wired to
 * charge super-groups. Which augmenting path the search finds first is what
 * puts an amide's hydrogen on its oxygen, so the network is rebuilt here
 * vertex for vertex and edge for edge, in the library's order - checked
 * against the library's own network by tools/oracle/inchi-network-dump.
 *
 * The C++ twin is colabfold-cuda's cpp/featurise/inchi_order.h.
 */

import { balancedNetworkSearch, MAX_ALTP } from "./inchi-bns.js";

// util.c ElData: symbol, metal type (1 METAL, 3 METAL2), skip-adding-H, and
// valences at charge -2..+2, by atomic number - 1.
const EL_DATA = [
  ["H",0,0,[[0],[0],[1],[0],[0]]], ["He",0,0,[[0],[0],[0],[0],[0]]], ["Li",1,0,[[0],[0],[1],[0],[0]]], ["Be",1,0,[[0],[0],[2],[1],[0]]],
  ["B",0,0,[[3],[4],[3],[2],[1]]], ["C",0,0,[[2],[3],[4],[3],[2]]], ["N",0,0,[[1],[2],[3,5],[4],[3]]], ["O",0,0,[[0],[1],[2],[3,5],[4]]],
  ["F",0,0,[[0],[0],[1],[2],[3,5]]], ["Ne",0,0,[[0],[0],[0],[0],[0]]], ["Na",1,0,[[0],[0],[1],[0],[0]]], ["Mg",1,0,[[0],[0],[2],[1],[0]]],
  ["Al",1,0,[[3,5],[4],[3],[2],[1]]], ["Si",0,0,[[2],[3,5],[4],[3],[2]]], ["P",0,0,[[1,3,5,7],[2,4,6],[3,5],[4],[3]]], ["S",0,0,[[0],[1,3,5,7],[2,4,6],[3,5],[4]]],
  ["Cl",0,0,[[0],[0],[1,3,5,7],[2,4,6],[3,5]]], ["Ar",0,0,[[0],[0],[0],[0],[0]]], ["K",1,0,[[0],[0],[1],[0],[0]]], ["Ca",1,0,[[0],[0],[2],[1],[0]]],
  ["Sc",1,1,[[0],[0],[3],[0],[0]]], ["Ti",1,1,[[0],[0],[3,4],[0],[0]]], ["V",1,1,[[0],[0],[2,3,4,5],[0],[0]]], ["Cr",1,1,[[0],[0],[2,3,6],[0],[0]]],
  ["Mn",3,1,[[0],[0],[2,3,4,6],[0],[0]]], ["Fe",3,1,[[0],[0],[2,3,4,6],[0],[0]]], ["Co",3,1,[[0],[0],[2,3],[0],[0]]], ["Ni",3,1,[[0],[0],[2,3],[0],[0]]],
  ["Cu",1,1,[[0],[0],[1,2],[0],[0]]], ["Zn",1,1,[[0],[0],[2],[0],[0]]], ["Ga",1,0,[[3,5],[4],[3],[0],[1]]], ["Ge",0,0,[[2,4,6],[3,5],[4],[3],[0]]],
  ["As",0,0,[[1,3,5,7],[2,4,6],[3,5],[4],[3]]], ["Se",0,0,[[0],[1,3,5,7],[2,4,6],[3,5],[4]]], ["Br",0,0,[[0],[0],[1,3,5,7],[2,4,6],[3,5]]], ["Kr",0,0,[[0],[0],[0],[0],[0]]],
  ["Rb",1,0,[[0],[0],[1],[0],[0]]], ["Sr",1,0,[[0],[0],[2],[1],[0]]], ["Y",1,1,[[0],[0],[3],[0],[0]]], ["Zr",1,1,[[0],[0],[4],[0],[0]]],
  ["Nb",1,1,[[0],[0],[3,5],[0],[0]]], ["Mo",1,1,[[0],[0],[3,4,5,6],[0],[0]]], ["Tc",1,1,[[0],[0],[7],[0],[0]]], ["Ru",1,1,[[0],[0],[2,3,4,6],[0],[0]]],
  ["Rh",1,1,[[0],[0],[2,3,4],[0],[0]]], ["Pd",1,1,[[0],[0],[2,4],[0],[0]]], ["Ag",1,1,[[0],[0],[1],[0],[0]]], ["Cd",1,1,[[0],[0],[2],[0],[0]]],
  ["In",1,0,[[3,5],[2,4],[3],[0],[1]]], ["Sn",3,0,[[2,4,6],[3,5],[2,4],[3],[0]]], ["Sb",1,0,[[1,3,5,7],[2,4,6],[3,5],[2,4],[3]]], ["Te",0,0,[[0],[1,3,5,7],[2,4,6],[3,5],[2,4]]],
  ["I",0,0,[[0],[0],[1,3,5,7],[2,4,6],[3,5]]], ["Xe",0,0,[[0],[0],[0],[0],[0]]], ["Cs",1,0,[[0],[0],[1],[0],[0]]], ["Ba",1,0,[[0],[0],[2],[1],[0]]],
  ["La",1,1,[[0],[0],[3],[0],[0]]], ["Ce",3,1,[[0],[0],[3,4],[0],[0]]], ["Pr",3,1,[[0],[0],[3,4],[0],[0]]], ["Nd",1,1,[[0],[0],[3],[0],[0]]],
  ["Pm",1,1,[[0],[0],[3],[0],[0]]], ["Sm",3,1,[[0],[0],[2,3],[0],[0]]], ["Eu",3,1,[[0],[0],[2,3],[0],[0]]], ["Gd",1,1,[[0],[0],[3],[0],[0]]],
  ["Tb",3,1,[[0],[0],[3,4],[0],[0]]], ["Dy",1,1,[[0],[0],[3],[0],[0]]], ["Ho",1,1,[[0],[0],[3],[0],[0]]], ["Er",1,1,[[0],[0],[3],[0],[0]]],
  ["Tm",3,1,[[0],[0],[2,3],[0],[0]]], ["Yb",3,1,[[0],[0],[2,3],[0],[0]]], ["Lu",1,1,[[0],[0],[3],[0],[0]]], ["Hf",1,1,[[0],[0],[4],[0],[0]]],
  ["Ta",1,1,[[0],[0],[5],[0],[0]]], ["W",3,1,[[0],[0],[3,4,5,6],[0],[0]]], ["Re",3,1,[[0],[0],[2,4,6,7],[0],[0]]], ["Os",3,1,[[0],[0],[2,3,4,6],[0],[0]]],
  ["Ir",3,1,[[0],[0],[2,3,4,6],[0],[0]]], ["Pt",3,1,[[0],[0],[2,4],[0],[0]]], ["Au",1,1,[[0],[0],[1,3],[0],[0]]], ["Hg",3,1,[[0],[0],[1,2],[0],[0]]],
  ["Tl",3,0,[[3,5],[2,4],[1,3],[0],[0]]], ["Pb",3,0,[[2,4,6],[3,5],[2,4],[3],[0]]], ["Bi",1,0,[[1,3,5,7],[2,4,6],[3,5],[2,4],[3]]], ["Po",3,0,[[0],[1,3,5,7],[2,4,6],[3,5],[2,4]]],
  ["At",0,0,[[0],[0],[1,3,5,7],[2,4,6],[3,5]]], ["Rn",0,0,[[0],[0],[0],[0],[0]]], ["Fr",1,0,[[0],[0],[1],[0],[0]]], ["Ra",1,0,[[0],[0],[2],[1],[0]]],
  ["Ac",1,1,[[0],[0],[3],[0],[0]]], ["Th",3,1,[[0],[0],[3,4],[0],[0]]], ["Pa",3,1,[[0],[0],[3,4,5],[0],[0]]], ["U",3,1,[[0],[0],[3,4,5,6],[0],[0]]],
  ["Np",3,1,[[0],[0],[3,4,5,6],[0],[0]]], ["Pu",3,1,[[0],[0],[3,4,5,6],[0],[0]]], ["Am",3,1,[[0],[0],[3,4,5,6],[0],[0]]], ["Cm",1,1,[[0],[0],[3],[0],[0]]],
  ["Bk",1,1,[[0],[0],[3,4],[0],[0]]], ["Cf",1,1,[[0],[0],[3],[0],[0]]], ["Es",1,1,[[0],[0],[3],[0],[0]]], ["Fm",1,1,[[0],[0],[3],[0],[0]]],
  ["Md",1,1,[[0],[0],[3],[0],[0]]], ["No",1,1,[[0],[0],[1],[0],[0]]], ["Lr",1,1,[[0],[0],[1],[0],[0]]], ["Rf",1,1,[[0],[0],[1],[0],[0]]],
  ["Db",1,1,[[0],[0],[1],[0],[0]]], ["Sg",1,1,[[0],[0],[1],[0],[0]]], ["Bh",1,1,[[0],[0],[1],[0],[0]]], ["Hs",1,1,[[0],[0],[1],[0],[0]]],
  ["Mt",1,1,[[0],[0],[1],[0],[0]]], ["Ds",1,1,[[0],[0],[1],[0],[0]]], ["Rg",1,1,[[0],[0],[1],[0],[0]]], ["Cn",1,1,[[0],[0],[1],[0],[0]]],
  ["Nh",1,1,[[0],[0],[1],[0],[0]]], ["Fl",1,1,[[0],[0],[1],[0],[0]]], ["Mc",1,1,[[0],[0],[1],[0],[0]]], ["Lv",1,1,[[0],[0],[1],[0],[0]]],
  ["Ts",1,1,[[0],[0],[1],[0],[0]]], ["Og",1,1,[[0],[0],[1],[0],[0]]], ["Zy",0,1,[[0],[0],[1],[0],[0]]], ["Zz",0,1,[[0],[0],[1],[0],[0]]],
  ["Zu",0,1,[[0],[0],[1],[0],[0]]], ["Zv",0,1,[[0],[0],[2],[0],[0]]], ["Zw",0,1,[[0],[0],[3],[0],[0]]], ["Zx",0,1,[[0],[0],[1,2],[0],[0]]]];

const Z_OF = new Map(EL_DATA.map((row, i) => [row[0], i + 1]));
export const elementNumber = (symbol) => Z_OF.get(symbol) ?? 0;
export const elementSymbol = (z) => EL_DATA[z - 1][0];
const getElValence = (z, charge, k) => {
  if (charge < -2 || charge > 2 || k >= 5) return 0;
  return EL_DATA[z - 1][3][charge + 2][k] ?? 0;
};
const isMetal = (z) => (EL_DATA[z - 1][1] & 3) !== 0;
const skipAddH = (z) => EL_DATA[z - 1][2];

/** get_sp_element_type: [type, row]. */
export function spElementType(z) {
  let type = 0;
  let row = 0;
  if (z === 1) { type = 1; row = 0; } else if (z === 2) { type = 0; row = 0; }
  else if (z <= 10) { type = z - 1; row = 1; } else if (z <= 18) { type = z - 9; row = 2; }
  else if (z <= 20) { type = z - 17; row = 3; } else if (z <= 30) { type = 0; row = 3; }
  else if (z <= 36) { type = z - 27; row = 3; } else if (z <= 38) { type = z - 35; row = 4; }
  else if (z <= 48) { type = 0; row = 4; } else if (z <= 54) { type = z - 45; row = 4; }
  else if (z <= 56) { type = z - 53; row = 5; } else if (z <= 80) { type = 0; row = 5; }
  else if (z <= 86) { type = z - 77; row = 5; } else if (z <= 88) { type = z - 85; row = 6; }
  else { type = 0; row = 6; }
  return [type === 9 ? 0 : type, row];
}

// ichi_bns.h vertex types
export const VT_ATOM = 0x1;
export const VT_ENDPOINT = 0x2;
export const VT_TGROUP = 0x4;
const VT_C_GROUP = 0x10;
const VT_SUPER_TGROUP = 0x20;
const VT_TEMP = 0x40;
const VT_AUX = 0x80;
const VT_C_NEGATIVE = 0x100;
const VT_METAL_GR = 0x800;
const VT_C_POS = VT_C_GROUP;
const VT_C_NEG = VT_C_GROUP | VT_C_NEGATIVE;
const VT_C_POS_C = VT_C_POS | 0x400;
const VT_C_NEG_C = VT_C_NEG | 0x400;
const VT_C_POS_M = VT_C_POS | VT_METAL_GR;
const VT_C_NEG_M = VT_C_NEG | VT_METAL_GR;
const VT_C_POS_ALL = VT_SUPER_TGROUP | VT_C_GROUP;
const VT_C_NEG_ALL = VT_C_POS_ALL | VT_C_NEGATIVE;
const VT_CHRG_STRUCT = VT_AUX | VT_TEMP;
const VT_YVCONNECTOR = VT_AUX;
const isCGroup = (t) => (t & VT_C_POS_ALL) === VT_C_GROUP;
const isMGroup = (t) => t === VT_METAL_GR;
const isChrgStruct = (t) => (t & VT_AUX) !== 0 && (t & VT_TEMP) !== 0;
export const EDGE_FORBIDDEN_MASK = 1;
export const EDGE_FORBIDDEN_TEMP = 2;

// ichirvr1.c cnList: [type, cap, flow, valence, n1, cap1, forbidden1, flow1, n2, ...]
const CN = {
  cnPNPN: [[1,3,3,1,2,3,0,3,0,0,0,0,0,0,0,0],[192,3,3,3,3,1,0,0,4,2,0,0,0,0,0,0],[192,2,2,3,5,1,0,0,4,2,0,2,0,0,0,0],[192,2,2,2,0,0,0,0,0,0,0,0,0,0,0,0],[16,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnNPNP: [[1,3,3,1,2,3,0,3,0,0,0,0,0,0,0,0],[192,3,3,3,3,2,0,0,4,1,0,0,0,0,0,0],[192,2,2,3,5,1,0,1,4,1,0,1,0,0,0,0],[192,1,1,2,0,0,0,0,0,0,0,0,0,0,0,0],[16,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnNPN: [[1,2,2,1,2,2,0,2,0,0,0,0,0,0,0,0],[192,2,2,3,3,1,0,0,4,1,0,0,0,0,0,0],[192,2,2,3,5,1,0,1,4,1,0,1,0,0,0,0],[192,1,1,2,0,0,0,0,0,0,0,0,0,0,0,0],[16,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnPNP: [[1,2,2,1,2,2,0,2,0,0,0,0,0,0,0,0],[192,2,2,3,3,1,0,0,4,1,0,0,0,0,0,0],[192,1,1,3,5,1,0,0,4,1,0,1,0,0,0,0],[192,1,1,2,0,0,0,0,0,0,0,0,0,0,0,0],[16,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnMNP: [[1,2,1,2,2,1,0,1,3,1,0,0,0,0,0,0],[16,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0],[272,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnPNM: [[1,2,2,1,2,2,0,2,0,0,0,0,0,0,0,0],[192,2,2,3,3,1,0,0,4,1,0,0,0,0,0,0],[16,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0],[272,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnEN: [[1,1,0,1,2,1,0,0,0,0,0,0,0,0,0,0],[192,1,1,2,3,1,0,1,0,0,0,0,0,0,0,0],[192,1,1,3,4,1,0,0,6,1,0,0,0,0,0,0],[192,1,1,2,5,1,0,1,0,0,0,0,0,0,0,0],[1040,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0],[1296,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnNMN: [[1,2,2,1,2,2,0,2,0,0,0,0,0,0,0,0],[192,2,2,3,3,1,0,0,4,1,0,0,0,0,0,0],[192,1,1,3,5,1,0,0,4,1,0,1,0,0,0,0],[192,1,1,2,0,0,0,0,0,0,0,0,0,0,0,0],[272,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnNE: [[1,1,1,1,2,1,0,1,0,0,0,0,0,0,0,0],[192,1,1,3,3,1,0,0,5,1,0,0,0,0,0,0],[192,1,1,2,4,1,0,1,0,0,0,0,0,0,0,0],[16,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0],[272,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnNEN: [[1,2,2,1,2,2,0,2,0,0,0,0,0,0,0,0],[192,2,2,3,3,1,0,0,4,1,0,0,0,0,0,0],[192,2,2,3,5,1,0,1,4,1,0,1,0,0,0,0],[192,1,1,3,6,1,0,0,0,0,0,0,0,0,0,0],[16,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0],[272,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnNP: [[1,1,1,1,2,1,0,1,0,0,0,0,0,0,0,0],[16,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnPN: [[1,1,1,1,2,1,0,1,0,0,0,0,0,0,0,0],[192,1,1,2,3,1,0,0,0,0,0,0,0,0,0,0],[16,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnNM: [[1,1,1,1,2,1,0,1,0,0,0,0,0,0,0,0],[192,1,1,2,3,1,0,0,0,0,0,0,0,0,0,0],[272,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnMN: [[1,1,0,1,2,1,0,0,0,0,0,0,0,0,0,0],[272,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnP_: [[1,0,0,1,2,1,1,0,0,0,0,0,0,0,0,0],[16,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnM_: [[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnN_: [[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]],
  cnMe: [[1,0,0,3,2,16,0,0,4,16,0,0,0,0,0,0],[192,16,16,2,3,16,0,16,0,0,0,0,0,0,0,0],[2064,16,16,1,0,0,0,0,0,0,0,2,0,0,0,0],[2320,16,0,1,0,0,0,0,0,0,0,0,0,0,0,0],[2048,0,0,3,1,3,0,0,0,0,0,0,0,0,0,0]],

};
const N_ = 1;
const P_ = 2;
const M_ = 4;
const bits = (a, b = 0, c = 0, d = 0) => ((((((d << 3) | c) << 3) | b) << 3) | a);
const CN_LIST = [
  [CN.cnPNPN, bits(P_, N_, P_, N_), 0], [CN.cnNPNP, bits(N_, P_, N_, P_), 0],
  [CN.cnNPN, bits(N_, P_, N_), 0], [CN.cnPNP, bits(P_, N_, P_), 0],
  [CN.cnMNP, bits(M_, N_, P_), 0], [CN.cnPNM, bits(P_, N_, M_), 0],
  [CN.cnEN, bits(P_ | M_, N_), 0], [CN.cnNMN, bits(N_, M_, N_), 0],
  [CN.cnNE, bits(N_, P_ | M_), 0], [CN.cnNEN, bits(N_, M_ | N_, N_), 0],
  [CN.cnNP, bits(N_, P_), 0], [CN.cnPN, bits(P_, N_), 0],
  [CN.cnNM, bits(N_, M_), 0], [CN.cnMN, bits(M_, N_), 0],
  [CN.cnP_, bits(P_), 0], [CN.cnM_, bits(M_), -1],
  [CN.cnN_, bits(N_), 0], [CN.cnMe, -1, 0],
].map(([pCN, b, charge]) => ({
  len: pCN.length, bits: b, charge,
  pCN: pCN.map((r) => ({
    type: r[0], cap: r[1], flow: r[2], valence: r[3],
    e: [0, 1, 2].map((k) => ({ neigh: r[4 + 4 * k], cap: r[5 + 4 * k],
      forbidden: r[6 + 4 * k], flow: r[7 + 4 * k] })).filter((e) => e.neigh),
  })),
}));
export const CN_BITS_MNP = bits(M_, N_, P_);
export const CN_BITS_MN = bits(M_, N_);

const TREAT_ATOM_AS_METAL = 99;
const BOND_SINGLE = 1;
const BOND_DOUBLE = 2;
const BOND_TRIPLE = 3;
const BOND_ALTERN = 4;
const BOND_STEREO = 0x11;   // ichirvrs.h BOND_TYPE_STEREO, replaced before any BNS

/** bMayBeACationInMobileHLayer. */
function mayBeCation(at, pVA, iat, mobileH) {
  if (!mobileH || !at[iat].numH) return true;
  let cVal;
  switch (at[iat].z) {
    case 7: case 15: cVal = 4; break;
    case 8: case 16: case 34: case 52: cVal = 3; break;
    default: return true;
  }
  if (at[iat].valence + at[iat].numH <= cVal) {
    for (const n of at[iat].neighbor) {
      if (at[n].valence === 4 && at[n].chemBondsValence === 4 && !at[n].numH
          && pVA[n].cNumValenceElectrons === 3 && pVA[n].cPeriodicRowNumber === 1) return true;
    }
    return false;
  }
  return true;
}

const cmpChargeVal = (a, b) => (a.nValence - b.nValence)
  || (Math.abs(a.nCharge) - Math.abs(b.nCharge))
  || (b.nCharge - a.nCharge)
  || (a.nValenceOrderingNumber - b.nValenceOrderingNumber);

/** clean_charge_val; sorts in place (insertion sort, stable) and returns the new length. */
function cleanChargeVal(cv, at, pVA, iat, isMetalAtom, mobileH) {
  const a = at[iat];
  const z = a.z;
  const numBonds = a.valence;
  const minValence = a.valence + a.numH;
  const tautomeric = a.endpoint !== 0;
  const fixedHTautomeric = false;   // mobile-H only
  const doNotAddH = skipAddH(z);
  const nNumValenceEl = spElementType(z)[0] - 1;
  const nPeriod = spElementType(z)[1];
  if (!cv.length) return 0;
  for (let k = 1; k < cv.length; k += 1) {
    for (let j = k; j > 0 && cmpChargeVal(cv[j - 1], cv[j]) > 0; j -= 1) {
      [cv[j - 1], cv[j]] = [cv[j], cv[j - 1]];
    }
  }
  if (isMetalAtom && doNotAddH) return Math.min(1, cv.length);
  let nNumEqAbsCharges = 0;
  let j = 0;
  for (let i = 0; i < cv.length && j < (nNumEqAbsCharges ? 3 + nNumEqAbsCharges : 4); i += 1) {
    const c = cv[i];
    if (Math.abs(c.nCharge) > 1) continue;
    if (BOND_TRIPLE + BOND_DOUBLE * (minValence - 1) < c.nValence) continue;
    if ((tautomeric || (j && fixedHTautomeric)) && c.nCharge < 0) continue;
    if ((tautomeric || fixedHTautomeric) && c.nCharge > 0) continue;
    if (j && !mayBeCation(at, pVA, iat, mobileH) && c.nCharge > 0) {
      if (i + 1 < cv.length && c.nValence === cv[i + 1].nValence && c.nCharge === -cv[i + 1].nCharge) i += 1;
      continue;
    }
    if (j && !tautomeric && c.nValence === cv[j - 1].nValence && c.nCharge === -cv[j - 1].nCharge) {
      if (nNumValenceEl === 4 && c.nCharge && !nNumEqAbsCharges) {
        cv[j] = c; j += 1;
        nNumEqAbsCharges += 1;
      }
      continue;
    }
    if (nNumValenceEl === 5 && nPeriod === 1 && a.numH && j && !mobileH
        && c.nValence === 5 && !c.nCharge) continue;
    if (j && c.nValence > cv[j - 1].nValence + 1) break;
    cv[j] = c; j += 1;
  }
  let len = j;
  if (!nNumEqAbsCharges && numBonds < 3 && len === 4) len -= 1;
  return len;
}

/** GetAtomRestoreInfo: pVA.cnListIndex, cInitCharge, cInitFreeValences. */
function getAtomRestoreInfo(at, iat, pVA, mobileH) {
  const a = at[iat];
  const va = pVA[iat];
  const z = a.z;
  va.cDoNotAddH = skipAddH(z);
  let metalBonds = 0;
  let nonMetalBonds = 0;
  let nToMetal = 0;
  for (let i = 0; i < a.valence; i += 1) {
    let bt = a.bondType[i];
    const v = bt <= BOND_TRIPLE ? Math.max(BOND_SINGLE, bt) : BOND_SINGLE;
    if (pVA[a.neighbor[i]].cMetal) { nToMetal += 1; metalBonds += v; } else nonMetalBonds += v;
  }
  if (va.cMetal) { metalBonds += nonMetalBonds; nonMetalBonds = 0; nToMetal = a.valence; }
  const bondsChemValence = metalBonds + nonMetalBonds;
  let altDelta = 0;
  if (a.chemBondsValence > bondsChemValence) {
    if (a.chemBondsValence - bondsChemValence > 1) a.chemBondsValence = bondsChemValence + 1;
    altDelta = a.chemBondsValence - bondsChemValence;
  }
  va.cNumBondsToMetal = nToMetal;
  if (z === 1) return 0;
  const numH = a.numH;
  const numBonds = a.valence;
  if (!numBonds && !numH) return 0;
  const curChemValence = bondsChemValence + altDelta + numH;
  // pSrm->bMetalAddFlower = 1, nMetalInitBondOrder = 1, nMetalMinBondOrder = 0, nMetalInitEdgeFlow = 1
  const curFixed = curChemValence;
  va.cInitOrigValenceToMetal = metalBonds;
  va.cInitValenceToMetal = metalBonds;
  va.cInitFlowToMetal = metalBonds;   // - nToMetal * nMetalMinBondOrder(0)
  if (va.cMetal) {
    va.cInitFreeValences += altDelta;
    va.cnListIndex = 17 + 1;
    return 0;
  }
  if (!getElValence(z, 0, 0)) {
    va.cInitFreeValences = a.chemBondsValence - a.valence;
    return TREAT_ATOM_AS_METAL;
  }
  const minChemValence = numBonds + numH;
  const cv = [];
  for (let charge = -2; charge <= 2; charge += 1) {
    for (let i = 0; i < 5; i += 1) {
      const known = getElValence(z, charge, i);
      if (curFixed > known || !known) continue;
      if (BOND_TRIPLE + BOND_DOUBLE * (numBonds - 1) + numH < known) continue;
      cv.push({ nValence: known, nCharge: charge, nValenceOrderingNumber: i });
    }
  }
  void minChemValence;
  let nSel = cleanChargeVal(cv, at, pVA, iat, va.cMetal, mobileH);
  if (!nSel) return TREAT_ATOM_AS_METAL;
  const arr = [0, 0, 0, 0, 0];
  let len = 0;
  for (let i = 0; i < nSel && len < 4; i += 1) {
    switch (cv[i].nCharge) {
      case -1: arr[len] |= M_; break;
      case 0: arr[len] |= N_; break;
      case 1: arr[len] |= P_; break;
      default: throw new Error("inchi-restore: charge state");
    }
    if (!(i + 1 < nSel && cv[i].nValence === cv[i + 1].nValence && cv[i].nCharge
        && cv[i].nCharge === -cv[i + 1].nCharge)) len += 1;
  }
  if (!len || len > 4) throw new Error("inchi-restore: charge states");
  if (len + 1 === nSel && nSel === 4) { len -= 1; nSel -= 1; arr[len] = 0; }
  if (len === 1 && arr[0] === (P_ | M_)
      && cv[0].nValence + 1 > BOND_TRIPLE + BOND_DOUBLE * (numBonds - 1) + numH) {
    arr[len] = N_; len += 1;
    cv[nSel] = { nValence: cv[nSel - 1].nValence, nCharge: 0, nValenceOrderingNumber: 0 };
  }
  for (;;) {
    const b = bits(arr[0], arr[1], arr[2], arr[3]);
    const j = CN_LIST.findIndex((c) => c.bits === b);
    if (j >= 0) {
      va.cnListIndex = j + 1;
      va.cInitCharge = CN_LIST[j].charge;
      const free = cv[0].nValence - curFixed;
      if (free < 0) throw new Error("inchi-restore: free valence");
      va.cInitFreeValences = free;
      return 1;
    }
    if (len > 1 && len + 1 === nSel) { len -= 1; arr[len] = 0; continue; }
    if (nSel === 4) { len -= 1; arr[len] = 0; nSel -= 1; continue; }
    throw new Error("inchi-restore: no ChargeStruct");
  }
}

/** The vertex/edge store the search runs on (inchi-bns.js reads these fields). */
function newVertex(net, type = 0) {
  net.vertices.push({ cap: 0, flow: 0, cap0: 0, flow0: 0, type, edges: [] });
  return net.vertices.length - 1;
}
function connect(net, a, b, cap, flow, forbidden = 0) {
  const e = net.edges.length;
  net.edges.push({ n1: Math.min(a, b), n12: a ^ b, cap, flow, cap0: cap, flow0: flow, forbidden });
  net.vertices[a].edges.push(e);
  net.vertices[b].edges.push(e);
  return e;
}
const addStCapFlow = (v, cap, flow) => { v.cap += cap; v.flow += flow; v.cap0 = v.cap; v.flow0 = v.flow; };
function addEdgeFlow(net, edgeCap, edgeFlow, e, src, dst) {
  const ed = net.edges[e];
  ed.cap += edgeCap; ed.flow += edgeFlow; ed.cap0 = ed.cap; ed.flow0 = ed.flow;
  const d = net.vertices[dst];
  d.cap += edgeCap; d.cap0 = d.cap; d.flow += edgeFlow; d.flow0 = d.flow;
  const s = net.vertices[src];
  s.flow += edgeFlow; s.flow0 = s.flow;
}

// TCGR_TYPE
const TCG = { Plus0: 0, Minus0: 2, Plus_C0: 4, Minus_C0: 6, Plus_M0: 8, Minus_M0: 10,
  MeFlower0: 12, MeFlower1: 13, MeFlower2: 14, MeFlower3: 15, Plus: 16, Minus: 17 };

/**
 * RestoreAtomMakeBNS's network for one component: GetAtomRestoreInfo,
 * nCountBnsSizes, nAddSuperCGroups, AllocateAndInitTCGBnStruct,
 * AddTGroups2TCGBnStruct and AddCGroups2TCGBnStruct.
 */
export function buildRestoreNetwork(at, groups, totalCharge, mobileH = true) {
  const n = at.length;
  const pVA = at.map((a) => {
    const [t, row] = spElementType(a.z);
    return { cNumValenceElectrons: t - 1, cPeriodicRowNumber: row, cPeriodicNumber: a.z,
      cMetal: isMetal(a.z) ? 1 : 0, cMinRingSize: 0, cInitFreeValences: 0, cnListIndex: 0,
      cInitCharge: 0, cNumBondsToMetal: 0, nCMinusGroupEdge: 0, nCPlusGroupEdge: 0,
      nTautGroupEdge: 0, cInitFlowToMetal: 0, cInitValenceToMetal: 0, cInitOrigValenceToMetal: 0 };
  });
  for (let i = 0; i < n; i += 1) {
    if (pVA[i].cMetal && (at[i].pParity || at[i].sbCount)) pVA[i].cMetal = 0;   // bStereoRemovesMetalFlag = 0: no
    if (at[i].valence === 2 && !at[i].numH) pVA[i].cMinRingSize = minRingThroughBond(at, i, 0, 99);
  }
  if (pVA.some((v, i) => v.cMetal && at[i].valence)) {
    throw new Error("inchi-restore: a metal bonded in a molecule is not ported");
  }
  let chargeOnAtoms = 0;
  let moreMetals = false;
  for (let i = 0; i < n; i += 1) {
    pVA[i].cInitFreeValences = 0;
    const r = getAtomRestoreInfo(at, i, pVA, mobileH);
    if (r === TREAT_ATOM_AS_METAL && !pVA[i].cMetal) moreMetals = true;
    chargeOnAtoms += pVA[i].cInitCharge;
  }
  if (moreMetals) throw new Error("inchi-restore: an atom the library treats as a metal is not ported");

  // ---- nCountBnsSizes
  const pTCG = [];
  const register = (type, ord, vcap, vflow, ecap, eflow, nEdges) => {
    let i = pTCG.findIndex((g) => g.type === type && g.ordNum === ord);
    let created = 0;
    if (i < 0) {
      pTCG.push({ type, ordNum: ord, numEdges: 0, stCap: 0, stFlow: 0, edgesCap: 0, edgesFlow: 0,
        vertex: -1, forwardEdge: -1, backwardEdge: -1, tgNumH: 0, tgNumMinus: 0 });
      i = pTCG.length - 1;
      created = i + 1;
    }
    const g = pTCG[i];
    g.numEdges += nEdges; g.stCap += vcap; g.stFlow += vflow; g.edgesCap += ecap; g.edgesFlow += eflow;
    return created;
  };
  let tgroupCharge = 0;
  groups.forEach((g, i) => {
    const r = register(VT_TGROUP, i + 1, g.hydrogens + g.minus, 0, 0, 0, g.endpoints.length);
    tgroupCharge -= g.minus;
    if (r > 0) { pTCG[r - 1].tgNumH = g.hydrogens; pTCG[r - 1].tgNumMinus = g.minus; }
  });
  for (let i = 0; i < n; i += 1) {
    if (pVA[i].cnListIndex) {
      const cn = CN_LIST[pVA[i].cnListIndex - 1];
      if (cn.bits === -1) continue;
      for (const v of cn.pCN) {
        for (const e of v.e) {
          const nt = cn.pCN[e.neigh - 1].type;
          if (isCGroup(nt)) {
            if (register(nt, 0, 0, 0, e.cap, e.flow, 1) > 0) register(nt, 0, 0, 0, 0, 0, 1);
          }
          if (isCGroup(v.type)) {
            if (register(v.type, 0, 0, 0, e.cap, e.flow, 1) > 0) register(v.type, 0, 0, 0, 0, 0, 1);
          }
        }
        if (v.type & VT_ATOM) continue;
        if (isChrgStruct(v.type)) continue;
        if (!isCGroup(v.type)) throw new Error("inchi-restore: ChargeStruct vertex");
        register(v.type, 0, v.cap, v.flow, 0, 0, 0);
      }
    }
    if (at[i].endpoint) {
      register(VT_TGROUP, at[i].endpoint, 0, 0, tautEndpointEdgeCap(at, pVA, i), 0, 0);
    }
  }
  const numTGroups = groups.length;

  // ---- nAddSuperCGroups
  const nGroup = new Array(18).fill(-1);
  pTCG.forEach((g, i) => {
    if (g.type & VT_TGROUP) return;
    const k = { [VT_C_POS]: TCG.Plus0, [VT_C_NEG]: TCG.Minus0, [VT_C_POS_C]: TCG.Plus_C0,
      [VT_C_NEG_C]: TCG.Minus_C0, [VT_C_POS_M]: TCG.Plus_M0, [VT_C_NEG_M]: TCG.Minus_M0 }[g.type];
    if (k === undefined) throw new Error("inchi-restore: group type");
    nGroup[k] = i;
  });
  if ([TCG.Plus0, TCG.Plus_C0, TCG.Plus_M0].some((k) => nGroup[k] >= 0)) {
    nGroup[TCG.Plus] = register(VT_C_POS_ALL, 0, 0, 0, 0, 0, 1) - 1;
  }
  if ([TCG.Minus0, TCG.Minus_C0, TCG.Minus_M0].some((k) => nGroup[k] >= 0)) {
    nGroup[TCG.Minus] = register(VT_C_NEG_ALL, 0, 0, 0, 0, 0, 1) - 1;
  }

  // ---- AllocateAndInitTCGBnStruct: atoms and bonds
  const net = { vertices: [], edges: [] };
  for (let i = 0; i < n; i += 1) {
    const v = newVertex(net, VT_ATOM);
    net.vertices[v].cap = net.vertices[v].cap0 = (at[i].chemBondsValence - at[i].valence)
      + pVA[i].cInitFreeValences;
  }
  const bondEdge = at.map((a) => new Array(a.valence).fill(-1));
  for (let i = 0; i < n; i += 1) {
    let stFlow = 0;
    for (let j = 0; j < at[i].valence; j += 1) {
      const nb = at[i].neighbor[j];
      if (at[i].bondType[j] !== BOND_SINGLE && at[i].bondType[j] !== BOND_DOUBLE
          && at[i].bondType[j] !== BOND_TRIPLE) {
        at[i].bondType[j] = BOND_SINGLE;
      }
      if (nb > i) {
        const k = at[nb].neighbor.indexOf(i);
        const flow = at[i].bondType[j] - 1;
        let forbidden = 0;
        if (at[i].bondType[j] === BOND_DOUBLE && at[i].sbOrd.includes(j)) forbidden = EDGE_FORBIDDEN_MASK;
        const e = net.edges.length;
        net.edges.push({ n1: i, n12: i ^ nb, cap: 2, flow, cap0: 2, flow0: flow, forbidden });
        bondEdge[i][j] = e;
        bondEdge[nb][k] = e;
        stFlow += flow;
      } else {
        stFlow += net.edges[bondEdge[i][j]].flow;
      }
    }
    net.vertices[i].edges = bondEdge[i].slice();
    net.vertices[i].flow = net.vertices[i].flow0 = stFlow;
  }

  // ---- AddTGroups2TCGBnStruct
  const tVertex = [];
  pTCG.forEach((g, i) => {
    if (!(g.type & VT_TGROUP)) return;
    const v = newVertex(net, g.type);
    net.vertices[v].cap = net.vertices[v].cap0 = g.stCap;
    g.vertex = v;
    tVertex[g.ordNum] = v;
    void i;
  });
  for (let i = 0; i < n; i += 1) {
    if (!at[i].endpoint) continue;
    const vt = tVertex[at[i].endpoint];
    const ve = net.vertices[i];
    ve.type |= VT_ENDPOINT;
    let cap = ve.cap - ve.flow;
    cap = Math.max(Math.min(cap, 2), 0);
    connect(net, i, vt, cap, 0);
    pVA[i].nTautGroupEdge = net.edges.length;
  }

  // ---- AddCGroups2TCGBnStruct
  const fstCgGroup = numTGroups;
  const numCg = pTCG.length - numTGroups;
  let addedCharge = 0;
  if (numCg > 0) {
    const fstCgVertex = net.vertices.length;
    for (let i = 0; i < numCg; i += 1) {
      const g = pTCG[i + fstCgGroup];
      const v = newVertex(net, g.type);
      addStCapFlow(net.vertices[v], g.stCap, g.stFlow);
      g.vertex = v;
    }
    const cgVertexOfType = (type) => {
      for (let j = 0; j < numCg; j += 1) {
        if (net.vertices[fstCgVertex + j].type === type) return fstCgVertex + j;
      }
      return -1;
    };
    for (let c = 0; c < n; c += 1) {
      if (!pVA[c].cnListIndex) continue;
      const cn = CN_LIST[pVA[c].cnListIndex - 1];
      if (cn.bits === -1) throw new Error("inchi-restore: metal ChargeStruct");
      const base = net.vertices.length - 1;
      const vOf = new Array(cn.len).fill(-1);
      for (let i1 = 0; i1 < cn.len; i1 += 1) {
        const t = cn.pCN[i1];
        if (!isChrgStruct(t.type)) continue;
        while (net.vertices.length <= base + i1) newVertex(net, 0);
        const v = base + i1;
        net.vertices[v].type = t.type;
        addStCapFlow(net.vertices[v], t.cap, t.flow);
        vOf[i1] = v;
      }
      for (let i1 = 0; i1 < cn.len; i1 += 1) {
        const t1 = cn.pCN[i1];
        let pv1 = -1;
        if (t1.type & VT_ATOM) {
          pv1 = c;
          addStCapFlow(net.vertices[c], t1.cap, t1.flow);
        } else if (isCGroup(t1.type)) pv1 = cgVertexOfType(t1.type);
        else if (isChrgStruct(t1.type)) pv1 = vOf[i1];
        if (pv1 < 0) throw new Error("inchi-restore: ChargeStruct vertex");
        for (const e of t1.e) {
          const t2 = cn.pCN[e.neigh - 1];
          let pv2 = -1;
          if (t2.type & VT_ATOM) {
            pv2 = c;
            addStCapFlow(net.vertices[c], t2.cap, t2.flow);
          } else if (isCGroup(t2.type)) pv2 = cgVertexOfType(t2.type);
          else if (isChrgStruct(t2.type)) pv2 = vOf[e.neigh - 1];
          if (pv2 < 0 || pv1 === pv2) throw new Error("inchi-restore: ChargeStruct edge");
          const ie = connect(net, pv1, pv2, e.cap, e.flow, e.forbidden ? EDGE_FORBIDDEN_MASK : 0);
          const type = isCGroup(net.vertices[pv1].type) ? net.vertices[pv1].type
            : isCGroup(net.vertices[pv2].type) ? net.vertices[pv2].type : 0;
          if (type) {
            if (type & VT_C_NEGATIVE) pVA[c].nCMinusGroupEdge = ie + 1;
            else pVA[c].nCPlusGroupEdge = ie + 1;
          }
        }
      }
    }
    for (let c = 0; c < n; c += 1) {
      const pv1 = net.vertices[c];
      for (let k = 0; k < pv1.edges.length; k += 1) {
        const edge = net.edges[pv1.edges[k]];
        const nb = edge.n12 ^ c;
        if (nb > c || !(net.vertices[nb].type & VT_ATOM)) continue;
        const max = Math.min(pv1.cap, net.vertices[nb].cap, 2);
        if (at[c].bondType[k] === BOND_SINGLE) { edge.cap = max; edge.cap0 = max; }
      }
    }
    // ConnectSuperCGroup(TCG_Plus), (TCG_Minus), then the (+)/(-) connector
    const superConnect = (superK, addKs) => {
      let i1 = -1;
      let fst = 0;
      if (superK >= 0) {
        i1 = nGroup[superK];
        if (i1 < 0) return 0;
      } else fst = 1;
      const iX = [i1];
      for (const k of addKs) {
        const ixx = nGroup[k];
        if (ixx >= 0 && ixx !== i1) iX.push(ixx);
      }
      const numGroups = iX.length - 1;
      if (numGroups < 1) return 0;
      const pv0 = newVertex(net, VT_YVCONNECTOR);
      const e0X = [];
      for (let i = fst; i <= numGroups; i += 1) {
        const e = connect(net, pv0, pTCG[iX[i]].vertex, 0, 0);
        e0X[i] = e;
        if (i) pTCG[iX[i]].forwardEdge = e; else pTCG[iX[i]].backwardEdge = e;
      }
      for (let i = 1; i <= numGroups; i += 1) {
        const g = pTCG[iX[i]];
        const nDelta = g.stCap - g.edgesCap;
        addEdgeFlow(net, g.edgesCap + nDelta, g.edgesCap - g.edgesFlow, e0X[i], g.vertex, pv0);
      }
      const v0 = net.vertices[pv0];
      if (fst === 0) {
        const edgeCap = v0.cap;
        const edgeFlow = v0.cap - v0.flow;
        addEdgeFlow(net, edgeCap, edgeFlow, e0X[0], pv0, pTCG[iX[0]].vertex);
        const g = pTCG[iX[0]];
        g.edgesCap += edgeCap; g.edgesFlow += edgeFlow; g.stCap += edgeCap; g.stFlow += edgeFlow;
      } else {
        v0.cap += v0.flow - v0.cap;
        v0.cap0 = v0.cap;
      }
      return numGroups;
    };
    superConnect(TCG.Plus, [TCG.Plus0, TCG.Plus_C0, TCG.Plus_M0]);
    superConnect(TCG.Minus, [TCG.Minus0, TCG.Minus_C0, TCG.Minus_M0]);
    const ret3 = superConnect(-1, [TCG.Plus, TCG.Minus]);
    const cgCharge = totalCharge - (-tgroupCharge === 0 ? 0 : tgroupCharge) - chargeOnAtoms;
    if (ret3 > 0) {
      const nPM = net.vertices.length - 1;
      const vPM = net.vertices[nPM];
      const hasP = nGroup[TCG.Plus] >= 0;
      const hasM = nGroup[TCG.Minus] >= 0;
      let ePlus = -1;
      let eMinus = -1;
      if (vPM.edges.length === 2 && hasP && hasM) { ePlus = vPM.edges[0]; eMinus = vPM.edges[1]; }
      else if (vPM.edges.length === 1 && hasP + hasM === 1) {
        if (hasP) ePlus = vPM.edges[0]; else eMinus = vPM.edges[0];
      } else if (hasP || hasM) throw new Error("inchi-restore: charge connector");
      const e = ePlus >= 0 ? ePlus : eMinus;
      const vv = e >= 0 ? net.edges[e].n12 ^ nPM : -1;
      if (vv >= 0 && e >= 0) {
        if (cgCharge > 0) { vPM.cap += cgCharge; vPM.cap0 = vPM.cap; }
        if (cgCharge < 0) {
          net.vertices[vv].cap -= cgCharge;
          net.vertices[vv].cap0 = net.vertices[vv].cap;
          const ed = net.edges[e];
          if (ed.cap - ed.flow + cgCharge < 0) ed.cap = ed.flow - cgCharge;
        }
        addedCharge = cgCharge;
      }
      net.edgePlus = ePlus;
      net.edgeMinus = eMinus;
    }
  }
  return { net, pVA, pTCG, nGroup, numTGroups, addedCharge, chargeOnAtoms, tgroupCharge };
}

/** nTautEndpointEdgeCap. */
function tautEndpointEdgeCap(at, pVA, i) {
  let cap = pVA[i].cInitFreeValences;
  if (pVA[i].cnListIndex > 0) {
    const pCN = CN_LIST[pVA[i].cnListIndex - 1].pCN;
    cap += pCN[0].cap - pCN[0].flow;
  }
  let excess = 0;
  for (const k of at[i].sbOrd) {
    if (at[i].bondType[k] < BOND_TRIPLE) excess += at[i].bondType[k] - BOND_SINGLE;
  }
  const bv = (at[i].chemBondsValence - at[i].valence) - excess;
  if (bv < 0) throw new Error("inchi-restore: endpoint cap");
  return cap + bv;
}

/** The smallest ring through bond `ord` of atom `a` (is_bond_in_Nmax_memb_ring), 0 if none. */
function minRingThroughBond(at, a, ord, max) {
  const b = at[a].neighbor[ord];
  const dist = new Map([[b, 1]]);
  const queue = [b];
  for (let q = 0; q < queue.length; q += 1) {
    const u = queue[q];
    if (dist.get(u) >= max) break;
    for (const w of at[u].neighbor) {
      if (u === b && w === a) continue;
      if (w === a) return dist.get(u) + 1;
      if (!dist.has(w)) { dist.set(w, dist.get(u) + 1); queue.push(w); }
    }
  }
  return 0;
}

/** Edge indices of a vertex that `forbid` marks, as ForbidCarbonChargeEdges & co. return. */
function forbidEdges(net, list, mask) {
  const out = [];
  for (const e of list) {
    if (e >= 0 && !(net.edges[e].forbidden & mask)) { net.edges[e].forbidden |= mask; out.push(e); }
  }
  return out;
}
const unforbid = (net, list, mask) => { for (const e of list) net.edges[e].forbidden &= ~mask; };

/** RunBnsRestoreOnce. */
export function runBnsRestoreOnce(net) {
  let total = 0;
  for (;;) {
    let delta = 0;
    for (let pass = 0; pass < MAX_ALTP; pass += 1) {
      const d = balancedNetworkSearch(net, true);
      if (d > 0) delta += d; else break;
    }
    total += delta;
    if (delta <= 0) break;
  }
  return total;
}

/**
 * The atoms of one parsed InChI component as RestoreAtomConnectionsSetStereo
 * and SetStereoBondTypesFrom0DStereo leave them: neighbours in canonical
 * order, every bond single except the isolated stereo double bonds, the
 * fixed hydrogens, the mobile groups' endpoints.
 */
export function atomsFromComponent(comp) {
  const n = comp.atoms.length;
  const at = comp.atoms.map((symbol, i) => ({
    z: elementNumber(symbol), symbol, valence: 0, neighbor: [], bondType: [],
    chemBondsValence: 0, numH: comp.fixedH[i], endpoint: 0, sbOrd: [], sbCount: 0,
    pParity: 0, charge: 0, radical: 0,
  }));
  const pairs = comp.bonds.map(([a, b]) => (a < b ? [a, b] : [b, a]));
  pairs.sort((x, y) => x[1] - y[1] || x[0] - y[0]);
  for (const [a, b] of pairs) { at[b].neighbor.push(a); at[a].neighbor.push(b); }
  for (const a of at) {
    a.neighbor.sort((x, y) => x - y);
    a.valence = a.neighbor.length;
    a.bondType = new Array(a.valence).fill(BOND_SINGLE);
    a.chemBondsValence = a.valence;
  }
  comp.groups.forEach((g, gi) => { for (const e of g.endpoints) at[e].endpoint = gi + 1; });
  // stereo double bonds (/b): mark both ends, then set the bond types
  for (const sb of comp.stereoBonds ?? []) {
    const path = cumulenePath(at, sb.a, sb.b);
    if (!path) continue;
    at[sb.a].sbCount += 1;
    at[sb.b].sbCount += 1;
    at[sb.a].sbOrd.push(at[sb.a].neighbor.indexOf(path[1]));
    at[sb.b].sbOrd.push(at[sb.b].neighbor.indexOf(path[path.length - 2]));
    const type = path.length === 2 ? BOND_STEREO : BOND_DOUBLE;
    for (let j = 1; j < path.length; j += 1) setBondType(at, path[j - 1], path[j], type);
  }
  if ((comp.stereoBonds ?? []).length) {
    for (let i = 0; i < n; i += 1) {
      const st = at[i].bondType.filter((t) => t === BOND_STEREO).length;
      const al = at[i].bondType.filter((t) => t === BOND_ALTERN).length;
      if (st + al > 1 && st) {
        for (let j = 0; j < at[i].valence; j += 1) {
          if (at[i].bondType[j] === BOND_STEREO) setBondType(at, i, at[i].neighbor[j], BOND_ALTERN);
        }
      }
    }
    for (let i = 0; i < n; i += 1) {
      const st = at[i].bondType.filter((t) => t === BOND_STEREO).length;
      const al = at[i].bondType.filter((t) => t === BOND_ALTERN).length;
      if (!st && al) at[i].chemBondsValence += 1;
      else if (st === 1) {
        for (let j = 0; j < at[i].valence; j += 1) {
          if (at[i].bondType[j] === BOND_STEREO) {
            const nb = at[i].neighbor[j];
            setBondType(at, i, nb, BOND_DOUBLE, false);
            at[i].chemBondsValence += 1;
            at[nb].chemBondsValence += 1;
          }
        }
      } else if (st + al) throw new Error("inchi-restore: stereo bond types");
    }
  }
  return at;
}

/** set_bond_type: a DOUBLE set directly adds to both chem_bonds_valence. */
function setBondType(at, a, b, type, adjust = true) {
  const ia = at[a].neighbor.indexOf(b);
  const ib = at[b].neighbor.indexOf(a);
  if (adjust && type === BOND_DOUBLE) {
    at[a].chemBondsValence += BOND_DOUBLE - at[a].bondType[ia];
    at[b].chemBondsValence += BOND_DOUBLE - at[b].bondType[ib];
  }
  at[a].bondType[ia] = type;
  at[b].bondType[ib] = type;
}

/** The atoms from a to b through a cumulene's middle atoms (a, b adjacent for a plain double bond). */
function cumulenePath(at, a, b) {
  if (at[a].neighbor.includes(b)) return [a, b];
  for (const first of at[a].neighbor) {
    const path = [a, first];
    let prev = a;
    let cur = first;
    while (at[cur].valence === 2 && !at[cur].numH && !at[cur].endpoint && path.length < 22) {
      const next = at[cur].neighbor[0] === prev ? at[cur].neighbor[1] : at[cur].neighbor[0];
      path.push(next);
      if (next === b) return path;
      prev = cur;
      cur = next;
    }
  }
  return null;
}

/** RunBnsRestore1's first part: the forbidden-edge passes, then the search proper. */
export function restoreBonds(built, at) {
  const { net, pVA, pTCG, nGroup } = built;
  const carbon = [];
  for (const k of [TCG.Plus_C0, TCG.Minus_C0]) {
    const g = nGroup[k];
    if (g >= 0) carbon.push(pTCG[g].forwardEdge);
  }
  const carbonEdges = forbidEdges(net, carbon, EDGE_FORBIDDEN_TEMP);
  for (const ring of [6, 8]) {
    const list = [];
    at.forEach((a, i) => {
      if (a.valence === 2 && !a.numH && !a.endpoint && pVA[i].cNumValenceElectrons === 5
          && pVA[i].cPeriodicRowNumber === 1 && pVA[i].nCPlusGroupEdge > 0
          && pVA[i].cnListIndex > 0 && CN_LIST[pVA[i].cnListIndex - 1].bits === CN_BITS_MNP
          && pVA[i].cMinRingSize && pVA[i].cMinRingSize <= ring) list.push(pVA[i].nCPlusGroupEdge - 1);
    });
    const nplus = forbidEdges(net, list, EDGE_FORBIDDEN_TEMP);
    if (nplus.length) {
      runBnsRestoreOnce(net);
      unforbid(net, nplus, EDGE_FORBIDDEN_TEMP);
    }
  }
  if (carbonEdges.length) {
    runBnsRestoreOnce(net);
    unforbid(net, carbonEdges, EDGE_FORBIDDEN_TEMP);
  }
  runBnsRestoreOnce(net);
}

/** CopyBnsToAtom: bond orders, charges and the mobile groups' H and (-) onto the atoms. */
export function copyBnsToAtom(built, at, allowZeroBondOrder = true) {
  const { net, pVA, pTCG } = built;
  const n = at.length;
  for (let i = 0; i < n; i += 1) {
    const pv = net.vertices[i];
    let cbv = 0;
    for (let j = 0; j < at[i].valence; j += 1) {
      let order = net.edges[pv.edges[j]].flow + 1;
      if (!allowZeroBondOrder && !order) order = 1;
      cbv += order;
      at[i].bondType[j] = order;
    }
    at[i].chemBondsValence = cbv;
    at[i].charge = pVA[i].cInitCharge;
    if (pVA[i].nCMinusGroupEdge) at[i].charge -= net.edges[pVA[i].nCMinusGroupEdge - 1].flow;
    if (pVA[i].nCPlusGroupEdge) {
      const e = net.edges[pVA[i].nCPlusGroupEdge - 1];
      at[i].charge += e.cap - e.flow;
    }
    if (pv.cap > pv.flow) at[i].radical = 1 + (pv.cap - pv.flow);
  }
  for (let i = 0; i < built.numTGroups; i += 1) {
    const g = pTCG[i];
    let numH = g.tgNumH;
    let numMinus = g.tgNumMinus;
    const pv = net.vertices[g.vertex];
    // tg_RestoreFlags (TGRF_MINUS_FIRST = 1) and tg_set_Minus are set only by
    // FixMobileHRestoredStructure (inchi-fixmobh.js); without them the edges
    // are read backwards and no endpoint is chosen for a (-)
    const minusFirst = (g.restoreFlags ?? 0) & 1;
    let vMinus = -2;
    if ((g.setMinus ?? 0) > 0 && numMinus > 0) {
      vMinus = g.setMinus - 1;
      numMinus -= 1;
    }
    const m = pv.edges.length;
    for (let jj = 0; jj < m; jj += 1) {
      const j = minusFirst ? jj : m - 1 - jj;
      const e = net.edges[pv.edges[j]];
      const v1 = e.n1;
      let add = e.flow;
      if (v1 === vMinus) {
        if (add) { at[v1].charge = -1; add -= 1; } else numMinus += 1;
        vMinus = -2;
      }
      if (add > 0) {
        if (numMinus && !at[v1].charge && at[v1].valence === at[v1].chemBondsValence) {
          at[v1].charge -= 1;
          add -= 1;
          numMinus -= 1;
        }
        if (add > 0) { at[v1].numH += add; numH -= add; }
      }
      at[v1].endpoint = i + 1;
    }
  }
}
