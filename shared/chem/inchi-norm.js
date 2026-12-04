/**
 * The InChI library's structure normalisation, ported: everything between the
 * atoms RDKit's MolToInchi hands GetINCHI and the normalised component(s) its
 * canonicalisation reads - the input conversion (inchi_dll.c
 * ExtractOneStructure), the whole-structure preprocessing (runichi3.c
 * PreprocessOneStructure: strutil.c fix_odd_things, remove_ion_pairs, the
 * component split), and per component Create_INChI's tautomeric pass
 * (ichi_bns.c mark_alt_bonds_and_taut_groups with its (de)protonation behind
 * the /p layer, moveable positive charges, alternating-bond marking, and
 * ichitaut.c / ichiqueu.c's mobile-H groups, 'salt' tautomerism and
 * CountTautomerGroups). InChI 1.07.3 (MIT licence), the version RDKit
 * 2026.03.6 bundles.
 *
 * 🔴 THIS IS NOT THE InChI LIBRARY AND DOES NOT LOAD IT. The library and
 * RDKit are ORACLES here (docs/SMILES.md). Which (de)protonation is applied,
 * which hydrogens are mobile and which group an endpoint joins are all
 * decided by balanced network searches whose answers depend on the order in
 * which vertices, edges and neighbours are visited, so the code is ported
 * line for line, in the library's order: every neighbour list is built as
 * SetBondProperties builds it from RDKit's bond list, every qsort used here
 * has a total-order comparator, and the network (BN_STRUCT, with its
 * alternating-path records) is the library's, vertex for vertex. Branches the
 * standard options never reach (non-standard tautomer rules, radicals, salt
 * and metal disconnection, stereo bookkeeping) throw rather than guess.
 *
 * Checked against the library itself (an instrumented build that prints the
 * normalised sp_ATOM array and t-groups just before canonicalisation) and
 * against RDKit's InChI strings through their AuxInfo numbering.
 *
 * The C++ twin will be colabfold-cuda's cpp/featurise/inchi_order.h.
 */

// util.c ElData, in its own order (H, D, T, He, ...): [symbol, nAtMass (avg mw),
// nNormAtMass, nType (METAL 1, METAL2 3), bDoNotAddH, cValence[-2..+2][]].
const EL_DATA = [
  ["H",1,1,0,0,[[0],[0],[1],[0],[0]]], ["D",2,2,0,0,[[0],[0],[1],[0],[0]]], ["T",3,3,0,0,[[0],[0],[1],[0],[0]]], ["He",4,4,0,0,[[0],[0],[0],[0],[0]]],
  ["Li",7,7,1,0,[[0],[0],[1],[0],[0]]], ["Be",9,9,1,0,[[0],[0],[2],[1],[0]]], ["B",11,11,0,0,[[3],[4],[3],[2],[1]]], ["C",12,12,0,0,[[2],[3],[4],[3],[2]]],
  ["N",14,14,0,0,[[1],[2],[3,5],[4],[3]]], ["O",16,16,0,0,[[0],[1],[2],[3,5],[4]]], ["F",19,19,0,0,[[0],[0],[1],[2],[3,5]]], ["Ne",20,20,0,0,[[0],[0],[0],[0],[0]]],
  ["Na",23,23,1,0,[[0],[0],[1],[0],[0]]], ["Mg",24,24,1,0,[[0],[0],[2],[1],[0]]], ["Al",27,27,1,0,[[3,5],[4],[3],[2],[1]]], ["Si",28,28,0,0,[[2],[3,5],[4],[3],[2]]],
  ["P",31,31,0,0,[[1,3,5,7],[2,4,6],[3,5],[4],[3]]], ["S",32,32,0,0,[[0],[1,3,5,7],[2,4,6],[3,5],[4]]], ["Cl",35,35,0,0,[[0],[0],[1,3,5,7],[2,4,6],[3,5]]], ["Ar",40,40,0,0,[[0],[0],[0],[0],[0]]],
  ["K",39,39,1,0,[[0],[0],[1],[0],[0]]], ["Ca",40,40,1,0,[[0],[0],[2],[1],[0]]], ["Sc",45,45,1,1,[[0],[0],[3],[0],[0]]], ["Ti",48,48,1,1,[[0],[0],[3,4],[0],[0]]],
  ["V",51,51,1,1,[[0],[0],[2,3,4,5],[0],[0]]], ["Cr",52,52,1,1,[[0],[0],[2,3,6],[0],[0]]], ["Mn",55,55,3,1,[[0],[0],[2,3,4,6],[0],[0]]], ["Fe",56,56,3,1,[[0],[0],[2,3,4,6],[0],[0]]],
  ["Co",59,59,3,1,[[0],[0],[2,3],[0],[0]]], ["Ni",59,58,3,1,[[0],[0],[2,3],[0],[0]]], ["Cu",64,63,1,1,[[0],[0],[1,2],[0],[0]]], ["Zn",65,64,1,1,[[0],[0],[2],[0],[0]]],
  ["Ga",70,69,1,0,[[3,5],[4],[3],[0],[1]]], ["Ge",73,74,0,0,[[2,4,6],[3,5],[4],[3],[0]]], ["As",75,75,0,0,[[1,3,5,7],[2,4,6],[3,5],[4],[3]]], ["Se",79,80,0,0,[[0],[1,3,5,7],[2,4,6],[3,5],[4]]],
  ["Br",80,79,0,0,[[0],[0],[1,3,5,7],[2,4,6],[3,5]]], ["Kr",84,84,0,0,[[0],[0],[0],[0],[0]]], ["Rb",85,85,1,0,[[0],[0],[1],[0],[0]]], ["Sr",88,88,1,0,[[0],[0],[2],[1],[0]]],
  ["Y",89,89,1,1,[[0],[0],[3],[0],[0]]], ["Zr",91,90,1,1,[[0],[0],[4],[0],[0]]], ["Nb",93,93,1,1,[[0],[0],[3,5],[0],[0]]], ["Mo",96,98,1,1,[[0],[0],[3,4,5,6],[0],[0]]],
  ["Tc",98,98,1,1,[[0],[0],[7],[0],[0]]], ["Ru",101,102,1,1,[[0],[0],[2,3,4,6],[0],[0]]], ["Rh",103,103,1,1,[[0],[0],[2,3,4],[0],[0]]], ["Pd",106,106,1,1,[[0],[0],[2,4],[0],[0]]],
  ["Ag",108,107,1,1,[[0],[0],[1],[0],[0]]], ["Cd",112,114,1,1,[[0],[0],[2],[0],[0]]], ["In",115,115,1,0,[[3,5],[2,4],[3],[0],[1]]], ["Sn",119,120,3,0,[[2,4,6],[3,5],[2,4],[3],[0]]],
  ["Sb",122,121,1,0,[[1,3,5,7],[2,4,6],[3,5],[2,4],[3]]], ["Te",128,130,0,0,[[0],[1,3,5,7],[2,4,6],[3,5],[2,4]]], ["I",127,127,0,0,[[0],[0],[1,3,5,7],[2,4,6],[3,5]]], ["Xe",131,132,0,0,[[0],[0],[0],[0],[0]]],
  ["Cs",133,133,1,0,[[0],[0],[1],[0],[0]]], ["Ba",137,138,1,0,[[0],[0],[2],[1],[0]]], ["La",139,139,1,1,[[0],[0],[3],[0],[0]]], ["Ce",140,140,3,1,[[0],[0],[3,4],[0],[0]]],
  ["Pr",141,141,3,1,[[0],[0],[3,4],[0],[0]]], ["Nd",144,142,1,1,[[0],[0],[3],[0],[0]]], ["Pm",145,145,1,1,[[0],[0],[3],[0],[0]]], ["Sm",150,152,3,1,[[0],[0],[2,3],[0],[0]]],
  ["Eu",152,153,3,1,[[0],[0],[2,3],[0],[0]]], ["Gd",157,158,1,1,[[0],[0],[3],[0],[0]]], ["Tb",159,159,3,1,[[0],[0],[3,4],[0],[0]]], ["Dy",163,164,1,1,[[0],[0],[3],[0],[0]]],
  ["Ho",165,165,1,1,[[0],[0],[3],[0],[0]]], ["Er",167,166,1,1,[[0],[0],[3],[0],[0]]], ["Tm",169,169,3,1,[[0],[0],[2,3],[0],[0]]], ["Yb",173,174,3,1,[[0],[0],[2,3],[0],[0]]],
  ["Lu",175,175,1,1,[[0],[0],[3],[0],[0]]], ["Hf",178,180,1,1,[[0],[0],[4],[0],[0]]], ["Ta",181,181,1,1,[[0],[0],[5],[0],[0]]], ["W",184,184,3,1,[[0],[0],[3,4,5,6],[0],[0]]],
  ["Re",186,187,3,1,[[0],[0],[2,4,6,7],[0],[0]]], ["Os",190,192,3,1,[[0],[0],[2,3,4,6],[0],[0]]], ["Ir",192,193,3,1,[[0],[0],[2,3,4,6],[0],[0]]], ["Pt",195,195,3,1,[[0],[0],[2,4],[0],[0]]],
  ["Au",197,197,1,1,[[0],[0],[1,3],[0],[0]]], ["Hg",201,202,3,1,[[0],[0],[1,2],[0],[0]]], ["Tl",204,205,3,0,[[3,5],[2,4],[1,3],[0],[0]]], ["Pb",207,208,3,0,[[2,4,6],[3,5],[2,4],[3],[0]]],
  ["Bi",209,209,1,0,[[1,3,5,7],[2,4,6],[3,5],[2,4],[3]]], ["Po",209,209,3,0,[[0],[1,3,5,7],[2,4,6],[3,5],[2,4]]], ["At",210,210,0,0,[[0],[0],[1,3,5,7],[2,4,6],[3,5]]], ["Rn",222,222,0,0,[[0],[0],[0],[0],[0]]],
  ["Fr",223,223,1,0,[[0],[0],[1],[0],[0]]], ["Ra",226,226,1,0,[[0],[0],[2],[1],[0]]], ["Ac",227,227,1,1,[[0],[0],[3],[0],[0]]], ["Th",232,232,3,1,[[0],[0],[3,4],[0],[0]]],
  ["Pa",231,231,3,1,[[0],[0],[3,4,5],[0],[0]]], ["U",238,238,3,1,[[0],[0],[3,4,5,6],[0],[0]]], ["Np",237,237,3,1,[[0],[0],[3,4,5,6],[0],[0]]], ["Pu",244,244,3,1,[[0],[0],[3,4,5,6],[0],[0]]],
  ["Am",243,243,3,1,[[0],[0],[3,4,5,6],[0],[0]]], ["Cm",247,247,1,1,[[0],[0],[3],[0],[0]]], ["Bk",247,247,1,1,[[0],[0],[3,4],[0],[0]]], ["Cf",251,251,1,1,[[0],[0],[3],[0],[0]]],
  ["Es",252,252,1,1,[[0],[0],[3],[0],[0]]], ["Fm",257,257,1,1,[[0],[0],[3],[0],[0]]], ["Md",258,258,1,1,[[0],[0],[3],[0],[0]]], ["No",259,259,1,1,[[0],[0],[1],[0],[0]]],
  ["Lr",260,260,1,1,[[0],[0],[1],[0],[0]]], ["Rf",261,261,1,1,[[0],[0],[1],[0],[0]]], ["Db",270,270,1,1,[[0],[0],[1],[0],[0]]], ["Sg",269,269,1,1,[[0],[0],[1],[0],[0]]],
  ["Bh",270,270,1,1,[[0],[0],[1],[0],[0]]], ["Hs",270,270,1,1,[[0],[0],[1],[0],[0]]], ["Mt",278,278,1,1,[[0],[0],[1],[0],[0]]], ["Ds",281,281,1,1,[[0],[0],[1],[0],[0]]],
  ["Rg",281,281,1,1,[[0],[0],[1],[0],[0]]], ["Cn",285,285,1,1,[[0],[0],[1],[0],[0]]], ["Nh",278,278,1,1,[[0],[0],[1],[0],[0]]], ["Fl",289,289,1,1,[[0],[0],[1],[0],[0]]],
  ["Mc",289,289,1,1,[[0],[0],[1],[0],[0]]], ["Lv",293,293,1,1,[[0],[0],[1],[0],[0]]], ["Ts",297,297,1,1,[[0],[0],[1],[0],[0]]], ["Og",294,294,1,1,[[0],[0],[1],[0],[0]]],
  ["Zy",0,0,0,1,[[0],[0],[1],[0],[0]]], ["Zz",0,0,0,1,[[0],[0],[1],[0],[0]]], ["Zu",0,0,0,1,[[0],[0],[1],[0],[0]]], ["Zv",0,0,0,1,[[0],[0],[2],[0],[0]]],
  ["Zw",0,0,0,1,[[0],[0],[3],[0],[0]]], ["Zx",0,0,0,1,[[0],[0],[1,2],[0],[0]]],
];

// ---------------------------------------------------------------------------
// Constants (mode.h, incomdef.h, inpdef.h, extr_ct.h, ichi_bns.h, ichitaut.h)
// ---------------------------------------------------------------------------

const MAXVAL = 20;
const NUM_H_ISOTOPES = 3;
const ATW_H = 1;
const MIN_ATOM_CHARGE = -2;
const MAX_ATOM_CHARGE = 2;
const NEUTRAL_STATE = 2;
const MAX_NUM_VALENCES = 5;
const ISOTOPIC_SHIFT_FLAG = 10000;
const ISOTOPIC_SHIFT_MAX = 100;
const ERR_ELEM = 255;

const RADICAL_SINGLET = 1;
const RADICAL_DOUBLET = 2;
const RADICAL_TRIPLET = 3;

const EL_NUMBER_H = 1;
const EL_NUMBER_B = 5;
const EL_NUMBER_C = 6;
const EL_NUMBER_N = 7;
const EL_NUMBER_O = 8;
const EL_NUMBER_F = 9;
const EL_NUMBER_SI = 14;
const EL_NUMBER_P = 15;
const EL_NUMBER_S = 16;
const EL_NUMBER_CL = 17;
const EL_NUMBER_GE = 32;
const EL_NUMBER_AS = 33;
const EL_NUMBER_SE = 34;
const EL_NUMBER_BR = 35;
const EL_NUMBER_SB = 51;
const EL_NUMBER_TE = 52;
const EL_NUMBER_I = 53;
const EL_NUMBER_PO = 84;
const EL_NUMBER_AT = 85;

const BOND_TYPE_SINGLE = 1;
const BOND_TYPE_DOUBLE = 2;
const BOND_TYPE_TRIPLE = 3;
const BOND_TYPE_ALTERN = 4;
const BOND_SINGLE = 1;
const BOND_DOUBLE = 2;
const BOND_TRIPLE = 3;
const BOND_ALTERN = 4;
const BOND_ALT_123 = 5;
const BOND_ALT_13 = 6;
const BOND_ALT_23 = 7;
const BOND_TAUTOM = 8;
const BOND_ALT12NS = 9;
const BOND_TYPE_MASK = 0x0f;
const BOND_MARK_ALL = 0xf0;
const BOND_MARK_ALT12 = 0x10;
const BOND_MARK_ALT123 = 0x20;
const BOND_MARK_ALT13 = 0x30;
const BOND_MARK_ALT23 = 0x40;
const BOND_MARK_ALT12NS = 0x50;
const BOND_MARK_MASK = 0x70;

const IS_METAL = 3;

// TG_FLAG_* (mode.h)
const TG_FLAG_TEST_TAUT__ATOMS = 0x00000001;
const TG_FLAG_DISCONNECT_SALTS = 0x00000002;
const TG_FLAG_TEST_TAUT__SALTS = 0x00000004;
const TG_FLAG_MOVE_POS_CHARGES = 0x00000008;
const TG_FLAG_TEST_TAUT2_SALTS = 0x00000010;
const TG_FLAG_ALLOW_NO_NEGTV_O = 0x00000020;
const TG_FLAG_MERGE_TAUT_SALTS = 0x00000040;
const TG_FLAG_DISCONNECT_COORD = 0x00000080;
const TG_FLAG_RECONNECT_COORD = 0x00000100;
const TG_FLAG_CHECK_VALENCE_COORD = 0x00000200;
const TG_FLAG_VARIABLE_PROTONS = 0x00000800;
const TG_FLAG_HARD_ADD_REM_PROTONS = 0x00001000;
const TG_FLAG_KETO_ENOL_TAUT = 0x00080000;
const TG_FLAG_1_5_TAUT = 0x00100000;
const TG_FLAG_FIX_TERM_H_CHRG_BUG = 0x00400000;
const TG_FLAG_PT_22_00 = 0x00800000;
const TG_FLAG_PT_16_00 = 0x01000000;
const TG_FLAG_PT_06_00 = 0x02000000;
const TG_FLAG_PT_39_00 = 0x04000000;
const TG_FLAG_PT_13_00 = 0x08000000;
const TG_FLAG_PT_18_00 = 0x10000000;

const TG_FLAG_MOVE_HPLUS2NEUTR_DONE = 0x00000001;
const TG_FLAG_TEST_TAUT__ATOMS_DONE = 0x00000002;
const TG_FLAG_DISCONNECT_SALTS_DONE = 0x00000004;
const TG_FLAG_TEST_TAUT__SALTS_DONE = 0x00000008;
const TG_FLAG_MOVE_POS_CHARGES_DONE = 0x00000010;
const TG_FLAG_TEST_TAUT2_SALTS_DONE = 0x00000020;
const TG_FLAG_MERGE_TAUT_SALTS_DONE = 0x00000080;
const TG_FLAG_DISCONNECT_COORD_DONE = 0x00000100;
const TG_FLAG_FIX_ODD_THINGS_DONE = 0x00000800;
const TG_FLAG_TEST_TAUT3_SALTS_DONE = 0x00001000;
const TG_FLAG_FOUND_ISOTOPIC_H_DONE = 0x00004000;
const TG_FLAG_FOUND_ISOTOPIC_ATOM_DONE = 0x00008000;

// The standard InChI's flags, measured at Create_INChI's entry (0x65b8df):
// what GetINCHI with no options sets.
const STD_TAUT_FLAGS = 0x65b8df;

// ---------------------------------------------------------------------------
// util.c: the element table and its accessors
// ---------------------------------------------------------------------------

const nElDataLen = EL_DATA.length;

/** el_number_in_internal_ref_table */
function elNumberInInternalRefTable(elname) {
  for (let i = 0; i < nElDataLen; i += 1) if (EL_DATA[i][0] === elname) return i;
  return ERR_ELEM;
}

/** get_periodic_table_number */
function getPeriodicTableNumber(elname) {
  if (elname.length === 1) {
    switch (elname) {
      case "H": return EL_NUMBER_H;
      case "B": return EL_NUMBER_B;
      case "C": return EL_NUMBER_C;
      case "N": return EL_NUMBER_N;
      case "O": return EL_NUMBER_O;
      case "P": return EL_NUMBER_P;
      case "S": return EL_NUMBER_S;
      case "F": return EL_NUMBER_F;
      case "I": return EL_NUMBER_I;
      default: break;
    }
  }
  let num = elNumberInInternalRefTable(elname);
  if (num < ERR_ELEM) num = Math.max(1, num - 1);
  return num;
}

/** get_el_valence */
function getElValence(nPeriodicNum, charge, valNum) {
  if (charge < MIN_ATOM_CHARGE || charge > MAX_ATOM_CHARGE || valNum >= MAX_NUM_VALENCES) return 0;
  const row = EL_DATA[nPeriodicNum > 1 ? nPeriodicNum + 1 : 0][5][NEUTRAL_STATE + charge];
  return valNum < row.length ? row[valNum] : 0;
}

/** get_el_type */
function getElType(nPeriodicNum) { return EL_DATA[nPeriodicNum + 1][3]; }

/** is_el_a_metal */
function isElAMetal(nPeriodicNum) { return (EL_DATA[nPeriodicNum + 1][3] & IS_METAL) !== 0 ? 1 : 0; }

/** if_skip_add_H */
function ifSkipAddH(nPeriodicNum) { return EL_DATA[nPeriodicNum > 1 ? nPeriodicNum + 1 : 0][4]; }

/** get_atomic_mass_from_elnum */
function getAtomicMassFromElnum(nAtNum) {
  nAtNum -= 1;
  if (nAtNum > 0) nAtNum += 2;
  if (nAtNum >= 0 && nAtNum < nElDataLen) return EL_DATA[nAtNum][1];
  return 0;
}

/** get_endpoint_valence */
function getEndpointValence(el) {
  switch (el) {
    case EL_NUMBER_O: case EL_NUMBER_S: case EL_NUMBER_SE: case EL_NUMBER_TE: return 2;
    case EL_NUMBER_N: return 3;
    default: return 0;
  }
}

/** is_centerpoint_elem */
function isCenterpointElem(el) {
  switch (el) {
    case EL_NUMBER_C: case EL_NUMBER_N: case EL_NUMBER_P: case EL_NUMBER_S: case EL_NUMBER_I:
    case EL_NUMBER_AS: case EL_NUMBER_SB: case EL_NUMBER_SE: case EL_NUMBER_TE:
    case EL_NUMBER_CL: case EL_NUMBER_BR:
      return 1;
    default: return 0;
  }
}

/** is_centerpoint_elem_strict */
function isCenterpointElemStrict(el) {
  switch (el) {
    case EL_NUMBER_C: case EL_NUMBER_N: case EL_NUMBER_P: case EL_NUMBER_AS: case EL_NUMBER_SB:
      return 1;
    default: return 0;
  }
}

/** ion_el_group */
function ionElGroup(el) {
  switch (el) {
    case EL_NUMBER_C: return EL_NUMBER_C;
    case EL_NUMBER_N: case EL_NUMBER_P: case EL_NUMBER_AS: case EL_NUMBER_SB: return EL_NUMBER_N;
    case EL_NUMBER_O: case EL_NUMBER_S: case EL_NUMBER_SE: case EL_NUMBER_TE: return EL_NUMBER_O;
    default: return 0;
  }
}

// ---------------------------------------------------------------------------
// inp_ATOM (inpdef.h), as a plain object; `copyAtom` is the C struct copy
// ---------------------------------------------------------------------------

function newInpAtom() {
  return {
    elname: "", el_number: 0,
    neighbor: new Array(MAXVAL).fill(0),
    orig_at_number: 0, orig_compt_at_numb: 0,
    bond_stereo: new Array(MAXVAL).fill(0),
    bond_type: new Array(MAXVAL).fill(0),
    valence: 0, chem_bonds_valence: 0, num_H: 0,
    num_iso_H: [0, 0, 0], iso_atw_diff: 0, charge: 0, radical: 0,
    bAmbiguousStereo: 0, cFlags: 0, at_type: 0, component: 0, endpoint: 0, c_point: 0,
    sb_parity: [0, 0, 0],
    bCutVertex: 0, nRingSystem: 0, nNumAtInRingSystem: 0, nBlockSystem: 0,
  };
}

function copyAtom(dst, src) {
  dst.elname = src.elname; dst.el_number = src.el_number;
  for (let j = 0; j < MAXVAL; j += 1) {
    dst.neighbor[j] = src.neighbor[j];
    dst.bond_stereo[j] = src.bond_stereo[j];
    dst.bond_type[j] = src.bond_type[j];
  }
  dst.orig_at_number = src.orig_at_number; dst.orig_compt_at_numb = src.orig_compt_at_numb;
  dst.valence = src.valence; dst.chem_bonds_valence = src.chem_bonds_valence; dst.num_H = src.num_H;
  for (let j = 0; j < NUM_H_ISOTOPES; j += 1) dst.num_iso_H[j] = src.num_iso_H[j];
  dst.iso_atw_diff = src.iso_atw_diff; dst.charge = src.charge; dst.radical = src.radical;
  dst.bAmbiguousStereo = src.bAmbiguousStereo; dst.cFlags = src.cFlags; dst.at_type = src.at_type;
  dst.component = src.component; dst.endpoint = src.endpoint; dst.c_point = src.c_point;
  for (let j = 0; j < 3; j += 1) dst.sb_parity[j] = src.sb_parity[j];
  dst.bCutVertex = src.bCutVertex; dst.nRingSystem = src.nRingSystem;
  dst.nNumAtInRingSystem = src.nNumAtInRingSystem; dst.nBlockSystem = src.nBlockSystem;
  return dst;
}

function cloneAtom(src) { return copyAtom(newInpAtom(), src); }
function cloneAtoms(at, n = at.length) {
  const out = new Array(n);
  for (let i = 0; i < n; i += 1) out[i] = cloneAtom(at[i]);
  return out;
}

const NUM_ISO_H = (at, n) => at[n].num_iso_H[0] + at[n].num_iso_H[1] + at[n].num_iso_H[2];
const NUMH = (at, n) => at[n].num_H + NUM_ISO_H(at, n);

/** is_in_the_list: the index of `value` in list[0..len), or -1 */
function isInTheList(list, value, len) {
  for (let i = 0; i < len; i += 1) if (list[i] === value) return i;
  return -1;
}

/** num_of_H */
function numOfH(at, iat) {
  const a = at[iat];
  let numExplicitH = 0;
  for (let i = 0; i < a.valence; i += 1) {
    const n = a.neighbor[i];
    numExplicitH += (at[n].valence === 1 && at[n].el_number === EL_NUMBER_H) ? 1 : 0;
  }
  return numExplicitH + NUMH(at, iat);
}

/** nNoMetalNumBonds */
function nNoMetalNumBonds(at, atNo) {
  const a = at[atNo];
  const numH = NUMH(at, atNo);
  const std = getElValence(a.el_number, a.charge, 0);
  if (a.chem_bonds_valence + numH > std) {
    let valenceToMetal = 0;
    let numBondsToMetal = 0;
    for (let i = 0; i < a.valence; i += 1) {
      if (isElAMetal(at[a.neighbor[i]].el_number)) {
        if ((a.bond_type[i] & BOND_TYPE_MASK) >= BOND_TYPE_ALTERN) return a.valence;
        numBondsToMetal += 1;
        valenceToMetal += a.bond_type[i] & BOND_TYPE_MASK;
      }
    }
    if (a.chem_bonds_valence + numH - valenceToMetal === std) return a.valence - numBondsToMetal;
  } else if (a.charge === 1 && getEndpointValence(a.el_number) === 2 && a.chem_bonds_valence + numH === std) {
    let valenceToMetal = 0;
    let numBondsToMetal = 0;
    for (let i = 0; i < a.valence; i += 1) {
      if (isElAMetal(at[a.neighbor[i]].el_number)) {
        if ((a.bond_type[i] & BOND_TYPE_MASK) >= BOND_TYPE_ALTERN) return a.valence;
        numBondsToMetal += 1;
        valenceToMetal += a.bond_type[i] & BOND_TYPE_MASK;
      }
    }
    if (valenceToMetal === 1) return a.valence - numBondsToMetal;
  }
  return a.valence;
}

/** nNoMetalBondsValence */
function nNoMetalBondsValence(at, atNo) {
  const a = at[atNo];
  const numH = NUMH(at, atNo);
  const std = getElValence(a.el_number, a.charge, 0);
  if (a.chem_bonds_valence + numH > std) {
    let valenceToMetal = 0;
    for (let i = 0; i < a.valence; i += 1) {
      if (isElAMetal(at[a.neighbor[i]].el_number)) {
        if ((a.bond_type[i] & BOND_TYPE_MASK) >= BOND_TYPE_ALTERN) return a.valence;
        valenceToMetal += a.bond_type[i] & BOND_TYPE_MASK;
      }
    }
    if (a.chem_bonds_valence + numH - valenceToMetal === std) return a.chem_bonds_valence - valenceToMetal;
  } else if (a.charge === 1 && getEndpointValence(a.el_number) === 2 && a.chem_bonds_valence + numH === std) {
    let valenceToMetal = 0;
    for (let i = 0; i < a.valence; i += 1) {
      if (isElAMetal(at[a.neighbor[i]].el_number)) {
        if ((a.bond_type[i] & BOND_TYPE_MASK) >= BOND_TYPE_ALTERN) return a.valence;
        valenceToMetal += a.bond_type[i] & BOND_TYPE_MASK;
      }
    }
    if (valenceToMetal === 1) return a.chem_bonds_valence - valenceToMetal;
  }
  return a.chem_bonds_valence;
}

/** nNoMetalNeighIndex */
function nNoMetalNeighIndex(at, atNo) {
  const a = at[atNo];
  for (let i = 0; i < a.valence; i += 1) if (!isElAMetal(at[a.neighbor[i]].el_number)) return i;
  return -1;
}

/** nNoMetalOtherNeighIndex */
function nNoMetalOtherNeighIndex(at, atNo, curNeigh) {
  const a = at[atNo];
  for (let i = 0; i < a.valence; i += 1) {
    const neigh = a.neighbor[i];
    if (neigh !== curNeigh && !isElAMetal(at[neigh].el_number)) return i;
  }
  return -1;
}

/** nNoMetalOtherNeighIndex2 */
function nNoMetalOtherNeighIndex2(at, atNo, curNeigh, curNeigh2) {
  const a = at[atNo];
  for (let i = 0; i < a.valence; i += 1) {
    const neigh = a.neighbor[i];
    if (neigh !== curNeigh && neigh !== curNeigh2 && !isElAMetal(at[neigh].el_number)) return i;
  }
  return -1;
}

/** has_other_ion_neigh */
function hasOtherIonNeigh(at, iat, iatIonNeigh) {
  const charge = at[iatIonNeigh].charge;
  for (let i = 0; i < at[iat].valence; i += 1) {
    const neigh = at[iat].neighbor[i];
    if (neigh !== iatIonNeigh && at[neigh].charge === charge && ionElGroup(at[neigh].el_number)) return 1;
  }
  return 0;
}

/** get_num_H, for a non-aliased atom with no user valence (what the API path asks) */
function getNumH(elname, inpNumH, inpNumIsoH, charge, radical, chemBondsValence, bDoNotAddH) {
  let numH = 0;
  let elNumber;
  if (MIN_ATOM_CHARGE <= charge && MAX_ATOM_CHARGE >= charge
    && ERR_ELEM !== (elNumber = elNumberInInternalRefTable(elname))
    && !EL_DATA[elNumber][4] && !bDoNotAddH) {
    const vals = EL_DATA[elNumber][5][NEUTRAL_STATE + charge];
    const valAt = (i) => (i < vals.length ? vals[i] : 0);
    let val;
    if (radical && radical !== RADICAL_SINGLET) {
      if ((val = valAt(0))) {
        val -= (radical === RADICAL_DOUBLET) ? 1
          : (radical === RADICAL_SINGLET || radical === RADICAL_TRIPLET) ? 2 : val;
        numH = Math.max(0, val - chemBondsValence);
      }
    } else {
      let i = 0;
      for (; (val = valAt(i)) && val < chemBondsValence; i += 1);
      if (elNumber === elNumberInInternalRefTable("N") && !charge && !radical && val === 5) val = 3;
      else if (elNumber === elNumberInInternalRefTable("S") && !charge && !radical && val === 4 && chemBondsValence === 3) val = 3;
      numH = Math.max(0, val - chemBondsValence);
    }
    let numIsoH = 0;
    if (inpNumIsoH) for (let i = 0; i < NUM_H_ISOTOPES; i += 1) numIsoH += inpNumIsoH[i];
    if (numIsoH) {
      if (numH >= numIsoH) numH -= numIsoH;
      else numH = inpNumH;
    }
    if (inpNumH > numH) numH = inpNumH;
  } else {
    numH = inpNumH;
  }
  return numH;
}

// ---------------------------------------------------------------------------
// inchi_dll.c ExtractOneStructure: inchi_Atom (RDKit's hand-over) -> inp_ATOM
// ---------------------------------------------------------------------------

/**
 * The atoms RDKit's MolToInchi hands GetINCHI, turned into the library's
 * inp_ATOM array exactly as ExtractOneStructure does: every bond stored on
 * its lower-indexed atom (RDKit's bond order), the neighbour lists built by
 * SetBondProperties in that order, chem_bonds_valence, the isotopic shift,
 * and the implicit hydrogens of the atoms RDKit left to the library
 * (implicitH -1) from SetNumImplicitH.
 */
function extractStructure(mol) {
  const n = mol.atoms.length;
  const at = new Array(n);
  const ati = new Array(n);
  for (let i = 0; i < n; i += 1) {
    at[i] = newInpAtom();
    ati[i] = { neighbor: [], bond_type: [] };
  }
  for (const b of mol.bonds) {
    const lo = Math.min(b.a, b.b);
    const hi = Math.max(b.a, b.b);
    ati[lo].neighbor.push(hi);
    ati[lo].bond_type.push(b.order);
  }
  for (let a1 = 0; a1 < n; a1 += 1) {
    const src = mol.atoms[a1];
    at[a1].elname = src.symbol ?? elementSymbolOf(src.z);
    at[a1].charge = src.charge | 0;
    at[a1].radical = src.radical | 0;
    at[a1].orig_at_number = a1 + 1;
    for (let j = 0; j < ati[a1].neighbor.length; j += 1) {
      // SetBondProperties
      let cBondType;
      switch (ati[a1].bond_type[j]) {
        case 1: cBondType = BOND_TYPE_SINGLE; break;
        case 2: cBondType = BOND_TYPE_DOUBLE; break;
        case 3: cBondType = BOND_TYPE_TRIPLE; break;
        case 4: cBondType = BOND_TYPE_ALTERN; break;
        default: throw new Error("inchi-norm: unrecognized bond type (the library returns no InChI)");
      }
      const a2 = ati[a1].neighbor[j];
      if (a2 === a1 || a2 < 0 || a2 >= n) throw new Error("inchi-norm: bad bond");
      const p1 = isInTheList(at[a1].neighbor, a2, at[a1].valence);
      const p2 = isInTheList(at[a2].neighbor, a1, at[a2].valence);
      if (p1 >= 0 || p2 >= 0) throw new Error("inchi-norm: multiple bonds between two atoms");
      if (at[a1].valence >= MAXVAL || at[a2].valence >= MAXVAL) throw new Error("inchi-norm: too many bonds");
      const n1 = at[a1].valence++;
      const n2 = at[a2].valence++;
      at[a1].bond_type[n1] = at[a2].bond_type[n2] = cBondType;
      at[a1].neighbor[n1] = a2;
      at[a2].neighbor[n2] = a1;
      at[a1].bond_stereo[n1] = 0;
      at[a2].bond_stereo[n2] = 0;
    }
  }
  for (let a1 = 0; a1 < n; a1 += 1) {
    // SetAtomAndBondProperties
    const a = at[a1];
    let chemValence = 0;
    let numAltBonds = 0;
    for (let j = 0; j < a.valence; j += 1) {
      if (a.bond_type[j] <= BOND_TYPE_TRIPLE) chemValence += a.bond_type[j];
      else numAltBonds += 1;
    }
    if (numAltBonds) throw new Error("inchi-norm: alternating input bonds are not handed over by RDKit");
    a.chem_bonds_valence = chemValence;
    const n1 = getPeriodicTableNumber(a.elname);
    if (n1 === ERR_ELEM || !n1) throw new Error(`inchi-norm: unknown element ${a.elname}`);
    a.el_number = n1;
    const isoMass = mol.atoms[a1].isoMass ?? isotopicMassOf(mol.atoms[a1]);
    if (n1 === EL_NUMBER_H && !a.iso_atw_diff) {
      if (isoMass >= 1) {
        let d;
        if (ISOTOPIC_SHIFT_FLAG - ISOTOPIC_SHIFT_MAX <= isoMass && ISOTOPIC_SHIFT_FLAG + ISOTOPIC_SHIFT_MAX >= isoMass) {
          d = isoMass - ISOTOPIC_SHIFT_FLAG;
        } else {
          d = isoMass - getAtomicMassFromElnum(a.el_number);
        }
        if (d >= 0) d += 1;
        if (d >= 1 && (a.valence !== 1 || d <= NUM_H_ISOTOPES)) a.iso_atw_diff = d;
      }
    } else if (isoMass) {
      let d;
      if (ISOTOPIC_SHIFT_FLAG - ISOTOPIC_SHIFT_MAX <= isoMass && ISOTOPIC_SHIFT_FLAG + ISOTOPIC_SHIFT_MAX >= isoMass) {
        d = isoMass - ISOTOPIC_SHIFT_FLAG;
      } else {
        d = isoMass - getAtomicMassFromElnum(a.el_number);
      }
      if (d >= 0) d += 1;
      a.iso_atw_diff = d;
    }
    const nh = mol.atoms[a1].implicitH;
    if (nh === -1 || nh === undefined) a.at_type |= 2; // the library adds H
    else a.num_H = nh;
    a.num_iso_H[0] = a.num_iso_H[1] = a.num_iso_H[2] = 0;
  }
  // SetNumImplicitH: metals first, then non-metals
  for (let bNonMetal = 0; bNonMetal < 2; bNonMetal += 1) {
    for (let a1 = 0; a1 < n; a1 += 1) {
      if (bNonMetal !== isElAMetal(at[a1].el_number)) continue;
      at[a1].num_H = getNumH(at[a1].elname, at[a1].num_H, at[a1].num_iso_H, at[a1].charge,
        at[a1].radical, at[a1].chem_bonds_valence, !(at[a1].at_type & 2) ? 1 : 0);
      at[a1].at_type = 0;
    }
  }
  return at;
}

function elementSymbolOf(z) {
  // ElData order is H, D, T, He, Li, ...: Z = 1 is row 0, Z >= 2 is row Z + 1
  if (!(z >= 1 && z + 1 < nElDataLen) || ["Zy", "Zz", "Zu", "Zv", "Zw", "Zx"].includes(EL_DATA[z > 1 ? z + 1 : 0][0])) {
    throw new Error(`inchi-norm: unknown element ${z} (the library returns no InChI)`);
  }
  return EL_DATA[z > 1 ? z + 1 : 0][0];
}

// RDKit's average atomic weights rounded, where they differ from the
// library's own (superheavy elements only); everywhere else they agree.
const RDKIT_ROUNDED_WEIGHT = { 103: 262, 104: 267, 105: 268, 108: 269, 113: 284, 115: 288, 117: 292 };

/** RDKit's isotopic_mass: ISOTOPIC_SHIFT_FLAG + isotope - round(RDKit's average weight) */
function isotopicMassOf(atom) {
  if (!atom.isotope) return 0;
  const z = atom.z ?? getPeriodicTableNumber(atom.symbol);
  const w = RDKIT_ROUNDED_WEIGHT[z] ?? EL_DATA[z > 1 ? z + 1 : 0][1];
  return ISOTOPIC_SHIFT_FLAG + atom.isotope - w;
}

// ---------------------------------------------------------------------------
// strutil.c: whole-structure preprocessing (PreprocessOneStructure)
// ---------------------------------------------------------------------------

/** fix_non_uniform_drawn_oxoanions */
function fixNonUniformDrawnOxoanions(numAtoms, at, nc) {
  const dCl = 17, dBr = 35, dI = 53, dAt = 85, dO = 8, dS = 16, dSe = 34, dTe = 52;
  for (let i = 0; i < numAtoms; i += 1) {
    if (at[i].charge !== -1) continue;
    const enCenter = at[i].el_number;
    if (![dCl, dBr, dI, dAt].includes(enCenter)) {
      if ([dS, dSe, dTe].includes(enCenter)) {
        if (at[i].chem_bonds_valence < 7) continue;
      } else {
        continue;
      }
    }
    if (at[i].radical && at[i].radical !== RADICAL_SINGLET) continue;
    let kk = 0, jj = -1, minEn = 999, minIso = 999;
    for (let k = 0; k < at[i].valence; k += 1) {
      const j = at[i].neighbor[k];
      if (at[j].valence !== 1) continue;
      if (at[i].bond_type[k] !== BOND_TYPE_DOUBLE) continue;
      if (at[j].charge !== 0) continue;
      if (at[j].radical && at[j].radical !== RADICAL_SINGLET) continue;
      const enTerm = at[j].el_number;
      let ok;
      switch (enTerm) {
        case dO: ok = true; break;
        case dS: ok = (enCenter === dSe || enCenter === dAt || enCenter === dTe); break;
        case dSe: ok = (enCenter === dAt || enCenter === dTe); break;
        case dTe: ok = (enCenter === dAt); break;
        default: ok = false;
      }
      if (!ok) continue;
      if (enTerm < minEn) {
        minEn = enTerm; kk = k; jj = j;
        minIso = at[j].iso_atw_diff > 0 ? at[i].iso_atw_diff - 1 : at[i].iso_atw_diff;
        continue;
      } else if (enTerm === minEn) {
        const iso = at[j].iso_atw_diff > 0 ? at[i].iso_atw_diff - 1 : at[i].iso_atw_diff;
        if (iso < minIso) { minIso = iso; kk = k; jj = j; continue; }
      }
    }
    if (jj >= 0) {
      at[i].charge = 0;
      at[jj].charge = -1;
      at[i].bond_type[kk] = BOND_TYPE_SINGLE;
      at[jj].bond_type[0] = BOND_TYPE_SINGLE;
      at[i].bond_stereo[kk] = at[jj].bond_stereo[0] = 0;
      at[i].chem_bonds_valence -= 1;
      at[jj].chem_bonds_valence -= 1;
      nc.n += 1;
    }
  }
  return 0;
}

/** fix_non_uniform_drawn_amidiniums */
function fixNonUniformDrawnAmidiniums(numAtoms, at, nc) {
  const dN = 7;
  for (let i = 0; i < numAtoms; i += 1) {
    if (at[i].charge !== 1) continue;
    const enCenter = at[i].el_number;
    if (![EL_NUMBER_C, EL_NUMBER_S, EL_NUMBER_P].includes(enCenter)) continue;
    if (at[i].valence !== 3) continue;
    if (at[i].chem_bonds_valence !== 3) continue;
    if (at[i].radical && at[i].radical !== RADICAL_SINGLET) continue;
    let mismatch = 0, nuH = 0, nuN = 0, kk = 0, jj = -1;
    for (let k = 0; k < at[i].valence; k += 1) {
      const j = at[i].neighbor[k];
      if (at[j].charge !== 0) { mismatch = 1; break; }
      if (at[j].el_number === dN) {
        if (at[j].valence > 3 || at[j].chem_bonds_valence > 3) { mismatch = 1; break; }
        nuH += NUMH(at, j);
        nuN += 1;
        if (jj < 0) { jj = j; kk = k; }
      }
    }
    if (mismatch) continue;
    if (nuN !== 2) continue;
    if (nuH < 1) continue;
    if (jj >= 0) {
      at[i].charge = 0;
      at[jj].charge = 1;
      at[i].bond_type[kk] = BOND_TYPE_DOUBLE;
      let k1 = 0;
      for (; k1 < at[jj].valence && i !== at[jj].neighbor[k1]; k1 += 1);
      at[jj].bond_type[k1] = BOND_TYPE_DOUBLE;
      at[i].chem_bonds_valence += 1;
      at[jj].chem_bonds_valence += 1;
      nc.n += 1;
    }
  }
  return 0;
}

const EN_ODD = [EL_NUMBER_N, EL_NUMBER_P, EL_NUMBER_AS, EL_NUMBER_SB, EL_NUMBER_O, EL_NUMBER_S, EL_NUMBER_SE, EL_NUMBER_TE];
const FIRST_NEIGHB2 = 4;
const FIRST_CENTER2 = 5;

/** fix_odd_things */
function fixOddThings(numAtoms, at, bFixBug, bFixNonUniformDraw) {
  const nc = { n: 0 };
  let i2, k1, k2, c = -1;
  if (bFixNonUniformDraw) {
    fixNonUniformDrawnOxoanions(numAtoms, at, nc);
    fixNonUniformDrawnAmidiniums(numAtoms, at, nc);
  }
  for (let i1 = 0; i1 < numAtoms; i1 += 1) {
    if (at[i1].valence === 1 && Math.abs(at[i1].charge) === 1
      && (at[i1].radical === 0 || at[i1].radical === RADICAL_SINGLET)
      && at[i1].bond_type[0] === BOND_TYPE_SINGLE
      && at[i1].el_number === EL_NUMBER_H && at[i2 = at[i1].neighbor[0]].el_number !== EL_NUMBER_H
      && !NUMH(at, i1) && !NUMH(at, i2)) {
      at[i2].charge += at[i1].charge;
      at[i1].charge = 0;
    }
  }
  for (let i1 = 0; i1 < numAtoms; i1 += 1) {
    if (at[i1].charge !== 1
      || (at[i1].radical && at[i1].radical !== RADICAL_SINGLET)
      || at[i1].chem_bonds_valence === at[i1].valence
      || !EN_ODD.includes(at[i1].el_number)
      || getElValence(at[i1].el_number, at[i1].charge, 0) !== at[i1].chem_bonds_valence + NUMH(at, i1)) {
      continue;
    }
    if (at[i1].valence === 1 && at[i1].bond_type[0] === BOND_TYPE_DOUBLE) {
      c = at[i1].neighbor[0];
      for (k2 = 0; k2 < at[c].valence; k2 += 1) {
        i2 = at[c].neighbor[k2];
        if (at[i2].valence === 1 && at[i2].charge === -1
          && at[i2].el_number === at[i1].el_number
          && (at[i2].radical === 0 || at[i2].radical === RADICAL_SINGLET)
          && at[i2].bond_type[0] === BOND_TYPE_SINGLE
          && getElValence(at[i2].el_number, at[i2].charge, 0) === at[i2].chem_bonds_valence + NUMH(at, i2)) {
          for (k1 = 0; k1 < at[c].valence && i1 !== at[c].neighbor[k1]; k1 += 1);
          at[i1].charge = at[i2].charge = 0;
          at[i1].bond_type[0] = at[c].bond_type[k1] = BOND_TYPE_SINGLE;
          at[i1].chem_bonds_valence -= 1;
          at[i2].bond_type[0] = at[c].bond_type[k2] = BOND_TYPE_DOUBLE;
          at[i2].chem_bonds_valence += 1;
          nc.n += 1;
          break;
        }
      }
    } else {
      let ineigh, neigh, i1c, i2c, numHi1, numHi2;
      for (ineigh = 0, numHi1 = 0, i1c = -1; ineigh < at[i1].valence; ineigh += 1) {
        neigh = at[i1].neighbor[ineigh];
        if (at[neigh].el_number === EL_NUMBER_H) {
          if (at[neigh].chem_bonds_valence === 1 && (at[neigh].radical === 0 || at[neigh].radical === RADICAL_SINGLET)) {
            numHi1 += 1;
          } else {
            break;
          }
        } else if (at[i1].bond_type[ineigh] === BOND_TYPE_DOUBLE) {
          i1c = ineigh;
          c = neigh;
        }
      }
      if (i1c < 0 || numHi1 + 1 !== at[i1].valence) continue;
      for (k2 = 0; k2 < at[c].valence; k2 += 1) {
        i2 = at[c].neighbor[k2];
        if (at[i2].charge === -1 && at[i2].el_number === at[i1].el_number
          && (at[i2].radical === 0 || at[i2].radical === RADICAL_SINGLET)
          && getElValence(at[i2].el_number, at[i2].charge, 0) === at[i2].chem_bonds_valence + NUMH(at, i2)) {
          for (ineigh = 0, numHi2 = 0, i2c = -1; ineigh < at[i2].valence; ineigh += 1) {
            neigh = at[i2].neighbor[ineigh];
            if (at[neigh].el_number === EL_NUMBER_H) {
              if (at[neigh].chem_bonds_valence === 1 && (at[neigh].radical === 0 || at[neigh].radical === RADICAL_SINGLET)) {
                numHi2 += 1;
              } else {
                break;
              }
            } else if (c === neigh && at[i2].bond_type[ineigh] === BOND_TYPE_SINGLE) {
              i2c = ineigh;
            } else {
              break;
            }
          }
          if (numHi2 + (i2c >= 0 ? 1 : 0) !== at[i2].valence) continue;
          for (k1 = 0; k1 < at[c].valence && i1 !== at[c].neighbor[k1]; k1 += 1);
          at[i1].charge = at[i2].charge = 0;
          at[i1].bond_type[i1c] = at[c].bond_type[k1] = BOND_TYPE_SINGLE;
          at[i1].chem_bonds_valence -= 1;
          at[i2].bond_type[i2c] = at[c].bond_type[k2] = BOND_TYPE_DOUBLE;
          at[i2].chem_bonds_valence += 1;
          nc.n += 1;
          break;
        }
      }
    }
  }
  // X- >Y++ X-  ->  X= >Y X=  (Y = S, Se, Te)
  for (let i1 = 0; i1 < numAtoms; i1 += 1) {
    if (at[i1].valence === 1 && at[i1].charge === -1
      && (at[i1].radical === 0 || at[i1].radical === RADICAL_SINGLET)
      && !NUMH(at, i1) && at[i1].bond_type[0] === BOND_TYPE_SINGLE
      && EN_ODD.indexOf(at[i1].el_number, FIRST_NEIGHB2) >= 0) {
      let charge;
      c = at[i1].neighbor[0];
      if ((charge = 2) === at[c].charge && EN_ODD.indexOf(at[c].el_number, FIRST_CENTER2) >= 0
        && at[c].valence === 4
        && (at[c].radical === 0 || at[c].radical === RADICAL_SINGLET)
        && at[c].valence === at[c].chem_bonds_valence
        && !NUMH(at, c)) {
        // accept
      } else {
        continue;
      }
      for (k2 = 0; k2 < at[c].valence; k2 += 1) {
        i2 = at[c].neighbor[k2];
        if (i2 === i1) continue;
        if (at[i2].valence === 1 && at[i2].charge === -1
          && EN_ODD.indexOf(at[i2].el_number, FIRST_NEIGHB2) >= 0
          && (at[i2].radical === 0 || at[i2].radical === RADICAL_SINGLET)
          && !NUMH(at, i2) && at[i2].bond_type[0] === BOND_TYPE_SINGLE) {
          for (k1 = 0; k1 < at[c].valence && i1 !== at[c].neighbor[k1]; k1 += 1);
          for (let i = 0; i < charge; i += 1) {
            if (i === 0) {
              at[i1].charge += 1;
              at[i1].bond_type[0] = at[c].bond_type[k1] = BOND_TYPE_DOUBLE;
              at[i1].bond_stereo[0] = at[c].bond_stereo[k1] = 0;
              at[i1].chem_bonds_valence += 1;
              at[c].chem_bonds_valence += 1;
              if (bFixBug) at[c].charge -= 1;
              nc.n += 1;
            } else if (i === 1) {
              at[i2].charge += 1;
              at[i2].bond_type[0] = at[c].bond_type[k2] = BOND_TYPE_DOUBLE;
              at[i2].bond_stereo[0] = at[c].bond_stereo[k2] = 0;
              at[i2].chem_bonds_valence += 1;
              at[c].chem_bonds_valence += 1;
              if (bFixBug) at[c].charge -= 1;
              nc.n += 1;
            }
          }
          break;
        }
      }
    }
  }
  for (let i1 = 0; i1 < numAtoms; i1 += 1) {
    if (at[i1].radical === RADICAL_DOUBLET) {
      const r = theOnlyDoubletNeigh(at, i1);
      if (r.neigh >= 0 && at[i1].bond_type[r.k1] <= BOND_TYPE_DOUBLE) {
        const i2b = r.neigh;
        at[i1].bond_type[r.k1] += 1;
        at[i1].chem_bonds_valence += 1;
        at[i2b].bond_type[r.k2] += 1;
        at[i2b].chem_bonds_valence += 1;
        at[i1].radical = 0;
        at[i2b].radical = 0;
      }
    }
  }
  nc.n += removeIonPairs(numAtoms, at);
  return nc.n;
}

/** the_only_doublet_neigh */
function theOnlyDoubletNeigh(at, i1) {
  let numRad1 = 0, numRad2 = 0, k1 = -1, k2 = -1;
  const a = at[i1];
  if (a.radical !== RADICAL_DOUBLET) return { neigh: -1 };
  for (let i = 0; i < a.valence; i += 1) {
    if (at[a.neighbor[i]].radical === RADICAL_DOUBLET) { numRad1 += 1; k1 = i; }
  }
  if (numRad1 === 1) {
    const neigh1 = a.neighbor[k1];
    const b = at[neigh1];
    for (let i = 0; i < b.valence; i += 1) {
      if (at[b.neighbor[i]].radical === RADICAL_DOUBLET) { numRad2 += 1; k2 = i; }
    }
    if (numRad2 === 1) return { neigh: neigh1, k1, k2 };
  }
  return { neigh: -1 };
}

/** has_other_ion_in_sphere_2 */
function hasOtherIonInSphere2(at, iat, iatIonNeigh) {
  const q = [iat];
  let nRet = 0;
  at[iat].cFlags = 1;
  let iq = 0;
  for (let dist = 1; dist <= 2; dist += 1) {
    for (const lenq2 = q.length; iq < lenq2; iq += 1) {
      const i = q[iq];
      for (let j = 0; j < at[i].valence; j += 1) {
        const neigh = at[i].neighbor[j];
        if (!at[neigh].cFlags && at[neigh].valence <= 3 && ionElGroup(at[neigh].el_number)) {
          q.push(neigh);
          at[neigh].cFlags = 1;
          if (neigh !== iatIonNeigh && at[iatIonNeigh].charge === at[neigh].charge) nRet += 1;
        }
      }
    }
  }
  for (iq = 0; iq < q.length; iq += 1) at[q[iq]].cFlags = 0;
  return nRet;
}

/** nFindOneOM */
function nFindOneOM(at, atNo, ordOM, numOM) {
  if (numOM === 1) return ordOM[0];
  if (numOM < 1) return -1;
  let numBest = 1;
  let nOM = at[atNo].neighbor[ordOM[0]];
  let bestValue = at[nOM].valence;
  for (let i = 1; i < numOM; i += 1) {
    nOM = at[atNo].neighbor[ordOM[i]];
    const cur = at[nOM].valence;
    const diff = cur - bestValue;
    if (diff < 0) { bestValue = cur; ordOM[0] = ordOM[i]; numBest = 1; }
    else if (diff === 0) ordOM[numBest++] = ordOM[i];
  }
  numOM = numBest;
  if (numOM === 1) return ordOM[0];
  numBest = 1;
  nOM = at[atNo].neighbor[ordOM[0]];
  bestValue = at[nOM].el_number;
  for (let i = 1; i < numOM; i += 1) {
    nOM = at[atNo].neighbor[ordOM[i]];
    const cur = at[nOM].el_number;
    const diff = cur - bestValue;
    if (diff < 0) { bestValue = cur; ordOM[0] = ordOM[i]; numBest = 1; }
    else if (diff === 0) ordOM[numBest++] = ordOM[i];
  }
  numOM = numBest;
  if (numOM === 1) return ordOM[0];
  if (at[nOM].valence > 1) return -1;
  numBest = 1;
  nOM = at[atNo].neighbor[ordOM[0]];
  bestValue = at[nOM].iso_atw_diff;
  for (let i = 1; i < numOM; i += 1) {
    nOM = at[atNo].neighbor[ordOM[i]];
    const cur = at[nOM].el_number; // sic: the library compares el_number with iso_atw_diff
    const diff = cur - bestValue;
    if ((!cur && bestValue) || diff < 0) { bestValue = cur; ordOM[0] = ordOM[i]; numBest = 1; }
    else if (diff === 0) ordOM[numBest++] = ordOM[i];
  }
  numOM = numBest;
  if (numOM === 1) return ordOM[0];
  return ordOM[0];
}

/** bump the bond i1 of atom i and its twin on n; the twin's index */
function twinIndex(at, n, i) { return isInTheList(at[n].neighbor, i, at[n].valence); }

/** remove_ion_pairs */
function removeIonPairs(numAtoms, at) {
  let numChanges = 0;
  let n, n2, i1, i2, i3, i4;
  let numCII = 0, numCplus = 0, numCminus = 0, numNplus = 0, numNminus = 0, numOplus = 0, numOminus = 0, numAll;
  let numPIVplus = 0;
  for (let i = 0; i < numAtoms; i += 1) {
    const a = at[i];
    const chrg = a.charge;
    if (chrg === 1 || chrg === -1) {
      switch (ionElGroup(a.el_number)) {
        case EL_NUMBER_C: if (chrg > 0) numCplus += 1; else numCminus += 1; break;
        case EL_NUMBER_O: if (chrg > 0) numOplus += 1; else numOminus += 1; break;
        case EL_NUMBER_N:
          if (chrg > 0) numNplus += 1; else numNminus += 1;
          numPIVplus += (a.el_number !== EL_NUMBER_N && chrg === 1 && a.valence === 4 && a.chem_bonds_valence === 4) ? 1 : 0;
          break;
        default: break;
      }
    } else if (!chrg && a.chem_bonds_valence + NUMH(at, i) === 2
      && getElValence(a.el_number, 0, 0) === 4 && ionElGroup(a.el_number) === EL_NUMBER_C) {
      numCII += 1;
    }
  }
  numAll = numCII + numCplus + numCminus + numNplus + numNminus + numOplus + numOminus;
  if (!numAll) return 0;
  for (let type = 1; type <= 18; type += 1) {
    if (type === 1) {
      for (let i = 0; i < numAtoms && numNplus > 0 && numOminus > 0; i += 1) {
        if (at[i].charge === 1 && nNoMetalNumBonds(at, i) === 3 && nNoMetalBondsValence(at, i) === 4
          && ionElGroup(at[i].el_number) === EL_NUMBER_N) {
          let numOM = 0, numO = 0, numOother = 0;
          const ordOM = [0, 0, 0];
          for (i1 = 0; i1 < at[i].valence; i1 += 1) {
            n = at[i].neighbor[i1];
            if (nNoMetalNumBonds(at, n) === 1 && numOfH(at, n) === 0 && ionElGroup(at[n].el_number) === EL_NUMBER_O) {
              if (at[i].bond_type[i1] === BOND_TYPE_SINGLE && at[n].charge === -1) ordOM[numOM++] = i1;
              else if (at[n].bond_type[0] === BOND_TYPE_DOUBLE && at[n].charge === 0) numO += 1;
              else numOother += 1;
            }
          }
          if (numOM > 0 && numO > 0 && !numOother && (i1 = nFindOneOM(at, i, ordOM, numOM)) >= 0) {
            n = at[i].neighbor[i1];
            i2 = twinIndex(at, n, i);
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[i].charge -= 1; at[n].charge += 1;
            at[i].radical = 0; at[n].radical = 0;
            numChanges += 1; numNplus -= 1; numOminus -= 1; numAll -= 2;
          }
        }
      }
      for (let i = 0; i < numAtoms && numPIVplus > 0 && numOminus > 0; i += 1) {
        if (at[i].charge === 1 && nNoMetalNumBonds(at, i) === 4 && nNoMetalBondsValence(at, i) === 4
          && at[i].el_number !== EL_NUMBER_N && ionElGroup(at[i].el_number) === EL_NUMBER_N) {
          let numOM = 0;
          const ordOM = [0, 0, 0, 0];
          for (i1 = 0; i1 < at[i].valence; i1 += 1) {
            n = at[i].neighbor[i1];
            if (nNoMetalNumBonds(at, n) === 1 && numOfH(at, n) === 0 && ionElGroup(at[n].el_number) === EL_NUMBER_O) {
              if (at[i].bond_type[i1] === BOND_TYPE_SINGLE && at[n].charge === -1) ordOM[numOM++] = i1;
            }
          }
          if (numOM > 0 && (i1 = nFindOneOM(at, i, ordOM, numOM)) >= 0) {
            n = at[i].neighbor[i1];
            i2 = twinIndex(at, n, i);
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[i].charge -= 1; at[n].charge += 1;
            at[i].radical = 0; at[n].radical = 0;
            numChanges += 1; numNplus -= 1; numOminus -= 1; numPIVplus -= 1; numAll -= 2;
          }
        }
      }
    }
    if (type >= 2 && type <= 9) {
      for (let i = 0; i < numAtoms && numAll > 0; i += 1) {
        if (at[i].charge === 0 && nNoMetalNumBonds(at, i) === 1 && nNoMetalBondsValence(at, i) === 2
          && numOfH(at, i) === 0 && ionElGroup(at[i].el_number) === EL_NUMBER_O
          && (i1 = nNoMetalNeighIndex(at, i)) >= 0 && at[i].bond_type[i1] <= BOND_TYPE_TRIPLE) {
          n = at[i].neighbor[i1];
          if (type === 2 && numCII > 0) {
            if (at[n].charge === 0 && nNoMetalNumBonds(at, n) === 2 && nNoMetalBondsValence(at, n) === 3
              && numOfH(at, n) === 0 && ionElGroup(at[n].el_number) === EL_NUMBER_N
              && (i2 = nNoMetalOtherNeighIndex(at, n, i)) >= 0 && at[n].bond_type[i2] <= BOND_TYPE_TRIPLE) {
              n2 = at[n].neighbor[i2];
              if (at[n2].charge === 0 && at[n2].valence === 2 && at[n2].chem_bonds_valence === 2
                && numOfH(at, n2) === 0 && ionElGroup(at[n2].el_number) === EL_NUMBER_C) {
                i3 = at[n2].neighbor[0] !== n ? 1 : 0;
                at[n].chem_bonds_valence = 5;
                at[n2].chem_bonds_valence = 4;
                at[n].bond_type[i2] = BOND_TYPE_TRIPLE;
                at[n2].bond_type[i3] = BOND_TYPE_TRIPLE;
                at[n2].radical = 0;
                numChanges += 1; numCII -= 1; numAll -= 1;
                continue;
              }
            }
          }
          if (type === 3 && numOplus > 0 && numCminus > 0) {
            if (at[n].charge === 1 && nNoMetalNumBonds(at, n) === 2 && nNoMetalBondsValence(at, n) === 3
              && numOfH(at, n) === 0 && ionElGroup(at[n].el_number) === EL_NUMBER_O
              && (i2 = nNoMetalOtherNeighIndex(at, n, i)) >= 0 && at[n].bond_type[i2] <= BOND_TYPE_TRIPLE) {
              n2 = at[n].neighbor[i2];
              if (at[n2].charge === -1 && nNoMetalNumBonds(at, n2) <= 3
                && nNoMetalBondsValence(at, n2) + NUMH(at, n2) === 3 && ionElGroup(at[n2].el_number) === EL_NUMBER_C) {
                i3 = at[n2].neighbor[0] !== n ? 1 : 0;
                at[n].charge -= 1; at[n2].charge += 1;
                at[n].chem_bonds_valence += 1; at[n2].chem_bonds_valence += 1;
                at[n].bond_type[i2] = BOND_TYPE_DOUBLE;
                at[n2].bond_type[i3] = BOND_TYPE_DOUBLE;
                numChanges += 1; numOplus -= 1; numCminus -= 1; numAll -= 2;
                continue;
              }
            }
          }
        } else if (at[i].charge === -1 && numOminus + numNminus > 0 && numNplus + numOplus + numCplus > 0
          && nNoMetalNumBonds(at, i) === 1 && nNoMetalBondsValence(at, i) === 1 && numOfH(at, i) === 0
          && ionElGroup(at[i].el_number) === EL_NUMBER_O
          && (i1 = nNoMetalNeighIndex(at, i)) >= 0 && at[i].bond_type[i1] <= BOND_TYPE_TRIPLE) {
          n = at[i].neighbor[i1];
          if (type === 4 && numOminus > 0 && numNplus > 0
            && at[n].charge === 1 && nNoMetalNumBonds(at, n) <= 3 && nNoMetalBondsValence(at, n) === 4
            && numOfH(at, n) === 0 && ionElGroup(at[n].el_number) === EL_NUMBER_N) {
            i2 = twinIndex(at, n, i);
            at[i].charge += 1; at[n].charge -= 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            numChanges += 1; numOminus -= 1; numNplus -= 1; numAll -= 2;
            continue;
          }
          if (type === 5 && numOminus > 0 && numOplus > 0
            && at[n].charge === 1 && nNoMetalNumBonds(at, n) <= 3 && nNoMetalBondsValence(at, n) === 3
            && numOfH(at, n) === 0 && ionElGroup(at[n].el_number) === EL_NUMBER_O) {
            i2 = twinIndex(at, n, i);
            at[i].charge += 1; at[n].charge -= 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            numChanges += 1; numOminus -= 1; numOplus -= 1; numAll -= 2;
            continue;
          }
          if (type === 6 && numOminus > 0 && numCplus > 0
            && at[n].charge === 0 && nNoMetalNumBonds(at, n) === 2 && nNoMetalBondsValence(at, n) === 2
            && numOfH(at, n) === 0 && ionElGroup(at[n].el_number) === EL_NUMBER_O
            && (i2 = nNoMetalOtherNeighIndex(at, n, i)) >= 0 && at[n].bond_type[i2] <= BOND_TYPE_TRIPLE) {
            n2 = at[n].neighbor[i2];
            if (at[n2].charge === 1 && nNoMetalNumBonds(at, n2) <= 3
              && nNoMetalBondsValence(at, n2) + NUMH(at, n2) === 3 && ionElGroup(at[n2].el_number) === EL_NUMBER_C) {
              i3 = twinIndex(at, n2, n);
              i4 = twinIndex(at, n, i);
              at[i].charge += 1; at[n2].charge -= 1;
              at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 2; at[n2].chem_bonds_valence += 1;
              at[i].bond_type[i1] = BOND_TYPE_DOUBLE;
              at[n].bond_type[i4] = BOND_TYPE_DOUBLE;
              at[n].bond_type[i2] = BOND_TYPE_DOUBLE;
              at[n2].bond_type[i3] = BOND_TYPE_DOUBLE;
              numChanges += 1; numOminus -= 1; numCplus -= 1; numAll -= 2;
              continue;
            }
          }
        } else if (at[i].charge === -1 && numNminus > 0 && numNplus + numOplus + numCplus > 0
          && nNoMetalNumBonds(at, i) === 1 && nNoMetalBondsValence(at, i) + NUMH(at, i) === 2
          && ionElGroup(at[i].el_number) === EL_NUMBER_N
          && (i1 = nNoMetalNeighIndex(at, i)) >= 0 && at[i].bond_type[i1] <= BOND_TYPE_TRIPLE) {
          n = at[i].neighbor[i1 = 0];
          if (type === 7 && numNplus > 0
            && at[n].charge === 1 && nNoMetalNumBonds(at, n) <= 3 && nNoMetalBondsValence(at, n) === 4
            && numOfH(at, n) === 0 && ionElGroup(at[n].el_number) === EL_NUMBER_N) {
            i2 = twinIndex(at, n, i);
            at[i].charge += 1; at[n].charge -= 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            numChanges += 1; numNminus -= 1; numNplus -= 1; numAll -= 2;
            continue;
          }
          if (type === 8 && numOplus > 0
            && at[n].charge === 1 && nNoMetalNumBonds(at, n) === 2 && nNoMetalBondsValence(at, n) === 3
            && numOfH(at, n) === 0 && ionElGroup(at[n].el_number) === EL_NUMBER_O) {
            i2 = twinIndex(at, n, i);
            at[i].charge += 1; at[n].charge -= 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            numChanges += 1; numNminus -= 1; numOplus -= 1; numAll -= 2;
            continue;
          }
          if (type === 9 && numCplus > 0
            && at[n].charge === 1 && at[n].valence === 2 && at[n].chem_bonds_valence === 3
            && numOfH(at, n) === 0 && ionElGroup(at[n].el_number) === EL_NUMBER_C) {
            i2 = twinIndex(at, n, i);
            at[i].charge += 1; at[n].charge -= 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            numChanges += 1; numNminus -= 1; numCplus -= 1; numAll -= 2;
            continue;
          }
        }
      }
    }
    if (type >= 10 && type <= 15) {
      for (let i = 0; i < numAtoms && numAll > 0; i += 1) {
        if (at[i].charge === 1 && numNplus + numOplus > 0 && numCminus + numNminus > 0
          && nNoMetalNumBonds(at, i) <= 4 && nNoMetalBondsValence(at, i) === 4 && numOfH(at, i) === 0
          && ionElGroup(at[i].el_number) === EL_NUMBER_N) {
          if (type === 10 && numNplus > 0 && numCminus > 0) {
            let numNeigh = 0, posNeigh = -1;
            for (i1 = 0; i1 < at[i].valence; i1 += 1) {
              n = at[i].neighbor[i1];
              if (at[n].charge === -1 && at[n].valence <= 3 && at[n].chem_bonds_valence + NUMH(at, n) === 3
                && at[i].bond_type[i1] === BOND_TYPE_SINGLE && ionElGroup(at[n].el_number) === EL_NUMBER_C) {
                numNeigh += 1; posNeigh = i1;
              }
            }
            i1 = posNeigh;
            if (numNeigh === 1 && at[i].bond_type[i1] <= BOND_TYPE_TRIPLE
              && !hasOtherIonNeigh(at, i, n = at[i].neighbor[i1]) && !hasOtherIonNeigh(at, n, i)) {
              i2 = twinIndex(at, n, i);
              at[i].charge -= 1; at[n].charge += 1;
              at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
              at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
              numChanges += 1; numCminus -= 1; numNplus -= 1; numAll -= 2;
              continue;
            }
          }
          if (type === 11 && numNplus > 0 && numCminus > 0) {
            let numNeigh = 0, posNeigh = -1;
            for (i1 = 0; i1 < at[i].valence; i1 += 1) {
              n = at[i].neighbor[i1];
              if (at[n].charge === -1 && at[n].valence <= 3 && at[n].chem_bonds_valence + NUMH(at, n) === 3
                && at[i].bond_type[i1] === BOND_TYPE_DOUBLE && ionElGroup(at[n].el_number) === EL_NUMBER_C) {
                numNeigh += 1; posNeigh = i1;
              }
            }
            if (numNeigh === 1 && !hasOtherIonNeigh(at, i, n = at[i].neighbor[i1 = posNeigh]) && !hasOtherIonNeigh(at, n, i)) {
              i2 = twinIndex(at, n, i);
              at[i].charge -= 1; at[n].charge += 1;
              at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
              at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
              numChanges += 1; numCminus -= 1; numNplus -= 1; numAll -= 2;
              continue;
            }
          }
          if (type === 12 && numNplus > 0 && numNminus > 0) {
            let numNeigh = 0, posNeigh = -1;
            for (i1 = 0; i1 < at[i].valence; i1 += 1) {
              n = at[i].neighbor[i1];
              if (at[n].charge === -1 && nNoMetalNumBonds(at, n) <= 2 && nNoMetalBondsValence(at, n) + NUMH(at, n) === 2
                && at[i].bond_type[i1] === BOND_TYPE_SINGLE && ionElGroup(at[n].el_number) === EL_NUMBER_N) {
                numNeigh += 1; posNeigh = i1;
              }
            }
            if (numNeigh === 1 && !hasOtherIonNeigh(at, i, n = at[i].neighbor[i1 = posNeigh]) && !hasOtherIonNeigh(at, n, i)) {
              i2 = twinIndex(at, n, i);
              at[i].charge -= 1; at[n].charge += 1;
              at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
              at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
              numChanges += 1; numNminus -= 1; numNplus -= 1; numAll -= 2;
              continue;
            }
          }
        } else if (at[i].charge === 1 && numOplus > 0 && numCminus + numNminus > 0
          && nNoMetalNumBonds(at, i) <= 3 && nNoMetalBondsValence(at, i) === 3 && numOfH(at, i) === 0
          && ionElGroup(at[i].el_number) === EL_NUMBER_O) {
          for (const [tp, bt, grp, cnt] of [[13, BOND_TYPE_SINGLE, EL_NUMBER_C, "C"], [14, BOND_TYPE_DOUBLE, EL_NUMBER_C, "C"], [15, BOND_TYPE_SINGLE, EL_NUMBER_N, "N"]]) {
            if (type !== tp) continue;
            if (cnt === "C" ? !(numCminus > 0) : !(numNminus > 0)) continue;
            let numNeigh = 0, posNeigh = -1;
            for (i1 = 0; i1 < at[i].valence; i1 += 1) {
              n = at[i].neighbor[i1];
              const ok = cnt === "C"
                ? (at[n].charge === -1 && at[n].valence <= 3 && at[n].chem_bonds_valence + NUMH(at, n) === 3
                  && at[i].bond_type[i1] === bt && ionElGroup(at[n].el_number) === grp)
                : (at[n].charge === -1 && nNoMetalNumBonds(at, n) <= 2 && nNoMetalBondsValence(at, n) + NUMH(at, n) === 2
                  && at[i].bond_type[i1] === bt && ionElGroup(at[n].el_number) === grp);
              if (ok) { numNeigh += 1; posNeigh = i1; }
            }
            if (numNeigh === 1 && !hasOtherIonNeigh(at, i, n = at[i].neighbor[i1 = posNeigh]) && !hasOtherIonNeigh(at, n, i)) {
              i2 = twinIndex(at, n, i);
              at[i].charge -= 1; at[n].charge += 1;
              at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
              at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
              numChanges += 1;
              if (cnt === "C") numCminus -= 1; else numNminus -= 1;
              numOplus -= 1; numAll -= 2;
              break; // continue (to the next atom)
            }
          }
        }
      }
    }
    if (type === 16 && numCplus > 0 && numNminus > 0) {
      const m = [0, 0], j = [0, 0];
      for (let i = 0; i < numAtoms; i += 1) {
        if (at[i].charge === 0 && nNoMetalNumBonds(at, i) === 2 && nNoMetalBondsValence(at, i) === 2
          && numOfH(at, i) === 0
          && (j[0] = nNoMetalNeighIndex(at, i)) >= 0
          && at[m[0] = at[i].neighbor[j[0]]].charge
          && (j[1] = nNoMetalOtherNeighIndex(at, i, m[0])) >= 0
          && at[m[0]].charge + at[m[1] = at[i].neighbor[j[1]]].charge === 0
          && nNoMetalBondsValence(at, m[0]) + nNoMetalBondsValence(at, m[1]) <= 5
          && ionElGroup(at[i].el_number) === EL_NUMBER_O) {
          let nN = -1, nC = -1, iC = -1;
          for (let k = 0; k < 2; k += 1) {
            n = m[k];
            if (at[n].charge === -1 && nNoMetalNumBonds(at, n) + NUMH(at, n) === 2 && ionElGroup(at[n].el_number) === EL_NUMBER_N) nN = n;
            else if (at[n].charge === 1 && at[n].chem_bonds_valence + NUMH(at, n) === 3 && ionElGroup(at[n].el_number) === EL_NUMBER_C) { nC = n; iC = k; }
          }
          if (nC < 0 || nN < 0 || hasOtherIonInSphere2(at, nC, nN) || hasOtherIonInSphere2(at, nN, nC)) continue;
          for (let k = 0; k < 2; k += 1) {
            n = k ? nC : nN;
            i1 = k ? j[iC] : j[1 - iC];
            i2 = twinIndex(at, n, i);
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[n].charge += k ? -1 : 1;
          }
          numChanges += 1; numNminus -= 1; numCplus -= 1; numAll -= 2;
        }
      }
    }
    if (type === 17 && numCplus > 0 && numCminus > 0) {
      const m = [0, 0, 0], c = [0, 0, 0], j = [0, 0, 0];
      for (let i = 0; i < numAtoms; i += 1) {
        if (at[i].charge === 0 && nNoMetalNumBonds(at, i) === 3 && nNoMetalBondsValence(at, i) === 3
          && numOfH(at, i) === 0
          && (j[0] = nNoMetalNeighIndex(at, i)) >= 0
          && (j[1] = nNoMetalOtherNeighIndex(at, i, m[0] = at[i].neighbor[j[0]])) >= 0
          && (j[2] = nNoMetalOtherNeighIndex2(at, i, m[0], m[1] = at[i].neighbor[j[1]])) >= 0
          && 1 === (!(c[0] = at[m[0]].charge) ? 1 : 0) + (!(c[1] = at[m[1]].charge) ? 1 : 0)
            + (!(c[2] = at[m[2] = at[i].neighbor[j[2]]].charge) ? 1 : 0)
          && c[0] + c[1] + c[2] === 0
          && 2 === ((3 === (c[0] ? at[m[0]].chem_bonds_valence + NUMH(at, m[0]) : 0)) ? 1 : 0)
            + ((3 === (c[1] ? at[m[1]].chem_bonds_valence + NUMH(at, m[1]) : 0)) ? 1 : 0)
            + ((3 === (c[2] ? at[m[2]].chem_bonds_valence + NUMH(at, m[2]) : 0)) ? 1 : 0)
          && ionElGroup(at[i].el_number) === EL_NUMBER_N) {
          let nCp = -1, nCm = -1, iCp = -1, iCm = -1;
          for (let k = 0; k < 3; k += 1) {
            if (c[k]) {
              n = m[k];
              if (at[n].charge === -1 && ionElGroup(at[n].el_number) === EL_NUMBER_C) { nCm = n; iCm = k; }
              else if (at[n].charge === 1 && ionElGroup(at[n].el_number) === EL_NUMBER_C) { nCp = n; iCp = k; }
            }
          }
          if (nCp < 0 || nCm < 0 || hasOtherIonInSphere2(at, nCp, nCm) || hasOtherIonInSphere2(at, nCm, nCp)) continue;
          for (let k = 0; k < 2; k += 1) {
            n = k ? nCp : nCm;
            i1 = k ? j[iCp] : j[iCm];
            i2 = twinIndex(at, n, i);
            at[i].bond_type[i1] += 1; at[n].bond_type[i2] += 1;
            at[i].chem_bonds_valence += 1; at[n].chem_bonds_valence += 1;
            at[n].charge += k ? -1 : 1;
          }
          numChanges += 1; numCminus -= 1; numCplus -= 1; numAll -= 2;
        }
      }
    }
    if (type === 18 && ((numCplus > 0 && numCminus > 0) || numCII > 0)) {
      const m = [0, 0], v = [0, 0], j = [0, 0];
      for (let i = 0; i < numAtoms; i += 1) {
        if (at[i].charge === 0 && nNoMetalNumBonds(at, i) === 2 && nNoMetalBondsValence(at, i) === 3
          && numOfH(at, i) === 0
          && (j[0] = nNoMetalNeighIndex(at, i)) >= 0
          && (j[1] = nNoMetalOtherNeighIndex(at, i, m[0] = at[i].neighbor[j[0]])) >= 0
          && at[m[0]].charge + at[m[1] = at[i].neighbor[j[1]]].charge === 0
          && 6 === (v[0] = at[m[0]].chem_bonds_valence + NUMH(at, m[0])) + (v[1] = at[m[1]].chem_bonds_valence + NUMH(at, m[1]))
          && Math.abs(v[0] - v[1]) <= 2
          && ionElGroup(at[i].el_number) === EL_NUMBER_N
          && ionElGroup(at[m[0]].el_number) === EL_NUMBER_C
          && ionElGroup(at[m[1]].el_number) === EL_NUMBER_C) {
          let nCp = -1, nCm = -1, iCp = -1, iCm = -1;
          for (let k = 0; k < 2; k += 1) {
            n = m[k];
            if (v[k] === 4 || (v[k] === 3 && at[i].bond_type[j[k]] === BOND_TYPE_SINGLE)) { nCm = n; iCm = k; }
            else if (v[k] === 2 || (v[k] === 3 && at[i].bond_type[j[k]] === BOND_TYPE_DOUBLE)) { nCp = n; iCp = k; }
          }
          if (nCp < 0 || nCm < 0 || at[nCp].valence + NUMH(at, nCp) !== 2) continue;
          if (v[iCp] === 2 || !at[nCp].charge) {
            if (at[nCp].valence === 2) {
              const k = at[nCp].neighbor[at[nCp].neighbor[0] === i ? 1 : 0];
              if (ionElGroup(at[k].el_number) === EL_NUMBER_N) continue;
            }
          } else if (at[nCp].charge) {
            if (hasOtherIonInSphere2(at, nCp, nCm) || hasOtherIonInSphere2(at, nCm, nCp)) continue;
          } else {
            continue;
          }
          if (at[nCp].charge) { numCminus -= 1; numCplus -= 1; numAll -= 2; }
          else { numCII -= 1; numAll -= 1; }
          for (let k = 0; k < 2; k += 1) {
            n = k ? nCp : nCm;
            i3 = k ? iCp : iCm;
            i1 = j[i3];
            if (v[i3] < 4) {
              const delta = 4 - v[i3];
              i2 = twinIndex(at, n, i);
              at[i].bond_type[i1] += delta; at[n].bond_type[i2] += delta;
              at[i].chem_bonds_valence += delta; at[n].chem_bonds_valence += delta;
              at[n].charge = 0;
              at[n].radical = 0;
            }
          }
          at[i].charge = 0;
          at[i].radical = 0;
          numChanges += 1;
        }
      }
    }
  }
  return numChanges;
}

/** bIsAmmoniumSalt */
function bIsAmmoniumSalt(at, i) { return ammoniumSaltInfo(at, i).ok; }

/** bIsMetalSalt */
function bIsMetalSalt(at, i) {
  let type, val;
  let bDisconnect = 1;
  if (!(val = at[i].valence) || !(type = getElType(at[i].el_number)) || !(type & IS_METAL)) {
    bDisconnect = 0;
  } else if (at[i].num_H) {
    bDisconnect = 0;
  } else if ((at[i].charge === 0
    && (((type & 1) && val === getElValence(at[i].el_number, 0, 0))
      || ((type & 2) && val === getElValence(at[i].el_number, 0, 1))))
    || (at[i].charge > 0 && (type & 1) && val === getElValence(at[i].el_number, at[i].charge, 0))) {
    // accept
  } else {
    bDisconnect = 0;
  }
  if (bDisconnect) {
    for (let k = 0; k < at[i].valence; k += 1) {
      const iO = at[i].neighbor[k];
      if ((at[iO].el_number === EL_NUMBER_F || at[iO].el_number === EL_NUMBER_CL
        || at[iO].el_number === EL_NUMBER_BR || at[iO].el_number === EL_NUMBER_I)
        && at[iO].valence === 1 && at[iO].chem_bonds_valence === 1
        && !at[iO].charge && !(at[iO].radical && at[iO].radical !== RADICAL_SINGLET) && !NUMH(at, iO)) {
        // halide
      } else {
        if (at[iO].el_number !== EL_NUMBER_O || NUMH(at, iO) || at[iO].valence !== 2 || at[iO].charge
          || (at[iO].radical && at[iO].radical !== RADICAL_SINGLET)
          || at[iO].valence !== at[iO].chem_bonds_valence) {
          bDisconnect = 0; break;
        }
        const iC = at[iO].neighbor[at[iO].neighbor[0] === i ? 1 : 0];
        if (at[iC].el_number !== EL_NUMBER_C || at[iC].num_H || at[iC].chem_bonds_valence !== 4
          || at[iC].charge || (at[iC].radical && at[iC].radical !== RADICAL_SINGLET)
          || at[iC].valence === at[iC].chem_bonds_valence) {
          bDisconnect = 0; break;
        }
        let j = 0;
        for (; j < at[iC].valence; j += 1) if (at[at[iC].neighbor[j]].el_number === EL_NUMBER_H) break;
        if (j !== at[iC].valence) { bDisconnect = 0; break; }
      }
    }
  }
  return bDisconnect;
}

/** DisconnectSalts( , 0): whether a salt bond would be disconnected */
function disconnectSaltsCount(at, numAt) {
  let numChanges = 0;
  for (let i = 0; i < numAt; i += 1) {
    const val = at[i].valence;
    if (!val || val !== at[i].chem_bonds_valence || (at[i].radical && at[i].radical !== RADICAL_SINGLET)) continue;
    if (bIsAmmoniumSalt(at, i)) numChanges += 1;
    else if (bIsMetalSalt(at, i)) numChanges += 1;
  }
  return numChanges;
}

/** bIsMetalToDisconnect, bCheckMetalValence = 0 (the standard flags) */
function bIsMetalToDisconnect(at, i) {
  const type = getElType(at[i].el_number);
  if (!type || !(type & IS_METAL)) return 0;
  const atValence = NUMH(at, i) + at[i].chem_bonds_valence;
  if (!atValence) return 0;
  return 1;
}

/** bMayDisconnectMetals: the number of metals DisconnectMetals would cut out */
function bMayDisconnectMetals(at, numAt) {
  let numChanges = 0;
  for (let i = 0; i < numAt; i += 1) {
    const val = at[i].valence;
    if (!val && !NUMH(at, i)) continue;
    const bRadOrMultBonds = val === 0 || val !== at[i].chem_bonds_valence
      || (at[i].radical && at[i].radical !== RADICAL_SINGLET);
    if (!bRadOrMultBonds && bIsAmmoniumSalt(at, i)) {
      // nothing
    } else if (!bRadOrMultBonds && bIsMetalSalt(at, i)) {
      // nothing
    } else if (bIsMetalToDisconnect(at, i) === 1) {
      numChanges += 1;
    }
  }
  return numChanges;
}

/** MarkDisconnectedComponents( , 0): at[].component and the atom count per component */
function markDisconnectedComponents(at, numAt) {
  const nNewCompNumber = new Array(numAt).fill(0);
  const nPrevAtom = new Array(numAt).fill(0);
  const iNeigh = new Array(numAt).fill(0);
  let numComponents = 0;
  for (let j = 0; j < numAt; j += 1) {
    if (!nNewCompNumber[j]) {
      let curAt = j;
      let curNeqFst = 1;
      numComponents += 1;
      const fstAt = curAt;
      nNewCompNumber[fstAt] = numComponents;
      do {
        if (iNeigh[curAt] < at[curAt].valence) {
          const nxtAt = at[curAt].neighbor[iNeigh[curAt]];
          iNeigh[curAt] += 1;
          if (!nNewCompNumber[nxtAt]) {
            nNewCompNumber[nxtAt] = numComponents;
            nPrevAtom[nxtAt] = curAt;
            curAt = nxtAt;
          }
        } else if (curAt === fstAt) {
          curNeqFst = 0;
        } else {
          curAt = nPrevAtom[curAt];
        }
      } while (curNeqFst);
    }
  }
  const componentNbr = [];
  for (let i = 0; i < numComponents; i += 1) componentNbr.push([0, i, 0]);
  for (let j = 0; j < numAt; j += 1) componentNbr[nNewCompNumber[j] - 1][0] += 1;
  // qsort with cmp_components: size descending, then the first index; a total order
  const sorted = componentNbr.slice().sort((a, b) => (b[0] - a[0]) || (a[1] - b[1]));
  const nCurAtLen = new Array(numComponents).fill(0);
  for (let i = 0; i < numComponents; i += 1) {
    nCurAtLen[i] = sorted[i][0];
    componentNbr[sorted[i][1]][2] = i + 1;
  }
  for (let j = 0; j < numAt; j += 1) {
    at[j].component = componentNbr[nNewCompNumber[j] - 1][2];
  }
  return { numComponents, nCurAtLen };
}

/** ExtractConnectedComponent */
function extractConnectedComponent(at, numAt, componentNumber) {
  const number = new Array(numAt).fill(0);
  const out = [];
  for (let i = 0; i < numAt; i += 1) {
    if (at[i].component === componentNumber) {
      number[i] = out.length;
      out.push(cloneAtom(at[i]));
    }
  }
  for (let i = 0; i < out.length; i += 1) {
    out[i].orig_compt_at_numb = i + 1;
    for (let j = 0; j < out[i].valence; j += 1) out[i].neighbor[j] = number[out[i].neighbor[j]];
  }
  return out;
}

/** bNumHeterAtomHasIsotopicH (its is_H latch is the library's) */
function bNumHeterAtomHasIsotopicH(atom, numAtoms) {
  let isH = 0, numIsoH = 0, numIsoAtoms = 0;
  for (let i = 0; i < numAtoms; i += 1) {
    const at = atom[i];
    numIsoAtoms += (at.iso_atw_diff !== 0 || NUM_ISO_H(atom, i)) ? 1 : 0;
    if (![EL_NUMBER_H, EL_NUMBER_C, EL_NUMBER_N, EL_NUMBER_P, EL_NUMBER_O, EL_NUMBER_S, EL_NUMBER_SE,
      EL_NUMBER_TE, EL_NUMBER_F, EL_NUMBER_CL, EL_NUMBER_BR, EL_NUMBER_I].includes(at.el_number)) continue;
    if (Math.abs(at.charge) > 1 || (at.radical && at.radical !== RADICAL_SINGLET)) continue;
    let val = -1;
    switch (at.el_number) {
      case EL_NUMBER_N: case EL_NUMBER_P: val = 3 + at.charge; break;
      case EL_NUMBER_O: case EL_NUMBER_S: case EL_NUMBER_SE: case EL_NUMBER_TE: val = 2 + at.charge; break;
      case EL_NUMBER_F: case EL_NUMBER_CL: case EL_NUMBER_BR: case EL_NUMBER_I: if (at.charge === 0) val = 1; break;
      case EL_NUMBER_H: if (at.valence === 0 && at.charge === 1) { isH = 1; val = 0; } break;
      default: break;
    }
    if (val < 0) continue;
    if (val !== at.chem_bonds_valence + NUMH(atom, i)) continue;
    let bAccept, curNumIsoH;
    if (isH) {
      bAccept = 1;
      curNumIsoH = at.iso_atw_diff !== 0 ? 1 : 0;
    } else {
      curNumIsoH = 0;
      bAccept = 1;
      for (let j = 0; j < at.valence && bAccept; j += 1) {
        const at2 = atom[at.neighbor[j]];
        if ((at2.charge && at.charge) || (at2.radical && at2.radical !== RADICAL_SINGLET)) { bAccept = 0; break; }
        else if (at2.el_number === EL_NUMBER_H && at2.valence === 1 && at2.iso_atw_diff) curNumIsoH += 1;
      }
      if (bAccept) {
        numIsoAtoms -= curNumIsoH;
        curNumIsoH += NUM_ISO_H(atom, i);
      }
    }
    numIsoH += (bAccept && curNumIsoH) ? 1 : 0;
  }
  return (numIsoH ? 1 : 0) | (numIsoAtoms ? 2 : 0);
}

// ---------------------------------------------------------------------------
// strutil.c: salt and metal disconnection
// ---------------------------------------------------------------------------

/** RemoveInpAtBond (no 0D stereo is handed over, so its parity bookkeeping is idle) */
function removeInpAtBond(atom, iat, k) {
  const at = atom[iat];
  const val = at.valence - 1;
  if (val < 0) return 0;
  let bond = at.bond_type[k];
  if (bond > BOND_TYPE_TRIPLE) bond = BOND_TYPE_SINGLE;
  if (at.sb_parity[0]) throw new Error("inchi-norm: stereo bond parity on a disconnected bond is not ported");
  for (let m = k; m < val; m += 1) {
    at.neighbor[m] = at.neighbor[m + 1];
    at.bond_stereo[m] = at.bond_stereo[m + 1];
    at.bond_type[m] = at.bond_type[m + 1];
  }
  at.neighbor[val] = 0;
  at.bond_stereo[val] = 0;
  at.bond_type[val] = 0;
  at.valence = val;
  at.chem_bonds_valence -= bond;
  return 1;
}

/** DisconnectInpAtBond (nOldCompNumber belongs to the reconnected layer, which standard InChI omits) */
function disconnectInpAtBond(at, iat, neighOrd) {
  let ret = 0;
  const neigh = at[iat].neighbor[neighOrd];
  let i = 0;
  for (; i < at[neigh].valence; i += 1) if (at[neigh].neighbor[i] === iat) break;
  if (i < at[neigh].valence) {
    ret += removeInpAtBond(at, iat, neighOrd);
    ret += removeInpAtBond(at, neigh, i);
  }
  return ret === 2 ? 1 : 0;
}

/** DisconnectMetalSalt */
function disconnectMetalSalt(at, i) {
  let k = 0;
  for (; k < at[i].valence; k += 1) {
    const iO = at[i].neighbor[k];
    if (at[iO].valence === 2) {
      if (at[iO].neighbor[0] === i) {
        at[iO].neighbor[0] = at[iO].neighbor[1];
        at[iO].bond_stereo[0] = at[iO].bond_stereo[1];
        at[iO].bond_type[0] = at[iO].bond_type[1];
      }
      at[iO].neighbor[1] = 0;
      at[iO].bond_stereo[1] = 0;
      at[iO].bond_type[1] = 0;
    } else {
      at[iO].neighbor[0] = 0;
      at[iO].bond_stereo[0] = 0;
      at[iO].bond_type[0] = 0;
    }
    at[iO].charge = -1;
    at[iO].valence -= 1;
    at[iO].chem_bonds_valence -= 1;
    at[i].neighbor[k] = 0;
    at[i].bond_stereo[k] = 0;
    at[i].bond_type[k] = 0;
    at[i].charge += 1;
  }
  at[i].valence = 0;
  at[i].chem_bonds_valence = 0;
  return k;
}

/** bIsAmmoniumSalt with its outputs: { ok, iO, k, numExplicitH } */
function ammoniumSaltInfo(at, i) {
  const r = { ok: 0, iO: -1, k: -1, numExplicitH: [0, 0, 0, 0] };
  if (at[i].el_number !== EL_NUMBER_N) return r;
  const val = at[i].valence;
  let numH = at[i].num_H + NUM_ISO_H(at, i);
  let bDisconnect = 1;
  if (val + numH !== 5) return r;
  let numO = 0;
  for (let j = 0; j < val; j += 1) {
    const neigh = at[i].neighbor[j];
    const n = at[neigh];
    if (n.num_H || (n.charge && (n.el_number !== EL_NUMBER_O || n.charge + at[i].charge))
      || (n.radical && n.radical !== RADICAL_SINGLET)) { bDisconnect = 0; break; }
    if (n.el_number === EL_NUMBER_H && n.valence === 1 && !n.charge && !n.radical) {
      numH += 1;
      r.numExplicitH[n.iso_atw_diff] += 1;
    } else if (n.el_number === EL_NUMBER_O && n.valence === 2 && !numO) {
      numO += 1;
      r.iO = neigh;
      r.k = j;
      const iC = at[neigh].neighbor[at[neigh].neighbor[0] === i ? 1 : 0];
      if (at[iC].el_number !== EL_NUMBER_C || at[iC].charge || (at[iC].radical && at[iC].radical !== RADICAL_SINGLET)) { bDisconnect = 0; break; }
    } else if ((n.el_number === EL_NUMBER_F || n.el_number === EL_NUMBER_CL || n.el_number === EL_NUMBER_BR || n.el_number === EL_NUMBER_I)
      && n.valence === 1 && n.chem_bonds_valence === 1 && !n.charge && !NUMH(at, neigh) && !numO) {
      numO += 1;
      r.iO = neigh;
      r.k = j;
    } else {
      bDisconnect = 0;
      break;
    }
  }
  if (bDisconnect && (numO !== 1 || numH !== 4)) bDisconnect = 0;
  r.ok = bDisconnect;
  return r;
}

/**
 * DisconnectAmmoniumSalt. The library picks the explicit H nearest the O by
 * the input coordinates; RDKit hands over none for a SMILES (all 0), so the
 * first candidate wins, as there.
 */
function disconnectAmmoniumSalt(at, iN, iO, k, numExplicitH) {
  let nMoveHIsoDiff = -1;
  let val = at[iN].valence;
  if (at[iN].charge && !(at[iN].charge + at[iO].charge)) at[iN].charge = at[iO].charge = 0;
  const neighPos = at[iO].valence === 2 ? (at[iO].neighbor[1] === iN ? 1 : 0) : 0;
  removeInpAtBond(at, iO, neighPos);
  removeInpAtBond(at, iN, k);
  val -= 1;
  for (let isoDiff = 0; isoDiff <= NUM_H_ISOTOPES; isoDiff += 1) {
    if (!isoDiff) {
      if (at[iN].num_H) { at[iN].num_H -= 1; at[iO].num_H += 1; break; }
      else if (numExplicitH[0]) { nMoveHIsoDiff = 0; break; }
    } else if (isoDiff < NUM_H_ISOTOPES ? at[iN].num_iso_H[isoDiff] : at[iN].iso_atw_diff) {
      // sic: the library indexes num_iso_H[] by the shift itself, and [3] is the next byte, iso_atw_diff
      if (isoDiff < NUM_H_ISOTOPES) { at[iN].num_iso_H[isoDiff] -= 1; at[iO].num_iso_H[isoDiff] += 1; }
      else { at[iN].iso_atw_diff -= 1; at[iO].iso_atw_diff += 1; }
      break;
    } else if (numExplicitH[isoDiff]) {
      nMoveHIsoDiff = isoDiff;
      break;
    }
  }
  if (nMoveHIsoDiff >= 0) {
    let jH = -1, iH = -1;
    for (let j = 0; j < val; j += 1) {
      const neigh = at[iN].neighbor[j];
      if (at[neigh].el_number === EL_NUMBER_H && at[neigh].iso_atw_diff === nMoveHIsoDiff && iH < 0) { iH = neigh; jH = j; }
    }
    const np = at[iO].valence;
    at[iO].neighbor[np] = iH;
    at[iO].bond_stereo[np] = 0;
    at[iO].bond_type[np] = at[iH].bond_type[0];
    at[iO].chem_bonds_valence += at[iH].bond_type[0];
    at[iO].valence += 1;
    at[iH].neighbor[0] = iO;
    at[iH].bond_stereo[0] = 0;
    removeInpAtBond(at, iN, jH);
  }
  return 1;
}

/** DisconnectSalts( , 1) */
function disconnectSalts(at, numAt) {
  let numChanges = 0;
  for (let i = 0; i < numAt; i += 1) {
    const val = at[i].valence;
    if (!val || val !== at[i].chem_bonds_valence || (at[i].radical && at[i].radical !== RADICAL_SINGLET)) continue;
    const am = ammoniumSaltInfo(at, i);
    if (am.ok) {
      disconnectAmmoniumSalt(at, i, am.iO, am.k, am.numExplicitH);
      numChanges += 1;
    } else if (bIsMetalSalt(at, i)) {
      disconnectMetalSalt(at, i);
      numChanges += 1;
    }
  }
  return numChanges;
}

const EL_HETERO_LIGAND = [EL_NUMBER_F, EL_NUMBER_CL, EL_NUMBER_BR, EL_NUMBER_I, EL_NUMBER_AT,
  EL_NUMBER_N, EL_NUMBER_P, EL_NUMBER_AS, EL_NUMBER_O, EL_NUMBER_S, EL_NUMBER_SE, EL_NUMBER_TE, EL_NUMBER_B];
const NUM_HALOGENS_LIGAND = 5;

/** DisconnectOneLigand */
function disconnectOneLigand(at, bMetal, numAtoms, iMetal, jLigand) {
  const iLigand = at[iMetal].neighbor[jLigand];
  const metalNeighOrd = [];
  let numDisconnections = 0, numDelAromBonds = 0, numTotAromBonds = 0;
  for (let i = 0; i < at[iLigand].valence; i += 1) {
    const neigh = at[iLigand].neighbor[i];
    if (neigh < numAtoms && bMetal[neigh]) {
      metalNeighOrd.push(i);
      if (at[iLigand].bond_type[i] > BOND_TYPE_TRIPLE) throw new Error("inchi-norm: aromatic bonds to a metal are not ported");
    }
    numTotAromBonds += at[iLigand].bond_type[i] > BOND_TYPE_TRIPLE ? 1 : 0;
  }
  for (let i = metalNeighOrd.length - 1; i >= 0; i -= 1) numDisconnections += disconnectInpAtBond(at, iLigand, metalNeighOrd[i]);
  const i = numTotAromBonds - numDelAromBonds;
  const p = EL_HETERO_LIGAND.indexOf(at[iLigand].el_number);
  if ((i && i !== 2 && i !== 3) || (at[iLigand].radical && at[iLigand].radical !== RADICAL_SINGLET) || p < 0) return numDisconnections;
  const val = at[iLigand].chem_bonds_valence + NUMH(at, iLigand);
  let newCharge = MAX_ATOMS;
  if (!val) {
    if (p < NUM_HALOGENS_LIGAND) newCharge = -1;
  } else {
    for (let c = -1; c <= 1; c += 1) {
      if (val === getElValence(at[iLigand].el_number, c, 0)) { newCharge = c; break; }
    }
  }
  if (newCharge !== MAX_ATOMS) {
    if ((newCharge !== at[iLigand].charge || (at[iLigand].radical && at[iLigand].radical !== RADICAL_SINGLET)) && metalNeighOrd.length === 1) {
      if (newCharge === 1 && val === 4 && at[iLigand].valence === 2 && at[iLigand].chem_bonds_valence === 4
        && at[iLigand].bond_type[0] === at[iLigand].bond_type[1]) {
        // =N(+)= : keep it
      } else {
        at[iMetal].charge -= newCharge - at[iLigand].charge;
        at[iLigand].charge = newCharge;
      }
    }
  }
  return numDisconnections;
}

/** DisconnectMetals (bCheckMetalValence 0, the standard flags) */
function disconnectMetals(at, numAtoms) {
  const bMetal = new Array(numAtoms).fill(0);
  let numImplH = 0, numDisconnected = 0;
  for (let i = 0; i < numAtoms; i += 1) {
    const val = at[i].valence;
    if (!val && !NUMH(at, i)) continue;
    const bRadOrMultBonds = val === 0 || val !== at[i].chem_bonds_valence || (at[i].radical && at[i].radical !== RADICAL_SINGLET);
    if (!bRadOrMultBonds && ammoniumSaltInfo(at, i).ok) {
      // nothing
    } else if (!bRadOrMultBonds && bIsMetalSalt(at, i)) {
      // nothing
    } else if (bIsMetalToDisconnect(at, i) === 1) {
      const k = NUMH(at, i);
      numImplH += k;
      bMetal[i] = 1 + k;
    }
  }
  if (numImplH) throw new Error("inchi-norm: hydrogens on a disconnected metal (explicit H cations) are not ported");
  for (const want of [0, 1]) {
    for (let i = 0; i < numAtoms; i += 1) {
      if (!bMetal[i]) continue;
      for (let j = at[i].valence - 1; j >= 0; j -= 1) {
        if (j < at[i].valence && (bMetal[at[i].neighbor[j]] ? 1 : 0) === want) {
          numDisconnected += disconnectOneLigand(at, bMetal, numAtoms, i, j);
        }
      }
    }
  }
  if (!numDisconnected) throw new Error("inchi-norm: DisconnectMetals found nothing to disconnect");
  return numDisconnected;
}

// ---------------------------------------------------------------------------
// Create_INChI's preprocessing of one component (ichimake.c, strutil.c, ichinorm.c)
// ---------------------------------------------------------------------------

/**
 * remove_terminal_HDT: terminal explicit H/D/T become implicit hydrogens of
 * their neighbour and move to the end of the array (sorted by isotope, then
 * by their original position). Returns the number of the remaining atoms;
 * `at` is rewritten in place. 0D stereo is not carried (none is handed over).
 */
function removeTerminalHDT(numAtoms, at, bFixTermHChrg) {
  const kMax = 4; // sizeof("HDT")
  const newOrd = new Array(numAtoms).fill(0);
  const newAt = new Array(numAtoms);
  let numHydrogens = 0;
  let numH = 0;
  const hdt = (e) => (e.length !== 1 ? kMax : "HDT".indexOf(e) >= 0 ? "HDT".indexOf(e) : kMax);
  for (let i = 0; i < numAtoms; i += 1) {
    at[i].component = i;
    let k = hdt(at[i].elname);
    if (k === ATW_H || k === ATW_H + 1) {
      at[i].elname = "H";
      at[i].iso_atw_diff = ++k;
    }
    numH += (k !== kMax && at[i].valence === 1 && at[i].chem_bonds_valence === 1 && !NUMH(at, i)) ? 1 : 0;
  }
  if (numH === 2 && numAtoms === 2 && !NUMH(at, 0) && !NUMH(at, 1)) {
    if (at[0].iso_atw_diff >= at[1].iso_atw_diff) { newOrd[0] = 0; newOrd[1] = 1; }
    else { newOrd[0] = 1; newOrd[1] = 0; }
    if (at[newOrd[1]].charge) {
      at[newOrd[0]].charge += at[newOrd[1]].charge;
      at[newOrd[1]].charge = 0;
    }
    newAt[newOrd[0]] = cloneAtom(at[0]);
    newAt[newOrd[1]] = cloneAtom(at[1]);
    numHydrogens = 1;
  } else {
    for (let i = 0; i < numAtoms; i += 1) {
      let n;
      const k = (at[i].elname.length !== 1 || NUMH(at, i)) ? kMax : (at[i].elname === "H") ? at[i].iso_atw_diff : kMax;
      if (k < kMax && at[i].valence === 1 && at[i].chem_bonds_valence === 1
        && ((n = at[i].neighbor[0]) > i || newOrd[n] < numAtoms - numHydrogens)) {
        numHydrogens += 1;
        if (at[i].charge) {
          at[n].charge += at[i].charge;
          at[i].charge = 0;
          if (bFixTermHChrg && i > n) newAt[newOrd[n]].charge = at[n].charge;
        }
        newOrd[i] = numAtoms - numHydrogens;
      } else {
        newOrd[i] = i - numHydrogens;
      }
      newAt[newOrd[i]] = cloneAtom(at[i]);
    }
  }
  if (!numHydrogens) return numAtoms;
  const numOthers = numAtoms - numHydrogens;
  if (numHydrogens > 1) {
    const tail = newAt.slice(numOthers).sort((a, b) => (a.iso_atw_diff - b.iso_atw_diff) || (a.component - b.component));
    for (let i = 0; i < tail.length; i += 1) newAt[numOthers + i] = tail[i];
  }
  for (let i = numOthers; i < numAtoms; i += 1) newOrd[newAt[i].component] = i;
  for (let i = 0; i < numOthers; i += 1) {
    let val = 0;
    for (let k = 0; k < newAt[i].valence; k += 1) {
      const n = newOrd[newAt[i].neighbor[k]];
      if (numOthers <= n) {
        if (newAt[n].iso_atw_diff > 0 && newAt[n].iso_atw_diff < ATW_H + NUM_H_ISOTOPES) {
          newAt[i].num_iso_H[newAt[n].iso_atw_diff - 1] += 1;
        } else {
          newAt[i].num_H += 1;
        }
        newAt[i].chem_bonds_valence = Math.max(0, newAt[i].chem_bonds_valence - 1);
        newAt[n].neighbor[0] = i;
      } else {
        newAt[i].neighbor[val] = newOrd[newAt[i].neighbor[k]];
        newAt[i].bond_type[val] = newAt[i].bond_type[k];
        newAt[i].bond_stereo[val] = newAt[i].bond_stereo[k];
        val += 1;
      }
    }
    newAt[i].valence = val;
  }
  for (let i = 0; i < numAtoms; i += 1) copyAtom(at[i], newAt[i]);
  return numOthers;
}

/** add_DT_to_num_H */
function addDTtoNumH(numAtoms, at) {
  for (let i = 0; i < numAtoms; i += 1) {
    for (let j = 0; j < NUM_H_ISOTOPES; j += 1) at[i].num_H += at[i].num_iso_H[j];
  }
}

/** MarkRingSystemsInp: blocks, cut vertices and ring systems (two DFS passes) */
function markRingSystemsInp(at, numAtoms, start) {
  const nStackAtom = new Array(numAtoms).fill(0);
  const nRingStack = new Array(numAtoms).fill(0);
  const nDfsNumber = new Array(numAtoms).fill(0);
  const nLowNumber = new Array(numAtoms).fill(0);
  const cNeighNumb = new Array(numAtoms).fill(0);
  let nNumRingSystems = 0;
  let u = start;
  let nDfs = 0;
  let nTopStackAtom = -1;
  let nTopRingStack = -1;
  let i, j;
  if (u > numAtoms - 1) throw new Error("inchi-norm: MarkRingSystemsInp overflow");
  nLowNumber[u] = nDfsNumber[u] = ++nDfs;
  nStackAtom[++nTopStackAtom] = u;
  nRingStack[++nTopRingStack] = u;
  let nNumStartChildren = 0;
  do {
    for (;;) {
      i = nStackAtom[nTopStackAtom];
      j = cNeighNumb[i];
      if (at[i].valence > j) {
        cNeighNumb[i] += 1;
        u = at[i].neighbor[j];
        if (!nDfsNumber[u]) {
          nStackAtom[++nTopStackAtom] = u;
          nRingStack[++nTopRingStack] = u;
          nLowNumber[u] = nDfsNumber[u] = ++nDfs;
          nNumStartChildren += i === start ? 1 : 0;
        } else if (!nTopStackAtom || u !== nStackAtom[nTopStackAtom - 1]) {
          if (nDfsNumber[u] < nDfsNumber[i] && nLowNumber[i] > nDfsNumber[u]) nLowNumber[i] = nDfsNumber[u];
        }
        continue;
      }
      cNeighNumb[i] = 0;
      break;
    }
    if (i !== start) {
      u = nStackAtom[nTopStackAtom - 1];
      if (nLowNumber[i] >= nDfsNumber[u]) {
        nNumRingSystems += 1;
        at[u].nBlockSystem = nNumRingSystems;
        if (u !== start || nNumStartChildren > 1) at[u].bCutVertex += 1;
        while (nTopRingStack >= 0) {
          j = nRingStack[nTopRingStack--];
          at[j].nBlockSystem = nNumRingSystems;
          if (i === j) break;
        }
      } else if (nLowNumber[u] > nLowNumber[i]) {
        nLowNumber[u] = nLowNumber[i];
      }
    }
  } while (--nTopStackAtom >= 0);
  nNumRingSystems = 0;
  u = start;
  nDfs = 0;
  nTopStackAtom = -1;
  nTopRingStack = -1;
  nDfsNumber.fill(0);
  cNeighNumb.fill(0);
  nLowNumber[u] = nDfsNumber[u] = ++nDfs;
  nStackAtom[++nTopStackAtom] = u;
  nRingStack[++nTopRingStack] = u;
  do {
    for (;;) {
      i = nStackAtom[nTopStackAtom];
      j = cNeighNumb[i];
      if (at[i].valence > j) {
        cNeighNumb[i] += 1;
        u = at[i].neighbor[j];
        if (!nDfsNumber[u]) {
          nStackAtom[++nTopStackAtom] = u;
          nRingStack[++nTopRingStack] = u;
          nLowNumber[u] = nDfsNumber[u] = ++nDfs;
        } else if (!nTopStackAtom || u !== nStackAtom[nTopStackAtom - 1]) {
          if (nDfsNumber[u] < nDfsNumber[i] && nLowNumber[i] > nDfsNumber[u]) nLowNumber[i] = nDfsNumber[u];
        }
        continue;
      }
      cNeighNumb[i] = 0;
      break;
    }
    if (nDfsNumber[i] === nLowNumber[i]) {
      nNumRingSystems += 1;
      let nNumAtInRingSystem = 0;
      for (j = nTopRingStack; j >= 0; j -= 1) {
        nNumAtInRingSystem += 1;
        if (i === nRingStack[j]) break;
      }
      while (nTopRingStack >= 0) {
        j = nRingStack[nTopRingStack--];
        at[j].nRingSystem = nNumRingSystems;
        at[j].nNumAtInRingSystem = nNumAtInRingSystem;
        if (i === j) break;
      }
    } else if (nTopStackAtom > 0) {
      j = nStackAtom[nTopStackAtom - 1];
      if (nLowNumber[j] > nLowNumber[i]) nLowNumber[j] = nLowNumber[i];
    }
  } while (--nTopStackAtom >= 0);
  return nNumRingSystems;
}

// ---------------------------------------------------------------------------
// ichi_bns.c: the balanced network (BN_STRUCT) and its search, as the
// normalisation uses it - with the alternating-path records (ALTP), the
// edge pass counters, the restore-after-search flags and the H/(-) guards
// (type_TACN) that shared/chem/inchi-bns.js, written for the restoration,
// does not carry. Vertex numbering is the library's: s = 0, t = 1,
// x_i = 2i + 2, y_i = 2i + 3.
// ---------------------------------------------------------------------------

const BN_MAX_ALTP = 16;
const BNS_EDGE_FORBIDDEN_MASK = 1;
const BNS_EDGE_FORBIDDEN_TEMP = 2;
const BNS_EDGE_FORBIDDEN_TEST = 4;

const BNS_VERT_TYPE_ATOM = 0x0001;
const BNS_VERT_TYPE_ENDPOINT = 0x0002;
const BNS_VERT_TYPE_TGROUP = 0x0004;
const BNS_VERT_TYPE_C_POINT = 0x0008;
const BNS_VERT_TYPE_C_GROUP = 0x0010;
const BNS_VERT_TYPE_SUPER_TGROUP = 0x0020;
const BNS_VERT_TYPE_TEMP = 0x0040;
const BNS_VERT_TYPE__AUX = 0x0080;
const BNS_VERT_TYPE_C_NEGATIVE = 0x0100;
const BNS_VERT_TYPE_ACID = 0x0200;
const BNS_VERT_TYPE_CARBON_GR = 0x0400;
const BNS_VERT_TYPE_METAL_GR = 0x0800;
const BNS_VERT_TYPE_ANY_GROUP = BNS_VERT_TYPE_TGROUP | BNS_VERT_TYPE_C_GROUP | BNS_VERT_TYPE_SUPER_TGROUP;
const BNS_VT_C_POS = BNS_VERT_TYPE_C_GROUP;
const BNS_VT_C_NEG = BNS_VERT_TYPE_C_GROUP | BNS_VERT_TYPE_C_NEGATIVE;
const BNS_VT_C_POS_ALL = BNS_VERT_TYPE_SUPER_TGROUP | BNS_VERT_TYPE_C_GROUP;
const BNS_VT_C_NEG_ALL = BNS_VT_C_POS_ALL | BNS_VERT_TYPE_C_NEGATIVE;

const BNS_ADD_SUPER_TGROUP = 1;
const NUM_KINDS_OF_GROUPS = 2;
const BNS_ADD_ATOMS = 2;
const BNS_ADD_EDGES = 1;

const NO_VERTEX = -2;
const BLOSSOM_BASE = -1;
const Vertex_s = 0;
const Vertex_t = 1;
const MAX_BOND_EDGE_CAP = 2;
const AROM_BOND_EDGE_CAP = 1;
const MAX_TGROUP_EDGE_CAP = 2;
const EDGE_FLOW_ST_MASK = 0x3fff;
const EDGE_FLOW_ST_PATH = 0x4000;
const EDGE_FLOW_MASK = 0x3fff;
const EDGE_FLOW_PATH = 0x4000;

const BNS_EF_CHNG_FLOW = 1;
const BNS_EF_RSTR_FLOW = 2;
const BNS_EF_CHNG_RSTR = BNS_EF_CHNG_FLOW | BNS_EF_RSTR_FLOW;
const BNS_EF_CHNG_BONDS = 4;
const BNS_EF_ALTR_BONDS = 8;
const BNS_EF_UPD_RAD_ORI = 16;
const BNS_EF_SET_NOSTEREO = 32;
const BNS_EF_UPD_H_CHARGE = 64;
const BNS_EF_SAVE_ALL = BNS_EF_CHNG_FLOW | BNS_EF_CHNG_BONDS | BNS_EF_UPD_RAD_ORI;
const BNS_EF_ALTR_NS = BNS_EF_ALTR_BONDS | BNS_EF_SET_NOSTEREO;
const BNS_EF_RAD_SRCH = 128;

const BNS_ERR = -9999;
const BNS_WRONG_PARMS = BNS_ERR + 0;
const BNS_OUT_OF_RAM = BNS_ERR + 1;
const BNS_PROGRAM_ERR = BNS_ERR + 2;
const BNS_ALTPATH_OVFL = BNS_ERR + 3;
const BNS_BOND_ERR = BNS_ERR + 4;
const BNS_VERT_EDGE_OVFL = BNS_ERR + 6;
const BNS_SET_ALTP_ERR = BNS_ERR + 7;
const BNS_CPOINT_ERR = BNS_ERR + 8;
const BNS_CANT_SET_BOND = BNS_ERR + 9;
const BNS_CAP_FLOW_ERR = BNS_ERR + 10;
const BNS_RADICAL_ERR = BNS_ERR + 11;
const BNS_REINIT_ERR = BNS_ERR + 12;
const BNS_ALTBOND_ERR = BNS_ERR + 13;
const BNS_TIMEOUT = BNS_ERR + 14;
const BNS_MAX_ERR_VALUE = BNS_ERR + 19;
const IS_BNS_ERROR = (x) => BNS_ERR <= x && x <= BNS_MAX_ERR_VALUE;

const TREE_NOT_IN_M = 0;
const TREE_IN_2 = 1;
const TREE_IN_2BLOSS = 2;
const TREE_IN_1 = 3;

const prim = (v) => v ^ 1;

// MAX_AT_FLOW (ADD_CAPACITY_RADICAL == 1)
function MAX_AT_FLOW(a) {
  return (a.chem_bonds_valence - a.valence)
    + ((isCenterpointElem(a.el_number) || getEndpointValence(a.el_number)) ? (a.radical === RADICAL_DOUBLET ? 1 : 0) : 0);
}

function newStEdge() { return { cap: 0, cap0: 0, flow: 0, flow0: 0, pass: 0 }; }
function newVertex() {
  // iedge is a window into the network's one iedge array: [base offset]
  return { st_edge: newStEdge(), type: 0, num_adj_edges: 0, max_adj_edges: 0, iedge: 0 };
}
function newEdge() {
  return { neighbor1: 0, neighbor12: 0, neigh_ord: [0, 0], cap: 0, cap0: 0, flow: 0, flow0: 0, pass: 0, forbidden: 0 };
}
function clearVertex(v) {
  v.st_edge.cap = v.st_edge.cap0 = v.st_edge.flow = v.st_edge.flow0 = v.st_edge.pass = 0;
  v.type = 0; v.num_adj_edges = 0; v.max_adj_edges = 0; v.iedge = 0;
}

/** an ALTP record: header slots plus the (this, next) neighbour pairs */
function newAltPath(len) {
  return { maxLen: len, delta: 0, overflow: 0, pathLen: 0, start: NO_VERTEX, end: NO_VERTEX, ineigh: [] };
}
const ALTP_MAY_ADD = (ap) => 5 + ap.pathLen < ap.maxLen; // iALTP_NEIGHBOR = 5

/** vert[v].iedge[k] */
const IE = (pBNS, v, k) => pBNS.iedgeArr[pBNS.vert[v].iedge + k];
const setIE = (pBNS, v, k, e) => { pBNS.iedgeArr[pBNS.vert[v].iedge + k] = e; };

/** AllocateAndInitBnStruct */
function allocateAndInitBnStruct(at, numAtoms, nMaxAddAtoms, nMaxAddEdges, maxAltp) {
  let numBonds = 0;
  let numRad = 0;
  nMaxAddEdges += 1; // BNS_RAD_SEARCH
  const maxTg = numAtoms;
  for (let i = 0; i < numAtoms; i += 1) {
    numBonds += at[i].valence;
    numRad += at[i].radical === RADICAL_DOUBLET ? 1 : 0;
  }
  numBonds = Math.trunc(numBonds / 2);
  const numEdges = numBonds;
  let maxVertices = numAtoms + nMaxAddAtoms + maxTg + 1;
  let maxEdges = numEdges + (nMaxAddEdges + NUM_KINDS_OF_GROUPS) * maxVertices + maxTg;
  if (numRad) { maxVertices *= 2; maxEdges *= 2; }
  const maxIedges = 2 * maxEdges;
  const lenAltPath = maxVertices + 5 + 1;
  const pBNS = {
    num_atoms: numAtoms, num_added_atoms: 0, nMaxAddAtoms, num_c_groups: 0, num_t_groups: 0,
    num_vertices: numAtoms, num_bonds: numBonds, num_edges: 0, num_iedges: 0, num_added_edges: 0,
    nMaxAddEdges, max_vertices: maxVertices, max_edges: maxEdges, max_iedges: maxIedges,
    tot_st_cap: 0, tot_st_flow: 0, len_alt_path: lenAltPath, bNotASimplePath: 0, bChangeFlow: 0,
    vert: [], edge: [], iedgeArr: new Array(maxIedges).fill(0),
    alt_path: null, altp: [], max_altp: 0, num_altp: 0,
    pbTautFlags: null, pbTautFlagsDone: null,
    type_TACN: 0, type_T: 0, type_CN: 0, edge_forbidden_mask: 0,
  };
  for (let i = 0; i < maxVertices; i += 1) pBNS.vert.push(newVertex());
  for (let i = 0; i < maxEdges; i += 1) pBNS.edge.push(newEdge());
  let numAltp = 0;
  for (; numAltp < maxAltp && numAltp < BN_MAX_ALTP; numAltp += 1) pBNS.altp.push(newAltPath(lenAltPath));
  pBNS.max_altp = numAltp;
  // vertices: their iedge windows
  pBNS.vert[0].iedge = 0;
  for (let i = 0; i < numAtoms; i += 1) {
    const k = pBNS.vert[i].max_adj_edges = at[i].valence + (nMaxAddEdges + NUM_KINDS_OF_GROUPS);
    pBNS.vert[i + 1].iedge = pBNS.vert[i].iedge + k;
  }
  let totStCap = 0, totStFlow = 0, nEdges = 0;
  for (let i = 0; i < numAtoms; i += 1) {
    const vert = pBNS.vert[i];
    let stFlow = 0;
    let j = 0;
    for (; j < at[i].valence; j += 1) {
      const neigh = at[i].neighbor[j];
      let k = 0;
      for (; k < at[neigh].valence; k += 1) if (at[neigh].neighbor[k] === i) break;
      let bondType = at[i].bond_type[j] & BOND_TYPE_MASK;
      const bondMark = at[i].bond_type[j] & ~BOND_TYPE_MASK;
      if (bondType !== BOND_SINGLE && bondType !== BOND_DOUBLE && bondType !== BOND_TRIPLE) {
        bondType = 1;
        at[i].bond_type[j] = bondMark | bondType;
      }
      let edgeFlow, edgeCap;
      if (neigh > i) {
        const f1 = MAX_AT_FLOW(at[i]);
        const f2 = MAX_AT_FLOW(at[neigh]);
        edgeFlow = bondType - 1;
        if (edgeFlow > MAX_BOND_EDGE_CAP) {
          edgeFlow = 0;
          edgeCap = AROM_BOND_EDGE_CAP;
        } else {
          edgeCap = Math.min(f1, f2);
          edgeCap = Math.min(edgeCap, MAX_BOND_EDGE_CAP);
        }
        const e = pBNS.edge[nEdges];
        e.neighbor1 = i;
        e.neighbor12 = i ^ neigh;
        e.flow = e.flow0 = edgeFlow;
        e.cap = e.cap0 = edgeCap;
        e.neigh_ord[0] = j;
        e.neigh_ord[1] = k;
        e.pass = 0;
        e.forbidden = 0;
        setIE(pBNS, i, j, nEdges);
        setIE(pBNS, neigh, k, nEdges);
        nEdges += 1;
      } else {
        const iedge = IE(pBNS, neigh, k);
        edgeFlow = pBNS.edge[iedge].flow;
      }
      stFlow += edgeFlow;
    }
    vert.num_adj_edges = j;
    vert.st_edge.cap = vert.st_edge.cap0 = MAX_AT_FLOW(at[i]);
    vert.st_edge.flow = vert.st_edge.flow0 = stFlow;
    vert.type = BNS_VERT_TYPE_ATOM;
    totStCap += vert.st_edge.cap;
    totStFlow += vert.st_edge.flow;
  }
  pBNS.num_edges = nEdges;
  pBNS.num_added_edges = 0;
  pBNS.tot_st_cap = totStCap;
  pBNS.tot_st_flow = totStFlow;
  return pBNS;
}

/** AllocateAndInitBnData */
function allocateAndInitBnData(maxNumVertices) {
  maxNumVertices = 2 * maxNumVertices + 2;
  let maxLenPuPv = Math.trunc(maxNumVertices / 2) + 1;
  maxLenPuPv += maxLenPuPv % 2;
  const pBD = {
    BasePtr: new Array(maxNumVertices).fill(NO_VERTEX),
    SwitchEdge: new Array(maxNumVertices),
    Tree: new Array(maxNumVertices).fill(TREE_NOT_IN_M),
    ScanQ: new Array(maxNumVertices).fill(0),
    QSize: -1,
    Pu: new Array(maxLenPuPv).fill(0),
    Pv: new Array(maxLenPuPv).fill(0),
    max_num_vertices: maxNumVertices,
    max_len_Pu_Pv: maxLenPuPv,
    RadEndpoints: new Array(maxLenPuPv).fill(0),
    nNumRadEndpoints: 0,
    RadEdges: new Array(maxLenPuPv).fill(0),
    nNumRadEdges: 0, nNumRadicals: 0, bRadSrchMode: 0,
  };
  for (let i = 0; i < maxNumVertices; i += 1) pBD.SwitchEdge[i] = [NO_VERTEX, 0];
  return pBD;
}

/** ReInitBnData */
function reInitBnData(pBD) {
  for (let i = 0; i <= pBD.QSize; i += 1) {
    const u = pBD.ScanQ[i];
    const v = prim(u);
    pBD.BasePtr[u] = pBD.BasePtr[v] = pBD.SwitchEdge[u][0] = pBD.SwitchEdge[v][0] = NO_VERTEX;
    pBD.Tree[u] = pBD.Tree[v] = TREE_NOT_IN_M;
  }
  pBD.QSize = -1;
  return 0;
}

/** GetVertexDegree */
function getVertexDegree(pBNS, v) {
  const i = Math.trunc(v / 2) - 1;
  if (i >= 0) return pBNS.vert[i].st_edge.cap > 0 ? pBNS.vert[i].num_adj_edges + 1 : 0;
  return pBNS.num_vertices;
}

/** Get2ndEdgeVertex( pBNS, uv ) */
function get2ndEdgeVertex(pBNS, uv) {
  if (uv[1] >= 0) return ((uv[0] - 2) ^ (2 * pBNS.edge[uv[1]].neighbor12 + 1)) + 2;
  if (uv[0] <= 1) return -(1 + uv[1]);
  return uv[0] % 2;
}

/** GetVertexNeighbor: [neighbour, iedge] */
function getVertexNeighbor(pBNS, v, neigh) {
  const i = v - 2;
  if (i >= 0) {
    if (neigh) {
      const iedge = IE(pBNS, i >> 1, neigh - 1);
      const e = pBNS.edge[iedge];
      if (!(e.cap & EDGE_FLOW_MASK) || e.forbidden) return [NO_VERTEX, iedge];
      return [(i ^ (2 * e.neighbor12 + 1)) + 2, iedge];
    }
    const n = v & 1;
    return [n, -(n + 1)];
  }
  if (!(pBNS.vert[neigh].st_edge.cap & EDGE_FLOW_ST_MASK)) return [NO_VERTEX, 0];
  const n = 2 * neigh + 2 + (v & 1);
  return [n, -(n + 1)];
}

/** GetEdgePointer: [edge object, bBackward, s_or_t] or [null, BNS_WRONG_PARMS, 0] */
function getEdgePointer(pBNS, u, v, iuv) {
  const i = Math.trunc(u / 2) - 1;
  const j = Math.trunc(v / 2) - 1;
  if (i >= 0) {
    if (j >= 0) {
      if ((u + v) % 2) return [pBNS.edge[iuv], u & 1, 0];
    } else if (v >= 0 && !((u + v) % 2)) {
      return [pBNS.vert[i].st_edge, !(v & 1) ? 1 : 0, v + 3];
    }
  } else if (j >= 0 && u >= 0 && !((u + v) % 2)) {
    return [pBNS.vert[j].st_edge, u & 1, u + 1];
  }
  return [null, BNS_WRONG_PARMS, 0];
}

/** rescap */
function rescap(pBNS, u, v, iuv) {
  const [e, back] = getEdgePointer(pBNS, u, v, iuv);
  if (IS_BNS_ERROR(back)) return back;
  const f = e.flow & EDGE_FLOW_MASK;
  return back ? f : e.cap - f;
}

/** rescap_mark */
function rescapMark(pBNS, u, v, iuv) {
  const [e, back] = getEdgePointer(pBNS, u, v, iuv);
  if (IS_BNS_ERROR(back)) return back;
  let f = e.flow & EDGE_FLOW_MASK;
  if (!back) f = e.cap - f;
  if (e.flow & EDGE_FLOW_PATH) {
    pBNS.bNotASimplePath += 1;
    f = Math.trunc(f / 2);
  } else {
    e.flow |= EDGE_FLOW_PATH;
  }
  return f;
}

/** AugmentEdge */
function augmentEdge(pBNS, u, v, iuv, delta, bReverse, bChangeFlow) {
  const [e, bBackward, sOrT] = getEdgePointer(pBNS, u, v, iuv);
  if (IS_BNS_ERROR(bBackward)) return bBackward;
  let ret = 0;
  if (bBackward) delta = -delta;
  let f;
  if (sOrT) {
    const pst = e;
    let flow = pst.flow;
    f = (flow & EDGE_FLOW_ST_MASK) + delta;
    if (!delta) {
      pst.flow = pst.flow & ~EDGE_FLOW_ST_PATH;
    } else {
      const cap = pst.cap;
      if (f < 0 || f > cap) {
        ret = BNS_WRONG_PARMS;
      } else {
        if (!(bChangeFlow & BNS_EF_CHNG_FLOW)) f -= delta;
        else if (delta) pst.pass += 1;
        flow = (flow & ~(EDGE_FLOW_ST_PATH | EDGE_FLOW_ST_MASK)) + f;
        pst.flow = flow;
        const ap = pBNS.alt_path;
        if (bReverse) {
          switch (sOrT) {
            case 1: ap.end = Math.trunc(v / 2) - 1; break;
            case 4: ap.start = Math.trunc(u / 2) - 1; ap.delta = delta; break;
            default: ret = BNS_WRONG_PARMS; break;
          }
        } else {
          switch (sOrT) {
            case 1: ap.start = Math.trunc(v / 2) - 1; ap.delta = delta; break;
            case 4: ap.end = Math.trunc(u / 2) - 1; break;
            default: ret = BNS_WRONG_PARMS; break;
          }
        }
      }
    }
  } else {
    f = (e.flow & EDGE_FLOW_MASK) + delta;
    if (!delta) {
      e.flow &= ~EDGE_FLOW_PATH;
    } else if (f < 0 || f > e.cap) {
      ret = BNS_WRONG_PARMS;
    } else {
      const iu = Math.trunc(u / 2) - 1;
      const iv = Math.trunc(v / 2) - 1;
      if (!(bChangeFlow & BNS_EF_CHNG_FLOW)) f -= delta;
      else if (delta) e.pass += 1;
      e.flow = (e.flow & ~(EDGE_FLOW_PATH | EDGE_FLOW_MASK)) | f;
      const ap = pBNS.alt_path;
      if (ALTP_MAY_ADD(ap)) {
        const indx = bReverse ? (e.neighbor1 === iv ? 1 : 0) : (e.neighbor1 === iu ? 1 : 0);
        ap.ineigh[ap.pathLen] = [e.neigh_ord[1 - indx], e.neigh_ord[indx]];
        ap.pathLen += 1;
      } else {
        ap.overflow = 1;
        ret = BNS_ALTPATH_OVFL;
      }
    }
  }
  return ret ? ret : f;
}

/** FindBase */
function findBase(u, BasePtr) {
  if (BasePtr[u] === NO_VERTEX) return NO_VERTEX;
  if (BasePtr[u] === BLOSSOM_BASE) return u;
  const b = findBase(BasePtr[u], BasePtr);
  BasePtr[u] = b;
  return b;
}

/** FindPathToVertex_s: the last index of the path of blossom bases to s */
function findPathToVertexS(x, SwitchEdge, BasePtr, Path, MaxPathLen) {
  let i = 0;
  Path[i] = x;
  while (x !== Vertex_s) {
    x = findBase(SwitchEdge[x][0], BasePtr);
    if (++i < MaxPathLen) Path[i] = x;
    else return BNS_WRONG_PARMS;
  }
  return i;
}

/** MakeBlossom */
function makeBlossom(pBNS, pBD, u, v, iuv, bU, bV) {
  const { ScanQ, Pu, Pv, SwitchEdge, BasePtr, Tree } = pBD;
  const lenPu = findPathToVertexS(bU, SwitchEdge, BasePtr, Pu, pBD.max_len_Pu_Pv);
  if (IS_BNS_ERROR(lenPu)) return lenPu;
  const lenPv = findPathToVertexS(bV, SwitchEdge, BasePtr, Pv, pBD.max_len_Pu_Pv);
  if (IS_BNS_ERROR(lenPv)) return lenPv;
  let i = lenPu;
  let j = lenPv;
  while (i >= 0 && j >= 0 && Pu[i] === Pv[j]) { i -= 1; j -= 1; }
  i += 1;
  let w = Pu[i];
  let z = SwitchEdge[w][0];
  let izw = SwitchEdge[w][1];
  while (w !== Vertex_s && rescap(pBNS, z, w, izw) >= 2) {
    i += 1;
    w = Pu[i];
    z = SwitchEdge[w][0];
    izw = SwitchEdge[w][1];
  }
  const mark = (x, m) => { if (Tree[x] < m) Tree[x] = m; };
  for (let k = i - 1; k >= 0; k -= 1) {
    z = Pu[k];
    BasePtr[z] = w;
    BasePtr[prim(z)] = w;
    if (!(Tree[prim(z)] >= TREE_IN_2BLOSS)) {
      SwitchEdge[prim(z)][0] = prim(v);
      SwitchEdge[prim(z)][1] = iuv;
      pBD.QSize += 1;
      ScanQ[pBD.QSize] = prim(z);
      mark(prim(z), TREE_IN_2BLOSS);
    }
  }
  for (let k = j; k >= 0; k -= 1) {
    z = Pv[k];
    BasePtr[z] = w;
    BasePtr[prim(z)] = w;
    if (!(Tree[prim(z)] >= TREE_IN_2BLOSS)) {
      SwitchEdge[prim(z)][0] = u;
      SwitchEdge[prim(z)][1] = iuv;
      pBD.QSize += 1;
      ScanQ[pBD.QSize] = prim(z);
      mark(prim(z), TREE_IN_2BLOSS);
    }
  }
  if (!(Tree[prim(w)] >= TREE_IN_2BLOSS)) {
    SwitchEdge[prim(w)][0] = u;
    SwitchEdge[prim(w)][1] = iuv;
    pBD.QSize += 1;
    ScanQ[pBD.QSize] = prim(w);
    mark(prim(w), TREE_IN_2BLOSS);
  }
  return w;
}

/** FindPathCap */
function findPathCap(pBNS, SwitchEdge, x, y, delta) {
  const w = SwitchEdge[y][0];
  const z = get2ndEdgeVertex(pBNS, SwitchEdge[y]);
  const iwz = SwitchEdge[y][1];
  const cap = rescapMark(pBNS, w, z, iwz);
  if (IS_BNS_ERROR(cap)) return cap;
  if (cap < delta) delta = cap;
  if (w !== x) delta = Math.min(findPathCap(pBNS, SwitchEdge, x, w, delta), delta);
  if (z !== y) delta = Math.min(findPathCap(pBNS, SwitchEdge, prim(y), prim(z), delta), delta);
  return delta;
}

/** PullFlow */
function pullFlow(pBNS, SwitchEdge, x, y, delta, bReverse, bChangeFlow) {
  const w = SwitchEdge[y][0];
  const z = get2ndEdgeVertex(pBNS, SwitchEdge[y]);
  const iwz = SwitchEdge[y][1];
  let ret = 0;
  if (bReverse) {
    if (z !== y) ret = pullFlow(pBNS, SwitchEdge, prim(y), prim(z), delta, 1 - bReverse, bChangeFlow);
    if (!IS_BNS_ERROR(ret)) ret = augmentEdge(pBNS, w, z, iwz, delta, bReverse, bChangeFlow);
    if (w !== x && !IS_BNS_ERROR(ret)) ret = pullFlow(pBNS, SwitchEdge, x, w, delta, bReverse, bChangeFlow);
  } else {
    if (w !== x && !IS_BNS_ERROR(ret)) ret = pullFlow(pBNS, SwitchEdge, x, w, delta, bReverse, bChangeFlow);
    if (!IS_BNS_ERROR(ret)) ret = augmentEdge(pBNS, w, z, iwz, delta, bReverse, bChangeFlow);
    if (z !== y && !IS_BNS_ERROR(ret)) ret = pullFlow(pBNS, SwitchEdge, prim(y), prim(z), delta, 1 - bReverse, bChangeFlow);
  }
  return ret;
}

/** GetPrevVertex: [vertex, iuv] */
function getPrevVertex(pBNS, y, SwitchEdge) {
  let w = SwitchEdge[y][0];
  let z = get2ndEdgeVertex(pBNS, SwitchEdge[y]);
  let iwy = SwitchEdge[y][1];
  if (z === y) return [w, iwy];
  const x2 = prim(y);
  let y2 = prim(z);
  while (y2 !== NO_VERTEX) {
    w = SwitchEdge[y2][0];
    z = get2ndEdgeVertex(pBNS, SwitchEdge[y2]);
    iwy = SwitchEdge[y2][1];
    if (w === x2) return [(y + z) % 2 ? z : prim(z), iwy];
    if (w === y2) return [NO_VERTEX, iwy];
    y2 = w;
  }
  return [y2, iwy];
}

/** bIgnoreVertexNonTACN_atom */
function bIgnoreVertexNonTACNAtom(pBNS, u, v) {
  let numAllowed = 0, numFoundGroups = 0;
  if (!pBNS.type_TACN || u <= 1 || v <= 1 || (pBNS.vert[Math.trunc(v / 2) - 1].type & pBNS.type_TACN)) return 0;
  if (!pBNS.type_T || !pBNS.type_CN) return 0;
  let uIsTaut;
  const tu = pBNS.vert[Math.trunc(u / 2) - 1].type;
  if ((uIsTaut = (tu & pBNS.type_T) === pBNS.type_T) || ((tu & pBNS.type_CN) === pBNS.type_CN)) {
    const degree = getVertexDegree(pBNS, v);
    for (let i = 0; i < degree; i += 1) {
      const [w, ivw] = getVertexNeighbor(pBNS, v, i);
      if (w === NO_VERTEX || w <= 1) continue;
      if (w !== u && rescap(pBNS, v, w, ivw) > 0) {
        numAllowed += 1;
        const tw = pBNS.vert[Math.trunc(w / 2) - 1].type;
        if (uIsTaut ? ((tw & pBNS.type_CN) === pBNS.type_CN) : ((tw & pBNS.type_T) === pBNS.type_T)) numFoundGroups += 1;
      }
    }
    if (numFoundGroups && numAllowed === 1) return 1;
  }
  return 0;
}

/** bIgnoreVertexNonTACN_group */
function bIgnoreVertexNonTACNGroup(pBNS, v, w, SwitchEdge) {
  if (v <= 1 || w <= 1) return 0;
  if (!pBNS.type_TACN || (pBNS.vert[Math.trunc(v / 2) - 1].type & pBNS.type_TACN)) return 0;
  if (!pBNS.type_T || !pBNS.type_CN) return 0;
  const [u, iuv] = getPrevVertex(pBNS, v, SwitchEdge);
  if (u === NO_VERTEX || iuv < 0) return 0;
  const e = pBNS.edge[iuv];
  const ui = Math.trunc(u / 2) - 1;
  const vi = Math.trunc(v / 2) - 1;
  if ((e.neighbor1 !== ui && e.neighbor1 !== vi) || ((e.neighbor12 ^ ui) !== vi)) return 0;
  const tu = pBNS.vert[ui].type;
  const tw = pBNS.vert[Math.trunc(w / 2) - 1].type;
  let uIsTaut = 0, wIsTaut = 0;
  if (((uIsTaut = ((tu & pBNS.type_T) === pBNS.type_T) ? 1 : 0) || ((tu & pBNS.type_CN) === pBNS.type_CN))
    && ((wIsTaut = ((tw & pBNS.type_T) === pBNS.type_T) ? 1 : 0) || ((tw & pBNS.type_CN) === pBNS.type_CN))
    && uIsTaut + wIsTaut === 1) {
    return 1;
  }
  return 0;
}

/** BalancedNetworkSearch, as the normalisation runs it */
function bnsSearch(pBNS, pBD, bChangeFlow) {
  const { BasePtr, SwitchEdge, Tree, ScanQ } = pBD;
  const bRadSearch = (BNS_EF_RAD_SRCH & bChangeFlow) && pBD.RadEndpoints;
  let bRadSrchMode = RAD_SRCH_NORM;
  let bRadSearchPrelim = 0;
  if (bRadSearch) {
    pBD.nNumRadEndpoints = 0;
    bRadSrchMode = pBD.bRadSrchMode;
    bRadSearchPrelim = pBNS.type_TACN && bRadSrchMode === RAD_SRCH_NORM;
  }
  let ret = 0;
  let k = 0;
  pBD.QSize = 0;
  ScanQ[0] = Vertex_s;
  BasePtr[Vertex_t] = Vertex_s;
  BasePtr[Vertex_s] = BLOSSOM_BASE;
  Tree[Vertex_s] = TREE_IN_1;
  const mark = (x, m) => { if (Tree[x] < m) Tree[x] = m; };
  do {
    const u = ScanQ[k];
    let bU = findBase(u, BasePtr);
    const degree = getVertexDegree(pBNS, u);
    let n = 0;
    for (let i = 0; i < degree; i += 1) {
      const [v, iuv] = getVertexNeighbor(pBNS, u, i);
      if (v === NO_VERTEX) continue;
      if (!k && bRadSrchMode === RAD_SRCH_FROM_FICT && Math.trunc(v / 2) <= pBNS.num_atoms) continue;
      if (bRadSearchPrelim && Math.trunc(v / 2) > pBNS.num_atoms) continue;
      if ((SwitchEdge[u][0] !== v || get2ndEdgeVertex(pBNS, SwitchEdge[u]) !== u)
        && (ret = rescap(pBNS, u, v, iuv)) > 0) {
        if (pBNS.type_TACN) {
          if (bIgnoreVertexNonTACNAtom(pBNS, u, v)) continue;
          if (bIgnoreVertexNonTACNGroup(pBNS, u, v, SwitchEdge)) continue;
        }
        const bV = findBase(v, BasePtr);
        if (bV === NO_VERTEX) {
          pBD.QSize += 1;
          ScanQ[pBD.QSize] = v;
          mark(v, TREE_IN_1);
          mark(prim(v), TREE_IN_2);
          SwitchEdge[v][0] = u;
          SwitchEdge[v][1] = iuv;
          BasePtr[prim(v)] = v;
          BasePtr[v] = BLOSSOM_BASE;
          n += 1;
        } else if (Tree[prim(v)] >= TREE_IN_2BLOSS
          && (SwitchEdge[prim(u)][0] !== prim(v) || get2ndEdgeVertex(pBNS, SwitchEdge[prim(u)]) !== prim(u))
          && bU !== bV
          && !(pBNS.type_TACN && bIgnoreVertexNonTACNGroup(pBNS, prim(v), u, SwitchEdge))) {
          n += 1;
          const w = makeBlossom(pBNS, pBD, u, v, iuv, bU, bV);
          if (IS_BNS_ERROR(w)) return w;
          bU = w;
          if (prim(w) === Vertex_t) {
            let delta = findPathCap(pBNS, SwitchEdge, Vertex_s, Vertex_t, 10000);
            if (IS_BNS_ERROR(delta)) return delta;
            if (delta) pBNS.bChangeFlow |= bChangeFlow & BNS_EF_CHNG_FLOW;
            ret = pullFlow(pBNS, SwitchEdge, Vertex_s, Vertex_t, delta, 0, bChangeFlow);
            return IS_BNS_ERROR(ret) ? ret : delta;
          }
        }
      } else if (IS_BNS_ERROR(ret)) {
        return ret;
      }
    }
    if (bRadSearch && !n) {
      // the search stopped at u
      n = registerRadEndpoint(pBNS, pBD, u);
      if (IS_BNS_ERROR(n)) return n;
    }
    k += 1;
  } while (k <= pBD.QSize);
  return 0;
}

const RAD_SRCH_NORM = 0;
const RAD_SRCH_FROM_FICT = 1;

/** RegisterRadEndpoint: the radical a dead end of the search was reached from */
function registerRadEndpoint(pBNS, pBD, u) {
  const { SwitchEdge } = pBD;
  const atomOf = (x) => Math.trunc(x / 2) - 1;
  const stFull = (w) => pBNS.vert[w].st_edge.cap === (pBNS.vert[w].st_edge.flow & EDGE_FLOW_ST_MASK);
  switch (pBD.bRadSrchMode) {
    case RAD_SRCH_NORM: {
      let numFound = 0;
      while (u > Vertex_t && (u % 2 || Math.trunc(u / 2) > pBNS.num_atoms)) u = getPrevVertex(pBNS, u, SwitchEdge)[0];
      const w = atomOf(u);
      if (Vertex_t < u && w < pBNS.num_atoms && stFull(w)) {
        let v = u;
        const uLast = u;
        while (v > Vertex_t) {
          u = v;
          v = getPrevVertex(pBNS, u, SwitchEdge)[0];
        }
        if (!(u % 2) && Vertex_t < u && (u = atomOf(u)) < pBNS.num_atoms
          && pBNS.vert[u].st_edge.cap > (pBNS.vert[u].st_edge.flow & EDGE_FLOW_ST_MASK)) {
          for (v = uLast; v > Vertex_t; v = getPrevVertex(pBNS, v, SwitchEdge)[0]) {
            let v2;
            if (!(v % 2) && (v2 = atomOf(v)) < pBNS.num_atoms && stFull(v2)) {
              if (pBNS.type_TACN) throw new Error("inchi-norm: bRadChangesAtomType (a radical search with acid types) is not ported");
              let i = 0;
              for (; i < pBD.nNumRadEndpoints; i += 2) {
                if (u === pBD.RadEndpoints[i] && v2 === pBD.RadEndpoints[i + 1]) break;
              }
              if (i >= pBD.nNumRadEndpoints) {
                if (pBD.nNumRadEndpoints + 2 <= pBD.max_num_vertices) {
                  pBD.RadEndpoints[pBD.nNumRadEndpoints++] = u;
                  pBD.RadEndpoints[pBD.nNumRadEndpoints++] = v2;
                  numFound += 1;
                } else {
                  return BNS_VERT_EDGE_OVFL;
                }
              }
            }
          }
          if (numFound) return 1;
        }
      }
      break;
    }
    case RAD_SRCH_FROM_FICT: {
      let v = u;
      let w = NO_VERTEX;
      u = NO_VERTEX;
      while (v > Vertex_t) {
        u = v;
        if (!(v % 2) && Math.trunc(v / 2) <= pBNS.num_atoms
          && pBNS.vert[Math.trunc(v / 2) - 1].st_edge.cap - pBNS.vert[Math.trunc(v / 2) - 1].st_edge.flow < 2) w = v;
        v = getPrevVertex(pBNS, u, SwitchEdge)[0];
      }
      v = Math.trunc(u / 2) - 1;
      if (w === NO_VERTEX || u === NO_VERTEX || w % 2 || u === w || v < pBNS.num_atoms
        || pBNS.vert[v].st_edge.cap === pBNS.vert[v].st_edge.flow || (w = Math.trunc(w / 2) - 1) >= pBNS.num_atoms) break;
      u = v;
      let i = 0;
      for (; i < pBD.nNumRadEndpoints; i += 2) {
        if (u === pBD.RadEndpoints[i] && w === pBD.RadEndpoints[i + 1]) break;
      }
      if (i >= pBD.nNumRadEndpoints) {
        if (pBD.nNumRadEndpoints + 2 <= pBD.max_num_vertices) {
          pBD.RadEndpoints[pBD.nNumRadEndpoints++] = u;
          pBD.RadEndpoints[pBD.nNumRadEndpoints++] = w;
          return 1;
        }
        return BNS_VERT_EDGE_OVFL;
      }
      break;
    }
    default:
      break;
  }
  return 0;
}

/** RunBalancedNetworkSearch */
function runBnsSearch(pBNS, pBD, bChangeFlow) {
  let delta = 0;
  let nSumDelta = 0;
  for (let pass = 0; pass < pBNS.max_altp; pass += 1) {
    pBNS.alt_path = pBNS.altp[pass];
    pBNS.bChangeFlow = 0;
    delta = bnsSearch(pBNS, pBD, bChangeFlow);
    reInitBnData(pBD);
    if (delta > 0) {
      pBNS.num_altp += 1;
      nSumDelta += Math.abs(delta);
    } else {
      break;
    }
  }
  if (IS_BNS_ERROR(delta)) return delta;
  return nSumDelta;
}

/** ReInitBnStructAltPaths */
function reInitBnStructAltPaths(pBNS) {
  let i = 0;
  for (; i < pBNS.max_altp && i < BN_MAX_ALTP; i += 1) {
    const ap = pBNS.altp[i];
    ap.delta = 0;
    ap.pathLen = 0;
    ap.start = NO_VERTEX;
    ap.end = NO_VERTEX;
  }
  pBNS.alt_path = null;
  pBNS.num_altp = 0;
  return i;
}

/** ReInitBnStruct */
function reInitBnStruct(pBNS, at, numAt, bRemoveGroupsFromAtoms) {
  let ret = 0;
  let i = 0;
  for (let k = 0; k < pBNS.num_edges; k += 1) if (pBNS.edge[k].pass) i += 1;
  ret += i * 100;
  for (let vfict = pBNS.num_atoms; vfict < pBNS.num_vertices; vfict += 1) {
    for (let kfict = 0; kfict < pBNS.vert[vfict].num_adj_edges; kfict += 1) {
      const iedgefict = IE(pBNS, vfict, kfict);
      const endpoint = pBNS.edge[iedgefict].neighbor12 ^ vfict;
      if (bRemoveGroupsFromAtoms && endpoint < numAt) {
        at[endpoint].c_point = 0;
        at[endpoint].endpoint = 0;
      }
      for (let k = 0; k < pBNS.vert[endpoint].num_adj_edges; k += 1) {
        const iedge = IE(pBNS, endpoint, k);
        const centerpoint = pBNS.edge[iedge].neighbor12 ^ endpoint;
        const e = pBNS.edge[iedge];
        e.cap = e.cap0;
        e.flow = e.flow0;
        e.pass = 0;
        e.forbidden &= pBNS.edge_forbidden_mask;
        pBNS.vert[centerpoint].st_edge.cap = pBNS.vert[centerpoint].st_edge.cap0;
        pBNS.vert[centerpoint].st_edge.flow = pBNS.vert[centerpoint].st_edge.flow0;
      }
      pBNS.vert[endpoint].st_edge.cap = pBNS.vert[endpoint].st_edge.cap0;
      pBNS.vert[endpoint].st_edge.flow = pBNS.vert[endpoint].st_edge.flow0;
      pBNS.vert[endpoint].type &= BNS_VERT_TYPE_ATOM;
    }
  }
  if (pBNS.num_edges > pBNS.num_bonds) {
    for (i = 0; i < pBNS.num_atoms; i += 1) {
      pBNS.vert[i].num_adj_edges = pBNS.vert[i].max_adj_edges - pBNS.nMaxAddEdges - NUM_KINDS_OF_GROUPS;
    }
  }
  reInitBnStructAltPaths(pBNS);
  pBNS.num_vertices = pBNS.num_atoms;
  pBNS.num_edges = pBNS.num_bonds;
  pBNS.num_added_atoms = 0;
  pBNS.num_t_groups = 0;
  pBNS.num_c_groups = 0;
  pBNS.num_added_edges = 0;
  return ret;
}

/** RestoreEdgeFlow */
function restoreEdgeFlow(edge, delta, bChangeFlow) {
  switch (bChangeFlow & BNS_EF_CHNG_RSTR) {
    case BNS_EF_CHNG_FLOW: edge.flow0 = edge.flow; break;
    case BNS_EF_CHNG_RSTR: edge.flow = edge.flow - delta; break;
    default: break;
  }
  return 0;
}

/** RestoreBnStructFlow */
function restoreBnStructFlow(pBNS, bChangeFlow) {
  let err = 0;
  for (let pass = pBNS.num_altp - 1; pass >= 0; pass -= 1) {
    const ap = pBNS.alt_path = pBNS.altp[pass];
    let v1 = ap.start;
    const n = ap.pathLen;
    let delta = ap.delta;
    const vLast = ap.end;
    let v2 = NO_VERTEX;
    if ((bChangeFlow & BNS_EF_CHNG_RSTR) === BNS_EF_CHNG_RSTR) pBNS.vert[v1].st_edge.flow -= delta;
    else if ((bChangeFlow & BNS_EF_SAVE_ALL) === BNS_EF_SAVE_ALL) pBNS.vert[v1].st_edge.flow0 = pBNS.vert[v1].st_edge.flow;
    for (let i = 0; i < n; i += 1, delta = -delta, v1 = v2) {
      const ineigh1 = ap.ineigh[i][0];
      const edge = pBNS.edge[IE(pBNS, v1, ineigh1)];
      v2 = edge.neighbor12 ^ v1;
      restoreEdgeFlow(edge, delta, bChangeFlow);
      edge.pass = 0;
    }
    if (v2 !== vLast) {
      err = BNS_PROGRAM_ERR;
    } else if ((bChangeFlow & BNS_EF_CHNG_RSTR) === BNS_EF_CHNG_RSTR) {
      pBNS.vert[v2].st_edge.flow += delta;
    } else if ((bChangeFlow & BNS_EF_SAVE_ALL) === BNS_EF_SAVE_ALL) {
      pBNS.vert[v2].st_edge.flow0 = pBNS.vert[v2].st_edge.flow;
    }
  }
  return err ? err : 0;
}

/** SetAtomBondType on at[v1].bond_type[i1] and its twin at[v2].bond_type[i2] */
function setAtomBondType(edge, at, v1, i1, v2, i2, delta, bChangeFlow) {
  let flow1, flow2, ret = 0, bondMark = 0, bondType, newBondType;
  if (!edge.pass) return 0;
  switch (bChangeFlow & BNS_EF_CHNG_RSTR) {
    case 0: case BNS_EF_RSTR_FLOW: flow1 = edge.flow0; flow2 = flow1 + delta; break;
    case BNS_EF_CHNG_FLOW: case BNS_EF_CHNG_RSTR: flow2 = edge.flow; flow1 = edge.flow0; break;
    default: return 0;
  }
  const bt12 = at[v1].bond_type[i1];
  if ((bChangeFlow & BNS_EF_CHNG_BONDS) && (bChangeFlow & BNS_EF_ALTR_NS) !== BNS_EF_ALTR_NS) {
    newBondType = flow2 + BOND_SINGLE;
    if (bt12 !== newBondType) {
      at[v1].bond_type[i1] = at[v2].bond_type[i2] = newBondType;
      ret += 1;
    }
    return ret;
  }
  if (!(bChangeFlow & BNS_EF_ALTR_BONDS)) return ret;
  if (flow1 === flow2) return ret;
  if (flow1 > flow2) { const tmp = flow1; flow1 = flow2; flow2 = tmp; }
  switch (bondType = (bt12 & BOND_TYPE_MASK)) {
    case BOND_SINGLE: case BOND_DOUBLE: case BOND_TRIPLE:
      if (flow1 === 0 && flow2 === 1) {
        if (bChangeFlow & BNS_EF_SET_NOSTEREO) { bondMark = BOND_MARK_ALT12NS; bondType = BOND_ALT12NS; }
        else { bondMark = BOND_MARK_ALT12; bondType = BOND_ALTERN; }
      } else if (flow1 === 0 && flow2 === 2) { bondMark = BOND_MARK_ALT13; bondType = BOND_ALT_13; }
      else if (flow1 === 1 && flow2 === 2) { bondMark = BOND_MARK_ALT23; bondType = BOND_ALT_23; }
      else return BNS_BOND_ERR;
      break;
    case BOND_TAUTOM:
      if (flow1 === 0 && flow2 === 1) bondMark = BOND_MARK_ALT12NS;
      else if (flow1 === 1 && flow2 === 2) bondMark = BOND_MARK_ALT23;
      else return BNS_BOND_ERR;
      break;
    default: {
      newBondType = bondType;
      bondMark = bt12 & BOND_MARK_MASK;
      switch (bondMark) {
        case BOND_MARK_ALT12:
          if ((bChangeFlow & BNS_EF_SET_NOSTEREO) && flow1 === 0 && flow2 === 1) {
            bondMark = BOND_MARK_ALT12NS;
            newBondType = BOND_ALT12NS;
            break;
          }
        // falls through
        case BOND_MARK_ALT12NS:
          if (flow1 === 2 || flow2 === 2) { bondMark = BOND_MARK_ALT123; newBondType = BOND_ALT_123; }
          break;
        case BOND_MARK_ALT13:
          if (flow1 === 1 || flow2 === 1) { bondMark = BOND_MARK_ALT123; newBondType = BOND_ALT_123; }
          break;
        case BOND_MARK_ALT23:
          if (flow1 === 0 || flow2 === 0) { bondMark = BOND_MARK_ALT123; newBondType = BOND_ALT_123; }
          break;
        case BOND_MARK_ALT123:
          break;
        case 0:
          if (flow1 === 0 && flow2 === 1) bondMark = BOND_MARK_ALT12;
          else if (flow1 === 0 && flow2 === 2) bondMark = BOND_MARK_ALT13;
          else if (flow1 === 1 && flow2 === 2) bondMark = BOND_MARK_ALT23;
          else return BNS_BOND_ERR;
          break;
        default:
          return BNS_BOND_ERR;
      }
      switch (bondType) {
        case BOND_TAUTOM: break;
        case BOND_ALTERN: case BOND_ALT12NS: case BOND_ALT_123: case BOND_ALT_13: case BOND_ALT_23:
          bondType = newBondType; break;
        default: return BNS_BOND_ERR;
      }
    }
  }
  newBondType = bondType | bondMark;
  if (newBondType !== bt12) {
    at[v1].bond_type[i1] = at[v2].bond_type[i2] = newBondType;
    ret += 1;
  }
  return ret;
}

/** SetBondsFromBnStructFlow */
function setBondsFromBnStructFlow(pBNS, at, numAtoms, bChangeFlow0) {
  let ret = 0, err = 0;
  const bChangeFlow = bChangeFlow0 & ~BNS_EF_SET_NOSTEREO;
  for (let pass = pBNS.num_altp - 1; pass >= 0; pass -= 1) {
    const ap = pBNS.alt_path = pBNS.altp[pass];
    let v1 = ap.start;
    const n = ap.pathLen;
    let delta = ap.delta;
    const vLast = ap.end;
    let bChangeFlowAdd;
    if ((bChangeFlow0 & BNS_EF_SET_NOSTEREO)
      && (pBNS.vert[v1].st_edge.cap0 > pBNS.vert[v1].st_edge.flow0
        || pBNS.vert[vLast].st_edge.cap0 > pBNS.vert[vLast].st_edge.flow0)) {
      bChangeFlowAdd = BNS_EF_SET_NOSTEREO;
      ret |= 2;
    } else {
      bChangeFlowAdd = 0;
    }
    if ((bChangeFlow & BNS_EF_CHNG_RSTR) !== BNS_EF_CHNG_RSTR
      && (bChangeFlow & BNS_EF_SAVE_ALL) === BNS_EF_SAVE_ALL && v1 < numAtoms) {
      throw new Error("inchi-norm: SetAtomRadAndChemValFromVertexCapFlow is not ported");
    }
    pBNS.vert[v1].st_edge.pass = 0;
    let v0 = NO_VERTEX;
    let v2 = NO_VERTEX;
    for (let i = 0; i < n; i += 1, delta = -delta, v0 = v1, v1 = v2) {
      const ineigh1 = ap.ineigh[i][0];
      const ineigh2 = ap.ineigh[i][1];
      const edge = pBNS.edge[IE(pBNS, v1, ineigh1)];
      v2 = edge.neighbor12 ^ v1;
      if ((bChangeFlow & BNS_EF_CHNG_BONDS) && v1 < numAtoms) {
        if (v0 >= numAtoms && v2 < numAtoms) at[v1].chem_bonds_valence += delta;
        else if (v0 < numAtoms && v2 >= numAtoms && v0 !== NO_VERTEX) at[v1].chem_bonds_valence -= delta;
      }
      if (!edge.pass) continue;
      if (v1 < numAtoms && ineigh1 < at[v1].valence && v2 < numAtoms && ineigh2 < at[v2].valence) {
        if ((bChangeFlow0 & BNS_EF_ALTR_NS) === BNS_EF_ALTR_NS && (bChangeFlow0 & BNS_EF_SAVE_ALL) === BNS_EF_SAVE_ALL) {
          bChangeFlowAdd = at[v1].nRingSystem !== at[v2].nRingSystem ? BNS_EF_ALTR_NS : 0;
        }
        const r = setAtomBondType(edge, at, v1, ineigh1, v2, ineigh2, delta, bChangeFlow | bChangeFlowAdd);
        if (r < 0) err = BNS_PROGRAM_ERR;
        else ret |= r > 0 ? 1 : 0;
      }
      edge.pass = 0;
    }
    if (v2 !== vLast) {
      err = BNS_PROGRAM_ERR;
    } else if ((bChangeFlow & BNS_EF_CHNG_RSTR) !== BNS_EF_CHNG_RSTR
      && (bChangeFlow & BNS_EF_SAVE_ALL) === BNS_EF_SAVE_ALL && v2 < numAtoms) {
      throw new Error("inchi-norm: SetAtomRadAndChemValFromVertexCapFlow is not ported");
    }
    pBNS.vert[v2].st_edge.pass = 0;
  }
  return err ? err : ret;
}

/** nBondsValenceInpAt: [valence, nAltBonds, nNumWrong] */
function nBondsValenceInpAt(a) {
  let nBondsValence = 0, nAltBonds = 0, nNumWrong = 0;
  for (let j = 0; j < a.valence; j += 1) {
    const bt = a.bond_type[j] & BOND_TYPE_MASK;
    switch (bt) {
      case 0: case BOND_SINGLE: case BOND_DOUBLE: case BOND_TRIPLE: nBondsValence += bt; break;
      case BOND_ALTERN: nAltBonds += 1; break;
      default: nNumWrong += 1;
    }
  }
  switch (nAltBonds) {
    case 0: break;
    case 1: nBondsValence += 1; nNumWrong += 1; break;
    default: nBondsValence += nAltBonds + 1; break;
  }
  return [nBondsValence, nAltBonds, nNumWrong];
}

/** BnsAdjustFlowBondsRad */
function bnsAdjustFlowBondsRad(pBNS, pBD, at, numAtoms) {
  let bError = 0, nOrigDelta = 0, ret, numRemoved;
  for (let i = 0; i < numAtoms; i += 1) {
    const [valen, nAltBonds, bIgnore0] = nBondsValenceInpAt(at[i]);
    const nValMinusBondsVal = at[i].chem_bonds_valence - valen;
    const bIgnore = bIgnore0 + (nAltBonds > 3 ? 1 : 0);
    if (!bIgnore && nValMinusBondsVal > 0) throw new Error("inchi-norm: input bonds below the chemical valence (BnsAdjustFlowBondsRad) are not ported");
  }
  do {
    numRemoved = 0;
    ret = runBnsSearch(pBNS, pBD, BNS_EF_CHNG_FLOW);
    if (IS_BNS_ERROR(ret)) {
      bError = ret;
    } else {
      nOrigDelta += ret;
      numRemoved = pBNS.num_altp;
      if (ret > 0) throw new Error("inchi-norm: BnsAdjustFlowBondsRad found a path (SAVE_ALL) - not ported");
      reInitBnStructAltPaths(pBNS);
    }
  } while (numRemoved && numRemoved === pBNS.max_altp && !bError);
  return bError ? bError : nOrigDelta;
}

/** nMinFlow2Check */
function nMinFlow2Check(pBNS, iedge) {
  const e = pBNS.edge[iedge];
  const v1 = e.neighbor1;
  const v2 = v1 ^ e.neighbor12;
  const f12 = e.flow & EDGE_FLOW_MASK;
  if (f12 > 0) {
    let rescap1 = 0, rescap2 = 0;
    for (let i = 0; i < pBNS.vert[v1].num_adj_edges; i += 1) {
      const ie = IE(pBNS, v1, i);
      if (ie === iedge) continue;
      rescap1 += (pBNS.edge[ie].cap & EDGE_FLOW_MASK) - (pBNS.edge[ie].flow & EDGE_FLOW_MASK);
    }
    for (let i = 0; i < pBNS.vert[v2].num_adj_edges; i += 1) {
      const ie = IE(pBNS, v2, i);
      if (ie === iedge) continue;
      rescap2 += (pBNS.edge[ie].cap & EDGE_FLOW_MASK) - (pBNS.edge[ie].flow & EDGE_FLOW_MASK);
    }
    let rescap12 = Math.min(rescap1, rescap2);
    rescap12 = Math.min(rescap12, f12);
    return f12 - rescap12;
  }
  return 0;
}
const nCurFlow2Check = (pBNS, iedge) => pBNS.edge[iedge].flow & EDGE_FLOW_MASK;
function nMaxFlow2Check(pBNS, iedge) {
  let m = pBNS.edge[iedge].cap & EDGE_FLOW_MASK;
  if (m > MAX_BOND_EDGE_CAP) m = MAX_BOND_EDGE_CAP;
  return m;
}

function newFcd() { return { iedge: NO_VERTEX, flow: 0, cap: 0, v1: NO_VERTEX, cap_st1: 0, flow_st1: 0, v2: NO_VERTEX, cap_st2: 0, flow_st2: 0 }; }
const BNS_MAX_NUM_FLOW_CHANGES = 1 + 2 * MAXVAL;
function newFcdArray() {
  const a = [];
  for (let i = 0; i <= BNS_MAX_NUM_FLOW_CHANGES; i += 1) a.push(newFcd());
  return a;
}
const stMask = (x, d) => ((x & EDGE_FLOW_ST_MASK) - d) | (x & ~EDGE_FLOW_ST_MASK);

/** bSetFlowToCheckOneBond */
function bSetFlowToCheckOneBond(pBNS, iedge, flow, fcd) {
  const pEdge = pBNS.edge[iedge];
  const f12 = pEdge.flow & EDGE_FLOW_MASK;
  let ifcd = 0;
  let nDots = 0;
  fcd[ifcd].iedge = NO_VERTEX;
  const saveFcd = (ie, e, v1, v2) => {
    const r = fcd[ifcd];
    r.iedge = ie; r.flow = e.flow; r.cap = e.cap;
    r.v1 = v1; r.flow_st1 = pBNS.vert[v1].st_edge.flow; r.cap_st1 = pBNS.vert[v1].st_edge.cap;
    r.v2 = v2;
    if (v2 !== NO_VERTEX) { r.flow_st2 = pBNS.vert[v2].st_edge.flow; r.cap_st2 = pBNS.vert[v2].st_edge.cap; }
    else { r.flow_st2 = 0; r.cap_st2 = 0; }
    fcd[++ifcd].iedge = NO_VERTEX;
  };
  if (f12 < flow) {
    const v1 = pEdge.neighbor1;
    const v2 = v1 ^ pEdge.neighbor12;
    const V1 = pBNS.vert[v1].st_edge;
    const V2 = pBNS.vert[v2].st_edge;
    if ((V1.cap & EDGE_FLOW_ST_MASK) < flow || (V2.cap & EDGE_FLOW_ST_MASK) < flow) return BNS_CANT_SET_BOND;
    if ((V1.flow & EDGE_FLOW_ST_MASK) < f12 || (V2.flow & EDGE_FLOW_ST_MASK) < f12) return BNS_CAP_FLOW_ERR;
    saveFcd(iedge, pEdge, v1, v2);
    pEdge.pass |= 64;
    let delta1 = flow - f12;
    let delta2 = delta1;
    if (f12 > 0) {
      V1.cap = stMask(V1.cap, f12);
      V2.cap = stMask(V2.cap, f12);
      V1.flow = stMask(V1.flow, f12);
      V2.flow = stMask(V2.flow, f12);
      pEdge.flow = pEdge.flow & ~EDGE_FLOW_MASK;
    }
    pEdge.cap = pEdge.cap & ~EDGE_FLOW_MASK;
    let stEdgeRescap = (V1.cap & EDGE_FLOW_ST_MASK) - (V1.flow & EDGE_FLOW_ST_MASK);
    while (stEdgeRescap && delta1) { stEdgeRescap -= 1; delta1 -= 1; V1.cap = stMask(V1.cap, 1); nDots -= 1; }
    stEdgeRescap = (V2.cap & EDGE_FLOW_ST_MASK) - (V2.flow & EDGE_FLOW_ST_MASK);
    while (stEdgeRescap && delta2) { stEdgeRescap -= 1; delta2 -= 1; V2.cap = stMask(V2.cap, 1); nDots -= 1; }
    for (const [vv, which] of [[v1, 1], [v2, 2]]) {
      for (let i = 0; (which === 1 ? delta1 : delta2) && i < pBNS.vert[vv].num_adj_edges; i += 1) {
        const iedgeI = IE(pBNS, vv, i);
        if (iedgeI === iedge) continue;
        const pEdgeI = pBNS.edge[iedgeI];
        if (pEdgeI.forbidden) continue;
        let f = pEdgeI.flow & EDGE_FLOW_MASK;
        if (f) {
          const vI = pEdgeI.neighbor12 ^ vv;
          saveFcd(iedgeI, pEdgeI, vI, NO_VERTEX);
          pEdgeI.pass |= 64;
          while (f && (which === 1 ? delta1 : delta2)) {
            f -= 1;
            if (which === 1) delta1 -= 1; else delta2 -= 1;
            pEdgeI.flow = ((pEdgeI.flow & EDGE_FLOW_MASK) - 1) | (pEdgeI.flow & ~EDGE_FLOW_MASK);
            pBNS.vert[vI].st_edge.flow = stMask(pBNS.vert[vI].st_edge.flow, 1);
            pBNS.vert[vv].st_edge.cap = stMask(pBNS.vert[vv].st_edge.cap, 1);
            pBNS.vert[vv].st_edge.flow = stMask(pBNS.vert[vv].st_edge.flow, 1);
            nDots += 1;
          }
        }
      }
    }
    if (delta1 || delta2) return BNS_CANT_SET_BOND;
  }
  if (f12 >= flow) {
    const v1 = pEdge.neighbor1;
    const v2 = v1 ^ pEdge.neighbor12;
    const V1 = pBNS.vert[v1].st_edge;
    const V2 = pBNS.vert[v2].st_edge;
    if ((V1.flow & EDGE_FLOW_ST_MASK) < f12 || (V2.flow & EDGE_FLOW_ST_MASK) < f12
      || (V1.cap & EDGE_FLOW_ST_MASK) < flow || (V2.cap & EDGE_FLOW_ST_MASK) < flow) return BNS_CAP_FLOW_ERR;
    saveFcd(iedge, pEdge, v1, v2);
    pEdge.pass |= 64;
    const delta = f12 - flow;
    V1.flow = stMask(V1.flow, f12);
    V2.flow = stMask(V2.flow, f12);
    V1.cap = stMask(V1.cap, flow);
    V2.cap = stMask(V2.cap, flow);
    pEdge.flow = pEdge.flow & ~EDGE_FLOW_MASK;
    pEdge.cap = pEdge.cap & ~EDGE_FLOW_MASK;
    nDots = 2 * delta;
  }
  return nDots;
}

/** bRestoreFlowAfterCheckOneBond */
function bRestoreFlowAfterCheckOneBond(pBNS, fcd) {
  let ifcd = 0;
  for (; fcd[ifcd].iedge !== NO_VERTEX; ifcd += 1);
  for (ifcd -= 1; ifcd >= 0; ifcd -= 1) {
    const pEdge = pBNS.edge[fcd[ifcd].iedge];
    pEdge.flow = fcd[ifcd].flow;
    pEdge.cap = fcd[ifcd].cap;
    pEdge.pass = 0;
    const v1 = fcd[ifcd].v1;
    if (v1 !== NO_VERTEX) {
      pBNS.vert[v1].st_edge.flow = fcd[ifcd].flow_st1;
      pBNS.vert[v1].st_edge.cap = fcd[ifcd].cap_st1;
      pBNS.vert[v1].st_edge.pass = 0;
    }
    const v2 = fcd[ifcd].v2;
    if (v2 !== NO_VERTEX) {
      pBNS.vert[v2].st_edge.flow = fcd[ifcd].flow_st2;
      pBNS.vert[v2].st_edge.cap = fcd[ifcd].cap_st2;
      pBNS.vert[v2].st_edge.pass = 0;
    }
  }
  return 0;
}

/** bSetBondsAfterCheckOneBond */
function bSetBondsAfterCheckOneBond(pBNS, fcd, nTestFlow, at, numAtoms, bChangeFlow0) {
  let nChanges = 0, bError = 0;
  bChangeFlow0 &= ~BNS_EF_CHNG_RSTR;
  if (!bChangeFlow0) return 0;
  let bChangeFlow = bChangeFlow0 & ~BNS_EF_SET_NOSTEREO;
  let ifcd = 0;
  if (bChangeFlow0 & BNS_EF_SET_NOSTEREO) {
    for (ifcd = 0; fcd[ifcd].iedge !== NO_VERTEX; ifcd += 1) {
      const pEdge = pBNS.edge[fcd[ifcd].iedge];
      if (!pEdge.pass) continue;
      const newFlow = (!ifcd && nTestFlow >= 0) ? nTestFlow : pEdge.flow;
      const v1 = pEdge.neighbor1;
      const v2 = pEdge.neighbor12 ^ v1;
      if (v1 < numAtoms && v2 < numAtoms && newFlow !== pEdge.flow0) {
        const A = pBNS.vert[v1].st_edge, B = pBNS.vert[v2].st_edge;
        if ((A.cap0 === A.flow0) !== (A.cap === A.flow) || (B.cap0 === B.flow0) !== (B.cap === B.flow)) {
          bChangeFlow |= BNS_EF_SET_NOSTEREO;
          nChanges |= BNS_EF_SET_NOSTEREO;
        }
      }
    }
  } else {
    for (ifcd = 0; fcd[ifcd].iedge !== NO_VERTEX; ifcd += 1);
  }
  for (ifcd -= 1; ifcd >= 0; ifcd -= 1) {
    const pEdge = pBNS.edge[fcd[ifcd].iedge];
    if (!pEdge.pass) continue;
    const newFlow = (!ifcd && nTestFlow >= 0) ? nTestFlow : pEdge.flow;
    const v1 = pEdge.neighbor1;
    const v2 = pEdge.neighbor12 ^ v1;
    if (v1 < numAtoms && v2 < numAtoms && bChangeFlow && newFlow !== pEdge.flow0) {
      const r = setAtomBondType(pEdge, at, v1, pEdge.neigh_ord[0], v2, pEdge.neigh_ord[1], newFlow - pEdge.flow0, bChangeFlow);
      if (!IS_BNS_ERROR(r)) nChanges |= r > 0 ? 1 : 0;
      else bError = r;
    }
    pEdge.pass = 0;
  }
  return bError ? bError : nChanges;
}

/** bNeedToTestTheFlow */
function bNeedToTestTheFlow(bondType, nTestFlow, bTestForNonStereoBond) {
  const nBondType = BOND_TYPE_MASK & bondType;
  const nBondAttrib = BOND_MARK_MASK & bondType;
  if (bTestForNonStereoBond) {
    if (nBondAttrib || nBondType === BOND_ALTERN || nBondType === BOND_ALT12NS) {
      switch (nTestFlow) {
        case 0: if (nBondAttrib === BOND_MARK_ALT12NS || nBondAttrib === BOND_MARK_ALT123 || nBondAttrib === BOND_MARK_ALT13) return 0; break;
        case 1: if (nBondAttrib === BOND_MARK_ALT12NS || nBondAttrib === BOND_MARK_ALT123 || nBondAttrib === BOND_MARK_ALT23) return 0; break;
        case 2: if (nBondAttrib === BOND_MARK_ALT13 || nBondAttrib === BOND_MARK_ALT123 || nBondAttrib === BOND_MARK_ALT23) return 0; break;
        default: break;
      }
    }
  } else if (nBondAttrib || nBondType === BOND_ALTERN || nBondType === BOND_ALT12NS) {
    switch (nTestFlow) {
      case 0: if (nBondAttrib === BOND_MARK_ALT12 || nBondAttrib === BOND_MARK_ALT12NS || nBondAttrib === BOND_MARK_ALT123 || nBondAttrib === BOND_MARK_ALT13) return 0; break;
      case 1: if (nBondAttrib === BOND_MARK_ALT12 || nBondAttrib === BOND_MARK_ALT12NS || nBondAttrib === BOND_MARK_ALT123 || nBondAttrib === BOND_MARK_ALT23) return 0; break;
      case 2: if (nBondAttrib === BOND_MARK_ALT13 || nBondAttrib === BOND_MARK_ALT123 || nBondAttrib === BOND_MARK_ALT23) return 0; break;
      default: break;
    }
  }
  return 1;
}

/** BnsTestAndMarkAltBonds */
function bnsTestAndMarkAltBonds(pBNS, pBD, at, numAtoms, fcd, bChangeFlow, nBondTypeToTest) {
  let bError = 0, nChanges = 0, ret;
  const bTestForNonStereoBond = pBNS.tot_st_cap > pBNS.tot_st_flow;
  for (let iat = 0; iat < numAtoms && !bError; iat += 1) {
    for (let ineigh = 0; ineigh < at[iat].valence && !bError; ineigh += 1) {
      const neigh = at[iat].neighbor[ineigh];
      if (neigh < iat) continue;
      const iedge = IE(pBNS, iat, ineigh);
      if (pBNS.edge[iedge].forbidden) continue;
      if (nBondTypeToTest && (at[iat].bond_type[ineigh] & BOND_TYPE_MASK) !== nBondTypeToTest) continue;
      let nMinFlow = nMinFlow2Check(pBNS, iedge);
      const nMaxFlow = nMaxFlow2Check(pBNS, iedge);
      const nCurFlow = nCurFlow2Check(pBNS, iedge);
      if (nMinFlow === nMaxFlow) {
        if (nMaxFlow && bTestForNonStereoBond) {
          const t = nMaxFlow - (pBNS.tot_st_cap - pBNS.tot_st_flow);
          nMinFlow = Math.max(0, t);
        } else {
          continue;
        }
      }
      for (let nTestFlow = nMinFlow; nTestFlow <= nMaxFlow && !bError; nTestFlow += 1) {
        if (nTestFlow === nCurFlow) continue;
        if (!bNeedToTestTheFlow(at[iat].bond_type[ineigh], nTestFlow, bTestForNonStereoBond)) continue;
        const nDots = bSetFlowToCheckOneBond(pBNS, iedge, nTestFlow, fcd);
        if (IS_BNS_ERROR(nDots)) {
          if (nDots === BNS_CANT_SET_BOND) {
            ret = bRestoreFlowAfterCheckOneBond(pBNS, fcd);
            if (!IS_BNS_ERROR(ret)) continue;
          }
          bError = nDots;
        } else if (nDots > 0) {
          ret = runBnsSearch(pBNS, pBD, bChangeFlow);
          if (IS_BNS_ERROR(ret)) {
            bError = ret;
          } else if (ret > 0) {
            if (2 * ret === nDots) {
              ret = bSetBondsAfterCheckOneBond(pBNS, fcd, nTestFlow, at, numAtoms, bChangeFlow);
              if (IS_BNS_ERROR(ret)) {
                bError = ret;
              } else {
                nChanges += ret & 1;
                ret = setBondsFromBnStructFlow(pBNS, at, numAtoms, bChangeFlow);
                if (IS_BNS_ERROR(ret)) bError = ret;
                else if (ret >= 0) nChanges += ret & 1;
                else bError = ret;
              }
            }
            ret = restoreBnStructFlow(pBNS, bChangeFlow & BNS_EF_CHNG_RSTR);
            if (IS_BNS_ERROR(ret)) bError = ret;
          }
          reInitBnStructAltPaths(pBNS);
        } else if (nDots === 0) {
          ret = bSetBondsAfterCheckOneBond(pBNS, fcd, nTestFlow, at, numAtoms, bChangeFlow);
          if (IS_BNS_ERROR(ret)) bError = ret;
          else nChanges += ret & 1;
        }
        ret = bRestoreFlowAfterCheckOneBond(pBNS, fcd);
        if (IS_BNS_ERROR(ret)) bError = ret;
      }
    }
  }
  return bError ? bError : nChanges;
}

/** remove_alt_bond_marks */
function removeAltBondMarks(at, numAtoms) {
  for (let i = 0; i < numAtoms; i += 1) {
    for (let j = 0; j < at[i].valence; j += 1) at[i].bond_type[j] &= BOND_TYPE_MASK;
  }
}

// the alternating-bond pass's names for the BN_STRUCT fields it borrows (ichi_bns.c)
const BT_ALTERN_BOND = 1;
const BT_OTHER_ALTERN_BOND = 2;
const BT_ALTERN_NS_BOND = 4;
const BT_TAUTOM_BOND = 8;
const BT_IGNORE_BOND = 0;
const BT_ALT_BOND_MASK = BT_ALTERN_BOND | BT_OTHER_ALTERN_BOND;

/** ReInitBnStructForAltBns (bUnknAltAsNoStereo = 0) */
function reInitBnStructForAltBns(pBNS, at, numAtoms) {
  let numToTest = 0;
  const ret = reInitBnStruct(pBNS, at, numAtoms, 0);
  if (ret || pBNS.num_atoms !== numAtoms || pBNS.num_vertices !== numAtoms || pBNS.num_bonds !== pBNS.num_edges) {
    return BNS_REINIT_ERR;
  }
  for (let v = 0; v < numAtoms; v += 1) {
    const pAtom = pBNS.vert[v];
    for (let j = 0; j < pAtom.num_adj_edges; j += 1) {
      const pBond = pBNS.edge[IE(pBNS, v, j)];
      if (pBond.neighbor1 === v) {
        let bondType = at[v].bond_type[j] & BOND_TYPE_MASK;
        const v2 = pBond.neighbor12 ^ v;
        if (at[v].endpoint || at[v2].endpoint) bondType = 0;
        switch (bondType) {
          case BOND_ALTERN: pBond.pass = BT_ALTERN_BOND; numToTest += 1; break;
          case BOND_ALT_123: case BOND_ALT_13: case BOND_ALT_23: pBond.pass = BT_OTHER_ALTERN_BOND; break;
          case BOND_TAUTOM: pBond.pass = BT_TAUTOM_BOND; break;
          case BOND_ALT12NS: pBond.pass = BT_ALTERN_NS_BOND; break;
          default: pBond.pass = BT_IGNORE_BOND; break;
        }
        pBond.cap = pBond.flow = pBond.cap = 0; // nBondNonStereoAltBns = nBlockNumberAltBns = nNumAtInBlockAltBns = 0
        pBond.forbidden &= pBNS.edge_forbidden_mask;
      }
    }
    pAtom.st_edge.cap0 = pAtom.st_edge.cap = pAtom.st_edge.flow0 = pAtom.st_edge.flow = 0;
  }
  return numToTest;
}

/** MarkRingSystemsAltBns: biconnected blocks of the alternating bonds */
function markRingSystemsAltBns(pBNS) {
  const at = pBNS.vert;
  const bond = pBNS.edge;
  const numAtoms = pBNS.num_atoms;
  const numEdges = pBNS.num_bonds;
  const nStackAtom = new Array(numAtoms).fill(0);
  const nRingStack = new Array(numAtoms).fill(0);
  const nDfsNumber = new Array(numAtoms).fill(0);
  const nLowNumber = new Array(numAtoms).fill(0);
  const nBondStack = numEdges ? new Array(numEdges).fill(0) : null;
  const cNeighNumb = new Array(numAtoms).fill(0);
  let nNumRingSystems = 0;
  for (let start = 0; start < numAtoms; start += 1) {
    if (nDfsNumber[start]) continue;
    let found = false;
    for (let i = 0; i < at[start].num_adj_edges; i += 1) {
      if (bond[IE(pBNS, start, i)].pass & BT_ALTERN_BOND) { found = true; break; }
    }
    if (!found) continue;
    let u = start;
    let nDfs = 0;
    let nTopStackAtom = -1;
    let nTopRingStack = -1;
    let nTopBondStack = -1;
    cNeighNumb.fill(0);
    nLowNumber[u] = nDfsNumber[u] = ++nDfs;
    nStackAtom[++nTopStackAtom] = u;
    nRingStack[++nTopRingStack] = u;
    let i, j, w;
    do {
      while ((i = nStackAtom[nTopStackAtom], j = cNeighNumb[i], at[i].num_adj_edges > j)) {
        cNeighNumb[i] += 1;
        w = IE(pBNS, i, j);
        if (!(bond[w].pass & BT_ALT_BOND_MASK)) continue;
        u = bond[w].neighbor12 ^ i;
        if (!nDfsNumber[u] && nBondStack) {
          nStackAtom[++nTopStackAtom] = u;
          nRingStack[++nTopRingStack] = u;
          nBondStack[++nTopBondStack] = w;
          nLowNumber[u] = nDfsNumber[u] = ++nDfs;
        } else if (!nTopStackAtom || u !== nStackAtom[nTopStackAtom - 1]) {
          if (nDfsNumber[u] < nDfsNumber[i] && nBondStack) {
            nBondStack[++nTopBondStack] = w;
            if (nLowNumber[i] > nDfsNumber[u]) nLowNumber[i] = nDfsNumber[u];
          }
        }
      }
      cNeighNumb[i] = 0;
      if (i !== start) {
        u = nStackAtom[nTopStackAtom - 1];
        if (nLowNumber[i] >= nDfsNumber[u]) {
          nNumRingSystems += 1;
          let nNumAtInRingSystem = 1;
          while (nTopRingStack >= 0) {
            j = nRingStack[nTopRingStack--];
            nNumAtInRingSystem += 1;
            if (i === j) break;
          }
          while (nTopBondStack >= 0) {
            w = nBondStack[nTopBondStack--];
            bond[w].flow = nNumRingSystems; // nBlockNumberAltBns
            bond[w].cap = nNumAtInRingSystem; // nNumAtInBlockAltBns
            if ((i === bond[w].neighbor1 && u === (i ^ bond[w].neighbor12))
              || (u === bond[w].neighbor1 && i === (u ^ bond[w].neighbor12))) break;
          }
        } else if (nLowNumber[u] > nLowNumber[i]) {
          nLowNumber[u] = nLowNumber[i];
        }
      }
    } while (--nTopStackAtom >= 0);
  }
  return nNumRingSystems;
}

/** MarkNonStereoAltBns (bUnknAltAsNoStereo = 0) */
function markNonStereoAltBns(pBNS, at, numAtoms) {
  let ret = 0;
  if (pBNS.num_atoms !== numAtoms || pBNS.num_vertices !== numAtoms || pBNS.num_bonds !== pBNS.num_edges) return BNS_REINIT_ERR;
  for (let ibond = 0; ibond < pBNS.num_bonds; ibond += 1) {
    const pBond = pBNS.edge[ibond];
    if (pBond.pass !== BT_ALTERN_BOND && pBond.pass !== BT_IGNORE_BOND) continue;
    const iat1 = pBond.neighbor1;
    const iat2 = pBond.neighbor12 ^ iat1;
    const ib1 = pBond.neigh_ord[0];
    const ib2 = pBond.neigh_ord[1];
    if ((pBond.pass === BT_ALTERN_BOND && pBond.cap <= 3)
      || (pBond.pass === BT_IGNORE_BOND && (at[iat1].bond_type[ib1] & BOND_TYPE_MASK) === BOND_ALTERN)) {
      at[iat1].bond_type[ib1] = at[iat2].bond_type[ib2] = BOND_ALT12NS;
      ret += 1;
    }
  }
  return ret;
}

// ---------------------------------------------------------------------------
// ichitaut.c / ichiqueu.c: mobile-H (tautomeric) groups
// ---------------------------------------------------------------------------

const T_NUM_NO_ISOTOPIC = 2;
const T_NUM_ISOTOPIC = NUM_H_ISOTOPES;
const TG_Num_dH = 0, TG_Num_dM = 1, TG_Num_aH = 2, TG_Num_aM = 3, TG_Num_dO = 4, TG_Num_aO = 5, TG_NUM_DA = 6;

const ATT_NONE = 0x0000;
const ATT_ACIDIC_CO = 0x0001;
const ATT_ACIDIC_S = 0x0002;
const ATT_OO = 0x0004;
const ATT_ZOO = 0x0008;
const ATT_NO = 0x0010;
const ATT_N_O = 0x0020;
const ATT_ATOM_N = 0x0040;
const ATT_ATOM_P = 0x0080;
const ATT_OTHER_NEG_O = 0x0100;
const ATT_OTHER_ZO = 0x0200;
const ATT_OH_MINUS = 0x0400;
const ATT_O_PLUS = 0x0800;
const ATT_PROTON = 0x1000;
const ATT_HalAnion = 0x2000;
const ATT_HalAcid = 0x4000;
const ATT_NP_MINUS_V23 = 0x8000;

const FLAG_PROTON_NPO_SIMPLE_REMOVED = 0x0001;
const FLAG_PROTON_NP_HARD_REMOVED = 0x0002;
const FLAG_PROTON_AC_SIMPLE_ADDED = 0x0004;
const FLAG_PROTON_AC_SIMPLE_REMOVED = 0x0008;
const FLAG_PROTON_AC_HARD_REMOVED = 0x0010;
const FLAG_PROTON_AC_HARD_ADDED = 0x0020;
const FLAG_PROTON_CHARGE_CANCEL = 0x0040;
const FLAG_PROTON_SINGLE_REMOVED = 0x0080;
const FLAG_NORM_CONSIDER_TAUT = 0xff;

const ALT_PATH_MODE_TAUTOM = 1;
const ALT_PATH_MODE_CHARGE = 2;
const ALT_PATH_MODE_4_SALT = 3;
const ALT_PATH_MODE_4_SALT2 = 4;
const ALT_PATH_MODE_REM2H_CHG = 5;
const ALT_PATH_MODE_ADD2H_CHG = 6;
const ALT_PATH_MODE_REM2H_TST = 7;
const ALT_PATH_MODE_ADD2H_TST = 8;
const ALT_PATH_MODE_REM_PROTON = 9;

const BNS_CHK_ALTP_NO_ALTPATH = 0;
const BNS_CHK_ALTP_SAME_TGROUP = 1;
const BNS_CHK_ALTP_SAME_VERTEX = 2;
const BNS_CHK_ALTP_SET_SUCCESS = 4;
const MAX_STACK_ARRAY_LEN = 127;

function newEndPoint() { return { num: [0, 0, 0, 0, 0], num_DA: [0, 0, 0, 0, 0, 0], nGroupNumber: 0, nEquNumber: 0, nAtomNumber: 0 }; }
function copyEndPoint(d, s) {
  for (let k = 0; k < 5; k += 1) d.num[k] = s.num[k];
  for (let k = 0; k < TG_NUM_DA; k += 1) d.num_DA[k] = s.num_DA[k];
  d.nGroupNumber = s.nGroupNumber; d.nEquNumber = s.nEquNumber; d.nAtomNumber = s.nAtomNumber;
}
function clearEndPoint(d) {
  d.num.fill(0); d.num_DA.fill(0); d.nGroupNumber = 0; d.nEquNumber = 0; d.nAtomNumber = 0;
}
function newTGroup() { return { num: [0, 0, 0, 0, 0], num_DA: [0, 0, 0, 0, 0, 0], iWeight: 0, nGroupNumber: 0, nNumEndpoints: 0, nFirstEndpointAtNoPos: 0 }; }
function copyTGroup(d, s) {
  for (let k = 0; k < 5; k += 1) d.num[k] = s.num[k];
  for (let k = 0; k < TG_NUM_DA; k += 1) d.num_DA[k] = s.num_DA[k];
  d.iWeight = s.iWeight; d.nGroupNumber = s.nGroupNumber; d.nNumEndpoints = s.nNumEndpoints;
  d.nFirstEndpointAtNoPos = s.nFirstEndpointAtNoPos;
}
function clearTGroup(d) { copyTGroup(d, newTGroup()); }
function newBondPos() { return { nAtomNumber: 0, neighbor_index: 0 }; }
function newTni() { return { nNumRemovedExplicitH: 0, nNumRemovedProtons: 0, nNumRemovedProtonsIsotopic: [0, 0, 0], bNormalizationFlags: 0 }; }
function newTGroupInfo() {
  return {
    t_group: null, nEndpointAtomNumber: null, tGroupNumber: null, nNumEndpoints: 0,
    num_t_groups: 0, max_num_t_groups: 0, bIgnoreIsotopic: 0,
    nIsotopicEndpointAtomNumber: null, nNumIsotopicEndpoints: 0, num_iso_H: [0, 0, 0],
    tni: newTni(), bTautFlags: 0, bTautFlagsDone: 0,
  };
}

const ALLOWED_EDGE = (pBNS, iat, ibond) => !pBNS || !pBNS.edge[IE(pBNS, iat, ibond)].forbidden;

/** nGetEndpointInfo: [nEndpointValence, eif] */
function nGetEndpointInfo(atom, iat, eif) {
  const a = atom[iat];
  if (a.radical && a.radical !== RADICAL_SINGLET) return 0;
  const nEndpointValence = getEndpointValence(a.el_number);
  if (!nEndpointValence) return 0;
  if (nEndpointValence <= a.valence) return 0;
  if (a.charge === -1 || a.charge === 0) {
    if (nEndpointValence < a.chem_bonds_valence) return 0;
    const nMobile = a.num_H + (a.charge === -1 ? 1 : 0);
    if (nMobile + a.chem_bonds_valence !== nEndpointValence) return 0;
    switch (a.chem_bonds_valence - a.valence) {
      case 0: eif.cDonor = 1; eif.cAcceptor = 0; break;
      case 1: eif.cDonor = 0; eif.cAcceptor = 1; break;
      default: return 0;
    }
    eif.cMobile = nMobile;
    eif.cNeutralBondsValence = nEndpointValence - nMobile;
    eif.cMoveableCharge = 0;
    eif.cKetoEnolCode = 0;
    return nEndpointValence;
  }
  if (a.c_point) {
    const sub = { v: 0 };
    if (getChargeType(atom, iat, sub) >= 0 && (sub.v & (C_SUBTYPE_H_ACCEPT | C_SUBTYPE_H_DONOR))) {
      if (sub.v & C_SUBTYPE_H_ACCEPT) { eif.cDonor = 0; eif.cAcceptor = 1; }
      else if (sub.v & C_SUBTYPE_H_DONOR) { eif.cDonor = 1; eif.cAcceptor = 0; }
      else return 0;
      eif.cMobile = a.num_H;
      eif.cNeutralBondsValence = nEndpointValence - a.num_H;
      eif.cMoveableCharge = a.charge;
      eif.cKetoEnolCode = 0;
      return nEndpointValence;
    }
  }
  return 0;
}
const newEif = () => ({ cMoveableCharge: 0, cNeutralBondsValence: 0, cMobile: 0, cDonor: 0, cAcceptor: 0, cKetoEnolCode: 0 });

/** AddAtom2num */
function addAtom2num(num, atom, atNo, bSubtract) {
  const at = atom[atNo];
  let nMobile = at.charge === -1 ? 1 : 0;
  if (bSubtract === 1) {
    num[1] -= nMobile;
    nMobile += at.num_H;
    num[0] -= nMobile;
    for (let k = 0; k < T_NUM_ISOTOPIC; k += 1) num[T_NUM_NO_ISOTOPIC + k] -= at.num_iso_H[NUM_H_ISOTOPES - k - 1];
  } else {
    if (bSubtract === 2) num.fill(0, 0, T_NUM_NO_ISOTOPIC + T_NUM_ISOTOPIC);
    num[1] += nMobile;
    nMobile += at.num_H;
    num[0] += nMobile;
    for (let k = 0; k < T_NUM_ISOTOPIC; k += 1) num[T_NUM_NO_ISOTOPIC + k] += at.num_iso_H[NUM_H_ISOTOPES - k - 1];
  }
  return nMobile;
}

/** AddAtom2DA */
function addAtom2DA(numDA, atom, atNo, bSubtract) {
  const at = atom[atNo];
  if (at.charge < -1 || (at.charge === 1 && !at.c_point) || at.charge > 1) return;
  const nDelta = bSubtract === 1 ? -1 : 1;
  const nAcidicO = (at.at_type & ATT_ACIDIC_CO) ? nDelta : 0;
  if (bSubtract === 2) numDA.fill(0, 0, TG_NUM_DA);
  if ((at.charge <= 0 && at.valence === at.chem_bonds_valence) || (at.charge > 0 && at.valence + 1 === at.chem_bonds_valence)) {
    if (at.charge < 0) {
      numDA[TG_Num_dM] += nDelta;
      numDA[TG_Num_dO] += nAcidicO;
    } else if (at.num_H) {
      numDA[TG_Num_dH] += nDelta;
      numDA[TG_Num_dO] += nAcidicO;
    }
  } else if ((at.charge <= 0 && at.valence + 1 === at.chem_bonds_valence) || (at.charge > 0 && at.valence + 2 === at.chem_bonds_valence)) {
    if (at.charge < 0) {
      numDA[TG_Num_aM] += nDelta;
    } else if (at.num_H) {
      numDA[TG_Num_aH] += nDelta;
    } else {
      numDA[TG_Num_aO] += nAcidicO;
    }
  }
}

/** SetTautomericBonds */
function setTautomericBonds(at, nNumBondPos, BondPos) {
  let n = 0;
  for (let k = 0; k < nNumBondPos; k += 1) {
    const ni = BondPos[k].neighbor_index;
    const center = BondPos[k].nAtomNumber;
    const bondMark = at[center].bond_type[ni];
    let bondType = bondMark & ~BOND_MARK_ALL;
    if (bondType !== BOND_TAUTOM) {
      bondType = (bondMark & BOND_MARK_ALL) | BOND_TAUTOM;
      at[center].bond_type[ni] = bondType;
      const neighbor = at[center].neighbor[ni];
      for (let ii = 0; ii < at[neighbor].valence; ii += 1) {
        if (at[neighbor].neighbor[ii] === center) { at[neighbor].bond_type[ii] = bondType; break; }
      }
      n += 1;
    }
  }
  return n;
}

/** GetNeutralRepsIfNeeded: [ri, rj] */
function getNeutralRepsIfNeeded(pri, prj, at, numAtoms, EndPoint, nNumEndPoints, cgi) {
  let ri = pri;
  let rj = prj;
  const cPoint = at[ri].c_point;
  if (cPoint && at[rj].c_point === cPoint && (at[ri].charge === 1 || at[rj].charge === 1) && cgi && cgi.num_c_groups > 0) {
    for (let k = 0; k < cgi.num_c_groups; k += 1) {
      if (cgi.c_group[k].nGroupNumber === cPoint) {
        if (cgi.c_group[k].num_CPoints - cgi.c_group[k].num[0] < 2) {
          let endpoint;
          if ((endpoint = at[rj].endpoint)) {
            for (let i = 0; i < nNumEndPoints; i += 1) {
              const r = EndPoint[i].nAtomNumber;
              if (r === prj) continue;
              if (at[r].endpoint !== endpoint) continue;
              if (!at[r].c_point) { rj = r; break; }
              if (at[r].c_point !== cPoint && cPoint === at[rj].c_point) rj = r;
            }
            if (rj === prj) {
              for (let i = 0; i < numAtoms; i += 1) {
                if (at[i].endpoint !== endpoint) continue;
                if (i === prj) continue;
                if (!at[i].c_point) { rj = i; break; }
                if (at[i].c_point !== cPoint && cPoint === at[rj].c_point) rj = i;
              }
            }
          }
          if ((endpoint = at[ri].endpoint)) {
            for (let i = 0; i < nNumEndPoints; i += 1) {
              const r = EndPoint[i].nAtomNumber;
              if (r === pri) continue;
              if (at[r].endpoint !== endpoint) continue;
              if (!at[r].c_point) { ri = r; break; }
              if (at[r].c_point !== cPoint && cPoint === at[ri].c_point && at[r].c_point !== at[rj].c_point) ri = r;
            }
            if (ri === pri && at[rj].endpoint) {
              for (let i = 0; i < numAtoms; i += 1) {
                if (at[i].endpoint !== endpoint) continue;
                if (i === pri) continue;
                if (!at[i].c_point) { ri = i; break; }
                if (at[i].c_point !== cPoint && cPoint === at[ri].c_point && at[i].c_point !== at[rj].c_point) ri = i;
              }
            }
          }
        }
        break;
      }
    }
    return [ri, rj];
  }
  return [pri, prj];
}

/** FindAccessibleEndPoints; n = {ep: nNumEndPoints, bp: nNumBondPos} */
function findAccessibleEndPoints(EndPoint, n, BondPos, pBNS, pBD, at, numAtoms, cgi, tautMode) {
  const nTGroupRepresenative = new Array(MAXVAL).fill(0);
  const nTGroupEqu = new Array(MAXVAL).fill(0);
  const nTGEndPointNo = new Array(MAXVAL).fill(0);
  let nNumDiffTGroupNumbers = 0, nNumFoundEqu, nErr;
  let nCurTGroupNumber, nMaxTGroupNumber;
  let i, j, k;
  if (n.ep !== n.bp) return 0;
  for (i = 0; i < n.ep; i += 1) {
    nCurTGroupNumber = EndPoint[i].nEquNumber = EndPoint[i].nGroupNumber;
    if (nCurTGroupNumber) {
      for (j = 0; j < nNumDiffTGroupNumbers; j += 1) if (nTGroupEqu[j] === nCurTGroupNumber) break;
      if (j === nNumDiffTGroupNumbers) {
        nTGroupRepresenative[nNumDiffTGroupNumbers] = EndPoint[i].nAtomNumber;
        nTGroupEqu[nNumDiffTGroupNumbers] = EndPoint[i].nGroupNumber;
        nTGEndPointNo[nNumDiffTGroupNumbers] = i;
        nNumDiffTGroupNumbers += 1;
      }
    }
  }
  for (i = 0, nNumFoundEqu = 0; i < nNumDiffTGroupNumbers; i += 1) {
    for (j = i + 1; j < nNumDiffTGroupNumbers; j += 1) {
      const [ri, rj] = getNeutralRepsIfNeeded(nTGroupRepresenative[i], nTGroupRepresenative[j], at, numAtoms, EndPoint, n.ep, cgi);
      nErr = bExistsAnyAltPath(pBNS, pBD, at, numAtoms, ri, rj, tautMode);
      if (IS_BNS_ERROR(nErr)) return nErr;
      if (nErr === 0) continue;
      nCurTGroupNumber = Math.min(nTGroupEqu[i], nTGroupEqu[j]);
      nMaxTGroupNumber = Math.max(nTGroupEqu[i], nTGroupEqu[j]);
      for (k = 0; k < nNumDiffTGroupNumbers; k += 1) {
        if (nTGroupEqu[k] === nMaxTGroupNumber) { nTGroupEqu[k] = nCurTGroupNumber; nNumFoundEqu += 1; }
      }
      for (k = 0; k < n.ep; k += 1) if (EndPoint[k].nEquNumber === nMaxTGroupNumber) EndPoint[k].nEquNumber = nCurTGroupNumber;
    }
  }
  if (nNumFoundEqu) {
    for (i = 1; i < nNumDiffTGroupNumbers; i += 1) {
      for (j = 0; j < i; j += 1) if (nTGroupEqu[j] === nTGroupEqu[i]) { nTGroupEqu[i] = 0; break; }
    }
    for (i = j = 0; i < nNumDiffTGroupNumbers; i += 1) {
      if (nTGroupEqu[i]) {
        if (i !== j) {
          nTGroupEqu[j] = nTGroupEqu[i];
          nTGroupRepresenative[j] = nTGroupRepresenative[i];
          nTGEndPointNo[j] = nTGEndPointNo[i];
        }
        j += 1;
      }
    }
    nNumDiffTGroupNumbers = j;
  }
  for (i = 0, j = nNumDiffTGroupNumbers; i < n.ep; i += 1) {
    if (EndPoint[i].nEquNumber) continue;
    nTGroupEqu[j] = 0;
    nTGroupRepresenative[j] = EndPoint[i].nAtomNumber;
    nTGEndPointNo[j] = i;
    j += 1;
  }
  const nNumTgroupNumbers = j;
  let nMaxEquNumber = numAtoms + 1;
  for (i = 0, nNumFoundEqu = 0; i < nNumTgroupNumbers; i += 1) {
    for (j = i + 1; j < nNumTgroupNumbers; j += 1) {
      if ((nTGroupEqu[i] !== nTGroupEqu[j] && (i >= nNumDiffTGroupNumbers || j >= nNumDiffTGroupNumbers))
        || (!nTGroupEqu[i] && !nTGroupEqu[j])) {
        const [ri, rj] = getNeutralRepsIfNeeded(nTGroupRepresenative[i], nTGroupRepresenative[j], at, numAtoms, EndPoint, n.ep, cgi);
        nErr = bExistsAnyAltPath(pBNS, pBD, at, numAtoms, ri, rj, tautMode);
        if (IS_BNS_ERROR(nErr)) return nErr;
        if (nErr <= 0) continue;
        if (nTGroupEqu[i] && nTGroupEqu[j]) {
          nCurTGroupNumber = Math.min(nTGroupEqu[i], nTGroupEqu[j]);
          nMaxTGroupNumber = Math.max(nTGroupEqu[i], nTGroupEqu[j]);
          for (k = 0; k < nNumTgroupNumbers; k += 1) {
            if (nTGroupEqu[k] === nMaxTGroupNumber) { nTGroupEqu[k] = nCurTGroupNumber; nNumFoundEqu += 1; }
          }
          for (k = 0; k < n.ep; k += 1) if (EndPoint[k].nEquNumber === nMaxTGroupNumber) EndPoint[k].nEquNumber = nCurTGroupNumber;
        } else if (nTGroupEqu[i]) {
          nTGroupEqu[j] = nTGroupEqu[i];
          EndPoint[nTGEndPointNo[j]].nEquNumber = nTGroupEqu[i];
        } else if (nTGroupEqu[j]) {
          nTGroupEqu[i] = nTGroupEqu[j];
          EndPoint[nTGEndPointNo[i]].nEquNumber = nTGroupEqu[j];
        } else {
          nTGroupEqu[i] = nTGroupEqu[j] = nMaxEquNumber;
          EndPoint[nTGEndPointNo[i]].nEquNumber = EndPoint[nTGEndPointNo[j]].nEquNumber = nMaxEquNumber;
          nMaxEquNumber += 1;
        }
      }
    }
  }
  for (i = 0, j = 0; i < n.ep; i += 1) {
    if (EndPoint[i].nEquNumber) {
      for (k = 0, nNumFoundEqu = 0; k < n.ep; k += 1) nNumFoundEqu += EndPoint[i].nEquNumber === EndPoint[k].nEquNumber ? 1 : 0;
      if (nNumFoundEqu <= 1) continue;
      if (i !== j) {
        copyEndPoint(EndPoint[j], EndPoint[i]);
        BondPos[j].nAtomNumber = BondPos[i].nAtomNumber;
        BondPos[j].neighbor_index = BondPos[i].neighbor_index;
      }
      j += 1;
    }
  }
  n.ep = n.bp = j;
  return j;
}

/** RegisterEndPoints */
function registerEndPoints(tgi, EndPoint, nNumEndPoints, at, numAtoms, cgi, pBNS) {
  const tGroup = tgi.t_group;
  const maxNumT = tgi.max_num_t_groups;
  let numT = tgi.num_t_groups;
  let difference = 0;
  let nNextGroupNumber = 0;
  let nNumZeroEqu = 0;
  const nGroupNumber = [];
  const nGroupNewNumber = [];
  let i, j, k, group;
  if (nNumEndPoints <= 0) return 0;
  for (i = 0; i < numT; i += 1) if (nNextGroupNumber < tGroup[i].nGroupNumber) nNextGroupNumber = tGroup[i].nGroupNumber;
  nNextGroupNumber += 1;
  let nLeastGroupNumber = nNextGroupNumber;
  const prevGroup = EndPoint[0].nGroupNumber;
  const prevEqnum = EndPoint[0].nEquNumber;
  for (i = j = k = 0; i < nNumEndPoints; i += 1) {
    if ((group = EndPoint[i].nGroupNumber)) if (group < nLeastGroupNumber) nLeastGroupNumber = group;
    j += prevGroup === EndPoint[i].nGroupNumber ? 1 : 0;
    k += prevEqnum === EndPoint[i].nEquNumber ? 1 : 0;
    nNumZeroEqu += !EndPoint[i].nEquNumber ? 1 : 0;
  }
  if (j === nNumEndPoints && prevGroup && k === nNumEndPoints) return 0;
  let nNumNewTGroups = 0;
  if (!nNumZeroEqu) {
    for (i = 0; i < nNumEndPoints; i += 1) {
      if ((group = EndPoint[i].nEquNumber) >= nNextGroupNumber) {
        for (j = 0; j < nNumNewTGroups; j += 1) if (group === nGroupNewNumber[j]) break;
        if (j === nNumNewTGroups) {
          nGroupNewNumber[j] = group;
          nNumNewTGroups += 1;
        }
        EndPoint[i].nEquNumber = nNextGroupNumber + j;
      }
    }
  } else if (nNumZeroEqu === nNumEndPoints) {
    if (nLeastGroupNumber === nNextGroupNumber) nNumNewTGroups = 1;
    for (i = 0; i < nNumEndPoints; i += 1) EndPoint[i].nEquNumber = nLeastGroupNumber;
  } else {
    return -1;
  }
  if (nNumNewTGroups) {
    if (numT + nNumNewTGroups > maxNumT) return -1;
    for (i = 0; i < nNumNewTGroups; i += 1) {
      clearTGroup(tGroup[numT + i]);
      tGroup[numT + i].nGroupNumber = nNextGroupNumber + i;
    }
  }
  let nNumGroups = 0;
  for (i = j = 0; i < nNumEndPoints; i += 1) {
    if ((group = EndPoint[i].nGroupNumber)) {
      if (group === EndPoint[i].nEquNumber) continue;
      for (j = 0; j < nNumGroups; j += 1) {
        if (group === nGroupNumber[j]) {
          if (EndPoint[i].nEquNumber !== nGroupNewNumber[j]) return -1;
          break;
        }
      }
      if (j === nNumGroups) {
        nGroupNumber[j] = group;
        nGroupNewNumber[j] = EndPoint[i].nEquNumber;
        nNumGroups += 1;
      }
    } else {
      group = EndPoint[i].nEquNumber;
      if (group >= nNextGroupNumber) {
        j = numT + group - nNextGroupNumber;
      } else if (j >= numT || group !== tGroup[j].nGroupNumber) {
        for (j = 0; j < numT; j += 1) if (group === tGroup[j].nGroupNumber) break;
        if (j === numT) return -1;
      }
      tGroup[j].nNumEndpoints += 1;
      for (k = 0; k < 5; k += 1) tGroup[j].num[k] += EndPoint[i].num[k];
      for (k = 0; k < TG_NUM_DA; k += 1) tGroup[j].num_DA[k] += EndPoint[i].num_DA[k];
      at[EndPoint[i].nAtomNumber].endpoint = group;
      difference += 1;
    }
  }
  difference += nNumGroups;
  numT += nNumNewTGroups;
  if (!difference) return 0;
  if (nNumGroups) {
    for (i = 0, nNextGroupNumber = 0; i < numT; i += 1) if (nNextGroupNumber < tGroup[i].nGroupNumber) nNextGroupNumber = tGroup[i].nGroupNumber;
  }
  for (i = 0; i < nNumGroups; i += 1) {
    const group1 = nGroupNumber[i];
    const group2 = nGroupNewNumber[i];
    let i1 = -1, i2 = -1;
    for (j = 0; j < numT && (i1 < 0 || i2 < 0); j += 1) {
      if (i1 < 0 && group1 === tGroup[j].nGroupNumber) i1 = j;
      if (i2 < 0 && group2 === tGroup[j].nGroupNumber) i2 = j;
    }
    if (i1 < 0 || i2 < 0) return -1;
    for (k = 0; k < 5; k += 1) tGroup[i2].num[k] += tGroup[i1].num[k];
    for (k = 0; k < TG_NUM_DA; k += 1) tGroup[i2].num_DA[k] += tGroup[i1].num_DA[k];
    tGroup[i2].nNumEndpoints += tGroup[i1].nNumEndpoints;
    numT -= 1;
    for (let m = i1; m < numT; m += 1) copyTGroup(tGroup[m], tGroup[m + 1]); // memmove
  }
  if (nNumGroups) {
    const nNewTgNumber = new Array(nNextGroupNumber + 1).fill(0);
    for (i = 0; i < numT; i += 1) nNewTgNumber[tGroup[i].nGroupNumber] = i + 1;
    for (j = 0; j < nNumGroups; j += 1) {
      if (!nNewTgNumber[nGroupNumber[j]] && nNewTgNumber[nGroupNewNumber[j]]) nNewTgNumber[nGroupNumber[j]] = nNewTgNumber[nGroupNewNumber[j]];
      else return -1;
    }
    for (i = 0; i < numT; i += 1) tGroup[i].nGroupNumber = nNewTgNumber[tGroup[i].nGroupNumber];
    for (i = 0; i < numAtoms; i += 1) {
      if ((group = at[i].endpoint)) {
        if (!(at[i].endpoint = nNewTgNumber[group]) || nNextGroupNumber <= nNewTgNumber[group]) return -1;
      }
    }
  }
  tgi.tGroupNumber.fill(0, 0, 2 * maxNumT);
  for (i = 0; i < numT; i += 1) {
    if (tGroup[i].nNumEndpoints && tGroup[i].nGroupNumber) tgi.tGroupNumber[tGroup[i].nGroupNumber] = i + 1;
  }
  if (pBNS) { // ALWAYS_ADD_TG_ON_THE_FLY
    const tgiTmp = newTGroupInfo();
    tgiTmp.num_t_groups = numT;
    tgiTmp.t_group = tGroup;
    tgiTmp.bTautFlags |= tgi.bTautFlags & (TG_FLAG_KETO_ENOL_TAUT | TG_FLAG_PT_22_00 | TG_FLAG_PT_16_00
      | TG_FLAG_PT_06_00 | TG_FLAG_PT_39_00 | TG_FLAG_PT_13_00 | TG_FLAG_PT_18_00);
    let r = reInitBnStruct(pBNS, at, numAtoms, 0);
    if (IS_BNS_ERROR(r)) return r;
    if (pBNS.pbTautFlags.v & TG_FLAG_MOVE_POS_CHARGES) {
      r = addCGroups2BnStruct(pBNS, at, numAtoms, cgi);
      if (IS_BNS_ERROR(r)) return r;
    }
    r = addTGroups2BnStruct(pBNS, at, numAtoms, tgiTmp);
    if (IS_BNS_ERROR(r)) return r;
  }
  tgi.num_t_groups = numT;
  return difference;
}

/** AddTGroups2BnStruct */
function addTGroups2BnStruct(pBNS, at, numAtoms, tgi) {
  let ret = 0;
  if (tgi && tgi.num_t_groups && tgi.t_group) {
    const numTg = tgi.num_t_groups;
    let numEdges = pBNS.num_edges;
    const numVertices = pBNS.num_vertices;
    let nMaxTGroupNumber = 0;
    const eif = newEif();
    if (numVertices + numTg >= pBNS.max_vertices) return BNS_VERT_EDGE_OVFL;
    for (let i = 0; i < numTg; i += 1) if (tgi.t_group[i].nGroupNumber > nMaxTGroupNumber) nMaxTGroupNumber = tgi.t_group[i].nGroupNumber;
    for (let i = 0; i < nMaxTGroupNumber; i += 1) clearVertex(pBNS.vert[numVertices + i]);
    if (nMaxTGroupNumber !== tgi.t_group[numTg - 1].nGroupNumber) throw new Error("inchi-norm: unsorted t-groups (insertions_sort) not ported");
    let prev = pBNS.vert[numVertices - 1];
    for (let i = 0; i < numTg; i += 1) {
      const vf = pBNS.vert[numVertices + tgi.t_group[i].nGroupNumber - 1];
      vf.iedge = prev.iedge + prev.max_adj_edges;
      vf.max_adj_edges = tgi.t_group[i].nNumEndpoints + BNS_ADD_EDGES + BNS_ADD_SUPER_TGROUP;
      vf.num_adj_edges = 0;
      vf.st_edge.flow = vf.st_edge.flow0 = 0;
      vf.st_edge.cap = vf.st_edge.cap0 = 0;
      vf.type = BNS_VERT_TYPE_TGROUP;
      prev = vf;
    }
    for (let endpoint = 0; endpoint < numAtoms; endpoint += 1) {
      if (!at[endpoint].endpoint) continue;
      const fictpoint = at[endpoint].endpoint + numVertices - 1;
      const vf = pBNS.vert[fictpoint];
      const ve = pBNS.vert[endpoint];
      if (fictpoint >= pBNS.max_vertices || numEdges >= pBNS.max_edges
        || vf.num_adj_edges >= vf.max_adj_edges || ve.num_adj_edges >= ve.max_adj_edges) {
        ret = BNS_VERT_EDGE_OVFL;
        break;
      }
      if (!nGetEndpointInfo(at, endpoint, eif)) { ret = BNS_BOND_ERR; break; }
      ve.type |= BNS_VERT_TYPE_ENDPOINT;
      for (let k = 0; k < ve.num_adj_edges; k += 1) {
        const iedge = IE(pBNS, endpoint, k);
        if (!pBNS.edge[iedge].cap) {
          const centerpoint = pBNS.edge[iedge].neighbor12 ^ endpoint;
          if (centerpoint < pBNS.num_atoms && pBNS.vert[centerpoint].st_edge.cap >= 1) {
            const bt = at[endpoint].bond_type[k] & BOND_TYPE_MASK;
            if (bt === BOND_TAUTOM || bt === BOND_ALTERN || bt === BOND_ALT12NS || bt === BOND_SINGLE) pBNS.edge[iedge].cap = 1;
          }
        }
      }
      const edge = pBNS.edge[numEdges];
      edge.cap = 1;
      edge.flow = 0;
      edge.pass = 0;
      edge.forbidden &= pBNS.edge_forbidden_mask;
      if (eif.cDonor) {
        edge.flow += 1;
        vf.st_edge.flow += 1;
        vf.st_edge.cap += 1;
        ve.st_edge.flow += 1;
        ve.st_edge.cap += 1;
      }
      edge.neighbor1 = endpoint;
      edge.neighbor12 = endpoint ^ fictpoint;
      setIE(pBNS, endpoint, ve.num_adj_edges, numEdges);
      setIE(pBNS, fictpoint, vf.num_adj_edges, numEdges);
      numEdges += 1;
      edge.neigh_ord[0] = ve.num_adj_edges++;
      edge.neigh_ord[1] = vf.num_adj_edges++;
      edge.cap0 = edge.cap;
      edge.flow0 = edge.flow;
    }
    pBNS.num_edges = numEdges;
    pBNS.num_vertices += nMaxTGroupNumber;
    pBNS.num_t_groups = numTg;
  }
  return ret;
}

/** AddCGroups2BnStruct */
function addCGroups2BnStruct(pBNS, at, numAtoms, cgi) {
  let ret = 0;
  if (cgi && cgi.num_c_groups && cgi.c_group) {
    const numCg = cgi.num_c_groups;
    let numEdges = pBNS.num_edges;
    const numVertices = pBNS.num_vertices;
    let nMaxCGroupNumber = 0;
    if (numVertices + numCg >= pBNS.max_vertices) return BNS_VERT_EDGE_OVFL;
    for (let i = 0; i < numCg; i += 1) if (cgi.c_group[i].nGroupNumber > nMaxCGroupNumber) nMaxCGroupNumber = cgi.c_group[i].nGroupNumber;
    for (let i = 0; i < nMaxCGroupNumber; i += 1) clearVertex(pBNS.vert[numVertices + i]);
    if (nMaxCGroupNumber !== cgi.c_group[numCg - 1].nGroupNumber) throw new Error("inchi-norm: unsorted c-groups (insertions_sort) not ported");
    let prev = pBNS.vert[numVertices - 1];
    for (let i = 0; i < numCg; i += 1) {
      const vf = pBNS.vert[numVertices + cgi.c_group[i].nGroupNumber - 1];
      vf.iedge = prev.iedge + prev.max_adj_edges;
      vf.max_adj_edges = cgi.c_group[i].num_CPoints + BNS_ADD_EDGES;
      vf.num_adj_edges = 0;
      vf.st_edge.flow = vf.st_edge.flow0 = 0;
      vf.st_edge.cap = vf.st_edge.cap0 = 0;
      vf.type = BNS_VERT_TYPE_C_GROUP;
      prev = vf;
    }
    for (let cPoint = 0; cPoint < numAtoms; cPoint += 1) {
      if (!at[cPoint].c_point) continue;
      const fictpoint = at[cPoint].c_point + numVertices - 1;
      const vf = pBNS.vert[fictpoint];
      const vc = pBNS.vert[cPoint];
      if (fictpoint >= pBNS.max_vertices || numEdges >= pBNS.max_edges
        || vf.num_adj_edges >= vf.max_adj_edges || vc.num_adj_edges >= vc.max_adj_edges) {
        ret = BNS_VERT_EDGE_OVFL;
        break;
      }
      vc.type |= BNS_VERT_TYPE_C_POINT;
      const edge = pBNS.edge[numEdges];
      edge.cap = 1;
      edge.flow = 0;
      edge.pass = 0;
      edge.forbidden &= pBNS.edge_forbidden_mask;
      if (at[cPoint].charge !== 1) { // !CHARGED_CPOINT
        edge.flow += 1;
        vf.st_edge.flow += 1;
        vf.st_edge.cap += 1;
        vc.st_edge.flow += 1;
        vc.st_edge.cap += 1;
      }
      for (let k = 0; k < vc.num_adj_edges; k += 1) {
        const iedge = IE(pBNS, cPoint, k);
        let nNewCap = vc.st_edge.cap;
        const centerpoint = pBNS.edge[iedge].neighbor12 ^ cPoint;
        if (!pBNS.edge[iedge].cap) {
          if (centerpoint < pBNS.num_atoms && pBNS.vert[centerpoint].st_edge.cap >= 1) {
            nNewCap = Math.min(pBNS.vert[centerpoint].st_edge.cap, nNewCap);
            nNewCap = Math.min(nNewCap, MAX_BOND_EDGE_CAP);
            pBNS.edge[iedge].cap = nNewCap;
          }
        }
      }
      edge.neighbor1 = cPoint;
      edge.neighbor12 = cPoint ^ fictpoint;
      setIE(pBNS, cPoint, vc.num_adj_edges, numEdges);
      setIE(pBNS, fictpoint, vf.num_adj_edges, numEdges);
      numEdges += 1;
      edge.neigh_ord[0] = vc.num_adj_edges++;
      edge.neigh_ord[1] = vf.num_adj_edges++;
      edge.cap0 = edge.cap;
      edge.flow0 = edge.flow;
    }
    pBNS.num_edges = numEdges;
    pBNS.num_vertices += nMaxCGroupNumber;
    pBNS.num_c_groups = numCg;
  }
  return ret;
}

/** ReInitBnStructAddGroups */
function reInitBnStructAddGroups(pBNS, at, numAtoms, tgi, cgi) {
  let ret = reInitBnStruct(pBNS, at, numAtoms, 0);
  if (ret) return BNS_REINIT_ERR;
  if (pBNS.pbTautFlags.v & TG_FLAG_MOVE_POS_CHARGES) {
    ret = addCGroups2BnStruct(pBNS, at, numAtoms, cgi);
    if (IS_BNS_ERROR(ret)) return ret;
  }
  ret = addTGroups2BnStruct(pBNS, at, numAtoms, tgi);
  return ret;
}

// ------------------------------------------------------- alternating paths

function newApc() {
  return {
    nOldCapsVert: [new Array(MAXVAL + 1).fill(0), new Array(MAXVAL + 1).fill(0)],
    vOldVert: [0, 0], bSetOldCapsVert: [0, 0], vNewVertex: [0, 0], bSetNew: [0, 0],
  };
}
function clearApc(apc) {
  apc.nOldCapsVert[0].fill(0); apc.nOldCapsVert[1].fill(0);
  apc.vOldVert[0] = apc.vOldVert[1] = 0;
  apc.bSetOldCapsVert[0] = apc.bSetOldCapsVert[1] = 0;
  apc.vNewVertex[0] = apc.vNewVertex[1] = 0;
  apc.bSetNew[0] = apc.bSetNew[1] = 0;
}

/** bIsBnsEndpoint */
function bIsBnsEndpoint(pBNS, v) {
  if (v >= 0 && v < pBNS.num_atoms && (pBNS.vert[v].type & BNS_VERT_TYPE_ENDPOINT)) {
    const pVert = pBNS.vert[v];
    for (let i = pVert.num_adj_edges - 1; i >= 0; i -= 1) {
      const pEdge = pBNS.edge[IE(pBNS, v, i)];
      const vt = pEdge.neighbor12 ^ v;
      if (pBNS.vert[vt].type & BNS_VERT_TYPE_TGROUP) return !pEdge.forbidden ? 1 : 0;
    }
  }
  return 0;
}

/** bAddStCapToAVertex */
function bAddStCapToAVertex(pBNS, v1, v2, nOld, nd, bAdjacentDonors) {
  const pVert1 = pBNS.vert[v1];
  let n = 0;
  nOld[n++] = pVert1.st_edge.cap;
  pVert1.st_edge.cap += 1;
  nd.v += 1;
  if (!(pVert1.type & BNS_VERT_TYPE_ANY_GROUP)) {
    for (let i = 0; i < pVert1.num_adj_edges; i += 1) {
      const pEdge = pBNS.edge[IE(pBNS, v1, i)];
      nOld[n++] = pEdge.cap;
      const v = pEdge.neighbor12 ^ v1;
      if (v === v2 && !bAdjacentDonors) continue;
      const pVert = pBNS.vert[v];
      if (pVert.type & BNS_VERT_TYPE_ANY_GROUP) continue;
      let nNewCap = Math.min(pVert.st_edge.cap, pVert1.st_edge.cap);
      nNewCap = Math.min(nNewCap, MAX_BOND_EDGE_CAP);
      pEdge.cap = nNewCap;
    }
  }
  return n;
}

/** GetGroupVertex */
function getGroupVertex(pBNS, v1, type) {
  if (v1 < pBNS.num_atoms) {
    const pVert1 = pBNS.vert[v1];
    let i = pVert1.num_adj_edges - 1;
    let type2;
    if (type === BNS_VERT_TYPE_ENDPOINT) type2 = BNS_VERT_TYPE_TGROUP;
    else if (type === BNS_VERT_TYPE_C_POINT) type2 = BNS_VERT_TYPE_C_GROUP;
    else type2 = 0;
    if ((pVert1.type & type) === type) {
      while (i >= 0) {
        const pEdge1 = pBNS.edge[IE(pBNS, v1, i)];
        const v2 = pEdge1.neighbor12 ^ v1;
        if (pBNS.vert[v2].type === type2) {
          if (pEdge1.forbidden) return NO_VERTEX;
          return v2;
        }
        i -= 1;
      }
    }
    return BNS_BOND_ERR;
  }
  if (v1 < pBNS.num_vertices) return NO_VERTEX;
  return BNS_VERT_EDGE_OVFL;
}

/** GetEdgeToGroupVertex */
function getEdgeToGroupVertex(pBNS, v1, type) {
  if (v1 < pBNS.num_atoms) {
    const pVert1 = pBNS.vert[v1];
    for (let i = pVert1.num_adj_edges - 1; i >= 0; i -= 1) {
      const ie = IE(pBNS, v1, i);
      const pEdge1 = pBNS.edge[ie];
      const v2 = pEdge1.neighbor12 ^ v1;
      if (pBNS.vert[v2].type === type) return pEdge1.forbidden ? NO_VERTEX : ie;
    }
    return NO_VERTEX;
  }
  if (v1 < pBNS.num_vertices) return NO_VERTEX;
  return BNS_VERT_EDGE_OVFL;
}

/** bAddNewVertex */
function bAddNewVertex(pBNS, nVertDoubleBond, nCap, nFlow, nMaxAdjEdges, nd) {
  const vlast = pBNS.num_vertices - 1;
  const vnew = pBNS.num_vertices;
  const v2 = nVertDoubleBond;
  const pVert2 = pBNS.vert[v2];
  const pNewVert = pBNS.vert[vnew];
  const iedge = pBNS.num_edges;
  const pEdge = pBNS.edge[iedge];
  if (iedge >= pBNS.max_edges || vnew >= pBNS.max_vertices) return BNS_VERT_EDGE_OVFL;
  if (pBNS.vert[vlast].iedge + pBNS.vert[vlast].max_adj_edges + nMaxAdjEdges >= pBNS.max_iedges) return BNS_VERT_EDGE_OVFL;
  if (pVert2.num_adj_edges >= pVert2.max_adj_edges || nMaxAdjEdges <= 0) return BNS_VERT_EDGE_OVFL;
  pEdge.cap = pEdge.cap0 = nCap;
  pEdge.flow = pEdge.flow0 = nFlow;
  pEdge.pass = 0;
  pEdge.neighbor1 = v2;
  pEdge.neighbor12 = v2 ^ vnew;
  pEdge.forbidden = 0;
  pNewVert.max_adj_edges = nMaxAdjEdges;
  pNewVert.num_adj_edges = 0;
  pNewVert.st_edge.cap0 = pNewVert.st_edge.cap = nCap;
  pNewVert.st_edge.flow0 = pNewVert.st_edge.flow = nFlow;
  pNewVert.st_edge.pass = 0;
  pNewVert.iedge = pBNS.vert[vlast].iedge + pBNS.vert[vlast].max_adj_edges;
  pNewVert.type = BNS_VERT_TYPE_TEMP;
  nd.v += nCap - nFlow;
  pEdge.neigh_ord[v2 > vnew ? 1 : 0] = pVert2.num_adj_edges;
  pEdge.neigh_ord[v2 < vnew ? 1 : 0] = pNewVert.num_adj_edges;
  setIE(pBNS, v2, pVert2.num_adj_edges++, iedge);
  setIE(pBNS, vnew, pNewVert.num_adj_edges++, iedge);
  nd.v -= pVert2.st_edge.cap - pVert2.st_edge.flow;
  pVert2.st_edge.flow += nFlow;
  if (pVert2.st_edge.cap < pVert2.st_edge.flow) pVert2.st_edge.cap = pVert2.st_edge.flow;
  nd.v += pVert2.st_edge.cap - pVert2.st_edge.flow;
  pBNS.num_edges += 1;
  pBNS.num_vertices += 1;
  return vnew;
}

/** bSetBnsToCheckAltPath */
function bSetBnsToCheckAltPath(pBNS, nVertDoubleBond, nVertSingleBond, type, pathType, apc, fcd, nd) {
  if (!pBNS.vert[nVertDoubleBond].st_edge.flow
    && !(pathType === ALT_PATH_MODE_REM2H_CHG || pathType === ALT_PATH_MODE_ADD2H_CHG
      || pathType === ALT_PATH_MODE_REM2H_TST || pathType === ALT_PATH_MODE_ADD2H_TST)) {
    return BNS_CHK_ALTP_NO_ALTPATH;
  }
  const v1 = nVertSingleBond;
  const v2 = nVertDoubleBond;
  const pVert1 = pBNS.vert[v1];
  const pVert2 = pBNS.vert[v2];
  let n, vNew, iapc;
  const t1 = NO_VERTEX;
  const t2 = NO_VERTEX;
  if ((pBNS.pbTautFlags.v & TG_FLAG_TEST_TAUT2_SALTS) && pathType === ALT_PATH_MODE_4_SALT2 && (BNS_VERT_TYPE_ENDPOINT & type)) {
    let v1t = NO_VERTEX, v2t = NO_VERTEX;
    clearApc(apc);
    fcd[0].iedge = NO_VERTEX;
    nd.v = 0;
    if (v1 === v2) return BNS_CHK_ALTP_SAME_VERTEX;
    n = 0;
    for (let i = 0; i < pVert1.num_adj_edges; i += 1) {
      const v = pBNS.edge[IE(pBNS, v1, i)].neighbor12 ^ v1;
      if (v === v2) continue;
      n += pBNS.vert[v].st_edge.cap > 0 ? 1 : 0;
    }
    if (!n) return BNS_CHK_ALTP_NO_ALTPATH;
    let v1Act = v1;
    let v2Act = v2;
    if ((pVert1.type & type) === type) {
      v1t = getGroupVertex(pBNS, v1, type);
      if (IS_BNS_ERROR(v1t)) return v1t;
      if (v1t !== NO_VERTEX) v1Act = v1t;
    }
    if ((pVert2.type & type) === type) {
      v2t = getGroupVertex(pBNS, v2, type);
      if (IS_BNS_ERROR(v2t)) return v2t;
      if (v2t !== NO_VERTEX) v2Act = v2t;
    }
    if (v1t !== NO_VERTEX && v1t === v2t) return BNS_CHK_ALTP_SAME_TGROUP;
    let bSetV1 = 0, bSetV2 = 0;
    iapc = 0;
    if (v1t !== NO_VERTEX) {
      vNew = bAddNewVertex(pBNS, v1t, 1, 0, 1, nd);
      if (IS_BNS_ERROR(vNew)) return vNew;
      apc.vNewVertex[iapc] = vNew; apc.bSetNew[iapc] = 1; bSetV1 = 1; iapc += 1;
    }
    if (v2t === NO_VERTEX) {
      vNew = bAddNewVertex(pBNS, v2, 1, 0, 1, nd);
      if (IS_BNS_ERROR(vNew)) return vNew;
      apc.vNewVertex[iapc] = vNew; apc.bSetNew[iapc] = 1; bSetV2 = 1; iapc += 1;
    }
    iapc = 0;
    if (!bSetV1) {
      if (v1t !== NO_VERTEX) return BNS_BOND_ERR;
      n = bAddStCapToAVertex(pBNS, v1, v2Act, apc.nOldCapsVert[iapc], nd, 0);
      apc.bSetOldCapsVert[iapc] = n; apc.vOldVert[iapc] = v1; iapc += 1;
    }
    if (!bSetV2) {
      if (v2t === NO_VERTEX) return BNS_BOND_ERR;
      n = bAddStCapToAVertex(pBNS, v2t, v1Act, apc.nOldCapsVert[iapc], nd, 0);
      apc.bSetOldCapsVert[iapc] = n; apc.vOldVert[iapc] = v2t; iapc += 1;
    }
    if (nd.v < 0 || nd.v % 2) return BNS_SET_ALTP_ERR;
    return BNS_CHK_ALTP_SET_SUCCESS;
  }
  if (pathType === ALT_PATH_MODE_REM2H_CHG || pathType === ALT_PATH_MODE_ADD2H_CHG
    || pathType === ALT_PATH_MODE_REM2H_TST || pathType === ALT_PATH_MODE_ADD2H_TST) {
    const bDonors = (pathType === ALT_PATH_MODE_REM2H_CHG) || (pathType === ALT_PATH_MODE_REM2H_TST);
    let cap = 1;
    let v1t = NO_VERTEX, v2t = NO_VERTEX;
    let bAdjacentDonors = 0;
    clearApc(apc);
    fcd[0].iedge = NO_VERTEX;
    nd.v = 0;
    n = 0;
    for (let i = 0; i < pVert1.num_adj_edges; i += 1) {
      const e = pBNS.edge[IE(pBNS, v1, i)];
      const v = e.neighbor12 ^ v1;
      n += bDonors ? (pBNS.vert[v].st_edge.cap > 0 ? 1 : 0) : (e.flow > 0 ? 1 : 0);
      bAdjacentDonors += bDonors ? ((v === v2 && e.flow < MAX_BOND_EDGE_CAP) ? 1 : 0) : 0;
    }
    if (!n && !bAdjacentDonors) return BNS_CHK_ALTP_NO_ALTPATH;
    n = 0;
    bAdjacentDonors = 0;
    for (let i = 0; i < pVert2.num_adj_edges; i += 1) {
      const e = pBNS.edge[IE(pBNS, v2, i)];
      const v = e.neighbor12 ^ v2;
      n += bDonors ? (pBNS.vert[v].st_edge.cap > 0 ? 1 : 0) : (e.flow > 0 ? 1 : 0);
      bAdjacentDonors += bDonors ? ((v === v1 && e.flow < MAX_BOND_EDGE_CAP) ? 1 : 0) : 0;
    }
    if (!n && !bAdjacentDonors) return BNS_CHK_ALTP_NO_ALTPATH;
    let v1Act = v1;
    let v2Act = v2;
    if ((pVert1.type & type) === type) {
      v1t = getGroupVertex(pBNS, v1, type);
      if (v1t === BNS_BOND_ERR) v1t = NO_VERTEX;
      else if (IS_BNS_ERROR(v1t)) return v1t;
      else if (v1t !== NO_VERTEX) v1Act = v1t;
    }
    if ((pVert2.type & type) === type) {
      v2t = getGroupVertex(pBNS, v2, type);
      if (v2t === BNS_BOND_ERR) v2t = NO_VERTEX;
      else if (IS_BNS_ERROR(v2t)) return v2t;
      else if (v2t !== NO_VERTEX) v2Act = v2t;
    }
    if (v1t !== NO_VERTEX && v1t === v2t) cap = 2;
    let bSetV1 = 0, bSetV2 = 0;
    iapc = 0;
    if (bDonors === (v1t !== NO_VERTEX)) {
      vNew = bAddNewVertex(pBNS, v1Act, cap, 0, 1, nd);
      if (IS_BNS_ERROR(vNew)) return vNew;
      apc.vNewVertex[iapc] = vNew; apc.bSetNew[iapc] = 1; bSetV1 = 1; iapc += 1;
    }
    if (bDonors === (v2t !== NO_VERTEX) && cap === 1) {
      vNew = bAddNewVertex(pBNS, v2Act, cap, 0, 1, nd);
      if (IS_BNS_ERROR(vNew)) return vNew;
      apc.vNewVertex[iapc] = vNew; apc.bSetNew[iapc] = 1; bSetV2 = 1; iapc += 1;
    } else if (bDonors === (v2t !== NO_VERTEX)) {
      bSetV2 = 1;
    }
    iapc = 0;
    if (!bSetV1) {
      if (bDonors === (v1t !== NO_VERTEX)) return BNS_BOND_ERR;
      n = bAddStCapToAVertex(pBNS, v1Act, v2Act, apc.nOldCapsVert[iapc], nd, bAdjacentDonors);
      apc.bSetOldCapsVert[iapc] = n; apc.vOldVert[iapc] = v1Act; iapc += 1;
    }
    if (!bSetV2) {
      if (bDonors === (v2t !== NO_VERTEX)) return BNS_BOND_ERR;
      n = bAddStCapToAVertex(pBNS, v2Act, v1Act, apc.nOldCapsVert[iapc], nd, bAdjacentDonors);
      apc.bSetOldCapsVert[iapc] = n; apc.vOldVert[iapc] = v2Act; iapc += 1;
    }
    if (nd.v < 0 || nd.v % 2) return BNS_SET_ALTP_ERR;
    return BNS_CHK_ALTP_SET_SUCCESS;
  }
  if (pathType === ALT_PATH_MODE_REM_PROTON) {
    if (v1 >= 0 && v2 >= 0 && (pVert1.type & BNS_VERT_TYPE_ANY_GROUP) && (pVert2.type & BNS_VERT_TYPE_ANY_GROUP)) {
      if ((pBNS.vert[v1].type & BNS_VERT_TYPE_C_GROUP) && pBNS.vert[v1].st_edge.flow === 2 * pBNS.vert[v1].num_adj_edges) {
        return BNS_CHK_ALTP_NO_ALTPATH;
      }
      clearApc(apc);
      fcd[0].iedge = NO_VERTEX;
      nd.v = 0;
      iapc = 0;
      vNew = bAddNewVertex(pBNS, v2, 1, 0, 1, nd);
      if (IS_BNS_ERROR(vNew)) return vNew;
      apc.vNewVertex[iapc] = vNew;
      apc.bSetNew[iapc] = 1;
      n = bAddStCapToAVertex(pBNS, v1, v2, apc.nOldCapsVert[iapc], nd, 0);
      apc.bSetOldCapsVert[iapc] = n;
      apc.vOldVert[iapc] = v1;
      return BNS_CHK_ALTP_SET_SUCCESS;
    }
  }
  nd.v = 0;
  clearApc(apc);
  fcd[0].iedge = NO_VERTEX;
  if (type & BNS_VERT_TYPE_ENDPOINT) {
    let ifcd = 0;
    const setOne = (iedge, flow) => {
      const ret2 = bSetFlowToCheckOneBond(pBNS, iedge, flow, fcd.slice(ifcd));
      return ret2;
    };
    for (const [vv, tp, flow] of [[v1, BNS_VERT_TYPE_C_GROUP, 1], [v2, BNS_VERT_TYPE_C_GROUP, 1], [v1, BNS_VERT_TYPE_TGROUP, 1], [v2, BNS_VERT_TYPE_TGROUP, 0]]) {
      const iedge = getEdgeToGroupVertex(pBNS, vv, tp);
      if (iedge !== NO_VERTEX) {
        const ret2 = setOne(iedge, flow);
        if (IS_BNS_ERROR(ret2)) return ret2;
        nd.v += ret2;
        while (fcd[ifcd].iedge !== NO_VERTEX) ifcd += 1;
      }
    }
    iapc = 0;
    if (t2 === NO_VERTEX) {
      vNew = bAddNewVertex(pBNS, v2, 1, 0, 1, nd);
      if (IS_BNS_ERROR(vNew)) return vNew;
      apc.vNewVertex[iapc] = vNew;
      apc.bSetNew[iapc] = 1;
      iapc += 1;
    }
    iapc = 0;
    if (t1 === NO_VERTEX) {
      n = bAddStCapToAVertex(pBNS, v1, t2 === NO_VERTEX ? v2 : t2, apc.nOldCapsVert[iapc], nd, 0);
      apc.bSetOldCapsVert[iapc] = n;
      apc.vOldVert[iapc] = v1;
      iapc += 1;
    }
  } else {
    vNew = bAddNewVertex(pBNS, v2, 1, 0, 1, nd);
    if (IS_BNS_ERROR(vNew)) return vNew;
    apc.vNewVertex[0] = vNew;
    apc.bSetNew[0] = 1;
    n = bAddStCapToAVertex(pBNS, v1, v2, apc.nOldCapsVert[0], nd, 0);
    apc.bSetOldCapsVert[0] = n;
    apc.vOldVert[0] = v1;
  }
  if (nd.v < 0 || nd.v % 2) return BNS_SET_ALTP_ERR;
  return BNS_CHK_ALTP_SET_SUCCESS;
}

/** bRestoreBnsAfterCheckAltPath */
function bRestoreBnsAfterCheckAltPath(pBNS, apc, bChangeFlow) {
  const removeNew = (updHCharge) => {
    for (let i = 1; i >= 0; i -= 1) {
      if (apc.bSetNew[i]) {
        const vNew = apc.vNewVertex[i];
        const pNewVert = pBNS.vert[vNew];
        for (let j = 0; j < pNewVert.num_adj_edges; j += 1) {
          const ie = IE(pBNS, vNew, j);
          const pEdge = pBNS.edge[ie];
          const vOld = pEdge.neighbor12 ^ vNew;
          const pOldVert = pBNS.vert[vOld];
          if (updHCharge) {
            pOldVert.st_edge.flow -= pEdge.flow;
            pOldVert.st_edge.cap -= pEdge.flow;
          }
          pOldVert.num_adj_edges -= 1;
          setIE(pBNS, vOld, pOldVert.num_adj_edges, 0);
          clearEdgeObj(pEdge);
          pBNS.num_edges -= 1;
        }
        clearVertex(pNewVert);
        pBNS.num_vertices -= 1;
      }
    }
  };
  const restoreCaps = (checkFlow) => {
    for (let i = 1; i >= 0; i -= 1) {
      let n = apc.bSetOldCapsVert[i];
      if (n) {
        const v = apc.vOldVert[i];
        const pOldVert = pBNS.vert[v];
        if (checkFlow && !(pOldVert.st_edge.flow <= apc.nOldCapsVert[i][0])) continue;
        pOldVert.st_edge.cap = apc.nOldCapsVert[i][0];
        n -= 1;
        for (let j = 0; j < n && j < pOldVert.num_adj_edges; j += 1) {
          pBNS.edge[IE(pBNS, v, j)].cap = apc.nOldCapsVert[i][j + 1];
        }
      }
    }
  };
  if (bChangeFlow & BNS_EF_UPD_H_CHARGE) {
    removeNew(true);
    restoreCaps(true);
  } else {
    restoreCaps(false);
    removeNew(false);
  }
  return 0;
}
function clearEdgeObj(e) {
  e.neighbor1 = 0; e.neighbor12 = 0; e.neigh_ord[0] = 0; e.neigh_ord[1] = 0;
  e.cap = 0; e.cap0 = 0; e.flow = 0; e.flow0 = 0; e.pass = 0; e.forbidden = 0;
}

/**
 * SetRadEndpoints2: each radical's reachable atoms (a search with the radical
 * alone enabled), then a new vertex per radical joined to them, so that the
 * search may move the radical. One radical at a time only: two or more
 * radicals need the library's NodeSet merging, which is not ported.
 */
const MAX_NUM_RAD = 256;
function setRadEndpoints2(pBNS, pBD, bRadSrchMode) {
  const delta = 1;
  if (pBNS.tot_st_cap <= pBNS.tot_st_flow) return 0;
  const vRadList = [];
  for (let i = 0; i < pBNS.num_atoms; i += 1) {
    if (pBNS.vert[i].st_edge.cap - delta === (pBNS.vert[i].st_edge.flow & EDGE_FLOW_ST_MASK)) {
      if (vRadList.length < MAX_NUM_RAD) {
        pBNS.vert[i].st_edge.cap -= delta;
        pBNS.tot_st_cap -= delta;
        vRadList.push(i);
      }
    }
  }
  const nNumRad = vRadList.length;
  if (pBNS.tot_st_cap - pBNS.tot_st_flow > nNumRad) return BNS_CAP_FLOW_ERR;
  if (nNumRad > 1) throw new Error("inchi-norm: a structure with more than one radical (SetRadEndpoints2's NodeSet merge) is not ported");
  let ret = 0;
  for (let j = 0; j < nNumRad; j += 1) {
    const i = vRadList[j];
    pBD.nNumRadEndpoints = 0;
    pBD.nNumRadEdges = 0;
    pBD.bRadSrchMode = bRadSrchMode;
    pBNS.alt_path = pBNS.altp[0];
    pBNS.bChangeFlow = 0;
    pBNS.vert[i].st_edge.cap += delta;
    pBNS.tot_st_cap += delta;
    ret = bnsSearch(pBNS, pBD, BNS_EF_RAD_SRCH);
    reInitBnData(pBD);
    reInitBnStructAltPaths(pBNS);
    pBD.bRadSrchMode = RAD_SRCH_NORM;
    pBNS.vert[i].st_edge.cap -= delta;
    pBNS.tot_st_cap -= delta;
    if (IS_BNS_ERROR(ret)) { removeRadEndpoints(pBNS, pBD, null); return ret; }
    if (ret) { removeRadEndpoints(pBNS, pBD, null); return BNS_RADICAL_ERR; }
    if (pBD.nNumRadEndpoints >= 2) {
      // qsort by (radical, endpoint): the pairs are distinct, so the order is the sort's
      const pairs = [];
      for (let k = 0; k < pBD.nNumRadEndpoints; k += 2) pairs.push([pBD.RadEndpoints[k], pBD.RadEndpoints[k + 1]]);
      pairs.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
      pairs.forEach((q, k) => { pBD.RadEndpoints[2 * k] = q[0]; pBD.RadEndpoints[2 * k + 1] = q[1]; });
      if (pBD.RadEndpoints[0] !== i || pBD.RadEndpoints[pBD.nNumRadEndpoints - 2] !== i) {
        removeRadEndpoints(pBNS, pBD, null);
        return BNS_RADICAL_ERR;
      }
    }
  }
  for (let j = 0; j < nNumRad; j += 1) {
    pBNS.vert[vRadList[j]].st_edge.cap += delta;
    pBNS.tot_st_cap += delta;
  }
  if (nNumRad === 1 && !pBD.nNumRadEndpoints) {
    pBD.RadEndpoints[0] = vRadList[0];
    pBD.RadEndpoints[1] = -1; // an immobile radical, only one edge to add
    pBD.nNumRadEndpoints = 2;
  }
  if (pBD.nNumRadEndpoints >= 2) {
    let nNumRadicals = 0;
    const nd = { v: 0 };
    let j;
    for (let i = 0; i < pBD.nNumRadEndpoints; i = j) {
      const wRad = pBD.RadEndpoints[i];
      const pRad = pBNS.vert[wRad];
      let d = pRad.st_edge.cap - (pRad.st_edge.flow & EDGE_FLOW_ST_MASK);
      if (d <= 0) d = 1;
      let nNumEdges = 0;
      for (j = i; j < pBD.nNumRadEndpoints && wRad === pBD.RadEndpoints[j]; j += 2) {
        nNumEdges += pBD.RadEndpoints[j + 1] !== -1 ? 1 : 0;
      }
      const vRad = bAddNewVertex(pBNS, wRad, d, d, nNumEdges + 1, nd);
      if (IS_BNS_ERROR(vRad)) { removeRadEndpoints(pBNS, pBD, null); return vRad; }
      const pNew = pBNS.vert[vRad];
      pBD.RadEdges[pBD.nNumRadEdges++] = IE(pBNS, vRad, pNew.num_adj_edges - 1);
      for (let k = i; k < j; k += 2) pBD.RadEndpoints[k] = vRad;
      nNumRadicals += 1;
    }
    for (let i = 0; i < pBD.nNumRadEndpoints; i = j) {
      const vRad = pBD.RadEndpoints[i];
      for (j = i; j < pBD.nNumRadEndpoints && vRad === pBD.RadEndpoints[j]; j += 2) {
        let vEndp = pBD.RadEndpoints[j + 1];
        if (vEndp === -1) continue;
        let edgeFlow = 0;
        if (vEndp < 0) { edgeFlow = 1; vEndp = -vEndp - 2; }
        const e = addNewEdge(pBNS, vRad, vEndp, 1, edgeFlow);
        if (IS_BNS_ERROR(e)) { removeRadEndpoints(pBNS, pBD, null); return e; }
        pBD.RadEdges[pBD.nNumRadEdges++] = e;
      }
    }
    pBD.nNumRadicals = nNumRadicals;
    return nNumRadicals;
  }
  return 0;
}

/** AddNewEdge */
function addNewEdge(pBNS, ip1, ip2, nEdgeCap, nEdgeFlow) {
  const ie = pBNS.num_edges;
  const p1 = pBNS.vert[ip1];
  const p2 = pBNS.vert[ip2];
  if (ip1 >= pBNS.max_vertices || ip1 < 0 || ip2 >= pBNS.max_vertices || ip2 < 0
    || ie >= pBNS.max_edges || ie < 0
    || p1.iedge < 0 || p1.iedge + p1.max_adj_edges > pBNS.max_iedges
    || p2.iedge < 0 || p2.iedge + p2.max_adj_edges > pBNS.max_iedges
    || p1.num_adj_edges >= p1.max_adj_edges || p2.num_adj_edges >= p2.max_adj_edges) return BNS_VERT_EDGE_OVFL;
  const e = pBNS.edge[ie];
  clearEdgeObj(e);
  e.neighbor1 = Math.min(ip1, ip2);
  e.neighbor12 = ip1 ^ ip2;
  setIE(pBNS, ip1, p1.num_adj_edges, ie);
  setIE(pBNS, ip2, p2.num_adj_edges, ie);
  e.neigh_ord[ip1 > ip2 ? 1 : 0] = p1.num_adj_edges++;
  e.neigh_ord[ip1 < ip2 ? 1 : 0] = p2.num_adj_edges++;
  e.cap = e.cap0 = nEdgeCap;
  e.flow = e.flow0 = nEdgeFlow;
  p1.st_edge.flow += nEdgeFlow;
  p2.st_edge.flow += nEdgeFlow;
  if (p1.st_edge.cap < p1.st_edge.flow) p1.st_edge.cap = p1.st_edge.flow;
  if (p2.st_edge.cap < p2.st_edge.flow) p2.st_edge.cap = p2.st_edge.flow;
  pBNS.num_edges += 1;
  return ie;
}

/** RemoveRadEndpoints: the radical vertices and edges taken out again, newest first */
function removeRadEndpoints(pBNS, pBD, at) {
  for (let i = pBD.nNumRadEdges - 1; i >= 0; i -= 1) {
    const ie = pBD.RadEdges[i];
    if (ie < 0 || ie >= pBNS.num_edges) return BNS_PROGRAM_ERR;
    const e = pBNS.edge[ie];
    const v1 = e.neighbor1;
    const v2 = e.neighbor12 ^ v1;
    if (ie + 1 !== pBNS.num_edges || v1 < 0 || v1 >= pBNS.num_vertices || v2 < 0 || v2 >= pBNS.num_vertices) return BNS_PROGRAM_ERR;
    const p1 = pBNS.vert[v1];
    const p2 = pBNS.vert[v2];
    if (IE(pBNS, v2, p2.num_adj_edges - 1) !== ie || IE(pBNS, v1, p1.num_adj_edges - 1) !== ie) return BNS_PROGRAM_ERR;
    p2.num_adj_edges -= 1;
    p1.num_adj_edges -= 1;
    setIE(pBNS, v2, p2.num_adj_edges, 0);
    setIE(pBNS, v1, p1.num_adj_edges, 0);
    p2.st_edge.flow -= e.flow;
    p1.st_edge.flow -= e.flow;
    if (!p2.num_adj_edges && v2 >= pBNS.num_atoms) {
      if (v2 + 1 !== pBNS.num_vertices) return BNS_PROGRAM_ERR;
      clearVertex(p2);
      pBNS.num_vertices -= 1;
    }
    if (!p1.num_adj_edges && v1 >= pBNS.num_atoms) {
      if (v1 + 1 !== pBNS.num_vertices) return BNS_PROGRAM_ERR;
      clearVertex(p1);
      pBNS.num_vertices -= 1;
    }
    if (at && v1 < pBNS.num_atoms) {
      const d = p1.st_edge.cap - p1.st_edge.flow;
      let rad = at[v1].radical;
      if (d === 0) { if (rad === RADICAL_DOUBLET) rad = 0; } else if (d === 1) { if (rad !== RADICAL_DOUBLET) rad = RADICAL_DOUBLET; }
      at[v1].radical = rad;
    }
    clearEdgeObj(e);
    pBNS.num_edges -= 1;
  }
  pBD.nNumRadEdges = 0;
  pBD.nNumRadicals = 0;
  pBD.bRadSrchMode = RAD_SRCH_NORM;
  return 0;
}

/** RestoreRadicalsOnly: the atoms' radicals as the radical edges now carry them */
function restoreRadicalsOnly(pBNS, pBD, at) {
  for (let i = pBD.nNumRadEdges - 1; i >= 0; i -= 1) {
    const ie = pBD.RadEdges[i];
    if (ie < 0 || ie >= pBNS.num_edges) return BNS_PROGRAM_ERR;
    const e = pBNS.edge[ie];
    const v1 = e.neighbor1;
    const v2 = e.neighbor12 ^ v1;
    if (v1 < 0 || v1 >= pBNS.num_atoms || v2 < pBNS.num_atoms || v2 >= pBNS.num_vertices) return BNS_PROGRAM_ERR;
    const p1 = pBNS.vert[v1];
    if (IE(pBNS, v2, e.neigh_ord[1]) !== ie || IE(pBNS, v1, e.neigh_ord[0]) !== ie) return BNS_PROGRAM_ERR;
    if (at && v1 < pBNS.num_atoms) {
      const d = p1.st_edge.cap - p1.st_edge.flow + e.flow;
      let rad = at[v1].radical;
      if (d === 0) { if (rad === RADICAL_DOUBLET) rad = 0; } else if (d === 1) { if (rad !== RADICAL_DOUBLET) rad = RADICAL_DOUBLET; }
      at[v1].radical = rad;
    }
  }
  return 0;
}

/** bExistsAltPath */
function bExistsAltPath(pBNS, pBD, pAATG, at, numAtoms, nVertDoubleBond, nVertSingleBond, pathType) {
  const apc = newApc();
  let ret, retVal = 0, bError = 0, bSuccess = 0, bChangeFlow = 0, nDelta = 0, bDoMarkChangedBonds = 1;
  let type;
  const fcd = [];
  for (let i = 0; i <= 4 * BNS_MAX_NUM_FLOW_CHANGES; i += 1) fcd.push(newFcd());
  const eif = newEif();
  switch (pathType) {
    case ALT_PATH_MODE_TAUTOM:
      type = BNS_VERT_TYPE_ENDPOINT;
      bChangeFlow = BNS_EF_CHNG_RSTR;
      if (!at[nVertSingleBond].endpoint && (!nGetEndpointInfo(at, nVertSingleBond, eif) || !eif.cDonor)) return 0;
      if (!at[nVertDoubleBond].endpoint && (!nGetEndpointInfo(at, nVertDoubleBond, eif) || !eif.cAcceptor)) return 0;
      break;
    case ALT_PATH_MODE_CHARGE:
      type = BNS_VERT_TYPE_C_POINT;
      bChangeFlow = BNS_EF_CHNG_RSTR | BNS_EF_ALTR_BONDS;
      break;
    case ALT_PATH_MODE_4_SALT:
    case ALT_PATH_MODE_4_SALT2:
      type = BNS_VERT_TYPE_ENDPOINT;
      bChangeFlow = BNS_EF_CHNG_RSTR | BNS_EF_ALTR_BONDS;
      if (!bIsBnsEndpoint(pBNS, nVertSingleBond) && (!nGetEndpointInfo(at, nVertSingleBond, eif) || !eif.cDonor)) return 0;
      if (!bIsBnsEndpoint(pBNS, nVertDoubleBond) && (!nGetEndpointInfo(at, nVertDoubleBond, eif) || !eif.cAcceptor)) return 0;
      break;
    case ALT_PATH_MODE_REM2H_CHG:
      bChangeFlow |= BNS_EF_ALTR_BONDS;
    // falls through
    case ALT_PATH_MODE_REM2H_TST:
      bChangeFlow |= BNS_EF_CHNG_RSTR;
      type = BNS_VERT_TYPE_ENDPOINT;
      if (!bIsBnsEndpoint(pBNS, nVertSingleBond) && (!nGetEndpointInfo(at, nVertSingleBond, eif) || !eif.cDonor)) return 0;
      if (!bIsBnsEndpoint(pBNS, nVertDoubleBond) && (!nGetEndpointInfo(at, nVertDoubleBond, eif) || !eif.cDonor)) return 0;
      break;
    case ALT_PATH_MODE_ADD2H_CHG:
      bChangeFlow |= BNS_EF_ALTR_BONDS;
    // falls through
    case ALT_PATH_MODE_ADD2H_TST:
      bChangeFlow |= BNS_EF_CHNG_RSTR;
      type = BNS_VERT_TYPE_ENDPOINT;
      if (!bIsBnsEndpoint(pBNS, nVertSingleBond) && (!nGetEndpointInfo(at, nVertSingleBond, eif) || !eif.cAcceptor)) return 0;
      if (!bIsBnsEndpoint(pBNS, nVertDoubleBond) && (!nGetEndpointInfo(at, nVertDoubleBond, eif) || !eif.cAcceptor)) return 0;
      break;
    case ALT_PATH_MODE_REM_PROTON:
      type = 0;
      bChangeFlow = (BNS_EF_SAVE_ALL | BNS_EF_UPD_H_CHARGE) | BNS_EF_ALTR_NS;
      break;
    default:
      type = 0;
      bChangeFlow = BNS_EF_CHNG_RSTR;
      break;
  }
  ret = setRadEndpoints2(pBNS, pBD, RAD_SRCH_NORM);
  if (IS_BNS_ERROR(ret)) return ret;
  const nd = { v: 0 };
  ret = bSetBnsToCheckAltPath(pBNS, nVertDoubleBond, nVertSingleBond, type, pathType, apc, fcd, nd);
  let gotoReinit = false;
  switch (ret) {
    case BNS_CHK_ALTP_NO_ALTPATH:
      return removeRadEndpoints(pBNS, pBD, null);
    case BNS_CHK_ALTP_SAME_TGROUP:
      bSuccess = 1;
      gotoReinit = true;
      break;
    case BNS_CHK_ALTP_SAME_VERTEX:
      ret = removeRadEndpoints(pBNS, pBD, null);
      return ret ? ret : 1;
    case BNS_CHK_ALTP_SET_SUCCESS:
      break;
    case BNS_CANT_SET_BOND:
      gotoReinit = true;
      break;
    default:
      removeRadEndpoints(pBNS, pBD, null);
      if (IS_BNS_ERROR(ret)) return ret;
      return BNS_PROGRAM_ERR;
  }
  const bAdjustRadicals = (bChangeFlow & BNS_EF_UPD_RAD_ORI) && !(bChangeFlow & BNS_EF_RSTR_FLOW);
  if (!gotoReinit) {
    ret = runBnsSearch(pBNS, pBD, bChangeFlow);
    if (IS_BNS_ERROR(ret)) {
      bError = ret;
    } else if (ret > 0) {
      if (2 * ret >= nd.v) {
        nDelta = 2 * ret - nd.v;
        if (pAATG && pAATG.nMarkedAtom) {
          if (pAATG.nAtTypeTotals && (bChangeFlow & BNS_EF_UPD_H_CHARGE)) {
            pAATG.nMarkedAtom.fill(0, 0, numAtoms);
            subtractOrChangeAtHChargeBNS(pBNS, at, numAtoms, pAATG.nAtTypeTotals, pAATG.nMarkedAtom, null, 1);
            subtractOrChangeAtHChargeBNS(pBNS, at, numAtoms, null, null, pAATG.t_group_info, 0);
          } else if (!pAATG.nAtTypeTotals) {
            throw new Error("inchi-norm: MarkAtomsAtTautGroups is not ported");
          }
        }
        if (bDoMarkChangedBonds) {
          retVal = bSetBondsAfterCheckOneBond(pBNS, fcd, -1, at, numAtoms, bChangeFlow);
          if (IS_BNS_ERROR(retVal)) bError = retVal;
          ret = setBondsFromBnStructFlow(pBNS, at, numAtoms, bChangeFlow);
          if (IS_BNS_ERROR(ret)) {
            bError = ret;
          } else if (!(ret & 1) && !(retVal & 1)) {
            bSuccess = 1;
          } else if ((((ret & 1) || (retVal & 1)) && (bChangeFlow & BNS_EF_ALTR_BONDS)) || (bChangeFlow & BNS_EF_UPD_H_CHARGE)) {
            bSuccess = 3;
          } else {
            bError = BNS_BOND_ERR;
          }
          if (!bError && pAATG && pAATG.nMarkedAtom && (bChangeFlow & BNS_EF_UPD_H_CHARGE)) {
            if (bAdjustRadicals) {
              const r = restoreRadicalsOnly(pBNS, pBD, at);
              if (IS_BNS_ERROR(r)) bError = r;
            }
            addChangedAtHChargeBNS(at, numAtoms, pAATG.nAtTypeTotals, pAATG.nMarkedAtom);
            if (bChangeFlow & BNS_EF_CHNG_FLOW) eliminatePlusMinusChargeAmbiguity(pBNS, numAtoms);
          }
        }
      }
      ret = restoreBnStructFlow(pBNS, bChangeFlow & BNS_EF_CHNG_RSTR);
      if (IS_BNS_ERROR(ret)) bError = ret;
    }
  }
  bRestoreBnsAfterCheckAltPath(pBNS, apc, bChangeFlow & BNS_EF_UPD_H_CHARGE);
  bRestoreFlowAfterCheckOneBond(pBNS, fcd);
  retVal = removeRadEndpoints(pBNS, pBD, bAdjustRadicals ? at : null);
  reInitBnStructAltPaths(pBNS);
  return bError ? bError : retVal ? retVal : (bSuccess + 4 * nDelta);
}

/** bExistsAnyAltPath */
function bExistsAnyAltPath(pBNS, pBD, at, numAtoms, nVert2, nVert1, pathType) {
  const nRet1 = bExistsAltPath(pBNS, pBD, null, at, numAtoms, nVert2, nVert1, pathType);
  if (nRet1 > 0) return nRet1;
  const nRet2 = bExistsAltPath(pBNS, pBD, null, at, numAtoms, nVert1, nVert2, pathType);
  if (nRet2 > 0) return nRet2;
  if (IS_BNS_ERROR(nRet1)) return nRet1;
  if (IS_BNS_ERROR(nRet2)) return nRet2;
  return 0;
}

// --------------------------------------------------------- MarkTautomerGroups

/** bIsCenterPointStrict */
function bIsCenterPointStrict(atom, iat) {
  const a = atom[iat];
  if (a.valence === a.chem_bonds_valence) {
    const ev = getEndpointValence(a.el_number);
    if (ev && ((ev > a.valence && (a.num_H || a.charge === -1)) || (!a.charge && a.c_point))) return 1;
    return 0;
  }
  if (a.valence + 1 === a.chem_bonds_valence && isCenterpointElemStrict(a.el_number)) return 1;
  return 0;
}

const REPLACE_THE_BOND = (x) => x === BOND_SINGLE || x === BOND_DOUBLE || x === BOND_ALTERN || x === BOND_ALT12NS;

/** are_alt_bonds */
function areAltBonds(bonds, len) {
  let bTautBondPresent = BOND_ALTERN;
  let nextBond;
  if (len < 2 || bonds[0] === BOND_TRIPLE || bonds[0] === BOND_ALT_13) return 0;
  if (bonds[0] === BOND_TAUTOM) {
    bTautBondPresent = BOND_TAUTOM;
    nextBond = 0;
  } else {
    nextBond = bonds[0] === BOND_SINGLE ? BOND_DOUBLE : bonds[0] === BOND_DOUBLE ? BOND_SINGLE : 0;
  }
  for (let i = 1; i < len; i += 1) {
    let bAnyBond;
    if (bonds[i] === BOND_TAUTOM) {
      bTautBondPresent = BOND_TAUTOM;
      bAnyBond = 1;
    } else {
      bAnyBond = (bonds[i] === BOND_ALTERN || bonds[i] === BOND_ALT12NS) ? 1 : 0;
    }
    if (nextBond) {
      if (bonds[i] === nextBond || bAnyBond) {
        nextBond = nextBond === BOND_SINGLE ? BOND_DOUBLE : BOND_SINGLE;
        continue;
      }
      return 0;
    }
    if (bonds[i] === BOND_SINGLE) { nextBond = BOND_DOUBLE; continue; }
    if (bonds[i] === BOND_DOUBLE) { nextBond = BOND_SINGLE; continue; }
    if (!bAnyBond) return 0;
  }
  return !nextBond ? bTautBondPresent : (nextBond === BOND_SINGLE ? BOND_DOUBLE : BOND_SINGLE);
}

/** AddEndPoints */
function addEndPoints(EndPointTmp, nNumNew, EndPoint, nMax, nNum) {
  for (let j = 0; j < nNumNew; j += 1) {
    let i = 0;
    for (; i < nNum; i += 1) if (EndPoint[i].nAtomNumber === EndPointTmp[j].nAtomNumber) break;
    if (i === nNum) {
      if (i > nMax) return -1;
      copyEndPoint(EndPoint[nNum++], EndPointTmp[j]);
    }
  }
  return nNum;
}

/** AddBondsPos */
function addBondsPos(atom, BondPosTmp, nNumTmp, BondPos, nMax, nNum) {
  for (let j = 0; j < nNumTmp; j += 2) {
    const curAt = BondPosTmp[j].nAtomNumber;
    const nxtAt = atom[curAt].neighbor[BondPosTmp[j].neighbor_index];
    for (let k = 0; k < atom[nxtAt].valence; k += 1) {
      if (curAt === atom[nxtAt].neighbor[k]) {
        BondPosTmp[j + 1].nAtomNumber = nxtAt;
        BondPosTmp[j + 1].neighbor_index = k;
        break;
      }
    }
  }
  for (let j = 0; j < nNumTmp; j += 2) {
    let i = 0;
    for (; i < nNum; i += 1) {
      if ((BondPos[i].nAtomNumber === BondPosTmp[j].nAtomNumber && BondPos[i].neighbor_index === BondPosTmp[j].neighbor_index)
        || (BondPos[i].nAtomNumber === BondPosTmp[j + 1].nAtomNumber && BondPos[i].neighbor_index === BondPosTmp[j + 1].neighbor_index)) break;
    }
    if (i === nNum) {
      if (i > nMax) return -1;
      BondPos[nNum].nAtomNumber = BondPosTmp[j].nAtomNumber;
      BondPos[nNum].neighbor_index = BondPosTmp[j].neighbor_index;
      nNum += 1;
    }
  }
  return nNum;
}

function fillEndPointTmp(ep, atom, endpoint) {
  if (!atom[endpoint].endpoint) {
    addAtom2num(ep.num, atom, endpoint, 2);
    addAtom2DA(ep.num_DA, atom, endpoint, 2);
  } else {
    clearEndPoint(ep);
  }
  ep.nAtomNumber = endpoint;
  ep.nGroupNumber = atom[endpoint].endpoint;
  ep.nEquNumber = 0;
}

function commitRing(ctx, BondPosTmp, nNumBondPosTmp, EndPointTmp, nNumEndPointTmp) {
  const nNumBondPos = addBondsPos(ctx.atom, BondPosTmp, nNumBondPosTmp, ctx.BondPos, ctx.nMaxBP, ctx.n.bp);
  const nNumEndPoint = addEndPoints(EndPointTmp, nNumEndPointTmp, ctx.EndPoint, ctx.nMaxEP, ctx.n.ep);
  let ret = 0;
  if (nNumBondPos >= 0 && nNumEndPoint >= 0) {
    if ((ret = (nNumBondPos > ctx.n.bp || nNumEndPoint > ctx.n.ep) ? 1 : 0)) {
      ctx.n.bp = nNumBondPos;
      ctx.n.ep = nNumEndPoint;
    }
  }
  return ret;
}

/** Check5MembTautRing */
function check5MembTautRing(ctx, DfsPath, nLenDfsPath, nStartAtomNeighbor, nStartAtomNeighbor2, nStartAtomNeighborNeighbor) {
  const { atom } = ctx;
  const n1 = DfsPath[0].at_no;
  const n2 = DfsPath[1].at_no;
  const EndPointTmp = [newEndPoint(), newEndPoint()];
  const BondPosTmp = [];
  for (let i = 0; i < 8; i += 1) BondPosTmp.push(newBondPos());
  const pathBonds = [];
  const eif1 = newEif(), eif2 = newEif();
  if (nLenDfsPath !== 4) return 0;
  if (nStartAtomNeighbor2 >= 0 || nStartAtomNeighborNeighbor >= 0) return 0;
  if (!nGetEndpointInfo(atom, n1, eif1) || !nGetEndpointInfo(atom, n2, eif2)) return 0;
  const nMobile = atom[n1].num_H + (atom[n1].charge === -1 ? 1 : 0) + atom[n2].num_H + (atom[n2].charge === -1 ? 1 : 0);
  const numTautEndpoints = (atom[n1].endpoint ? 1 : 0) + (atom[n2].endpoint ? 1 : 0);
  if (numTautEndpoints === 0 && nMobile !== 1) return 0;
  if (atom[n1].endpoint !== atom[n2].endpoint || !atom[n1].endpoint) {
    const nErr = bExistsAnyAltPath(ctx.pBNS, ctx.pBD, atom, ctx.numAtoms, n1, n2, ALT_PATH_MODE_TAUTOM);
    if (nErr <= 0) return nErr;
  }
  let nNumEndPointTmp = 0;
  for (let j = 0; j < 2; j += 1) fillEndPointTmp(EndPointTmp[nNumEndPointTmp++], atom, j ? n1 : n2);
  let nNumBondPosTmp = 0;
  let i;
  for (i = 1; i <= nLenDfsPath; i += 1) {
    const bt = DfsPath[i].bond_type;
    pathBonds[i - 1] = bt;
    if (REPLACE_THE_BOND(bt)) {
      BondPosTmp[nNumBondPosTmp].nAtomNumber = DfsPath[i].at_no;
      BondPosTmp[nNumBondPosTmp].neighbor_index = DfsPath[i].bond_pos;
      nNumBondPosTmp += 2;
    }
  }
  if (!(i = areAltBonds(pathBonds, nLenDfsPath))) return 0;
  if ((i === BOND_SINGLE && ((!atom[n1].endpoint && !eif1.cDonor) || (!atom[n2].endpoint && !eif2.cAcceptor)))
    || (i === BOND_DOUBLE && ((!atom[n1].endpoint && !eif1.cAcceptor) || (!atom[n2].endpoint && !eif2.cDonor)))) return 0;
  return commitRing(ctx, BondPosTmp, nNumBondPosTmp, EndPointTmp, nNumEndPointTmp);
}

/** Check6MembTautRing */
function check6MembTautRing(ctx, DfsPath, nLenDfsPath, nStartAtomNeighbor, nStartAtomNeighbor2, nStartAtomNeighborNeighbor) {
  const { atom } = ctx;
  const EndPointTmp = [newEndPoint(), newEndPoint()];
  const BondPosTmp = [];
  for (let i = 0; i < 16; i += 1) BondPosTmp.push(newBondPos());
  const pathBonds = [[], []];
  const eif1 = newEif(), eif2 = newEif();
  if (nStartAtomNeighbor >= 0 || nStartAtomNeighbor2 >= 0 || nStartAtomNeighborNeighbor >= 0) return -1;
  if (nLenDfsPath !== 5) return -1;
  const nAt = DfsPath[0].at_no;
  const middlePos = Math.trunc((nLenDfsPath + 1) / 2);
  const nxtAt = DfsPath[middlePos].at_no;
  if (atom[nxtAt].valence !== 3 || !atom[nxtAt].bCutVertex) return 0;
  let i, oAt = 0;
  for (i = 0; i < atom[nxtAt].valence; i += 1) {
    oAt = atom[nxtAt].neighbor[i];
    if (oAt !== DfsPath[middlePos - 1].at_no && oAt !== DfsPath[middlePos + 1].at_no) break;
  }
  if (i === atom[nxtAt].valence) return 0;
  let bt = atom[nxtAt].bond_type[i] & ~BOND_MARK_ALL;
  if (bt !== BOND_SINGLE && bt !== BOND_DOUBLE && bt !== BOND_TAUTOM && bt !== BOND_ALT12NS && bt !== BOND_ALTERN) return 0;
  const ev1 = nGetEndpointInfo(atom, oAt, eif1);
  if (!ev1) return 0;
  const nMobile1 = atom[oAt].num_H + (atom[oAt].charge === -1 ? 1 : 0);
  if (bt === BOND_SINGLE && !eif1.cDonor && !atom[oAt].endpoint) return 0;
  const ev2 = nGetEndpointInfo(atom, nAt, eif2);
  if (!ev2) return 0;
  const nMobile2 = atom[nAt].num_H + (atom[nAt].charge === -1 ? 1 : 0);
  let nMobile = 0;
  nMobile += ((atom[oAt].endpoint || eif1.cDonor) && bt !== BOND_DOUBLE
    && (atom[nAt].endpoint || eif2.cNeutralBondsValence > atom[nAt].valence)) ? 1 : 0;
  nMobile += ((atom[nAt].endpoint || eif2.cDonor) && (atom[oAt].endpoint || eif1.cNeutralBondsValence > atom[oAt].valence)
    && bt !== BOND_SINGLE) ? 1 : 0;
  if (!nMobile) return 0;
  let nNumBondPosTmp = 0;
  pathBonds[0][0] = pathBonds[1][0] = bt;
  if (REPLACE_THE_BOND(bt)) {
    BondPosTmp[nNumBondPosTmp].nAtomNumber = nxtAt;
    BondPosTmp[nNumBondPosTmp].neighbor_index = i;
    nNumBondPosTmp += 2;
  }
  for (let j = 0; j < middlePos; j += 1) {
    for (i = 0; i < 2; i += 1) {
      const k = i ? middlePos + j : middlePos - 1 - j;
      bt = DfsPath[k].bond_type;
      pathBonds[i][j + 1] = bt;
      if (REPLACE_THE_BOND(bt)) {
        BondPosTmp[nNumBondPosTmp].nAtomNumber = DfsPath[k].at_no;
        BondPosTmp[nNumBondPosTmp].neighbor_index = DfsPath[k].bond_pos;
        nNumBondPosTmp += 2;
      }
    }
  }
  if (!areAltBonds(pathBonds[0], middlePos + 1) || !areAltBonds(pathBonds[1], middlePos + 1)) return 0;
  if (atom[oAt].endpoint !== atom[nAt].endpoint || !atom[oAt].endpoint) {
    const nErr = bExistsAnyAltPath(ctx.pBNS, ctx.pBD, atom, ctx.numAtoms, nAt, oAt, ALT_PATH_MODE_TAUTOM);
    if (nErr <= 0) return nErr;
  }
  let nNumEndPointTmp = 0;
  for (let j = 0; j < 2; j += 1) {
    const endpoint = j ? nAt : oAt;
    if (!atom[endpoint].endpoint) {
      const ev = j ? ev2 : ev1;
      const cbv = j ? eif2.cNeutralBondsValence : eif1.cNeutralBondsValence;
      const nm = j ? nMobile2 : nMobile1;
      if (nm + cbv !== ev) return 0;
    }
    fillEndPointTmp(EndPointTmp[nNumEndPointTmp++], atom, endpoint);
  }
  return commitRing(ctx, BondPosTmp, nNumBondPosTmp, EndPointTmp, nNumEndPointTmp);
}

/** Check7MembTautRing */
function check7MembTautRing(ctx, DfsPath, nLenDfsPath, nStartAtomNeighbor, nStartAtomNeighbor2, nStartAtomNeighborNeighbor) {
  const { atom } = ctx;
  const EndPointTmp = [newEndPoint(), newEndPoint()];
  const BondPosTmp = [];
  for (let i = 0; i < 16; i += 1) BondPosTmp.push(newBondPos());
  const pathBonds = [];
  const eif1 = newEif(), eif2 = newEif();
  if (nLenDfsPath + 2 > 8) return -1;
  if (nLenDfsPath !== 6 && nLenDfsPath !== 4) return -1;
  let nNumBondPosTmp = 0;
  let nNumEndPointTmp = 0;
  const o1 = atom[DfsPath[1].at_no].neighbor[nStartAtomNeighborNeighbor];
  const o2 = atom[DfsPath[0].at_no].neighbor[nStartAtomNeighbor2];
  if (!nGetEndpointInfo(atom, o1, eif1) || !nGetEndpointInfo(atom, o2, eif2)) return 0;
  for (let j = 0; j < 2; j += 1) fillEndPointTmp(EndPointTmp[nNumEndPointTmp++], atom, j ? o2 : o1);
  let k = DfsPath[1].at_no;
  let bt = atom[k].bond_type[nStartAtomNeighborNeighbor] & ~BOND_MARK_ALL;
  pathBonds[0] = bt;
  if (REPLACE_THE_BOND(bt)) {
    BondPosTmp[nNumBondPosTmp].nAtomNumber = k;
    BondPosTmp[nNumBondPosTmp].neighbor_index = nStartAtomNeighborNeighbor;
    nNumBondPosTmp += 2;
  }
  let i;
  for (i = 1; i <= nLenDfsPath; i += 1) {
    bt = DfsPath[i].bond_type;
    pathBonds[i] = bt;
    if (REPLACE_THE_BOND(bt)) {
      BondPosTmp[nNumBondPosTmp].nAtomNumber = DfsPath[i].at_no;
      BondPosTmp[nNumBondPosTmp].neighbor_index = DfsPath[i].bond_pos;
      nNumBondPosTmp += 2;
    }
  }
  bt = atom[DfsPath[0].at_no].bond_type[nStartAtomNeighbor2] & ~BOND_MARK_ALL;
  pathBonds[i++] = bt;
  if (REPLACE_THE_BOND(bt)) {
    BondPosTmp[nNumBondPosTmp].nAtomNumber = DfsPath[0].at_no;
    BondPosTmp[nNumBondPosTmp].neighbor_index = nStartAtomNeighbor2;
    nNumBondPosTmp += 2;
  }
  if (!areAltBonds(pathBonds, i)) return 0;
  const j = areAltBonds(pathBonds, i);
  if (!j) return 0;
  if ((j === BOND_SINGLE && ((!atom[o2].endpoint && !eif2.cDonor) || (!atom[o1].endpoint && !eif1.cAcceptor)))
    || (j === BOND_DOUBLE && ((!atom[o2].endpoint && !eif2.cAcceptor) || (!atom[o1].endpoint && !eif1.cDonor)))) return 0;
  const ret = commitRing(ctx, BondPosTmp, nNumBondPosTmp, EndPointTmp, nNumEndPointTmp);
  if (ret) {
    if (atom[o1].endpoint !== atom[o2].endpoint || !atom[o1].endpoint) {
      const nErr = bExistsAnyAltPath(ctx.pBNS, ctx.pBD, atom, ctx.numAtoms, o1, o2, ALT_PATH_MODE_TAUTOM);
      if (nErr <= 0) return nErr;
    }
  }
  return ret;
}

/** DFS_FindTautInARing */
function dfsFindTautInARing(ctx, nStartAtom, nStartAtomNeighbor, nStartAtomNeighbor2, nStartAtomNeighborNeighbor,
  nCycleLen, nDfsPathPos, DfsPath, checkDfsRing) {
  const { atom } = ctx;
  let nLenDfsPath = 0;
  let nNumFound = 0;
  let nDoNotTouchAtom1 = -1, nDoNotTouchAtom2 = -1;
  let curAt, prvAt, j;
  nCycleLen -= 1;
  DfsPath[nLenDfsPath].at_no = curAt = nStartAtom;
  DfsPath[nLenDfsPath].bond_type = 0;
  DfsPath[nLenDfsPath].bond_pos = -1;
  nDfsPathPos[curAt] = nLenDfsPath + 1;
  let nMinLenDfsPath = 0;
  if (nStartAtomNeighbor2 >= 0) nDoNotTouchAtom1 = atom[curAt].neighbor[nStartAtomNeighbor2];
  if (nStartAtomNeighbor >= 0) {
    j = nStartAtomNeighbor;
    prvAt = curAt;
    curAt = atom[prvAt].neighbor[j];
    DfsPath[nLenDfsPath].bond_type = atom[prvAt].bond_type[j] & ~BOND_MARK_ALL;
    DfsPath[nLenDfsPath].bond_pos = j;
    nLenDfsPath += 1;
    DfsPath[nLenDfsPath].at_no = curAt;
    DfsPath[nLenDfsPath].bond_type = 0;
    DfsPath[nLenDfsPath].bond_pos = -1;
    nDfsPathPos[curAt] = nLenDfsPath + 1;
    nMinLenDfsPath += 1;
    if (nStartAtomNeighborNeighbor >= 0) nDoNotTouchAtom2 = atom[curAt].neighbor[nStartAtomNeighborNeighbor];
  }
  while (nLenDfsPath >= nMinLenDfsPath) {
    j = ++DfsPath[nLenDfsPath].bond_pos;
    if (j < atom[curAt = DfsPath[nLenDfsPath].at_no].valence) {
      DfsPath[nLenDfsPath].bond_type = atom[curAt].bond_type[j] & ~BOND_MARK_ALL;
      const nxtAt = atom[curAt].neighbor[j];
      if (nxtAt === nDoNotTouchAtom1 || nxtAt === nDoNotTouchAtom2) {
        // skip
      } else if (nDfsPathPos[nxtAt]) {
        if (nDfsPathPos[nxtAt] === 1 && nLenDfsPath === nCycleLen) {
          const ret = checkDfsRing(ctx, DfsPath, nLenDfsPath, nStartAtomNeighbor, nStartAtomNeighbor2, nStartAtomNeighborNeighbor);
          if (ret < 0) { nNumFound = ret; break; }
          nNumFound += ret;
        }
      } else if (bIsCenterPointStrict(atom, nxtAt) && nLenDfsPath < nCycleLen) {
        nLenDfsPath += 1;
        curAt = nxtAt;
        DfsPath[nLenDfsPath].at_no = curAt;
        DfsPath[nLenDfsPath].bond_type = 0;
        DfsPath[nLenDfsPath].bond_pos = -1;
        nDfsPathPos[curAt] = nLenDfsPath + 1;
      }
    } else {
      nDfsPathPos[DfsPath[nLenDfsPath].at_no] = 0;
      nLenDfsPath -= 1;
    }
  }
  while (nLenDfsPath >= 0) {
    nDfsPathPos[DfsPath[nLenDfsPath].at_no] = 0;
    nLenDfsPath -= 1;
  }
  return nNumFound;
}

const MAX_ALT_PATH_LEN = 8;

/** MarkTautomerGroups (no PT_xx, keto-enol or 1,5 rules: the standard flags leave them off) */
function markTautomerGroups(at, numAtoms, tgi, cgi, pBNS, pBD) {
  let numChanges = 0, totChanges = 0, nErr = 0;
  const EndPoint = [];
  const BondPos = [];
  for (let i = 0; i < MAXVAL; i += 1) { EndPoint.push(newEndPoint()); BondPos.push(newBondPos()); }
  const eif1 = newEif(), eif2 = newEif();
  if (!tgi || !(tgi.bTautFlags & TG_FLAG_TEST_TAUT__ATOMS)) return 0;
  if (tgi.bTautFlags & (TG_FLAG_PT_22_00 | TG_FLAG_PT_16_00 | TG_FLAG_PT_06_00 | TG_FLAG_PT_39_00
    | TG_FLAG_PT_13_00 | TG_FLAG_PT_18_00 | TG_FLAG_KETO_ENOL_TAUT | TG_FLAG_1_5_TAUT)) {
    throw new Error("inchi-norm: non-standard tautomerism rules are not ported");
  }
  if (!tgi.t_group && !tgi.max_num_t_groups) {
    const { bTautFlags, bTautFlagsDone, tni, tGroupNumber, bIgnoreIsotopic } = tgi;
    Object.assign(tgi, newTGroupInfo());
    tgi.bIgnoreIsotopic = bIgnoreIsotopic;
    tgi.bTautFlags = bTautFlags;
    tgi.bTautFlagsDone = bTautFlagsDone;
    tgi.tni = tni;
    tgi.tGroupNumber = tGroupNumber;
    tgi.max_num_t_groups = Math.trunc(numAtoms / 2) + 1;
    tgi.t_group = [];
    for (let i = 0; i < tgi.max_num_t_groups + 1; i += 1) tgi.t_group.push(newTGroup());
  }
  if (!tgi.t_group || !tgi.max_num_t_groups) return 0;
  const n = { ep: 0, bp: 0 };
  for (let i = 0; i < numAtoms; i += 1) {
    if (!nGetEndpointInfo(at, i, eif1)) continue;
    for (let j = 0; j < at[i].valence; j += 1) {
      let bondType = at[i].bond_type[j] & ~BOND_MARK_ALL;
      const centerpoint = at[i].neighbor[j];
      if (!((bondType === BOND_DOUBLE || bondType === BOND_ALTERN || bondType === BOND_ALT12NS || bondType === BOND_TAUTOM)
        && isCenterpointElem(at[centerpoint].el_number) && ALLOWED_EDGE(pBNS, i, j))) continue;
      let nNumPossibleMobile = 0;
      let nGroupNumber = numAtoms;
      let bDiffGroups = -1;
      let nNumDonor = 0, nNumAcceptor = 0;
      n.ep = 0;
      n.bp = 0;
      for (let k = 0; k < at[centerpoint].valence; k += 1) {
        const endpoint = at[centerpoint].neighbor[k];
        bondType = at[centerpoint].bond_type[k] & ~BOND_MARK_ALL;
        let bNonTautBond = 0, bPossiblyEndpoint = 0;
        if (!ALLOWED_EDGE(pBNS, centerpoint, k)) continue;
        if (bondType === BOND_ALTERN || bondType === BOND_ALT12NS || bondType === BOND_TAUTOM) {
          // alternating
        } else if (bondType === BOND_SINGLE || bondType === BOND_DOUBLE) {
          bNonTautBond = 1;
        } else {
          continue;
        }
        if (!nGetEndpointInfo(at, endpoint, eif1)) continue;
        const nMobile = addAtom2num(EndPoint[n.ep].num, at, endpoint, 2);
        addAtom2DA(EndPoint[n.ep].num_DA, at, endpoint, 2);
        let m;
        if (bNonTautBond) {
          m = (bondType === BOND_SINGLE && (nMobile || at[endpoint].endpoint)) ? 1 : 0;
          nNumDonor += m; bPossiblyEndpoint += m;
          m = bondType === BOND_DOUBLE ? 1 : 0;
          nNumAcceptor += m; bPossiblyEndpoint += m;
        } else {
          m = (at[endpoint].endpoint !== 0 || eif1.cDonor) ? 1 : 0;
          nNumDonor += m; bPossiblyEndpoint += m;
          m = (at[endpoint].endpoint || eif1.cNeutralBondsValence > at[endpoint].valence) ? 1 : 0;
          nNumAcceptor += m; bPossiblyEndpoint += m;
        }
        if (!bPossiblyEndpoint) continue;
        EndPoint[n.ep].nGroupNumber = at[endpoint].endpoint;
        EndPoint[n.ep].nEquNumber = 0;
        EndPoint[n.ep].nAtomNumber = endpoint;
        if (nGroupNumber !== at[endpoint].endpoint) {
          bDiffGroups += 1;
          nGroupNumber = at[endpoint].endpoint;
        }
        BondPos[n.bp].nAtomNumber = centerpoint;
        BondPos[n.bp].neighbor_index = k;
        n.bp += 1;
        nNumPossibleMobile += (nMobile > 0 || at[endpoint].endpoint) ? 1 : 0;
        n.ep += 1;
      }
      if (n.ep > 1 && nNumPossibleMobile && nNumDonor && nNumAcceptor) {
        nErr = findAccessibleEndPoints(EndPoint, n, BondPos, pBNS, pBD, at, numAtoms, cgi, ALT_PATH_MODE_TAUTOM);
        if (IS_BNS_ERROR(nErr)) return nErr;
        nErr = 0;
        if (n.ep > 0) {
          if (!nGroupNumber || bDiffGroups > 0) {
            numChanges = registerEndPoints(tgi, EndPoint, n.ep, at, numAtoms, cgi, pBNS);
            if (numChanges === -1) nErr = -1; // CT_TAUCOUNT_ERR
            if (numChanges < 0) nErr = numChanges;
            if (nErr) return nErr;
            totChanges += numChanges > 0 ? 1 : 0;
          }
          if (n.bp > 0) {
            numChanges = setTautomericBonds(at, n.bp, BondPos);
            totChanges += numChanges > 0 ? 1 : 0;
          }
        }
      }
    }
  }
  if (!totChanges) {
    const nDfsPathPos = new Array(numAtoms).fill(0);
    const DfsPath = [];
    for (let i = 0; i < MAX_ALT_PATH_LEN; i += 1) DfsPath.push({ at_no: 0, bond_type: 0, bond_pos: -1 });
    const ctx = { atom: at, EndPoint, BondPos, nMaxEP: MAXVAL, nMaxBP: MAXVAL, n, pBNS, pBD, numAtoms };
    const register = (ret) => {
      if (ret > 0) {
        if (n.ep) {
          numChanges = registerEndPoints(tgi, EndPoint, n.ep, at, numAtoms, cgi, pBNS);
          if (numChanges === -1) nErr = -1;
          if (numChanges < 0) nErr = numChanges;
          if (nErr) return false;
          totChanges += numChanges > 0 ? 1 : 0;
        }
        if (n.bp) totChanges += setTautomericBonds(at, n.bp, BondPos) > 0 ? 1 : 0;
      } else if (IS_BNS_ERROR(ret)) {
        nErr = ret;
        return false;
      }
      return true;
    };
    let ok = true;
    // 1,5 tautomerism in 6-membered alternating rings
    for (let i1 = 0; i1 < numAtoms && ok; i1 += 1) {
      if (nGetEndpointInfo(at, i1, eif1) !== 3 || at[i1].valence !== 2) continue;
      if (at[i1].nNumAtInRingSystem >= 6) {
        n.ep = 0; n.bp = 0;
        const ret = dfsFindTautInARing(ctx, i1, -1, -1, -1, 6, nDfsPathPos, DfsPath, check6MembTautRing);
        ok = register(ret);
      }
    }
    // 1,2 tautomerism in 5-membered rings
    for (let i1 = 0; i1 < numAtoms && ok; i1 += 1) {
      if (!(at[i1].valence === 2 && at[i1].nNumAtInRingSystem >= 5 && nGetEndpointInfo(at, i1, eif1) === 3)) continue;
      const nMobile = at[i1].num_H + (at[i1].charge === -1 ? 1 : 0);
      for (let j = 0; j < at[i1].valence && ok; j += 1) {
        const i2 = at[i1].neighbor[j];
        if (i2 >= i1) continue;
        if (at[i2].nRingSystem !== at[i1].nRingSystem) continue;
        const bt = at[i1].bond_type[j] & ~BOND_MARK_ALL;
        if ((bt !== BOND_SINGLE && bt !== BOND_TAUTOM && bt !== BOND_ALT12NS && bt !== BOND_ALTERN)
          || at[i2].valence !== 2 || nGetEndpointInfo(at, i2, eif2) !== 3) continue;
        const nMobile2 = at[i2].num_H + (at[i2].charge === -1 ? 1 : 0);
        if (!at[i1].endpoint && !at[i2].endpoint && nMobile + nMobile2 !== 1) continue;
        n.ep = 0; n.bp = 0;
        const ret = dfsFindTautInARing(ctx, i1, j, -1, -1, 5, nDfsPathPos, DfsPath, check5MembTautRing);
        ok = register(ret);
      }
    }
    // 1,4 tautomerism in 7- and 5-membered rings
    for (let i1 = 0; i1 < numAtoms && ok; i1 += 1) {
      if (!(at[i1].nNumAtInRingSystem >= 5 && bIsCenterPointStrict(at, i1) && at[i1].bCutVertex
        && at[i1].valence === 3 && !at[i1].endpoint)) continue;
      for (let j = 0; j < at[i1].valence && ok; j += 1) {
        const i2 = at[i1].neighbor[j];
        if (at[i2].nRingSystem !== at[i1].nRingSystem || !bIsCenterPointStrict(at, i2) || !at[i2].bCutVertex
          || at[i2].valence !== 3 || at[i2].endpoint) continue;
        const bt = at[i1].bond_type[j] & ~BOND_MARK_ALL;
        if (bt !== BOND_SINGLE && bt !== BOND_TAUTOM && bt !== BOND_ALT12NS && bt !== BOND_ALTERN) continue;
        for (let k = 0; k < at[i1].valence && ok; k += 1) {
          const endpoint1 = at[i1].neighbor[k];
          if (endpoint1 === i2) continue;
          const ev1 = nGetEndpointInfo(at, endpoint1, eif1);
          if (!ev1) continue;
          if (at[endpoint1].nRingSystem === at[i1].nRingSystem) continue;
          const nMobile1 = at[endpoint1].num_H + (at[endpoint1].charge === -1 ? 1 : 0);
          if (nMobile1 + at[endpoint1].chem_bonds_valence !== ev1) continue;
          const bt1 = at[i1].bond_type[k] & ~BOND_MARK_ALL;
          if (bt1 !== BOND_SINGLE && bt1 !== BOND_DOUBLE && bt1 !== BOND_TAUTOM && bt1 !== BOND_ALT12NS && bt1 !== BOND_ALTERN) continue;
          for (let m = 0; m < at[i2].valence && ok; m += 1) {
            const endpoint2 = at[i2].neighbor[m];
            if (endpoint2 === i1) continue;
            if (!nGetEndpointInfo(at, endpoint2, eif2)) continue;
            if (at[endpoint2].nRingSystem === at[i2].nRingSystem) continue;
            const nMobile2 = at[endpoint2].num_H + (at[endpoint2].charge === -1 ? 1 : 0);
            const bt2 = at[i2].bond_type[m] & ~BOND_MARK_ALL;
            if (bt2 !== BOND_SINGLE && bt2 !== BOND_DOUBLE && bt2 !== BOND_TAUTOM && bt2 !== BOND_ALT12NS && bt2 !== BOND_ALTERN) continue;
            let nMobile = 0;
            if (ALLOWED_EDGE(pBNS, i1, k) && ALLOWED_EDGE(pBNS, i2, m)) {
              nMobile += ((at[endpoint1].endpoint || nMobile1) && bt1 !== BOND_DOUBLE
                && (at[endpoint2].endpoint || eif2.cNeutralBondsValence > at[endpoint2].valence) && bt2 !== BOND_SINGLE) ? 1 : 0;
              nMobile += ((at[endpoint2].endpoint || nMobile2) && bt2 !== BOND_DOUBLE
                && (at[endpoint1].endpoint || eif1.cNeutralBondsValence > at[endpoint1].valence) && bt1 !== BOND_SINGLE) ? 1 : 0;
            }
            if (!nMobile) continue;
            if (bt1 === bt2 && (bt1 === BOND_SINGLE || bt1 === BOND_DOUBLE)) continue;
            if (at[i1].nNumAtInRingSystem >= 7) {
              n.ep = 0; n.bp = 0;
              const ret = dfsFindTautInARing(ctx, i1, j, k, m, 7, nDfsPathPos, DfsPath, check7MembTautRing);
              ok = register(ret);
              if (!ok) break;
            }
            if (at[i1].nNumAtInRingSystem >= 5) {
              n.ep = 0; n.bp = 0;
              const ret = dfsFindTautInARing(ctx, i1, j, k, m, 5, nDfsPathPos, DfsPath, check7MembTautRing);
              ok = register(ret);
            }
          }
        }
      }
    }
  }
  return nErr < 0 ? nErr : totChanges;
}

// ---------------------------------------------------------------------------
// ichi_bns.c: atom charge types and (de)protonation (the /p layer);
// ichitaut.c: moveable positive charges (c-groups)
// ---------------------------------------------------------------------------

const ATTOT_NUM_NP_Plus = 0, ATTOT_NUM_NP_Proton = 1, ATTOT_NUM_NP_H = 2, ATTOT_NUM_N_Minus = 3, ATTOT_NUM_NP = 4,
  ATTOT_NUM_ON = 5, ATTOT_NUM_COH = 6, ATTOT_NUM_CSH = 7, ATTOT_NUM_ZOH = 8, ATTOT_NUM_OOH = 9, ATTOT_NUM_ZOOH = 10,
  ATTOT_NUM_NOH = 11, ATTOT_NUM_N_OH = 12, ATTOT_NUM_CO = 13, ATTOT_NUM_ZO = 14, ATTOT_NUM_NO = 15, ATTOT_NUM_N_O = 16,
  ATTOT_NUM_CO_Minus = 17, ATTOT_NUM_CS_Minus = 18, ATTOT_NUM_ZO_Minus = 19, ATTOT_NUM_OO_Minus = 20,
  ATTOT_NUM_ZOO_Minus = 21, ATTOT_NUM_NO_Minus = 22, ATTOT_NUM_N_O_Minus = 23, ATTOT_NUM_O_Minus = 24,
  ATTOT_NUM_OH_Plus = 25, ATTOT_NUM_O_Plus = 26, ATTOT_NUM_Proton = 27, ATTOT_NUM_HalAnion = 28, ATTOT_NUM_HalAcid = 29,
  ATTOT_NUM_Errors = 30, ATTOT_TOT_CHARGE = 31, ATTOT_NUM_CHARGES = 32, ATTOT_ARRAY_LEN = 33;
const ATBIT = (k) => 1 << k;
const ATBIT_NP_Plus = ATBIT(ATTOT_NUM_NP_Plus), ATBIT_NP_Proton = ATBIT(ATTOT_NUM_NP_Proton), ATBIT_NP_H = ATBIT(ATTOT_NUM_NP_H),
  ATBIT_N_Minus = ATBIT(ATTOT_NUM_N_Minus), ATBIT_NP = ATBIT(ATTOT_NUM_NP), ATBIT_ON = ATBIT(ATTOT_NUM_ON),
  ATBIT_COH = ATBIT(ATTOT_NUM_COH), ATBIT_CSH = ATBIT(ATTOT_NUM_CSH), ATBIT_ZOH = ATBIT(ATTOT_NUM_ZOH),
  ATBIT_OOH = ATBIT(ATTOT_NUM_OOH), ATBIT_ZOOH = ATBIT(ATTOT_NUM_ZOOH), ATBIT_NOH = ATBIT(ATTOT_NUM_NOH),
  ATBIT_N_OH = ATBIT(ATTOT_NUM_N_OH), ATBIT_CO = ATBIT(ATTOT_NUM_CO), ATBIT_ZO = ATBIT(ATTOT_NUM_ZO), ATBIT_NO = ATBIT(ATTOT_NUM_NO),
  ATBIT_N_O = ATBIT(ATTOT_NUM_N_O), ATBIT_CO_Minus = ATBIT(ATTOT_NUM_CO_Minus), ATBIT_CS_Minus = ATBIT(ATTOT_NUM_CS_Minus),
  ATBIT_ZO_Minus = ATBIT(ATTOT_NUM_ZO_Minus), ATBIT_OO_Minus = ATBIT(ATTOT_NUM_OO_Minus), ATBIT_ZOO_Minus = ATBIT(ATTOT_NUM_ZOO_Minus),
  ATBIT_NO_Minus = ATBIT(ATTOT_NUM_NO_Minus), ATBIT_N_O_Minus = ATBIT(ATTOT_NUM_N_O_Minus), ATBIT_O_Minus = ATBIT(ATTOT_NUM_O_Minus),
  ATBIT_OH_Plus = ATBIT(ATTOT_NUM_OH_Plus), ATBIT_O_Plus = ATBIT(ATTOT_NUM_O_Plus), ATBIT_Proton = ATBIT(ATTOT_NUM_Proton),
  ATBIT_HalAnion = ATBIT(ATTOT_NUM_HalAnion), ATBIT_HalAcid = ATBIT(ATTOT_NUM_HalAcid), ATBIT_Errors = ATBIT(ATTOT_NUM_Errors);

const PR_SIMPLE_MSK = ATBIT_NP_Proton | ATBIT_OH_Plus;
const PR_SIMPLE_TYP = ATT_ATOM_N | ATT_ATOM_P | ATT_O_PLUS;
const ATBIT_MSK_NP = ATBIT_NP_Plus | ATBIT_NP_Proton | ATBIT_NP_H | ATBIT_N_Minus | ATBIT_NP;
const KNOWN_ACIDIC_TYPE = ATT_ACIDIC_CO | ATT_ACIDIC_S | ATT_OO | ATT_ZOO | ATT_NO;
const ATBIT_MSK_OS = ATBIT_COH | ATBIT_CSH | ATBIT_ZOH | ATBIT_OOH | ATBIT_ZOOH | ATBIT_NOH | ATBIT_N_OH
  | ATBIT_CO | ATBIT_ZO | ATBIT_NO | ATBIT_N_O | ATBIT_CO_Minus | ATBIT_CS_Minus | ATBIT_ZO_Minus | ATBIT_OO_Minus
  | ATBIT_ZOO_Minus | ATBIT_NO_Minus | ATBIT_N_O_Minus;
const ATTYP_OS = ATT_ACIDIC_CO | ATT_ACIDIC_S | ATT_OO | ATT_ZOO | ATT_NO | ATT_OTHER_ZO;
const ATTYP_N = ATT_ATOM_N;
const AR_SIMPLE_MSK1 = ATBIT_COH | ATBIT_CSH | ATBIT_OOH | ATBIT_ZOOH | ATBIT_NOH | ATBIT_HalAcid;
const AR_SIMPLE_TYP1 = ATT_ACIDIC_CO | ATT_ACIDIC_S | ATT_OO | ATT_ZOO | ATT_NO | ATT_HalAcid;
const AA_SIMPLE_MSK1 = ATBIT_CO_Minus | ATBIT_CS_Minus | ATBIT_OO_Minus | ATBIT_ZOO_Minus | ATBIT_NO_Minus | ATBIT_O_Minus | ATBIT_HalAnion;
const AA_SIMPLE_TYP1 = ATT_ACIDIC_CO | ATT_ACIDIC_S | ATT_OO | ATT_ZOO | ATT_NO | ATT_OH_MINUS | ATT_HalAnion;
const AA_SIMPLE_MSK4 = ATBIT_N_Minus;
const AA_SIMPLE_TYP4 = ATT_NP_MINUS_V23;
const ArTypMask = [AR_SIMPLE_TYP1, AR_SIMPLE_MSK1, 0, 0, 0, 0, 0, 0];
const AaTypMask = [AA_SIMPLE_TYP1, AA_SIMPLE_MSK1, AA_SIMPLE_TYP4, AA_SIMPLE_MSK4, 0, 0, 0, 0, 0, 0];
const PR_HARD_MSK_POS = ATBIT_MSK_NP, PR_HARD_TYP_POS = ATTYP_N;
const PR_HARD_MSK_NEG = ATBIT_MSK_NP | ATBIT_MSK_OS, PR_HARD_TYP_NEG = ATTYP_N | ATTYP_OS;
const PR_HARD_MSK_H = ATBIT_MSK_NP | ATBIT_MSK_OS, PR_HARD_TYP_H = ATTYP_N | ATTYP_OS;
const AR_HARD_MSK_POS = ATBIT_MSK_NP, AR_HARD_TYP_POS = ATTYP_N;
const AR_HARD_MSK_NEG = ATBIT_MSK_NP | ATBIT_MSK_OS, AR_HARD_TYP_NEG = ATTYP_N | ATTYP_OS;
const AR_HARD_MSK_HA = ATBIT_CO | ATBIT_NO, AR_HARD_TYP_HA = ATT_ACIDIC_CO | ATT_NO;
const AR_HARD_MSK_HN = (ATBIT_MSK_NP | ATBIT_MSK_OS) & ~AR_HARD_MSK_HA, AR_HARD_TYP_HN = ATTYP_N | ATTYP_OS;
const AA_HARD_MSK_POS = ATBIT_MSK_NP, AA_HARD_TYP_POS = ATTYP_N;
const AA_HARD_MSK_NEG = (ATBIT_MSK_NP | ATBIT_MSK_OS) & ~(ATBIT_CO | ATBIT_NO), AA_HARD_TYP_NEG = ATTYP_N | ATTYP_OS;
const AA_HARD_MSK_CO = ATBIT_CO | ATBIT_NO, AA_HARD_TYP_CO = ATT_ACIDIC_CO | ATT_NO;
const AA_HARD_MSK_H = ATBIT_MSK_NP | ATBIT_MSK_OS, AA_HARD_TYP_H = ATTYP_N | ATTYP_OS;

/** detect_unusual_el_valence */
function detectUnusualElValence(nPeriodicNum, charge, radical, bondsValence, numH, numBonds) {
  if (!numBonds && !numH) return 0;
  if (charge < MIN_ATOM_CHARGE || charge > MAX_ATOM_CHARGE) {
    if (bondsValence === numBonds) return 0;
    return bondsValence;
  }
  if (!getElValence(nPeriodicNum, charge, 0) && bondsValence === numBonds) return 0;
  const chemValence = bondsValence + numH;
  let radAdj = 0;
  if (radical === RADICAL_DOUBLET) radAdj = 1;
  else if (radical === RADICAL_TRIPLET || radical === RADICAL_SINGLET) radAdj = 2;
  for (let i = 0; i < MAX_NUM_VALENCES; i += 1) {
    const known = getElValence(nPeriodicNum, charge, i) - radAdj;
    if (known > 0 && known === chemValence) return 0;
  }
  return chemValence;
}

/** is_Z_atom */
function isZAtom(el) {
  switch (el) {
    case EL_NUMBER_C: case EL_NUMBER_N: case EL_NUMBER_P: case EL_NUMBER_AS: case EL_NUMBER_SB:
    case EL_NUMBER_S: case EL_NUMBER_SE: case EL_NUMBER_TE: case EL_NUMBER_CL: case EL_NUMBER_BR: case EL_NUMBER_I:
      return 1;
    default: return 0;
  }
}

/** IsZOX */
function isZOX(atom, atX, ord) {
  const atZ = atom[atom[atX].neighbor[ord]];
  let numO = 0;
  for (let i = 0; i < atZ.valence; i += 1) {
    const neigh = atZ.neighbor[i];
    if (neigh === atX) continue;
    const n = atom[neigh];
    if (n.valence === 1 && n.chem_bonds_valence === 2 && n.charge === 0 && n.radical === 0
      && (n.el_number === EL_NUMBER_O || n.el_number === EL_NUMBER_S || n.el_number === EL_NUMBER_SE || n.el_number === EL_NUMBER_TE)) {
      numO += 1;
    }
  }
  return numO;
}

/**
 * GetAtomChargeType; pMask = {v} keeps its old value on the paths that
 * leave the library's *pMask unwritten.
 */
function getAtomChargeType(atom, atNo, nAtTypeTotals, pMask, bSubtract) {
  const at = atom[atNo];
  const delta = bSubtract > 0 ? -1 : 1;
  const bNoAdjIon = bSubtract === 0 || bSubtract === 1;
  let bUnsatNHasTerminalO = 0;
  let type = ATT_NONE;
  let mask = 0;
  let numZ = 0, numM = 0, numO = 0;
  const isHal = (e) => e === EL_NUMBER_F || e === EL_NUMBER_CL || e === EL_NUMBER_BR || e === EL_NUMBER_I;
  const isChalc = (e) => e === EL_NUMBER_O || e === EL_NUMBER_S || e === EL_NUMBER_SE || e === EL_NUMBER_TE;
  const exitFunction = () => {
    if (mask & ATBIT_Errors) {
      type = 0;
      if (nAtTypeTotals) nAtTypeTotals[ATTOT_NUM_Errors] += 1;
    }
    return type;
  };
  const countMaskBits = () => {
    if (nAtTypeTotals) {
      if (mask && !(mask & ATBIT_Errors)) {
        for (let i = 0, bit = 1; i < ATTOT_ARRAY_LEN; i += 1, bit *= 2) if (bit & mask) nAtTypeTotals[i] += delta;
      }
      if (at.charge) {
        nAtTypeTotals[ATTOT_TOT_CHARGE] += delta * at.charge;
        nAtTypeTotals[ATTOT_NUM_CHARGES] += delta;
      }
    }
    if (pMask) pMask.v = mask;
    return exitFunction();
  };
  if (at.radical && at.radical !== RADICAL_SINGLET) return exitFunction();
  if (isElAMetal(at.el_number)) return exitFunction();
  if (at.charge < -1 || at.charge > 1) return exitFunction();
  if (!at.valence && at.charge === 1 && !at.num_H && !at.radical && at.el_number === EL_NUMBER_H) {
    type = ATT_PROTON; mask = ATBIT_Proton; return countMaskBits();
  }
  if (!at.valence && at.charge === -1 && !at.num_H && !at.radical && isHal(at.el_number)) {
    type = ATT_HalAnion; mask = ATBIT_HalAnion; return countMaskBits();
  }
  if ((!at.valence && at.charge === 0 && at.num_H === 1 && !at.radical && isHal(at.el_number))
    || (!at.valence && at.charge === 0 && at.num_H === 2 && !at.radical && isChalc(at.el_number))) {
    type = ATT_HalAcid; mask = ATBIT_HalAcid; return countMaskBits();
  }
  if (detectUnusualElValence(at.el_number, at.charge, at.radical, at.chem_bonds_valence, at.num_H, at.valence)) return exitFunction();
  for (let i = 0; i < at.valence; i += 1) {
    const n = atom[at.neighbor[i]];
    if (n.charge < -1 || n.charge > 1) return exitFunction();
    if (n.charge && at.charge) {
      if (bNoAdjIon) return countMaskBits();
      type = ATT_NONE; mask = 0; return countMaskBits();
    }
    if (detectUnusualElValence(n.el_number, n.charge, n.radical, n.chem_bonds_valence, n.num_H, n.valence)) return exitFunction();
    if (isZAtom(n.el_number)) numZ += 1;
    if (isElAMetal(n.el_number)) numM += 1;
    numO += n.el_number === EL_NUMBER_O ? 1 : 0;
    if (at.el_number === EL_NUMBER_N && at.valence === 2 && !at.charge && n.valence === 1 && n.chem_bonds_valence === 2 && isChalc(n.el_number)) {
      bUnsatNHasTerminalO += 1;
    }
  }
  if (isChalc(at.el_number)) {
    if (at.charge === 1) {
      type = ATT_O_PLUS;
      mask |= at.num_H ? ATBIT_OH_Plus : ATBIT_O_Plus;
    } else if (at.valence > 1) {
      return exitFunction();
    } else if (at.valence && !(numZ || numO)) {
      if (numM === at.valence) return exitFunction();
      return countMaskBits();
    } else if (at.valence) {
      const neigh = at.neighbor[0];
      const N = atom[neigh];
      if (!N.charge && N.el_number === EL_NUMBER_C && N.chem_bonds_valence > N.valence) {
        type = ATT_ACIDIC_CO;
        if (at.num_H === 1) mask |= ATBIT_COH;
        else if (at.charge === -1) mask |= ATBIT_CO_Minus;
        else if (!at.num_H && !at.charge) mask |= ATBIT_CO;
        else mask |= ATBIT_Errors;
      } else if (!N.charge && isChalc(N.el_number) && N.chem_bonds_valence === N.valence) {
        type = ATT_OO;
        if (at.num_H === 1) mask |= ATBIT_OOH;
        else if (at.charge === -1) mask |= ATBIT_OO_Minus;
        else mask |= ATBIT_Errors;
      } else if (!N.charge && N.chem_bonds_valence === N.valence && N.el_number === EL_NUMBER_C && at.el_number !== EL_NUMBER_O) {
        type = ATT_ACIDIC_S;
        if (at.num_H === 1) mask |= ATBIT_CSH;
        else if (at.charge === -1) mask |= ATBIT_CS_Minus;
        else mask |= ATBIT_Errors;
      } else if (N.el_number === EL_NUMBER_N && N.valence === 2 && (!N.num_H || (N.num_H === 1 && N.charge === 1))) {
        type = ATT_NO;
        if (at.num_H === 1) mask |= ATBIT_NOH;
        else if (at.charge === -1) mask |= ATBIT_NO_Minus;
        else if (N.charge === 1 || N.charge === 0) mask |= ATBIT_NO;
        else mask |= ATBIT_Errors;
      } else if (N.el_number === EL_NUMBER_N) {
        type = ATT_N_O;
        if (at.num_H === 1) mask |= ATBIT_N_OH;
        else if (at.charge === -1) mask |= ATBIT_N_O_Minus;
        else if (N.charge === 1) mask |= ATBIT_N_O;
        else mask |= ATBIT_Errors;
      } else if (N.el_number !== EL_NUMBER_C && N.el_number !== EL_NUMBER_O && !isElAMetal(N.el_number)
        && N.chem_bonds_valence > N.valence) {
        if (at.chem_bonds_valence === 1 && isZOX(atom, atNo, 0)) {
          type = ATT_ZOO;
          if (at.num_H === 1) mask |= ATBIT_ZOOH;
          else if (at.charge === -1) mask |= ATBIT_ZOO_Minus;
          else mask |= ATBIT_Errors;
        } else {
          type = ATT_OTHER_ZO;
          if (at.num_H === 1) mask |= ATBIT_ZOH;
          else if (at.charge === -1) mask |= ATBIT_ZO_Minus;
          else if (at.num_H === 0) mask |= ATBIT_ZO;
          else mask |= ATBIT_Errors;
        }
      } else if (at.charge === -1 && !isElAMetal(N.el_number)) {
        type = ATT_OTHER_NEG_O;
        mask |= ATBIT_O_Minus;
      }
    } else if (at.charge === -1 && at.num_H === 1) {
      type = ATT_OH_MINUS;
      mask |= ATBIT_O_Minus;
    }
  } else if ((at.el_number === EL_NUMBER_N || at.el_number === EL_NUMBER_P)
    && at.valence >= 0 && at.valence <= 3 && at.chem_bonds_valence + at.num_H === 3 + at.charge) {
    if (at.valence && !numZ) {
      if (numM === at.valence) return exitFunction();
      return countMaskBits();
    }
    type = at.el_number === EL_NUMBER_N ? ATT_ATOM_N : ATT_ATOM_P;
    switch (at.charge) {
      case -1:
        if (at.el_number === EL_NUMBER_N) {
          mask |= ATBIT_N_Minus;
          if (at.num_H) mask |= ATBIT_NP_H;
          else if (at.valence === 1 && at.chem_bonds_valence >= 2 && (at.bond_type[0] & BOND_MARK_ALL)) type |= ATT_NP_MINUS_V23;
        }
        break;
      case 0:
        if (at.num_H) mask |= ATBIT_NP_H;
        else if (bUnsatNHasTerminalO === 1) mask |= ATBIT_ON;
        else mask |= ATBIT_NP;
        break;
      case 1:
        if (at.num_H) mask |= ATBIT_NP_Proton;
        else if (at.chem_bonds_valence > at.valence) mask |= ATBIT_NP_Plus;
        else type = 0;
        break;
      default:
        mask |= ATBIT_Errors;
        break;
    }
  }
  return countMaskBits();
}

/** mark_at_type */
function markAtType(atom, numAtoms, nAtTypeTotals) {
  if (nAtTypeTotals) nAtTypeTotals.fill(0, 0, ATTOT_ARRAY_LEN);
  const mask = { v: 0 };
  for (let i = 0; i < numAtoms; i += 1) atom[i].at_type = getAtomChargeType(atom, i, nAtTypeTotals, mask, 0);
  return nAtTypeTotals ? nAtTypeTotals[ATTOT_NUM_CHARGES] : 0;
}

/** AddOrRemoveExplOrImplH; `at` holds the removed explicit H from at[numAtoms] on */
function addOrRemoveExplOrImplH(nDelta, at, numAtoms, atNo, tgi) {
  if (!nDelta) return 0;
  if (nDelta > 0) {
    at[atNo].num_H += nDelta;
    tgi.tni.nNumRemovedProtons -= 1;
    return nDelta;
  }
  let nNum2Remove = -nDelta;
  let nNumRemovedExplicitH = tgi.tni.nNumRemovedExplicitH;
  const totNumIsoH = NUM_ISO_H(at, atNo);
  let numH = at[atNo].num_H;
  const numIsoH = at[atNo].num_iso_H.slice();
  for (let i = 0; i < nNumRemovedExplicitH;) {
    const atH = at[numAtoms + i];
    if (atH.neighbor[0] === atNo) {
      nNumRemovedExplicitH -= 1;
      if (nNumRemovedExplicitH > i) {
        const atI = cloneAtom(at[numAtoms + i]);
        for (let k = i; k < nNumRemovedExplicitH; k += 1) copyAtom(at[numAtoms + k], at[numAtoms + k + 1]);
        copyAtom(at[numAtoms + nNumRemovedExplicitH], atI);
      }
      if (at[atNo].sb_parity[0]) throw new Error("inchi-norm: stereo bond parity on a deprotonated atom is not ported");
    } else {
      i += 1;
    }
  }
  for (let iso = -1; iso < NUM_H_ISOTOPES && nNum2Remove > 0; iso += 1) {
    if (iso < 0) {
      while (totNumIsoH < numH && nNum2Remove > 0) {
        numH -= 1;
        tgi.tni.nNumRemovedProtons += 1;
        nNum2Remove -= 1;
      }
    } else {
      while (numIsoH[iso] && numH && nNum2Remove > 0) {
        numH -= 1;
        numIsoH[iso] -= 1;
        tgi.tni.nNumRemovedProtonsIsotopic[iso] += 1;
        tgi.tni.nNumRemovedProtons += 1;
        nNum2Remove -= 1;
      }
    }
  }
  if (nDelta + nNum2Remove < 0) {
    at[atNo].num_H = numH;
    for (let k = 0; k < NUM_H_ISOTOPES; k += 1) at[atNo].num_iso_H[k] = numIsoH[k];
    tgi.tni.nNumRemovedExplicitH = nNumRemovedExplicitH;
  }
  return nDelta + nNum2Remove;
}

/** SimpleRemoveHplusNPO */
function simpleRemoveHplusNPO(at, numAtoms, nAtTypeTotals, tgi) {
  const mask = { v: 0 };
  let numRemoved = 0;
  for (let i = 0; i < numAtoms; i += 1) {
    if ((PR_SIMPLE_TYP & getAtomChargeType(at, i, null, mask, 0)) && (PR_SIMPLE_MSK & mask.v)) {
      getAtomChargeType(at, i, nAtTypeTotals, mask, 1);
      at[i].charge = 0;
      addOrRemoveExplOrImplH(-1, at, numAtoms, i, tgi);
      numRemoved += 1;
      getAtomChargeType(at, i, nAtTypeTotals, mask, 0);
    }
  }
  return numRemoved;
}

/** SimpleRemoveAcidicProtons (its `mask && ...` is the library's) */
function simpleRemoveAcidicProtons(at, numAtoms, pAATG, num2remove) {
  let maxJ = -1;
  const num = [0, 0, 0, 0];
  const mask = { v: 0 };
  let type;
  for (let j = 0; ArTypMask[2 * j]; j += 1) num[maxJ = j] = 0;
  for (let i = 0; i < numAtoms; i += 1) {
    if (!at[i].charge && at[i].num_H && (type = getAtomChargeType(at, i, null, mask, 0))) {
      for (let j = 0; j <= maxJ; j += 1) {
        if ((type & ArTypMask[2 * j]) && (mask.v && ArTypMask[2 * j + 1])) { num[j] += 1; break; }
      }
    }
  }
  let numTot = 0;
  for (let j = 0; j <= maxJ; j += 1) {
    if ((numTot += num[j]) >= num2remove) { maxJ = j; break; }
  }
  if (!numTot) return 0;
  let numRemoved = 0;
  for (let i = 0; i < numAtoms && numRemoved < num2remove; i += 1) {
    if (!at[i].charge && at[i].num_H && (type = getAtomChargeType(at, i, null, mask, 0))) {
      for (let j = 0; j <= maxJ; j += 1) {
        if (num[j] && (type & ArTypMask[2 * j]) && (mask.v && ArTypMask[2 * j + 1])) {
          getAtomChargeType(at, i, pAATG.nAtTypeTotals, mask, 1);
          num[j] -= 1;
          at[i].charge -= 1;
          addOrRemoveExplOrImplH(-1, at, numAtoms, i, pAATG.t_group_info);
          numRemoved += 1;
          getAtomChargeType(at, i, pAATG.nAtTypeTotals, mask, 0);
          break;
        }
      }
    }
  }
  return numRemoved;
}

/** SimpleAddAcidicProtons (its `mask && ...` is the library's) */
function simpleAddAcidicProtons(at, numAtoms, pAATG, num2add) {
  let maxJ = -1;
  const num = [0, 0, 0, 0];
  const mask = { v: 0 };
  let type;
  for (let j = 0; AaTypMask[2 * j]; j += 1) num[maxJ = j] = 0;
  for (let i = 0; i < numAtoms; i += 1) {
    if (at[i].charge === -1 && (type = getAtomChargeType(at, i, null, mask, 0))) {
      for (let j = 0; j <= maxJ; j += 1) {
        if ((type & AaTypMask[2 * j]) && (mask.v && AaTypMask[2 * j + 1])) { num[j] += 1; break; }
      }
    }
  }
  let numTot = 0;
  for (let j = 0; j <= maxJ; j += 1) {
    if ((numTot += num[j]) >= num2add) { maxJ = j; break; }
  }
  if (!numTot) return 0;
  let numAdded = 0;
  for (let i = 0; i < numAtoms && numAdded < num2add; i += 1) {
    if (at[i].charge === -1 && (type = getAtomChargeType(at, i, null, mask, 0))) {
      for (let j = 0; j <= maxJ; j += 1) {
        if (num[j] && (type & AaTypMask[2 * j]) && (mask.v && AaTypMask[2 * j + 1])) {
          getAtomChargeType(at, i, pAATG.nAtTypeTotals, mask, 1);
          num[j] -= 1;
          at[i].charge += 1;
          addOrRemoveExplOrImplH(1, at, numAtoms, i, pAATG.t_group_info);
          numAdded += 1;
          getAtomChargeType(at, i, pAATG.nAtTypeTotals, mask, 0);
          break;
        }
      }
    }
  }
  return numAdded;
}

/** CreateCGroupInBnStruct: the new vertex, or 0 */
function createCGroupInBnStruct(at, numAtoms, pBNS, nType, nMask, nCharge) {
  const numCg = 1;
  let numEdges = pBNS.num_edges;
  const numVertices = pBNS.num_vertices;
  const mask = { v: 0 };
  let numCPoints = 0;
  if (numVertices + numCg >= pBNS.max_vertices) return BNS_VERT_EDGE_OVFL;
  for (let c = 0; c < numAtoms; c += 1) {
    if ((nType & getAtomChargeType(at, c, null, mask, 0)) && (mask.v & nMask)) numCPoints += 1;
  }
  if (!numCPoints) return 0;
  clearVertex(pBNS.vert[numVertices]);
  const prev = pBNS.vert[numVertices - 1];
  const vf = pBNS.vert[numVertices];
  vf.iedge = prev.iedge + prev.max_adj_edges;
  vf.max_adj_edges = numCPoints + BNS_ADD_EDGES;
  vf.num_adj_edges = 0;
  vf.st_edge.flow = vf.st_edge.flow0 = 0;
  vf.st_edge.cap = vf.st_edge.cap0 = 0;
  vf.type = BNS_VERT_TYPE_C_GROUP | (nCharge < 0 ? BNS_VERT_TYPE_C_NEGATIVE : 0);
  const fictpoint = numVertices;
  for (let c = 0; c < numAtoms; c += 1) {
    const type = getAtomChargeType(at, c, null, mask, 0);
    if (!((nType & type) && (mask.v & nMask))) continue;
    const vc = pBNS.vert[c];
    if (fictpoint >= pBNS.max_vertices || numEdges >= pBNS.max_edges
      || vf.num_adj_edges >= vf.max_adj_edges || vc.num_adj_edges >= vc.max_adj_edges) break;
    vc.type |= BNS_VERT_TYPE_C_POINT;
    if ((KNOWN_ACIDIC_TYPE & type) && nCharge < 0) vc.type |= pBNS.type_TACN;
    const edge = pBNS.edge[numEdges];
    edge.cap = 1;
    edge.flow = 0;
    edge.pass = 0;
    edge.forbidden &= pBNS.edge_forbidden_mask;
    if ((nCharge === 1 && at[c].charge !== 1) || (nCharge === -1 && at[c].charge === -1)) {
      edge.flow += 1;
      vf.st_edge.flow += 1;
      vf.st_edge.cap += 1;
      vc.st_edge.flow += 1;
      vc.st_edge.cap += 1;
    }
    for (let k = 0; k < vc.num_adj_edges; k += 1) {
      const iedge = IE(pBNS, c, k);
      let nNewCap = vc.st_edge.cap;
      const centerpoint = pBNS.edge[iedge].neighbor12 ^ c;
      if (!pBNS.edge[iedge].cap && centerpoint < pBNS.num_atoms && pBNS.vert[centerpoint].st_edge.cap >= 1) {
        nNewCap = Math.min(pBNS.vert[centerpoint].st_edge.cap, nNewCap);
        nNewCap = Math.min(nNewCap, MAX_BOND_EDGE_CAP);
        pBNS.edge[iedge].cap = nNewCap;
      }
    }
    edge.neighbor1 = c;
    edge.neighbor12 = c ^ fictpoint;
    setIE(pBNS, c, vc.num_adj_edges, numEdges);
    setIE(pBNS, fictpoint, vf.num_adj_edges, numEdges);
    numEdges += 1;
    edge.neigh_ord[0] = vc.num_adj_edges++;
    edge.neigh_ord[1] = vf.num_adj_edges++;
    edge.cap0 = edge.cap;
    edge.flow0 = edge.flow;
  }
  const ret = pBNS.num_vertices;
  pBNS.num_edges = numEdges;
  pBNS.num_vertices += numCg;
  pBNS.num_c_groups += numCg;
  return ret;
}

/** CreateTGroupInBnStruct: the new vertex, or 0 */
function createTGroupInBnStruct(at, numAtoms, pBNS, nType, nMask) {
  const numTg = 1;
  let numEdges = pBNS.num_edges;
  const numVertices = pBNS.num_vertices;
  const mask = { v: 0 };
  let numEndpoints = 0;
  if (numVertices + numTg >= pBNS.max_vertices) return BNS_VERT_EDGE_OVFL;
  for (let e = 0; e < numAtoms; e += 1) {
    if ((nType & getAtomChargeType(at, e, null, mask, 0)) && (mask.v & nMask)) numEndpoints += 1;
  }
  if (!numEndpoints) return 0;
  clearVertex(pBNS.vert[numVertices]);
  const prev = pBNS.vert[numVertices - 1];
  const vf = pBNS.vert[numVertices];
  vf.iedge = prev.iedge + prev.max_adj_edges;
  vf.max_adj_edges = numEndpoints + BNS_ADD_EDGES + BNS_ADD_SUPER_TGROUP;
  vf.num_adj_edges = 0;
  vf.st_edge.flow = vf.st_edge.flow0 = 0;
  vf.st_edge.cap = vf.st_edge.cap0 = 0;
  vf.type |= BNS_VERT_TYPE_TGROUP;
  const fictpoint = numVertices;
  for (let endpoint = 0; endpoint < numAtoms; endpoint += 1) {
    if (!((nType & getAtomChargeType(at, endpoint, null, mask, 0)) && (mask.v & nMask))) continue;
    const ve = pBNS.vert[endpoint];
    if (fictpoint >= pBNS.max_vertices || numEdges >= pBNS.max_edges
      || vf.num_adj_edges >= vf.max_adj_edges || ve.num_adj_edges >= ve.max_adj_edges) break;
    const neutralValence = at[endpoint].chem_bonds_valence + at[endpoint].num_H - at[endpoint].charge;
    if (neutralValence !== 2 && neutralValence !== 3) break;
    let edgeFlow = at[endpoint].num_H;
    const numBonds = at[endpoint].valence;
    let edgeCap = neutralValence - numBonds;
    if (neutralValence === 3 && numBonds > 1) edgeCap += 1;
    edgeFlow = Math.min(edgeFlow, edgeCap);
    ve.type |= BNS_VERT_TYPE_ENDPOINT;
    const edge = pBNS.edge[numEdges];
    edge.cap = edgeCap;
    edge.flow = edgeFlow;
    edge.pass = 0;
    edge.forbidden &= pBNS.edge_forbidden_mask;
    vf.st_edge.flow += edge.flow;
    vf.st_edge.cap += edge.flow;
    ve.st_edge.flow += edge.flow;
    ve.st_edge.cap += edge.flow;
    for (let k = 0; k < ve.num_adj_edges; k += 1) {
      const iedge = IE(pBNS, endpoint, k);
      let nNewCap = ve.st_edge.cap;
      if (!pBNS.edge[iedge].cap) {
        const centerpoint = pBNS.edge[iedge].neighbor12 ^ endpoint;
        if (centerpoint < pBNS.num_atoms && pBNS.vert[centerpoint].st_edge.cap >= 1) {
          nNewCap = Math.min(pBNS.vert[centerpoint].st_edge.cap, nNewCap);
          nNewCap = Math.min(nNewCap, MAX_BOND_EDGE_CAP);
          pBNS.edge[iedge].cap = nNewCap;
        }
      }
    }
    edge.neighbor1 = endpoint;
    edge.neighbor12 = endpoint ^ fictpoint;
    setIE(pBNS, endpoint, ve.num_adj_edges, numEdges);
    setIE(pBNS, fictpoint, vf.num_adj_edges, numEdges);
    numEdges += 1;
    edge.neigh_ord[0] = ve.num_adj_edges++;
    edge.neigh_ord[1] = vf.num_adj_edges++;
    edge.cap0 = edge.cap;
    edge.flow0 = edge.flow;
  }
  const ret = pBNS.num_vertices;
  pBNS.num_edges = numEdges;
  pBNS.num_vertices += numTg;
  pBNS.num_t_groups += numTg;
  return ret;
}

/** RemoveLastGroupFromBnStruct (its at->endpoint is at[0], as in the library) */
function removeLastGroupFromBnStruct(at, numAtoms, tg, pBNS) {
  let numEdges = pBNS.num_edges;
  let numVertices = pBNS.num_vertices;
  if (pBNS.num_added_atoms + pBNS.num_c_groups + pBNS.num_t_groups + numAtoms >= pBNS.max_vertices) return BNS_VERT_EDGE_OVFL;
  if (tg + 1 !== numVertices) return BNS_VERT_EDGE_OVFL;
  const vf = pBNS.vert[tg];
  let isT = 0, isC = 0;
  if (vf.type & BNS_VERT_TYPE_TGROUP) isT = 1;
  if (vf.type & BNS_VERT_TYPE_C_GROUP) { isC = 1; if (vf.type & BNS_VERT_TYPE_C_NEGATIVE) isC = 2; }
  for (let k = vf.num_adj_edges - 1; k >= 0; k -= 1) {
    const iedge = IE(pBNS, tg, k);
    if (iedge + 1 !== numEdges) return BNS_VERT_EDGE_OVFL;
    const edge = pBNS.edge[iedge];
    const endpoint = edge.neighbor12 ^ tg;
    const ve = pBNS.vert[endpoint];
    ve.st_edge.cap0 = ve.st_edge.cap -= edge.flow;
    ve.st_edge.flow0 = ve.st_edge.flow -= edge.flow;
    if (pBNS.type_TACN && (ve.type & pBNS.type_TACN) === pBNS.type_TACN) ve.type ^= pBNS.type_TACN;
    if (isT) ve.type ^= vf.type & BNS_VERT_TYPE_ENDPOINT;
    if (isC) ve.type ^= vf.type & BNS_VERT_TYPE_C_POINT;
    if (edge.neigh_ord[0] + 1 !== ve.num_adj_edges) return BNS_VERT_EDGE_OVFL;
    ve.num_adj_edges -= 1;
    clearEdgeObj(edge);
    numEdges -= 1;
    if (isT === 1 && endpoint < numAtoms) at[0].endpoint = 0;
    if (isC === 1 && endpoint < numAtoms) at[0].c_point = 0;
  }
  clearVertex(vf);
  numVertices -= 1;
  pBNS.num_edges = numEdges;
  pBNS.num_vertices = numVertices;
  if (isT) pBNS.num_t_groups -= 1;
  if (isC) pBNS.num_c_groups -= 1;
  return 0;
}

/** SetInitCapFlowToCurrent */
function setInitCapFlowToCurrent(pBNS) {
  for (let i = 0; i < pBNS.num_vertices; i += 1) {
    pBNS.vert[i].st_edge.flow0 = pBNS.vert[i].st_edge.flow;
    pBNS.vert[i].st_edge.cap0 = pBNS.vert[i].st_edge.cap;
    for (let j = 0; j < pBNS.vert[i].num_adj_edges; j += 1) {
      const e = pBNS.edge[IE(pBNS, i, j)];
      e.cap0 = e.cap;
      e.flow0 = e.flow;
    }
  }
  return 0;
}

/** SubtractOrChangeAtHChargeBNS */
function subtractOrChangeAtHChargeBNS(pBNS, at, numAtoms, nAtTypeTotals, mark, tgi, bSubtract) {
  let ret = 0, err = 0;
  const mask = { v: 0 };
  for (let pass = pBNS.num_altp - 1; pass >= 0; pass -= 1) {
    const ap = pBNS.alt_path = pBNS.altp[pass];
    let v1 = ap.start;
    const n = ap.pathLen;
    let delta = ap.delta;
    const vLast = ap.end;
    let v0 = NO_VERTEX, v2 = NO_VERTEX;
    for (let i = 0; i < n; i += 1, delta = -delta, v0 = v1, v1 = v2) {
      const edge = pBNS.edge[IE(pBNS, v1, ap.ineigh[i][0])];
      v2 = edge.neighbor12 ^ v1;
      if (v1 < numAtoms && (v0 >= numAtoms || v2 >= numAtoms)) {
        let nDeltaH = 0, nDeltaCharge = 0;
        if (v0 >= numAtoms) {
          if (pBNS.vert[v0].type & BNS_VERT_TYPE_TGROUP) nDeltaH -= delta;
          else if (pBNS.vert[v0].type & BNS_VERT_TYPE_C_GROUP) nDeltaCharge += delta;
        }
        if (v2 >= numAtoms) {
          if (pBNS.vert[v2].type & BNS_VERT_TYPE_TGROUP) nDeltaH += delta;
          else if (pBNS.vert[v2].type & BNS_VERT_TYPE_C_GROUP) nDeltaCharge -= delta;
        }
        if (nDeltaH || nDeltaCharge) {
          if (bSubtract) {
            if (!mark[v1]) {
              getAtomChargeType(at, v1, nAtTypeTotals, mask, 2);
              ret += 1;
              mark[v1] += 1;
            }
          } else {
            at[v1].charge += nDeltaCharge;
            if (nDeltaH) addOrRemoveExplOrImplH(nDeltaH, at, numAtoms, v1, tgi);
            ret += 1;
          }
        }
      }
    }
    if (v2 !== vLast) err = BNS_PROGRAM_ERR;
  }
  return err ? err : ret;
}

/** EliminatePlusMinusChargeAmbiguity */
function eliminatePlusMinusChargeAmbiguity(pBNS, numAtoms) {
  let ret = 0, err = 0;
  for (let pass = pBNS.num_altp - 1; pass >= 0; pass -= 1) {
    const ap = pBNS.alt_path = pBNS.altp[pass];
    let v1 = ap.start;
    const n = ap.pathLen;
    let delta = ap.delta;
    const vLast = ap.end;
    let v0 = NO_VERTEX, v2 = NO_VERTEX;
    for (let i = 0; i < n; i += 1, delta = -delta, v0 = v1, v1 = v2) {
      const edge = pBNS.edge[IE(pBNS, v1, ap.ineigh[i][0])];
      v2 = edge.neighbor12 ^ v1;
      if (v1 < numAtoms && ((v0 >= numAtoms && (pBNS.vert[v0].type & BNS_VERT_TYPE_C_GROUP))
        || (v2 >= numAtoms && (pBNS.vert[v2].type & BNS_VERT_TYPE_C_GROUP)))) {
        let cgPos = 0, cgNeg = 0, neighPos = -1, neighNeg = -1, nFound = 0;
        for (let k = pBNS.vert[v1].num_adj_edges - 1; k >= 0 && (neighPos < 0 || neighNeg < 0); k -= 1) {
          const ne = pBNS.edge[IE(pBNS, v1, k)];
          const v = ne.neighbor12 ^ v1;
          if (pBNS.vert[v].type & BNS_VERT_TYPE_C_GROUP) {
            if (pBNS.vert[v].type & BNS_VERT_TYPE_C_NEGATIVE) { cgNeg = v; neighNeg = k; nFound += 1; }
            else { cgPos = v; neighPos = k; nFound += 1; }
          }
        }
        if (nFound === 2 && neighPos >= 0 && neighNeg >= 0) {
          const edgePos = pBNS.edge[IE(pBNS, v1, neighPos)];
          const edgeNeg = pBNS.edge[IE(pBNS, v1, neighNeg)];
          if (edgePos.flow < edgeNeg.flow) {
            const dflow = edgeNeg.flow - edgePos.flow;
            edgePos.flow += dflow;
            pBNS.vert[cgPos].st_edge.cap += dflow;
            pBNS.vert[cgPos].st_edge.flow += dflow;
            edgeNeg.flow -= dflow;
            pBNS.vert[cgNeg].st_edge.cap -= dflow;
            pBNS.vert[cgNeg].st_edge.flow -= dflow;
            ret += 1;
          }
        }
      }
    }
    if (v2 !== vLast) err = BNS_PROGRAM_ERR;
  }
  return err ? err : ret;
}

/** AddChangedAtHChargeBNS */
function addChangedAtHChargeBNS(at, numAtoms, nAtTypeTotals, mark) {
  const mask = { v: 0 };
  let num = 0;
  for (let i = 0; i < numAtoms; i += 1) {
    if (mark[i]) {
      mark[i] = 0;
      at[i].at_type = getAtomChargeType(at, i, nAtTypeTotals, mask, -2);
      num += 1;
    }
  }
  return num;
}

/** HardRemoveHplusNP */
function hardRemoveHplusNP(at, numAtoms, bCancelChargesAlways, canceled, pAATG, pBNS, pBD) {
  const T = pAATG.nAtTypeTotals;
  let ret = 0;
  let nNumRemovedProtons = 0, nNumNeutralized = 0;
  const nPosCharges = Math.trunc((T[ATTOT_NUM_CHARGES] + T[ATTOT_TOT_CHARGE]) / 2);
  const nNegCharges = Math.trunc((T[ATTOT_NUM_CHARGES] - T[ATTOT_TOT_CHARGE]) / 2);
  pBNS.type_CN = BNS_VERT_TYPE_C_GROUP | BNS_VERT_TYPE_C_NEGATIVE;
  pBNS.type_T = BNS_VERT_TYPE_TGROUP;
  pBNS.type_TACN = BNS_VERT_TYPE_ACID;
  const cgPlus = createCGroupInBnStruct(at, numAtoms, pBNS, PR_HARD_TYP_POS, PR_HARD_MSK_POS, 1);
  const cgMinus = createCGroupInBnStruct(at, numAtoms, pBNS, PR_HARD_TYP_NEG, PR_HARD_MSK_NEG, -1);
  const tgH = createTGroupInBnStruct(at, numAtoms, pBNS, PR_HARD_TYP_H, PR_HARD_MSK_H);
  if (tgH >= numAtoms && cgPlus >= numAtoms) {
    do {
      const nPrevNumCharges = T[ATTOT_NUM_CHARGES];
      const nPrevRemovedProtons = pAATG.t_group_info.tni.nNumRemovedProtons;
      ret = bExistsAltPath(pBNS, pBD, pAATG, at, numAtoms, tgH, cgPlus, ALT_PATH_MODE_REM_PROTON);
      if (IS_BNS_ERROR(ret)) return ret;
      if (pAATG.t_group_info.tni.nNumRemovedProtons !== nPrevRemovedProtons + (ret & 1)) return BNS_RADICAL_ERR;
      if (ret & 1) {
        nNumRemovedProtons += 1;
        if (nPrevNumCharges > T[ATTOT_NUM_CHARGES] + 1) {
          nNumNeutralized += Math.trunc((nPrevNumCharges - (T[ATTOT_NUM_CHARGES] - 1)) / 2);
        }
      }
    } while (ret & 1);
    if ((nNumRemovedProtons || bCancelChargesAlways) && cgMinus >= numAtoms && cgPlus >= numAtoms
      && T[ATTOT_NUM_CHARGES] > Math.abs(T[ATTOT_TOT_CHARGE])) {
      do {
        const nPrevNumCharges = T[ATTOT_NUM_CHARGES];
        const nPrevRemovedProtons = pAATG.t_group_info.tni.nNumRemovedProtons;
        ret = bExistsAltPath(pBNS, pBD, pAATG, at, numAtoms, cgMinus, cgPlus, ALT_PATH_MODE_REM_PROTON);
        if (IS_BNS_ERROR(ret)) return ret;
        if (pAATG.t_group_info.tni.nNumRemovedProtons !== nPrevRemovedProtons) return BNS_RADICAL_ERR;
        if (ret & 1) {
          if (nPrevNumCharges > T[ATTOT_NUM_CHARGES]) nNumNeutralized += Math.trunc((nPrevNumCharges - T[ATTOT_NUM_CHARGES]) / 2);
        }
      } while (ret & 1);
    }
  }
  ret = 0;
  let ret2;
  if (tgH >= numAtoms) { ret2 = removeLastGroupFromBnStruct(at, numAtoms, tgH, pBNS); if (!ret && ret2) ret = ret2; }
  if (cgMinus >= numAtoms) { ret2 = removeLastGroupFromBnStruct(at, numAtoms, cgMinus, pBNS); if (!ret && ret2) ret = ret2; }
  if (cgPlus >= numAtoms) { ret2 = removeLastGroupFromBnStruct(at, numAtoms, cgPlus, pBNS); if (!ret && ret2) ret = ret2; }
  pBNS.type_CN = 0;
  pBNS.type_T = 0;
  pBNS.type_TACN = 0;
  if (ret) return ret;
  const nPosCharges2 = Math.trunc((T[ATTOT_NUM_CHARGES] + T[ATTOT_TOT_CHARGE]) / 2);
  const nNegCharges2 = Math.trunc((T[ATTOT_NUM_CHARGES] - T[ATTOT_TOT_CHARGE]) / 2);
  if ((nPosCharges - nNegCharges) - (nPosCharges2 - nNegCharges2) !== nNumRemovedProtons) return BNS_PROGRAM_ERR;
  canceled.v = 2 * nNumNeutralized;
  return nNumRemovedProtons;
}

/** HardAddAcidicProtons / HardRemoveAcidicProtons share one shape */
function hardMoveAcidic(at, numAtoms, pAATG, numLimit, canceled, pBNS, pBD, add) {
  const T = pAATG.nAtTypeTotals;
  let ret = 0;
  let nNumMoved = 0, nNumNeutralized = 0;
  const nPosCharges = Math.trunc((T[ATTOT_NUM_CHARGES] + T[ATTOT_TOT_CHARGE]) / 2);
  const nNegCharges = Math.trunc((T[ATTOT_NUM_CHARGES] - T[ATTOT_TOT_CHARGE]) / 2);
  const set = () => {
    pBNS.type_CN = BNS_VERT_TYPE_C_GROUP | BNS_VERT_TYPE_C_NEGATIVE;
    pBNS.type_T = BNS_VERT_TYPE_TGROUP;
    pBNS.type_TACN = BNS_VERT_TYPE_ACID;
  };
  set();
  let cgPlus, cgMinusA, cgMinusB = 0, tgA = 0, tgB = 0;
  let v1, v2;
  if (add) {
    cgPlus = createCGroupInBnStruct(at, numAtoms, pBNS, AA_HARD_TYP_POS, AA_HARD_MSK_POS, 1);
    cgMinusA = createCGroupInBnStruct(at, numAtoms, pBNS, AA_HARD_TYP_CO, AA_HARD_MSK_CO, -1);
    cgMinusB = createCGroupInBnStruct(at, numAtoms, pBNS, AA_HARD_TYP_NEG, AA_HARD_MSK_NEG, -1);
    set();
    tgA = createTGroupInBnStruct(at, numAtoms, pBNS, AA_HARD_TYP_H, AA_HARD_MSK_H);
    v1 = cgMinusB; v2 = cgMinusA; // cg_Minus_Other, cg_Minus_CO
  } else {
    cgPlus = createCGroupInBnStruct(at, numAtoms, pBNS, AR_HARD_TYP_POS, AR_HARD_MSK_POS, 1);
    cgMinusA = createCGroupInBnStruct(at, numAtoms, pBNS, AR_HARD_TYP_NEG, AR_HARD_MSK_NEG, -1);
    set();
    tgA = createTGroupInBnStruct(at, numAtoms, pBNS, AR_HARD_TYP_HN, AR_HARD_MSK_HN);
    tgB = createTGroupInBnStruct(at, numAtoms, pBNS, AR_HARD_TYP_HA, AR_HARD_MSK_HA);
    v1 = tgA; v2 = tgB; // tg_H_Other, tg_H_Acid
  }
  if (v1 >= numAtoms && v2 >= numAtoms) {
    do {
      const nPrevNumCharges = T[ATTOT_NUM_CHARGES];
      ret = bExistsAltPath(pBNS, pBD, pAATG, at, numAtoms, v1, v2, ALT_PATH_MODE_REM_PROTON);
      if (IS_BNS_ERROR(ret)) return ret;
      if (ret & 1) {
        nNumMoved += 1;
        if (nPrevNumCharges > T[ATTOT_NUM_CHARGES] + 1) nNumNeutralized += Math.trunc((nPrevNumCharges - (T[ATTOT_NUM_CHARGES] - 1)) / 2);
      }
    } while ((ret & 1) && nNumMoved < numLimit);
    const cgMinusNeg = add ? cgMinusB : cgMinusA;
    if (nNumMoved && cgMinusNeg >= numAtoms && cgPlus >= numAtoms && T[ATTOT_NUM_CHARGES] > Math.abs(T[ATTOT_TOT_CHARGE])) {
      do {
        const nPrevNumCharges = T[ATTOT_NUM_CHARGES];
        ret = bExistsAltPath(pBNS, pBD, pAATG, at, numAtoms, cgMinusNeg, cgPlus, ALT_PATH_MODE_REM_PROTON);
        if (IS_BNS_ERROR(ret)) return ret;
        if (ret & 1) {
          if (nPrevNumCharges > T[ATTOT_NUM_CHARGES]) nNumNeutralized += Math.trunc((nPrevNumCharges - T[ATTOT_NUM_CHARGES]) / 2);
        }
      } while (ret & 1);
    }
  }
  ret = 0;
  let ret2;
  const order = add ? [tgA, cgMinusB, cgMinusA, cgPlus] : [tgB, tgA, cgMinusA, cgPlus];
  for (const g of order) {
    if (g >= numAtoms) { ret2 = removeLastGroupFromBnStruct(at, numAtoms, g, pBNS); if (!ret && ret2) ret = ret2; }
  }
  pBNS.type_CN = 0;
  pBNS.type_T = 0;
  pBNS.type_TACN = 0;
  if (ret) return ret;
  const nPosCharges2 = Math.trunc((T[ATTOT_NUM_CHARGES] + T[ATTOT_TOT_CHARGE]) / 2);
  const nNegCharges2 = Math.trunc((T[ATTOT_NUM_CHARGES] - T[ATTOT_TOT_CHARGE]) / 2);
  if ((nPosCharges - nNegCharges) - (nPosCharges2 - nNegCharges2) !== 0) return BNS_PROGRAM_ERR;
  canceled.v = 2 * nNumNeutralized;
  return nNumMoved;
}

/** RemoveNPProtonsAndAcidCharges */
function removeNPProtonsAndAcidCharges(at, numAtoms, pAATG, pBNS, pBD) {
  const tgi = pAATG.t_group_info;
  const T = pAATG.nAtTypeTotals;
  const canceled = { v: 0 };
  let ret = 0;
  let num;
  const bAllowHardRemove = (tgi.bTautFlags & TG_FLAG_TEST_TAUT__SALTS) && (tgi.bTautFlags & TG_FLAG_TEST_TAUT2_SALTS)
    && (tgi.bTautFlags & TG_FLAG_MOVE_POS_CHARGES) && (tgi.bTautFlags & TG_FLAG_HARD_ADD_REM_PROTONS);
  if (!pAATG.nMarkedAtom) {
    pAATG.nMarkedAtom = new Array(numAtoms).fill(0);
    pAATG.nAllocLen = numAtoms;
    pAATG.nNumFound = 0;
  }
  if ((num = T[ATTOT_NUM_NP_Proton] + T[ATTOT_NUM_OH_Plus])) {
    ret = simpleRemoveHplusNPO(at, numAtoms, T, tgi);
    if (ret !== num) return BNS_PROGRAM_ERR;
    tgi.tni.bNormalizationFlags |= ret > 0 ? FLAG_PROTON_NPO_SIMPLE_REMOVED : 0;
  }
  if ((num = T[ATTOT_NUM_NP_Plus]) && bAllowHardRemove) {
    ret = hardRemoveHplusNP(at, numAtoms, 1, canceled, pAATG, pBNS, pBD);
    if (IS_BNS_ERROR(ret)) return ret;
    tgi.tni.bNormalizationFlags |= ret > 0 ? FLAG_PROTON_NP_HARD_REMOVED : 0;
  }
  if (T[ATTOT_TOT_CHARGE] > 0) {
    ret = simpleRemoveAcidicProtons(at, numAtoms, pAATG, T[ATTOT_TOT_CHARGE]);
    if (IS_BNS_ERROR(ret)) return ret;
    tgi.tni.bNormalizationFlags |= ret > 0 ? FLAG_PROTON_AC_SIMPLE_REMOVED : 0;
    if (T[ATTOT_TOT_CHARGE] > 0 && bAllowHardRemove) {
      ret = hardMoveAcidic(at, numAtoms, pAATG, T[ATTOT_TOT_CHARGE], canceled, pBNS, pBD, false);
      if (IS_BNS_ERROR(ret)) return ret;
      if (ret > 0) {
        const ret2 = simpleRemoveAcidicProtons(at, numAtoms, pAATG, ret);
        if (ret2 !== ret) return BNS_PROGRAM_ERR;
        tgi.tni.bNormalizationFlags |= FLAG_PROTON_AC_HARD_REMOVED;
      }
    }
  } else if (T[ATTOT_TOT_CHARGE] < 0) {
    ret = simpleAddAcidicProtons(at, numAtoms, pAATG, -T[ATTOT_TOT_CHARGE]);
    if (IS_BNS_ERROR(ret)) return ret;
    tgi.tni.bNormalizationFlags |= ret > 0 ? FLAG_PROTON_AC_SIMPLE_ADDED : 0;
    if (T[ATTOT_TOT_CHARGE] < 0 && bAllowHardRemove) {
      ret = hardMoveAcidic(at, numAtoms, pAATG, -T[ATTOT_TOT_CHARGE], canceled, pBNS, pBD, true);
      if (IS_BNS_ERROR(ret)) return ret;
      if (ret > 0) {
        const ret2 = simpleAddAcidicProtons(at, numAtoms, pAATG, ret);
        if (ret2 !== ret) return BNS_PROGRAM_ERR;
        tgi.tni.bNormalizationFlags |= FLAG_PROTON_AC_HARD_ADDED;
      }
    }
  }
  tgi.tni.bNormalizationFlags |= canceled.v ? FLAG_PROTON_CHARGE_CANCEL : 0;
  return ret;
}

// ------------------------------------------------------------ c-groups

const C_SUBTYPE_CHARGED = 0, C_SUBTYPE_p_DONOR = 1, C_SUBTYPE_p_ACCEPT = 2, C_SUBTYPE_H_ACCEPT = 4, C_SUBTYPE_H_DONOR = 8, C_SUBTYPE_NEUTRAL = 16;
const C_SUBTYPE_CHARGED_NON_TAUT = C_SUBTYPE_CHARGED;
const C_SUBTYPE_CHARGED_p_DONOR = C_SUBTYPE_CHARGED | C_SUBTYPE_p_DONOR;
const C_SUBTYPE_CHARGED_H_ACCEPT = C_SUBTYPE_CHARGED | C_SUBTYPE_H_ACCEPT;
const C_SUBTYPE_CHARGED_H_ACCEPT_p_DONOR = C_SUBTYPE_CHARGED | C_SUBTYPE_H_ACCEPT | C_SUBTYPE_p_DONOR;
const C_SUBTYPE_CHARGED_H_DONOR = C_SUBTYPE_CHARGED | C_SUBTYPE_H_DONOR | C_SUBTYPE_p_DONOR;
const C_SUBTYPE_NEUTRAL_NON_TAUT = C_SUBTYPE_NEUTRAL;
const C_SUBTYPE_NEUTRAL_H_ACCEPT = C_SUBTYPE_NEUTRAL | C_SUBTYPE_H_ACCEPT;
const C_SUBTYPE_NEUTRAL_H_ACCEPT_p_ACCEPT = C_SUBTYPE_NEUTRAL | C_SUBTYPE_H_ACCEPT | C_SUBTYPE_p_ACCEPT;
const C_SUBTYPE_NEUTRAL_H_DONOR = C_SUBTYPE_NEUTRAL | C_SUBTYPE_H_DONOR;

// CType: elname, charge, neutral_valence, neutral_bonds_valence, cChangeValence, cChargeType, num_bonds
const CTYPE = [["N", 1, 3, 3, 1, 0, 0], ["P", 1, 3, 3, 1, 1, 0], ["O", 1, 2, 2, 1, 2, 2], ["S", 1, 2, 2, 1, 3, 2],
  ["Se", 1, 2, 2, 1, 4, 2], ["Te", 1, 2, 2, 1, 5, 2]];

/** bCanBeACPoint */
function bCanBeACPoint(at, cCharge, cChangeValence, neutralBondsValence, neutralValence, nEndpointValence, sub) {
  const bNegCharge = at.charge === -1 ? 1 : 0;
  if (at.charge === cCharge && at.valence === at.chem_bonds_valence && at.num_H) {
    const nChangeValence = at.charge * cChangeValence;
    const nBondsValence = at.chem_bonds_valence + at.num_H;
    if (nBondsValence === neutralBondsValence + nChangeValence && nEndpointValence) sub.v = C_SUBTYPE_CHARGED_p_DONOR;
    return 0;
  }
  if (at.charge === cCharge && at.valence < at.chem_bonds_valence) {
    const nChangeValence = at.charge * cChangeValence;
    const nBondsValence = at.chem_bonds_valence + at.num_H;
    const nNumBonds = at.valence + at.num_H;
    if (nBondsValence === neutralBondsValence + nChangeValence) {
      if (nNumBonds === neutralValence) {
        sub.v = (at.valence === neutralValence || !nEndpointValence) ? C_SUBTYPE_CHARGED_NON_TAUT : C_SUBTYPE_CHARGED_H_DONOR;
        return 1;
      }
      if (nNumBonds === neutralValence - 1) {
        sub.v = nEndpointValence ? (at.num_H ? C_SUBTYPE_CHARGED_H_ACCEPT_p_DONOR : C_SUBTYPE_CHARGED_H_ACCEPT) : C_SUBTYPE_CHARGED_NON_TAUT;
        return 1;
      }
    }
  } else if (at.charge === 0 || bNegCharge) {
    const nBondsValence = at.chem_bonds_valence + at.num_H + bNegCharge;
    const nNumBonds = at.valence + at.num_H + bNegCharge;
    if (nBondsValence === neutralBondsValence) {
      if (nNumBonds === neutralValence) {
        if (at.valence === neutralValence || !nEndpointValence) sub.v = C_SUBTYPE_NEUTRAL_NON_TAUT;
        else if (at.valence < neutralValence) sub.v = at.num_H ? C_SUBTYPE_NEUTRAL_H_DONOR : C_SUBTYPE_NEUTRAL_H_ACCEPT;
        else return 0;
        return 1;
      }
      if (nNumBonds === neutralValence - 1) {
        sub.v = nEndpointValence ? C_SUBTYPE_NEUTRAL_H_ACCEPT_p_ACCEPT : C_SUBTYPE_NEUTRAL_NON_TAUT;
        return 1;
      }
    }
  }
  return 0;
}

/** GetChargeType; sub = {v} */
function getChargeType(atom, iat, sub) {
  const at = atom[iat];
  sub.v = 0;
  if (Math.abs(at.charge) === 1) {
    for (let i = 0; i < at.valence; i += 1) {
      const n = atom[at.neighbor[i]];
      if (Math.abs(n.charge + at.charge) < Math.abs(n.charge - at.charge) && !n.endpoint) return -1;
    }
  } else if (at.charge) {
    return -1;
  }
  for (const ct of CTYPE) {
    if (at.elname === ct[0] && (!ct[6] || (ct[6] === at.valence && at.nNumAtInRingSystem >= 5))) {
      const nEndpointValence = getEndpointValence(at.el_number);
      if (bCanBeACPoint(at, ct[1], ct[4], ct[3], ct[2], nEndpointValence, sub)) return ct[5];
    }
  }
  return -1;
}

/** RegisterCPoints */
function registerCPoints(cgi, tgi, point1, point2, ctype, at, numAtoms) {
  const cGroup = cgi.c_group;
  let numC = cgi.num_c_groups;
  if (at[point1].c_point === at[point2].c_point) {
    if (at[point1].c_point) return 0;
    if (numC < cgi.max_num_c_groups) {
      const g = cGroup[numC];
      g.num[0] = g.num[1] = 0; g.num_CPoints = 0; g.nGroupNumber = 0; g.cGroupType = 0;
      g.num[0] = (at[point1].charge === 1 ? 1 : 0) + (at[point2].charge === 1 ? 1 : 0);
      g.num_CPoints += 2;
      g.cGroupType = ctype;
      let nGroupNumber = 0;
      for (let i = 0; i < numC; i += 1) if (nGroupNumber < cGroup[i].nGroupNumber) nGroupNumber = cGroup[i].nGroupNumber;
      nGroupNumber += 1;
      g.nGroupNumber = at[point1].c_point = at[point2].c_point = nGroupNumber;
      cgi.num_c_groups = numC + 1;
      if (at[point1].num_H) g.num[1] += 1;
      else if (at[point2].num_H) g.num[1] += 1;
      return 1;
    }
    return BNS_CPOINT_ERR;
  }
  if (at[point1].c_point > at[point2].c_point) { const t = point1; point1 = point2; point2 = t; }
  if (!at[point1].c_point) {
    const nGroupNumber = at[point2].c_point;
    for (let i = 0; i < numC; i += 1) {
      if (nGroupNumber === cGroup[i].nGroupNumber) {
        at[point1].c_point = at[point2].c_point;
        cGroup[i].num_CPoints += 1;
        cGroup[i].num[0] += at[point1].charge === 1 ? 1 : 0;
        return 1;
      }
    }
    return BNS_CPOINT_ERR;
  }
  const nNewGroupNumber = at[point1].c_point;
  const nGroupNumber = at[point2].c_point;
  let i1 = -1, i2 = -1;
  for (let i = 0; i < numC && (i1 < 0 || i2 < 0); i += 1) {
    if (nNewGroupNumber === cGroup[i].nGroupNumber) { i1 = i; continue; }
    if (nGroupNumber === cGroup[i].nGroupNumber) { i2 = i; continue; }
  }
  if (i1 < 0 || i2 < 0) return BNS_CPOINT_ERR;
  cGroup[i1].num[0] += cGroup[i2].num[0];
  cGroup[i1].num_CPoints += cGroup[i2].num_CPoints;
  numC -= 1;
  for (let m = i2; m < numC; m += 1) copyCGroup(cGroup[m], cGroup[m + 1]);
  cgi.num_c_groups = numC;
  for (let i = 0; i < numC; i += 1) if (cGroup[i].nGroupNumber > nGroupNumber) cGroup[i].nGroupNumber -= 1;
  for (let i = 0; i < numAtoms; i += 1) {
    if (at[i].c_point > nGroupNumber) at[i].c_point -= 1;
    else if (at[i].c_point === nGroupNumber) at[i].c_point = nNewGroupNumber;
  }
  return 1;
}
function newCGroup() { return { num: [0, 0], num_CPoints: 0, nGroupNumber: 0, cGroupType: 0 }; }
function copyCGroup(d, s) { d.num[0] = s.num[0]; d.num[1] = s.num[1]; d.num_CPoints = s.num_CPoints; d.nGroupNumber = s.nGroupNumber; d.cGroupType = s.cGroupType; }

/** MarkChargeGroups */
function markChargeGroups(at, numAtoms, cgi, tgi, pBNS, pBD) {
  let nNumChanges = 0;
  if (cgi && cgi.c_candidate && cgi.max_num_candidates > 0) {
    const cand = cgi.c_candidate;
    let nNumCandidates = cgi.num_candidates;
    const sub = { v: 0 };
    if (nNumCandidates === -1) nNumCandidates = 0;
    if (nNumCandidates === 0) {
      for (let i = 0; i < numAtoms; i += 1) {
        const cType = getChargeType(at, i, sub);
        if (cType >= 0) {
          if (nNumCandidates >= cgi.max_num_candidates) return BNS_VERT_EDGE_OVFL;
          cand[nNumCandidates].atnumber = i;
          cand[nNumCandidates].type = cType;
          cand[nNumCandidates].subtype = sub.v;
          nNumCandidates += 1;
        }
      }
      if (nNumCandidates <= 1) {
        cgi.num_candidates = -1;
        return 0;
      }
    }
    // qsort with CmpCCandidates (type, subtype, atnumber): a total order
    const sorted = cand.slice(0, nNumCandidates).map((c) => ({ ...c }))
      .sort((a, b) => (a.type - b.type) || (a.subtype - b.subtype) || (a.atnumber - b.atnumber));
    for (let i = 0; i < nNumCandidates; i += 1) Object.assign(cand[i], sorted[i]);
    let i1 = 0;
    let numTested = 0;
    outer: while (i1 < nNumCandidates) {
      for (; i1 < nNumCandidates && (cand[i1].subtype & C_SUBTYPE_NEUTRAL); i1 += 1);
      if (i1 === nNumCandidates) break;
      let i2 = i1 + 1;
      for (; i2 < nNumCandidates && cand[i2].type === cand[i1].type && !(cand[i2].subtype & C_SUBTYPE_NEUTRAL); i2 += 1);
      if (i2 === nNumCandidates) break;
      let i3 = i2;
      for (; i3 < nNumCandidates && cand[i3].type === cand[i1].type; i3 += 1);
      if (i3 === i2) {
        if (i2 < nNumCandidates) { i1 = i3; continue; }
        break;
      }
      for (let i = i1; i < i2; i += 1) {
        const iat1 = cand[i].atnumber;
        for (let j = i2; j < i3; j += 1) {
          numTested += 1;
          const iat2 = cand[j].atnumber;
          if (at[iat1].c_point && at[iat1].c_point === at[iat2].c_point) continue;
          let ret = bExistsAltPath(pBNS, pBD, null, at, numAtoms, iat1, iat2, ALT_PATH_MODE_CHARGE);
          if (IS_BNS_ERROR(ret)) return ret;
          if (ret & 1) {
            const nDelta = (ret & ~3) >> 2;
            nNumChanges += ret & 2;
            ret = registerCPoints(cgi, tgi, iat1, iat2, cand[i1].type, at, numAtoms);
            if (IS_BNS_ERROR(ret)) return ret;
            if (nDelta) break outer;
          }
        }
      }
      i1 = i3;
    }
    if (cgi.num_candidates === 0) cgi.num_candidates = numTested ? nNumCandidates : -1;
  }
  return nNumChanges;
}

// ---------------------------------------------------------------------------
// ichitaut.c: 'salt' tautomerism (=C-OH / >C=O, -SH, charged endpoints)
// ---------------------------------------------------------------------------

const SALT_DONOR_H = 1, SALT_DONOR_Neg = 2, SALT_ACCEPTOR = 4, SALT_p_DONOR = 8, SALT_p_ACCEPTOR = 16;
const SALT_DONOR_ALL = SALT_DONOR_Neg | SALT_DONOR_H | SALT_p_ACCEPTOR | SALT_p_DONOR;
const SALT_DONOR_Neg2 = SALT_DONOR_Neg | SALT_p_ACCEPTOR;
const SALT_DONOR_H2 = SALT_DONOR_H | SALT_p_DONOR;
const SALT_DONOR = SALT_DONOR_Neg | SALT_DONOR_H;
const SALT_SELECTED = 32;
const TG_FLAG_ALLOW_NO_NEGTV_O_DONE = 0x00000040;
const TG_FLAG_FOUND_SALT_CHARGES_DONE = 0x00002000;
const FLAG_FORCE_SALT_TAUT = FLAG_PROTON_NP_HARD_REMOVED | FLAG_PROTON_AC_HARD_REMOVED | FLAG_PROTON_AC_HARD_ADDED;
const DISABLE_CANDIDATE = 10;
const ACCEPTOR_PAIR = 1, DONOR_PAIR = 2;
const AT_FLAG_ISO_H_POINT = 0x01;

function newSCandidate() { return { atnumber: 0, type: 0, subtype: 0, endpoint: 0 }; }

/** GetSaltChargeType; sub = {v} */
function getSaltChargeType(at, atNo, tgi, sub) {
  sub.v = 0;
  const a = at[atNo];
  if (a.valence !== 1 || (a.radical && a.radical !== RADICAL_SINGLET) || a.charge < -1 || (a.charge > 0 && !a.c_point)) return -1;
  const type = (a.el_number === EL_NUMBER_O || a.el_number === EL_NUMBER_S || a.el_number === EL_NUMBER_SE || a.el_number === EL_NUMBER_TE) ? 0 : -1;
  if (type < 0 || a.chem_bonds_valence + a.num_H !== getElValence(a.el_number, a.charge, 0)) return -1;
  const iC = a.neighbor[0];
  const c = at[iC];
  if (c.el_number !== EL_NUMBER_C || c.chem_bonds_valence + c.num_H !== 4 || c.charge
    || (c.radical && c.radical !== RADICAL_SINGLET) || c.valence === c.chem_bonds_valence) return -1;
  const tg = a.endpoint;
  if (tg && tgi && tgi.t_group) {
    for (let i = 0; i < tgi.num_t_groups; i += 1) {
      if (tg === tgi.t_group[i].nGroupNumber) {
        if (tgi.t_group[i].num[0] > tgi.t_group[i].num[1]) sub.v |= SALT_DONOR_H;
        if (tgi.t_group[i].num[1]) sub.v |= SALT_DONOR_Neg;
        sub.v |= SALT_ACCEPTOR;
        return type;
      }
    }
    return -1;
  }
  if (a.charge === -1) sub.v |= SALT_DONOR_Neg;
  if (a.charge <= 0 && a.num_H) sub.v |= SALT_DONOR_H;
  if (a.charge === 0 && a.chem_bonds_valence === 2) sub.v |= SALT_ACCEPTOR;
  if (a.charge === 1 && a.c_point && a.chem_bonds_valence === 2 && a.num_H) sub.v |= SALT_DONOR_H;
  return type;
}

/** GetOtherSaltChargeType */
function getOtherSaltChargeType(at, atNo, tgi, sub, bAcceptO) {
  sub.v = 0;
  const a = at[atNo];
  if (!bAcceptO && (a.el_number === EL_NUMBER_O || a.el_number === EL_NUMBER_S || a.el_number === EL_NUMBER_SE || a.el_number === EL_NUMBER_TE)) return -1;
  const type = 1;
  const eif = newEif();
  if (!nGetEndpointInfo(at, atNo, eif)) return -1;
  let numCenterpoints = 0;
  for (let j = 0; j < a.valence; j += 1) {
    const bt = a.bond_type[j] & BOND_TYPE_MASK;
    const cp = at[a.neighbor[j]];
    if (((eif.cAcceptor && (bt === BOND_DOUBLE || bt === BOND_ALTERN || bt === BOND_ALT12NS || bt === BOND_TAUTOM))
      || (eif.cDonor && (bt === BOND_SINGLE || bt === BOND_ALTERN || bt === BOND_ALT12NS || bt === BOND_TAUTOM)))
      && (cp.chem_bonds_valence > cp.valence || (cp.chem_bonds_valence === cp.valence && (cp.endpoint || cp.c_point)))
      && isCenterpointElem(cp.el_number)) {
      numCenterpoints += 1;
      break;
    }
  }
  if (!numCenterpoints) return -1;
  const tg = a.endpoint;
  if (tg && tgi && tgi.t_group) {
    for (let i = 0; i < tgi.num_t_groups; i += 1) {
      if (tg === tgi.t_group[i].nGroupNumber) {
        if (tgi.t_group[i].num[0] > tgi.t_group[i].num[1]) sub.v |= SALT_DONOR_H;
        if (tgi.t_group[i].num[1]) sub.v |= SALT_DONOR_Neg;
        sub.v |= SALT_ACCEPTOR;
        return type;
      }
    }
    return -1;
  }
  if (eif.cAcceptor) sub.v |= SALT_ACCEPTOR;
  if (eif.cDonor) {
    if (a.charge === -1) sub.v |= SALT_DONOR_Neg;
    if (a.num_H) sub.v |= SALT_DONOR_H;
  }
  return type;
}

/** GetOtherSaltType */
function getOtherSaltType(at, atNo, sub) {
  const a = at[atNo];
  if (a.valence !== 1 || a.chem_bonds_valence !== 1 || 1 !== (a.num_H === 1 ? 1 : 0) + (a.charge === -1 ? 1 : 0)) return -1;
  sub.v = 0;
  if (!(a.el_number === EL_NUMBER_S || a.el_number === EL_NUMBER_SE || a.el_number === EL_NUMBER_TE)) return -1;
  const type = 2;
  const eif = newEif();
  if (!nGetEndpointInfo(at, atNo, eif) || (eif.cMoveableCharge && !a.c_point) || !eif.cDonor || eif.cAcceptor) return -1;
  const c = at[a.neighbor[0]];
  if (c.el_number !== EL_NUMBER_C || c.charge || (c.radical && c.radical !== RADICAL_SINGLET) || c.valence !== c.chem_bonds_valence) return -1;
  if (a.num_H === 1) sub.v |= SALT_p_DONOR;
  else if (a.charge === -1) sub.v |= SALT_p_ACCEPTOR;
  else return -1;
  return type;
}

const bDoNotMergeNonTautAtom = (at, atNo) => (at[atNo].el_number === EL_NUMBER_N ? 1 : 0);

/** bHasAcidicHydrogen */
function bHasAcidicHydrogen(at, i) {
  const mask = { v: 0 };
  let type;
  if (!at[i].charge && at[i].num_H && (type = getAtomChargeType(at, i, null, mask, 0))) {
    for (let j = 0; ArTypMask[2 * j]; j += 1) if ((type & ArTypMask[2 * j]) && (mask.v & ArTypMask[2 * j + 1])) return 1;
  }
  return 0;
}
/** bHasAcidicMinus */
function bHasAcidicMinus(at, i) {
  const mask = { v: 0 };
  let type;
  if (at[i].charge === -1 && (type = getAtomChargeType(at, i, null, mask, 0))) {
    for (let j = 0; AaTypMask[2 * j]; j += 1) if ((type & AaTypMask[2 * j]) && (mask.v & AaTypMask[2 * j + 1])) return 1;
  }
  return 0;
}
/** bHasOtherExchangableH */
function bHasOtherExchangableH(at, i) {
  const mask = { v: 0 };
  let type;
  if (at[i].num_H && (type = getAtomChargeType(at, i, null, mask, 0))) {
    if ((type & ATT_ATOM_N) && (mask.v & ATBIT_NP_H)) return 1;
  }
  return 0;
}

/** bIsAtomTypeHard */
function bIsAtomTypeHard(at, endpoint, nType, nMask) {
  const mask = { v: 0 };
  return ((nType & getAtomChargeType(at, endpoint, null, mask, 0)) && (mask.v & nMask)) ? 1 : 0;
}
/** bIsHDonorAccAtomType */
function bIsHDonorAccAtomType(at, endpoint, sub) {
  if (bIsAtomTypeHard(at, endpoint, PR_HARD_TYP_H, PR_HARD_MSK_H)) {
    const a = at[endpoint];
    const nv = a.chem_bonds_valence + a.num_H - a.charge;
    if (nv !== 2 && nv !== 3) return -1;
    let edgeFlow = a.num_H;
    const edgeCap = nv - a.valence;
    edgeFlow = Math.min(edgeFlow, edgeCap);
    if (edgeCap) {
      if (edgeCap > edgeFlow) sub.v |= SALT_ACCEPTOR;
      if (edgeFlow) sub.v |= SALT_DONOR_H;
      return 4;
    }
  }
  return -1;
}
/** bIsNegAtomType */
function bIsNegAtomType(at, endpoint, sub) {
  let subType = 0;
  if (bIsAtomTypeHard(at, endpoint, PR_HARD_TYP_NEG, PR_HARD_MSK_NEG)) {
    const a = at[endpoint];
    const nv = a.chem_bonds_valence + a.num_H - a.charge;
    if (nv !== 2 && nv !== 3) return -1;
    let edgeFlow = a.charge === -1 ? 1 : 0;
    const edgeCap = nv - a.valence - a.num_H;
    edgeFlow = Math.min(edgeFlow, edgeCap);
    if (edgeCap) {
      if (edgeCap > edgeFlow) subType |= SALT_ACCEPTOR;
      if (edgeFlow) subType |= SALT_DONOR_Neg;
      if (subType) {
        sub.v |= subType;
        return 4;
      }
    }
  }
  return -1;
}
/** bIsHardRemHCandidate */
function bIsHardRemHCandidate(at, i, cSubType) {
  const sub = { v: 0 };
  const ret1 = bIsHDonorAccAtomType(at, i, sub);
  const ret2 = bIsNegAtomType(at, i, sub);
  const ret = Math.max(ret1, ret2);
  if (ret > 0 && sub.v) {
    cSubType.v |= sub.v;
    return ret;
  }
  return -1;
}

/** AddEndPoint */
function addEndPoint(ep, at, iat) {
  ep.nAtomNumber = iat;
  ep.nEquNumber = 0;
  ep.nGroupNumber = at[iat].endpoint;
  if (at[iat].endpoint) {
    ep.num.fill(0);
  } else {
    addAtom2num(ep.num, at, iat, 2);
    addAtom2DA(ep.num_DA, at, iat, 2);
  }
  return 0;
}

/** MarkSaltChargeGroups */
function markSaltChargeGroups(at, numAtoms, sgi, tgi, cgi, pBNS, pBD) {
  let nNumChanges = 0, nTotNumChanges = 0;
  if (sgi && sgi.s_candidate && sgi.max_num_candidates > 0) {
    const cand = sgi.s_candidate;
    let nNumCandidates = sgi.num_candidates;
    let nNumOtherCandidates = 0;
    let numTested = 0;
    let sSubtypeAll = 0;
    const EndPoint = [newEndPoint(), newEndPoint()];
    const sub = { v: 0 };
    let sType;
    if (nNumCandidates <= -1 || !tgi || !tgi.t_group) return 0;
    nNumCandidates = 0;
    for (let i = 0; i < numAtoms; i += 1) {
      if ((sType = getSaltChargeType(at, i, tgi, sub)) === 0
        || (sType = getOtherSaltChargeType(at, i, tgi, sub, 1)) === 1
        || (sType = getOtherSaltType(at, i, sub)) === 2) {
        if (nNumCandidates >= sgi.max_num_candidates) return BNS_VERT_EDGE_OVFL;
        cand[nNumCandidates].atnumber = i;
        cand[nNumCandidates].type = sType;
        cand[nNumCandidates].subtype = sub.v;
        cand[nNumCandidates].endpoint = at[i].endpoint;
        nNumCandidates += 1;
        nNumOtherCandidates += sType === 1 ? 1 : 0;
        sSubtypeAll |= sub.v;
      }
    }
    const cond1 = sSubtypeAll & SALT_ACCEPTOR;
    let cond2;
    if ((tgi.bTautFlags & TG_FLAG_ALLOW_NO_NEGTV_O) || (tgi.bTautFlagsDone & TG_FLAG_FOUND_SALT_CHARGES_DONE)
      || (tgi.tni.bNormalizationFlags & FLAG_FORCE_SALT_TAUT)) {
      cond2 = !(sSubtypeAll & (SALT_DONOR_Neg | SALT_DONOR_H));
    } else {
      cond2 = !(sSubtypeAll & SALT_DONOR_Neg) || nNumOtherCandidates === nNumCandidates;
    }
    let quick = false;
    if (nNumCandidates <= 1 || !cond1 || cond2) {
      sgi.num_candidates = -1;
      quick = true;
    } else if (!(sSubtypeAll & SALT_DONOR_Neg)) {
      tgi.bTautFlagsDone |= TG_FLAG_ALLOW_NO_NEGTV_O_DONE;
    }
    if (!quick) {
      do {
        nNumChanges = 0;
        for (let i1 = 0; i1 < nNumCandidates; i1 += 1) {
          const j1 = cand[i1].atnumber;
          for (let i2 = i1 + 1; i2 < nNumCandidates; i2 += 1) {
            const j2 = cand[i2].atnumber;
            if (at[j1].endpoint && at[j1].endpoint === at[j2].endpoint) continue;
            for (let j = 0; j < 2; j += 1) {
              const ii1 = j ? i2 : i1;
              const ii2 = j ? i1 : i2;
              const jj1 = j ? j2 : j1;
              const jj2 = j ? j1 : j2;
              if ((cand[ii1].subtype & (SALT_DONOR_Neg | SALT_DONOR_H)) && (cand[ii2].subtype & SALT_ACCEPTOR)) {
                let ret = bExistsAltPath(pBNS, pBD, null, at, numAtoms, jj2, jj1, ALT_PATH_MODE_4_SALT);
                numTested += 1;
                if (IS_BNS_ERROR(ret)) return ret;
                if (ret & 1) {
                  const nDelta = (ret & ~3) >> 2;
                  nNumChanges += ret & 2;
                  for (let i = 0; i < 2; i += 1) addEndPoint(EndPoint[i], at, i ? jj2 : jj1);
                  ret = registerEndPoints(tgi, EndPoint, 2, at, numAtoms, cgi, pBNS);
                  if (ret === -1) ret = BNS_PROGRAM_ERR;
                  if (ret < 0) return ret;
                  if (nDelta) return BNS_RADICAL_ERR;
                  nNumChanges += ret > 0 ? 1 : 0;
                  break;
                }
              }
            }
          }
        }
        nTotNumChanges += nNumChanges;
      } while (numTested && nNumChanges);
    }
    nTotNumChanges += nNumChanges;
    if (sgi.num_candidates === 0) sgi.num_candidates = numTested ? nNumCandidates : -1;
  }
  return nTotNumChanges;
}

/** MarkSaltChargeGroups2 */
function markSaltChargeGroups2(at, numAtoms, sgi, tgi, cgi, pBNS, pBD) {
  let nNumOtherChanges = 0, nTotNumChanges = 0;
  if (sgi && sgi.s_candidate && sgi.max_num_candidates > 0) {
    const cand = sgi.s_candidate;
    const nMax = sgi.max_num_candidates;
    let nNumCandidates = sgi.num_candidates;
    let nNumOtherCandidates = 0;
    let nNumLeftCandidates = 0;
    let nNumMarkedCandidates = 0;
    const bHard = tgi && (tgi.tni.bNormalizationFlags & FLAG_FORCE_SALT_TAUT);
    let sSubtypeAll = 0;
    let bTGroupHasNegativeChargesOnly = 1;
    const sub = { v: 0 };
    let sType, ret;
    if (nNumCandidates <= -2 || !tgi || !tgi.t_group) return 0;
    nNumCandidates = 0;
    for (let i = 0; i < numAtoms; i += 1) {
      if ((sType = getSaltChargeType(at, i, tgi, sub)) === 0
        || (sType = getOtherSaltChargeType(at, i, tgi, sub, 1)) === 1
        || (sType = getOtherSaltType(at, i, sub)) === 2
        || (bHard && (sType = bIsHardRemHCandidate(at, i, sub)) === 4)) {
        if (nNumCandidates >= nMax) return BNS_VERT_EDGE_OVFL;
        cand[nNumCandidates].atnumber = i;
        cand[nNumCandidates].type = sType;
        cand[nNumCandidates].subtype = sub.v;
        cand[nNumCandidates].endpoint = at[i].endpoint;
        nNumCandidates += 1;
        nNumOtherCandidates += sType === 1 ? 1 : 0;
        sSubtypeAll |= sub.v;
      }
    }
    if (nNumCandidates <= 1 || !(sSubtypeAll & SALT_ACCEPTOR)
      || (((tgi.bTautFlags & TG_FLAG_ALLOW_NO_NEGTV_O) || (tgi.bTautFlagsDone & TG_FLAG_FOUND_SALT_CHARGES_DONE)
        || (tgi.tni.bNormalizationFlags & FLAG_FORCE_SALT_TAUT))
        ? !(sSubtypeAll & SALT_DONOR)
        : (!(sSubtypeAll & SALT_DONOR_Neg) || nNumOtherCandidates === nNumCandidates))) {
      sgi.num_candidates = 0;
      return 0;
    }
    if (!(sSubtypeAll & SALT_DONOR_Neg)) tgi.bTautFlagsDone |= TG_FLAG_ALLOW_NO_NEGTV_O_DONE;
    for (let i = 0; i < nNumCandidates; i += 1) {
      // the library reads one past the last candidate here
      if (nNumCandidates < nMax && cand[nNumCandidates].type === 2) {
        cand[i].type -= DISABLE_CANDIDATE;
        nNumLeftCandidates += 1;
        continue;
      }
      if (cand[i].endpoint) {
        for (let j = i - 1; j >= 0; j -= 1) {
          if (cand[i].endpoint === cand[j].endpoint) {
            cand[i].type -= DISABLE_CANDIDATE;
            nNumLeftCandidates += 1;
            break;
          }
        }
      }
    }
    nNumLeftCandidates = nNumCandidates - nNumLeftCandidates;
    sgi.num_candidates = 0;
    const sorted = cand.slice(0, nNumCandidates).map((c) => ({ ...c })).sort((s1, s2) => {
      if (s1.type >= 0 && s2.type < 0) return -1;
      if (s1.type < 0 && s2.type >= 0) return 1;
      if (s1.endpoint && !s2.endpoint) return -1;
      if (!s1.endpoint && s2.endpoint) return 1;
      if (s1.endpoint && s2.endpoint && s1.endpoint !== s2.endpoint) return s1.endpoint - s2.endpoint;
      return s1.atnumber - s2.atnumber;
    });
    for (let i = 0; i < nNumCandidates; i += 1) Object.assign(cand[i], sorted[i]);
    if (!nNumLeftCandidates) return finishSalt2(nNumOtherChanges, nTotNumChanges);
    const cPair = new Array(nNumLeftCandidates * nNumLeftCandidates).fill(0);
    const cP = (a, b) => a + b * nNumLeftCandidates;
    let nDonorPairs = 0, nAcceptorPairs = 0;
    let found = null;
    for (let i = 0; i < nNumLeftCandidates && !found; i += 1) {
      let nCurDonorPairs = 0, nCurAcceptorPairs = 0;
      for (let j = 0; j <= i && !found; j += 1) {
        if (i === j && !cand[i].endpoint) continue;
        if ((cand[i].subtype & SALT_ACCEPTOR) && (cand[j].subtype & SALT_ACCEPTOR)
          && (ret = bExistsAltPath(pBNS, pBD, null, at, numAtoms, cand[i].atnumber, cand[j].atnumber, ALT_PATH_MODE_ADD2H_TST))) {
          if (IS_BNS_ERROR(ret)) return ret;
          if (ret & 1) {
            if ((ret & ~3) >> 2) return BNS_RADICAL_ERR;
            cPair[cP(i, j)] |= ACCEPTOR_PAIR;
          }
        }
        if ((cand[i].subtype & SALT_DONOR) && (cand[j].subtype & SALT_DONOR)
          && (ret = bExistsAltPath(pBNS, pBD, null, at, numAtoms, cand[i].atnumber, cand[j].atnumber, ALT_PATH_MODE_REM2H_TST))) {
          if (IS_BNS_ERROR(ret)) return ret;
          if (ret & 1) {
            if ((ret & ~3) >> 2) return BNS_RADICAL_ERR;
            cPair[cP(i, j)] |= DONOR_PAIR;
          }
        }
        if (cPair[cP(i, j)] & ACCEPTOR_PAIR) {
          nCurAcceptorPairs += 1;
          if (nDonorPairs) {
            for (let i1 = 0; i1 < i && !found; i1 += 1) {
              for (let j1 = 0; j1 <= i1; j1 += 1) {
                if (j1 !== j && i1 !== j && (cPair[cP(i1, j1)] & DONOR_PAIR)) { found = [i, j]; break; }
              }
            }
          }
        }
        if (!found && (cPair[cP(i, j)] & DONOR_PAIR)) {
          nCurDonorPairs += 1;
          if (nAcceptorPairs) {
            for (let i1 = 0; i1 < i && !found; i1 += 1) {
              for (let j1 = 0; j1 <= i1; j1 += 1) {
                if (j1 !== j && i1 !== j && (cPair[cP(i1, j1)] & ACCEPTOR_PAIR)) { found = [i, j]; break; }
              }
            }
          }
        }
      }
      if (!found) {
        nDonorPairs += nCurDonorPairs;
        nAcceptorPairs += nCurAcceptorPairs;
      }
    }
    if (!found) return finishSalt2(nNumOtherChanges, nTotNumChanges);
    // bFound2Pairs
    let [i1, j1] = found;
    nNumMarkedCandidates = 0;
    for (let i = 0; i < nNumLeftCandidates; i += 1) {
      for (let j = 0; j <= i; j += 1) {
        const bAlreadyTested = (i < i1 || (i === i1 && j <= j1));
        if ((bAlreadyTested && (cPair[cP(i, j)] & ACCEPTOR_PAIR)) || !bAlreadyTested) {
          if ((cand[i].subtype & SALT_ACCEPTOR) && (cand[j].subtype & SALT_ACCEPTOR)
            && (ret = bExistsAltPath(pBNS, pBD, null, at, numAtoms, cand[i].atnumber, cand[j].atnumber, ALT_PATH_MODE_ADD2H_CHG))) {
            if (IS_BNS_ERROR(ret)) return ret;
            if (ret & 1) {
              if ((ret & ~3) >> 2) return BNS_RADICAL_ERR;
              cPair[cP(i, j)] |= ACCEPTOR_PAIR;
              for (const k of [i, j]) {
                if (!(cand[k].subtype & SALT_SELECTED)) {
                  cand[k].subtype |= SALT_SELECTED;
                  nNumMarkedCandidates += 1;
                  if (!cand[k].endpoint && cand[k].type) nNumOtherChanges += 1;
                }
              }
            }
          }
        }
        if ((bAlreadyTested && (cPair[cP(i, j)] & DONOR_PAIR)) || !bAlreadyTested) {
          if ((cand[i].subtype & SALT_DONOR) && (cand[j].subtype & SALT_DONOR)
            && (ret = bExistsAltPath(pBNS, pBD, null, at, numAtoms, cand[i].atnumber, cand[j].atnumber, ALT_PATH_MODE_REM2H_CHG))) {
            if (IS_BNS_ERROR(ret)) return ret;
            if (ret & 1) {
              if ((ret & ~3) >> 2) return BNS_RADICAL_ERR;
              cPair[cP(i, j)] |= DONOR_PAIR;
              for (const k of [i, j]) {
                if (!(cand[k].subtype & SALT_SELECTED)) {
                  cand[k].subtype |= SALT_SELECTED;
                  nNumMarkedCandidates += 1;
                  if (!cand[k].endpoint && cand[k].type) nNumOtherChanges += 1;
                }
              }
            }
          }
        }
      }
    }
    if (nNumMarkedCandidates) {
      const EndPoint = [];
      for (let i = 0; i < nNumMarkedCandidates; i += 1) EndPoint.push(newEndPoint());
      let j = 0;
      for (let i = 0; i < nNumLeftCandidates; i += 1) {
        if (cand[i].subtype & SALT_SELECTED) {
          cand[i].subtype ^= SALT_SELECTED;
          if (j < nNumMarkedCandidates) {
            i1 = cand[i].atnumber;
            addEndPoint(EndPoint[j], at, i1);
          }
          j += 1;
        }
      }
      if (j !== nNumMarkedCandidates) return finishSalt2(nNumOtherChanges, BNS_PROGRAM_ERR);
      ret = registerEndPoints(tgi, EndPoint, nNumMarkedCandidates, at, numAtoms, cgi, pBNS);
      if (ret === -1) ret = BNS_PROGRAM_ERR;
      if (ret < 0) return finishSalt2(nNumOtherChanges, ret);
      nTotNumChanges += ret > 0 ? 1 : 0;
      for (let i = nNumLeftCandidates; i < nNumCandidates; i += 1) {
        cand[i].type += DISABLE_CANDIDATE;
        const jj = cand[i].atnumber;
        if (at[jj].endpoint === at[i1].endpoint && !cand[i].endpoint && cand[i].type) nNumOtherChanges += 1;
      }
      bTGroupHasNegativeChargesOnly = 0;
      for (let i = 0; i < tgi.num_t_groups; i += 1) {
        if (tgi.t_group[i].nGroupNumber === at[i1].endpoint && tgi.t_group[i].num[0] === tgi.t_group[i].num[1]) {
          bTGroupHasNegativeChargesOnly = 1;
          break;
        }
      }
    }
    nTotNumChanges = nTotNumChanges > 0 ? 1 : 0;
    if (nTotNumChanges && bTGroupHasNegativeChargesOnly) nTotNumChanges = 2;
  }
  return finishSalt2(nNumOtherChanges, nTotNumChanges);
}
function finishSalt2(nNumOtherChanges, nTotNumChanges) {
  if (nNumOtherChanges && nTotNumChanges === 1) return 5;
  return nTotNumChanges;
}

/** MergeSaltTautGroups */
function mergeSaltTautGroups(at, numAtoms, sgi, tgi, cgi, pBNS) {
  if (!sgi || !sgi.s_candidate || !tgi || !tgi.t_group || !cgi) return 0;
  let nMinNumEndpoints = 0;
  const nMax = sgi.max_num_candidates;
  let nCurTGroupNumber = MAX_ATOMS;
  let sSubtypeAll = 0;
  const cand = sgi.s_candidate;
  let nNumCandidates = 0;
  const sub = { v: 0 };
  let sType;
  for (let i = 0; i < numAtoms; i += 1) {
    sub.v = 0;
    if ((sType = getSaltChargeType(at, i, tgi, sub)) === 0
      || (sType = getOtherSaltChargeType(at, i, tgi, sub, 1)) === 1
      || (sType = getOtherSaltType(at, i, sub)) === 2
      || (bHasAcidicHydrogen(at, i) && ((sType = 3), (sub.v = SALT_p_DONOR)))
      || (bHasAcidicMinus(at, i) && ((sType = 3), (sub.v = SALT_p_ACCEPTOR)))) {
      if (nNumCandidates >= nMax) return BNS_VERT_EDGE_OVFL;
      if (!at[i].endpoint && bDoNotMergeNonTautAtom(at, i)) continue;
      if (!(sub.v & SALT_DONOR_ALL) || ((sub.v & SALT_ACCEPTOR) && !at[i].endpoint)) continue;
      cand[nNumCandidates].atnumber = i;
      cand[nNumCandidates].type = sType;
      cand[nNumCandidates].subtype = sub.v;
      cand[nNumCandidates].endpoint = at[i].endpoint;
      nNumCandidates += 1;
      sSubtypeAll |= sub.v;
    }
  }
  if ((tgi.bTautFlags & TG_FLAG_ALLOW_NO_NEGTV_O) || (tgi.bTautFlagsDone & TG_FLAG_FOUND_SALT_CHARGES_DONE)
    || (tgi.tni.bNormalizationFlags & FLAG_FORCE_SALT_TAUT)) {
    if (nNumCandidates <= 1 || ((!(sSubtypeAll & SALT_DONOR_Neg2) || !(sSubtypeAll & SALT_DONOR_H2)) && !tgi.num_t_groups)) {
      sgi.num_candidates = -1;
      return 0;
    }
  } else if (nNumCandidates <= 1 || !(sSubtypeAll & SALT_DONOR_Neg2) || !(sSubtypeAll & SALT_DONOR_H2)) {
    sgi.num_candidates = -1;
    return 0;
  }
  if (!(sSubtypeAll & SALT_DONOR_Neg2)) tgi.bTautFlagsDone |= TG_FLAG_ALLOW_NO_NEGTV_O_DONE;
  sgi.num_candidates = nNumCandidates;
  for (let i = 0; i < sgi.num_candidates; i += 1) {
    const iat = cand[i].atnumber;
    if ((cand[i].subtype & SALT_ACCEPTOR) && !at[iat].endpoint) continue;
    sSubtypeAll |= cand[i].subtype;
    if (at[iat].endpoint !== nCurTGroupNumber || !at[iat].endpoint) nMinNumEndpoints += 1;
    nCurTGroupNumber = at[iat].endpoint;
  }
  if (nMinNumEndpoints <= 1) return 0;
  const EndPoint = [];
  for (let i = 0; i < nMinNumEndpoints; i += 1) EndPoint.push(newEndPoint());
  nCurTGroupNumber = MAX_ATOMS;
  let j = 0;
  for (let i = 0; i < sgi.num_candidates; i += 1) {
    const iat = cand[i].atnumber;
    if (cand[i].subtype === SALT_ACCEPTOR && !at[iat].endpoint) continue;
    if (at[iat].endpoint !== nCurTGroupNumber || !at[iat].endpoint) {
      addEndPoint(EndPoint[j], at, iat);
      j += 1;
    }
    nCurTGroupNumber = at[iat].endpoint;
  }
  let ret = registerEndPoints(tgi, EndPoint, j, at, numAtoms, cgi, pBNS);
  if (ret === -1) ret = BNS_PROGRAM_ERR;
  return ret;
}

/** MakeIsotopicHGroup */
function makeIsotopicHGroup(at, numAtoms, sgi, tgi) {
  if (!sgi || !sgi.s_candidate || !tgi || !tgi.t_group) return 0;
  const nMax = sgi.max_num_candidates;
  tgi.num_iso_H = [0, 0, 0];
  const cand = sgi.s_candidate;
  let nNumCandidates = 0, nNumNonTautCandidates = 0;
  const sub = { v: 0 };
  let sType;
  for (let i = 0; i < numAtoms; i += 1) {
    sub.v = 0;
    sType = 0;
    let bHasH;
    if (at[i].endpoint) {
      let tg = tgi.tGroupNumber[at[i].endpoint];
      if (tg && at[i].endpoint === tgi.t_group[tg -= 1].nGroupNumber) bHasH = tgi.t_group[tg].num[0] - tgi.t_group[tg].num[1];
      else return BNS_PROGRAM_ERR;
    } else {
      bHasH = at[i].num_H;
    }
    if ((bHasH && at[i].endpoint)
      || (bHasH && ((sType = getSaltChargeType(at, i, tgi, sub)) === 0
        || (sType = getOtherSaltChargeType(at, i, tgi, sub, 1)) === 1
        || (sType = getOtherSaltType(at, i, sub)) === 2
        || (bHasAcidicHydrogen(at, i) && ((sType = 3), (sub.v = SALT_p_DONOR)))
        || (bHasAcidicMinus(at, i) && ((sType = 3), (sub.v = SALT_p_ACCEPTOR)))
        || (bHasOtherExchangableH(at, i) && ((sType = 3), (sub.v = SALT_DONOR_H)))))) {
      if (nNumCandidates >= nMax) return BNS_VERT_EDGE_OVFL;
      cand[nNumCandidates].atnumber = i;
      cand[nNumCandidates].type = sType;
      cand[nNumCandidates].subtype = sub.v;
      cand[nNumCandidates].endpoint = at[i].endpoint;
      nNumCandidates += 1;
      nNumNonTautCandidates += !at[i].endpoint ? 1 : 0;
    }
  }
  if (nNumCandidates > 0) {
    tgi.nIsotopicEndpointAtomNumber = new Array(nNumNonTautCandidates + 1).fill(0);
    tgi.nIsotopicEndpointAtomNumber[0] = nNumNonTautCandidates;
    for (let i = 0, n = 1; i < nNumCandidates; i += 1) {
      const k = cand[i].atnumber;
      if (!at[k].endpoint) tgi.nIsotopicEndpointAtomNumber[n++] = k;
      for (let j = 0; j < NUM_H_ISOTOPES; j += 1) tgi.num_iso_H[j] += at[k].num_iso_H[j];
      at[k].cFlags |= AT_FLAG_ISO_H_POINT;
    }
    tgi.nNumIsotopicEndpoints = nNumNonTautCandidates + 1;
  }
  return nNumCandidates;
}

// ---------------------------------------------------------------------------
// ichi_bns.c mark_alt_bonds_and_taut_groups, ichitaut.c CountTautomerGroups,
// and the per-component path of Create_INChI
// ---------------------------------------------------------------------------

const MAX_ATOMS = 32766;

/** mark_alt_bonds_and_taut_groups (tautomeric pass: t_group_info given) */
function markAltBondsAndTautGroups(at, numAtoms, tgi) {
  let bError = 0, nChanges = 0, ret;
  let bChangeFlow = BNS_EF_CHNG_RSTR | BNS_EF_ALTR_BONDS;
  const fcd = newFcdArray();
  const cgi = { c_group: null, num_c_groups: 0, max_num_c_groups: 0, c_candidate: null, max_num_candidates: 0, num_candidates: 0 };
  const sgi = { s_candidate: null, max_num_candidates: 0, num_candidates: 0, num_other_candidates: 0, num_p_only_candidates: 0 };
  const pbTautFlags = { get v() { return tgi.bTautFlags; }, set v(x) { tgi.bTautFlags = x; } };
  const pbTautFlagsDone = { get v() { return tgi.bTautFlagsDone; }, set v(x) { tgi.bTautFlagsDone = x; } };
  const nAtTypeTotals = new Array(ATTOT_ARRAY_LEN).fill(0);
  const pAATG = { nAllocLen: 0, nNumFound: 0, nNumMainAdj2Tgroup: 0, nNumOthersAdj2Tgroup: 0, nEndPoint: null, nMarkedAtom: null, nAtTypeTotals: null, t_group_info: null };
  for (let i = 0; i < numAtoms; i += 1) {
    if (at[i].radical === RADICAL_DOUBLET && at[i].valence === 2
      && at[i].bond_type[0] === BOND_ALTERN && at[i].bond_type[1] === BOND_ALTERN) {
      throw new Error("inchi-norm: aromatic radicals (FIX_AROM_RADICAL) are not ported");
    }
  }
  if ((pbTautFlags.v & TG_FLAG_MOVE_POS_CHARGES) && numAtoms > 1) {
    const n = Math.trunc(numAtoms / 2);
    cgi.c_group = [];
    for (let i = 0; i < n; i += 1) cgi.c_group.push(newCGroup());
    cgi.c_candidate = [];
    for (let i = 0; i < numAtoms; i += 1) cgi.c_candidate.push({ atnumber: 0, type: 0, subtype: 0 });
    cgi.max_num_c_groups = n;
    cgi.max_num_candidates = numAtoms;
  }
  if (pbTautFlags.v & TG_FLAG_TEST_TAUT__SALTS) {
    sgi.s_candidate = [];
    for (let i = 0; i < numAtoms; i += 1) sgi.s_candidate.push(newSCandidate());
    sgi.max_num_candidates = numAtoms;
  }
  tgi.tGroupNumber = new Array(2 * numAtoms + 1).fill(0);
  const numRemovedExplicitH = tgi.tni.nNumRemovedExplicitH;
  tgi.tni = newTni();
  tgi.tni.nNumRemovedExplicitH = numRemovedExplicitH;

  const pBNS = allocateAndInitBnStruct(at, numAtoms, BNS_ADD_ATOMS, BNS_ADD_EDGES, BN_MAX_ALTP);
  const pBD = allocateAndInitBnData(pBNS.max_vertices);
  pBNS.pbTautFlags = pbTautFlags;
  pBNS.pbTautFlagsDone = pbTautFlagsDone;
  setForbiddenEdges(pBNS, at, numAtoms, BNS_EDGE_FORBIDDEN_MASK);
  ret = bnsAdjustFlowBondsRad(pBNS, pBD, at, numAtoms);
  if (IS_BNS_ERROR(ret)) throw new Error(`inchi-norm: BNS error ${ret}`);
  pBNS.tot_st_flow += 2 * ret;
  if (pBNS.tot_st_cap > pBNS.tot_st_flow) bChangeFlow |= BNS_EF_SET_NOSTEREO;

  if ((pbTautFlags.v & TG_FLAG_VARIABLE_PROTONS) && tgi && markAtType(at, numAtoms, nAtTypeTotals) && nAtTypeTotals[ATTOT_NUM_CHARGES]) {
    pAATG.nAtTypeTotals = nAtTypeTotals;
    pAATG.t_group_info = tgi;
    ret = removeNPProtonsAndAcidCharges(at, numAtoms, pAATG, pBNS, pBD);
    if (IS_BNS_ERROR(ret)) throw new Error(`inchi-norm: BNS error ${ret}`);
    if (tgi.tni.bNormalizationFlags) setInitCapFlowToCurrent(pBNS);
  }
  if (pbTautFlags.v & TG_FLAG_MOVE_POS_CHARGES) {
    do {
      ret = markChargeGroups(at, numAtoms, cgi, tgi, pBNS, pBD);
      if (IS_BNS_ERROR(ret)) throw new Error(`inchi-norm: BNS error ${ret}`);
      if (ret) {
        nChanges += ret;
        const ret2 = addCGroups2BnStruct(pBNS, at, numAtoms, cgi);
        if (IS_BNS_ERROR(ret2)) throw new Error(`inchi-norm: BNS error ${ret2}`);
        pbTautFlagsDone.v |= TG_FLAG_MOVE_POS_CHARGES_DONE;
      }
    } while (ret > 0);
    if (pBNS.tot_st_cap > pBNS.tot_st_flow) {
      ret = bnsAdjustFlowBondsRad(pBNS, pBD, at, numAtoms);
      if (IS_BNS_ERROR(ret)) throw new Error(`inchi-norm: BNS error ${ret}`);
      if (ret > 0) throw new Error("inchi-norm: BNS_RADICAL_ERR");
    }
  }
  ret = bnsTestAndMarkAltBonds(pBNS, pBD, at, numAtoms, fcd, bChangeFlow, 0);
  if (IS_BNS_ERROR(ret)) throw new Error(`inchi-norm: BNS error ${ret}`);

  let saltPass = 0, saltStep = 0, saltFound = 0;
  do {
    nChanges = 0;
    let tautFound;
    do {
      for (tautFound = 0; (ret = markTautomerGroups(at, numAtoms, tgi, cgi, pBNS, pBD)) > 0; tautFound += 1);
      if (ret < 0) bError = ret;
      if (tautFound && !saltPass) pbTautFlagsDone.v |= TG_FLAG_TEST_TAUT__ATOMS_DONE;
      if (tautFound || saltFound) {
        ret = reInitBnStructAddGroups(pBNS, at, numAtoms, tgi, cgi);
        if (IS_BNS_ERROR(ret)) throw new Error(`inchi-norm: BNS error ${ret}`);
        if (pBNS.tot_st_cap > pBNS.tot_st_flow) {
          ret = bnsAdjustFlowBondsRad(pBNS, pBD, at, numAtoms);
          if (IS_BNS_ERROR(ret)) throw new Error(`inchi-norm: BNS error ${ret}`);
          if (ret > 0) throw new Error("inchi-norm: BNS_RADICAL_ERR");
        }
        if (pbTautFlags.v & TG_FLAG_MOVE_POS_CHARGES) {
          do {
            ret = markChargeGroups(at, numAtoms, cgi, tgi, pBNS, pBD);
            if (IS_BNS_ERROR(ret)) throw new Error(`inchi-norm: BNS error ${ret}`);
            nChanges += ret;
            if (ret > 0) {
              const ret2 = reInitBnStructAddGroups(pBNS, at, numAtoms, tgi, cgi);
              if (IS_BNS_ERROR(ret2)) throw new Error(`inchi-norm: BNS error ${ret2}`);
              pbTautFlagsDone.v |= TG_FLAG_MOVE_POS_CHARGES_DONE;
            }
          } while (ret > 0);
        }
        ret = bnsTestAndMarkAltBonds(pBNS, pBD, at, numAtoms, fcd, bChangeFlow, 0);
        if (IS_BNS_ERROR(ret)) throw new Error(`inchi-norm: BNS error ${ret}`);
        nChanges += ret;
      }
      saltFound = 0;
    } while (tautFound && !bError);
    if (bError) break;
    if (pbTautFlags.v & TG_FLAG_TEST_TAUT__SALTS) {
      if (pbTautFlags.v & TG_FLAG_TEST_TAUT2_SALTS) {
        if (!nChanges && saltPass && saltStep) break;
        if (!saltStep) {
          saltFound = markSaltChargeGroups(at, numAtoms, sgi, tgi, cgi, pBNS, pBD);
          if (saltFound < 0) { bError = saltFound; break; }
          if (saltFound > 0) pbTautFlagsDone.v |= TG_FLAG_TEST_TAUT__SALTS_DONE;
          saltStep = !saltFound ? 1 : 0;
        }
        if (saltStep) {
          saltFound = markSaltChargeGroups2(at, numAtoms, sgi, tgi, cgi, pBNS, pBD);
          if (saltFound < 0) { bError = saltFound; break; }
          if (saltFound === 1 || saltFound === 5) {
            pbTautFlagsDone.v |= TG_FLAG_TEST_TAUT2_SALTS_DONE;
            if (saltFound === 5) pbTautFlagsDone.v |= TG_FLAG_TEST_TAUT3_SALTS_DONE;
          }
        }
        saltPass += 1;
      } else {
        if (!nChanges && saltPass) break;
        saltFound = markSaltChargeGroups(at, numAtoms, sgi, tgi, cgi, pBNS, pBD);
        if (saltFound < 0) { bError = saltFound; break; }
        if (saltFound > 0) pbTautFlagsDone.v |= TG_FLAG_TEST_TAUT__SALTS_DONE;
        saltPass += 1;
      }
    }
  } while (saltFound && !bError);
  if (pbTautFlags.v & TG_FLAG_MERGE_TAUT_SALTS) {
    if (!bError && sgi) {
      ret = mergeSaltTautGroups(at, numAtoms, sgi, tgi, cgi, pBNS);
      if (ret < 0) bError = ret;
      else if (ret > 0) pbTautFlagsDone.v |= TG_FLAG_MERGE_TAUT_SALTS_DONE;
    }
  }
  if (!bError && tgi && (tgi.bTautFlags & TG_FLAG_VARIABLE_PROTONS)
    && (tgi.bTautFlagsDone & (TG_FLAG_FOUND_ISOTOPIC_ATOM_DONE | TG_FLAG_FOUND_ISOTOPIC_H_DONE))) {
    ret = makeIsotopicHGroup(at, numAtoms, sgi, tgi);
    if (ret < 0) bError = ret;
  }
  if (bError) throw new Error(`inchi-norm: normalisation error ${bError}`);
  removeAltBondMarks(at, numAtoms);
  ret = reInitBnStructForAltBns(pBNS, at, numAtoms);
  if (IS_BNS_ERROR(ret)) throw new Error(`inchi-norm: BNS error ${ret}`);
  markRingSystemsAltBns(pBNS);
  markNonStereoAltBns(pBNS, at, numAtoms);
  tgi.tGroupNumber = null;
  if (numAtoms === 1 && at[0].at_type === ATT_PROTON && !tgi.tni.nNumRemovedExplicitH) {
    tgi.tni.nNumRemovedProtons = 1;
    tgi.tni.bNormalizationFlags |= FLAG_PROTON_SINGLE_REMOVED;
    if (at[0].iso_atw_diff && at[0].iso_atw_diff <= NUM_H_ISOTOPES) tgi.tni.nNumRemovedProtonsIsotopic[at[0].iso_atw_diff - 1] += 1;
  }
  return numAtoms;
}

/** SetForbiddenEdges (with fix_special_bonds) */
function setForbiddenEdges(pBNS, at, numAtoms, forbiddenMask) {
  pBNS.edge_forbidden_mask |= forbiddenMask;
  let numFound = 0;
  for (let i = 0; i < numAtoms; i += 1) {
    const a = at[i];
    const isC = a.el_number === EL_NUMBER_C && a.valence === 3 && a.chem_bonds_valence === 4;
    const isN = !isC && a.el_number === EL_NUMBER_N && a.valence === 3 && (a.chem_bonds_valence === 4 || a.chem_bonds_valence === 5);
    if (!isC && !isN) continue;
    let numO = 0, bondToOVal = 0, pos = -1, val = -1;
    for (let j = 0; j < a.valence; j += 1) {
      const n = at[a.neighbor[j]];
      if (n.el_number === EL_NUMBER_O && n.valence === 1) {
        numO += 1;
        bondToOVal += a.bond_type[j] & BOND_TYPE_MASK;
      } else {
        pos = j;
        val = a.bond_type[j] & BOND_TYPE_MASK;
      }
    }
    if (numO === 2 && (bondToOVal === 3 || (isN && bondToOVal === 4)) && val === 1) {
      pBNS.edge[IE(pBNS, i, pos)].forbidden |= forbiddenMask;
      numFound += 1;
    }
  }
  numFound += fixSpecialBonds(pBNS, at, numAtoms, forbiddenMask);
  return numFound;
}

/** fix_special_bonds */
function fixSpecialBonds(pBNS, at, numAtoms, mask) {
  let numChanges = 0;
  pBNS.edge_forbidden_mask |= mask;
  const forbid = (v, k) => { pBNS.edge[IE(pBNS, v, k)].forbidden |= mask; };
  for (let i = 0; i < numAtoms; i += 1) {
    const a = at[i];
    const numH = NUMH(at, i);
    const ev = getElValence(a.el_number, 0, 0);
    if (!a.charge && !a.radical && a.chem_bonds_valence + numH - ev >= 2 && numOfH(at, i) === 0
      && nNoMetalBondsValence(at, i) + numH - ev === 2 && ionElGroup(a.el_number) === EL_NUMBER_N) {
      if (nNoMetalNumBonds(at, i) === 2) {
        let i1, i2, n1;
        if ((i1 = nNoMetalNeighIndex(at, i)) < 0 || (i2 = nNoMetalOtherNeighIndex(at, i, n1 = a.neighbor[i1])) < 0) continue;
        const n2 = a.neighbor[i2];
        forbid(i, i1);
        forbid(i, i2);
        numChanges += 1;
        let n3;
        if ((a.bond_type[i1] & BOND_TYPE_MASK) === BOND_TYPE_DOUBLE) n3 = n1; else n3 = n2;
        let k;
        if (NUMH(at, n3) === 0 && nNoMetalNumBonds(at, n3) === 2 && nNoMetalBondsValence(at, n3) === 3
          && ionElGroup(at[n3].el_number) === EL_NUMBER_N && (k = nNoMetalOtherNeighIndex(at, n3, i)) >= 0) {
          forbid(n3, k);
          numChanges += 1;
        }
      } else if (nNoMetalNumBonds(at, i) === 3) {
        const j = [0, 0, 0], m = [0, 0, 0];
        if ((j[0] = nNoMetalNeighIndex(at, i)) >= 0
          && (j[1] = nNoMetalOtherNeighIndex(at, i, m[0] = a.neighbor[j[0]])) >= 0
          && (j[2] = nNoMetalOtherNeighIndex2(at, i, m[0], m[1] = a.neighbor[j[1]])) >= 0) {
          m[2] = a.neighbor[j[2]];
          let numO = 0, numN = 0, kO = 0, kN = 0;
          for (let k = 0; k < 3; k += 1) {
            const n1 = m[k];
            if (ionElGroup(at[n1].el_number) === EL_NUMBER_N) { kN = k; numN += 1; }
            else if (ionElGroup(at[n1].el_number) === EL_NUMBER_O && nNoMetalNumBonds(at, n1) === 1) { kO = k; numO += 1; }
          }
          let numOther = 0;
          let n1, i1;
          if (numO === 1 && at[n1 = m[kO]].charge === 0 && at[n1].radical === 0
            && (a.bond_type[i1 = j[kO]] & BOND_TYPE_MASK) === BOND_TYPE_DOUBLE) {
            forbid(i, i1);
            numChanges += 1;
            numOther += 1;
          }
          if (!numOther && numO <= 1 && numN === 1 && at[n1 = m[kN]].charge === 0 && at[n1].radical === 0
            && (a.bond_type[i1 = j[kN]] & BOND_TYPE_MASK) === BOND_TYPE_DOUBLE) {
            forbid(i, i1);
            numChanges += 1;
          }
        }
      } else if (nNoMetalNumBonds(at, i) === 4) {
        let numN = 0, n2 = 0, i2 = 0, n1;
        for (let i1 = 0; i1 < a.valence; i1 += 1) {
          if ((a.bond_type[i1] & BOND_TYPE_MASK) === BOND_TYPE_DOUBLE && !isElAMetal(at[n1 = a.neighbor[i1]].el_number)
            && ionElGroup(at[n1].el_number) === EL_NUMBER_N) { numN += 1; n2 = n1; i2 = i1; }
        }
        let i3;
        if (numN === 1 && NUMH(at, n2) === 0 && nNoMetalNumBonds(at, n2) === 2 && nNoMetalBondsValence(at, n2) === 3
          && (i3 = nNoMetalOtherNeighIndex(at, n2, i)) >= 0 && (at[n2].bond_type[i3] & BOND_TYPE_MASK) === BOND_TYPE_SINGLE) {
          forbid(n2, i3);
          numChanges += 1;
          forbid(i, i2);
          numChanges += 1;
        }
      }
    } else if (!a.charge && !a.radical && a.chem_bonds_valence + numH - ev >= 2 && numOfH(at, i) === 0
      && nNoMetalBondsValence(at, i) + numH - ev === 2 && a.el_number !== EL_NUMBER_O
      && ionElGroup(a.el_number) === EL_NUMBER_O && nNoMetalNumBonds(at, i) === 3) {
      let numN = 0, numOH = 0, numOM = 0, numO = 0, numOther = 0;
      let n2 = 0, i2 = 0, i4 = 0;
      for (let i1 = 0; i1 < a.valence; i1 += 1) {
        const n1 = a.neighbor[i1];
        if (isElAMetal(at[n1].el_number)) continue;
        const bt = a.bond_type[i1] & BOND_TYPE_MASK;
        if (bt === BOND_TYPE_DOUBLE) {
          numN += 1; n2 = n1; i2 = i1;
          if (ionElGroup(at[n1].el_number) === EL_NUMBER_O) numO += 1;
        } else if (bt === BOND_TYPE_SINGLE && nNoMetalNumBonds(at, n1) === 1 && nNoMetalBondsValence(at, n1) === 1
          && ionElGroup(at[n1].el_number) === EL_NUMBER_O) {
          if (at[n1].charge === 0) numOH += 1;
          else numOM += 1;
        } else {
          numOther += 1;
          i4 = i1;
        }
      }
      if (numN === 1 && numO === 1 && numOH + numOM === 1) {
        if (numOther === 1) { forbid(i, i4); numChanges += 1; }
      } else if (numN === 1 && !numOH && !numOM) {
        let bFound = 0, bDoNotFixAnyBond = 0, n3 = 0;
        if (ionElGroup(at[n2].el_number) === EL_NUMBER_N) {
          const el = at[n2].el_number;
          for (let i1 = 0; i1 < a.valence; i1 += 1) {
            const n1 = a.neighbor[i1];
            const bt = a.bond_type[i1] & BOND_TYPE_MASK;
            if (bt === BOND_TYPE_SINGLE && (NUMH(at, n1) || at[n1].charge === -1) && el === at[n1].el_number) { n3 = n1; bFound += 1; }
          }
        }
        for (let i1 = 0; i1 < a.valence; i1 += 1) {
          if (i1 !== i2) {
            const n1 = a.neighbor[i1];
            if (at[n2].el_number === at[n1].el_number && at[n2].nRingSystem === at[n1].nRingSystem) bDoNotFixAnyBond += 1;
          }
        }
        let i4b;
        if (bDoNotFixAnyBond) {
          // nothing
        } else if (bFound) {
          if (bFound === 1 && (i4b = nNoMetalOtherNeighIndex2(at, i, n2, n3)) >= 0) { forbid(i, i4b); numChanges += 1; }
        } else {
          forbid(i, i2);
          numChanges += 1;
        }
      }
    } else if (!a.charge && !a.radical && a.chem_bonds_valence + numH - ev >= 4 && numOfH(at, i) === 0
      && nNoMetalBondsValence(at, i) + numH - ev === 4 && a.el_number !== EL_NUMBER_O
      && ionElGroup(a.el_number) === EL_NUMBER_O && nNoMetalNumBonds(at, i) === 4) {
      numChanges += fixSOxide(at, i, 2, forbid);
    } else if (!a.charge && !a.radical && a.chem_bonds_valence + numH - ev >= 6 && numOfH(at, i) === 0
      && nNoMetalBondsValence(at, i) + numH - ev === 6 && a.el_number !== EL_NUMBER_O
      && ionElGroup(a.el_number) === EL_NUMBER_O && nNoMetalNumBonds(at, i) === 5) {
      numChanges += fixSOxide(at, i, 3, forbid);
    }
  }
  return numChanges;
}

/** the S(VI) / S(VIII) branches of fix_special_bonds */
function fixSOxide(at, i, wantO, forbid) {
  const a = at[i];
  let numN = 0, numOH = 0, numOM = 0, numO = 0, numX = 0, numOther = 0, changes = 0;
  const iN = [];
  for (let i1 = 0; i1 < a.valence; i1 += 1) {
    const n1 = a.neighbor[i1];
    if (isElAMetal(at[n1].el_number)) continue;
    const bt = a.bond_type[i1] & BOND_TYPE_MASK;
    if (bt === BOND_TYPE_DOUBLE) {
      numN += 1;
      if ((at[n1].charge === 0 || (at[n1].charge === 1 && at[n1].valence === 2)) && at[n1].radical === 0
        && numOfH(at, n1) === 0 && ionElGroup(at[n1].el_number) === EL_NUMBER_O && nNoMetalNumBonds(at, n1) === 1) numO += 1;
    } else if (bt === BOND_TYPE_SINGLE && nNoMetalNumBonds(at, n1) === 1 && ionElGroup(at[n1].el_number) === EL_NUMBER_O
      && numOfH(at, n1) <= 1
      && 1 === ((at[n1].charge === 0 && numOfH(at, n1) === 1) ? 1 : 0) + ((at[n1].charge === -1 && numOfH(at, n1) === 0) ? 1 : 0)) {
      numOH += 1;
    } else if (bt === BOND_TYPE_SINGLE && nNoMetalNumBonds(at, n1) > 1) {
      iN[numOM++] = i1;
    } else if (bt === BOND_TYPE_SINGLE && nNoMetalNumBonds(at, n1) === 1) {
      numX += 1;
    } else {
      numOther += 1;
    }
  }
  if (numN === numO && numO === wantO && numOH + numOM + numX === 2 && numOther === 0) {
    for (let i2 = 0; i2 < numOM; i2 += 1) { forbid(i, iN[i2]); changes += 1; }
  }
  return changes;
}

/** CountTautomerGroups on the normalised atoms; renumbers endpoints and drops groups with no H */
function countTautomerGroups(at, numAtoms, tgi) {
  let ret = 0;
  if (!tgi || !tgi.t_group || tgi.max_num_t_groups <= 0) return 0;
  let numT = tgi.num_t_groups;
  const tGroup = tgi.t_group;
  let numGroupsNoH = 0;
  let maxTGroup = 0;
  for (let i = 0; i < tgi.num_t_groups; i += 1) if (maxTGroup < tGroup[i].nGroupNumber) maxTGroup = tGroup[i].nGroupNumber;
  const nTautomerGroupNumber = maxTGroup ? new Array(maxTGroup + 1).fill(0) : null;
  let nNumEndpoints = 0;
  const fail = () => { throw new Error("inchi-norm: CT_TAUCOUNT_ERR"); };
  for (let i = 0; i < numAtoms; i += 1) {
    const j = at[i].endpoint;
    if (j === 0) continue;
    if (j > maxTGroup) fail();
    if (nTautomerGroupNumber) nTautomerGroupNumber[j] += 1;
    nNumEndpoints += 1;
  }
  const finishEmpty = () => {
    tgi.nNumEndpoints = 0;
    tgi.num_t_groups = 0;
    if (!ret && ((tgi.tni.bNormalizationFlags & FLAG_NORM_CONSIDER_TAUT)
      || (tgi.nNumIsotopicEndpoints > 1 && (tgi.bTautFlagsDone & (TG_FLAG_FOUND_ISOTOPIC_H_DONE | TG_FLAG_FOUND_ISOTOPIC_ATOM_DONE))))) ret = 1;
    return ret;
  };
  if (!nNumEndpoints) return finishEmpty();
  const nEndpointAtomNumber = new Array(nNumEndpoints).fill(0);
  const nCurrEndpointAtNoPos = new Array(numT).fill(0);
  let nNewGroupNumber = 0;
  for (let i = 0; i < numT;) {
    let bNoH = 0;
    const nGroupNumber = tGroup[i].nGroupNumber;
    let nNumH = tGroup[i].num[0];
    for (let j = 1; j < T_NUM_NO_ISOTOPIC; j += 1) nNumH -= tGroup[i].num[j];
    if (nTautomerGroupNumber) {
      if (tGroup[i].nNumEndpoints !== nTautomerGroupNumber[nGroupNumber] || (bNoH = (tGroup[i].num[0] === tGroup[i].num[1]) ? 1 : 0)) {
        if (!nTautomerGroupNumber[nGroupNumber] || bNoH) {
          numT -= 1;
          for (let m = i; m < numT; m += 1) copyTGroup(tGroup[m], tGroup[m + 1]);
          if (bNoH) {
            nTautomerGroupNumber[nGroupNumber] = 0;
            numGroupsNoH += 1;
          }
        } else {
          fail();
        }
      } else {
        nTautomerGroupNumber[nGroupNumber] = tGroup[i].nGroupNumber = ++nNewGroupNumber;
        tGroup[i].nFirstEndpointAtNoPos = nCurrEndpointAtNoPos[i] = i ? (tGroup[i - 1].nFirstEndpointAtNoPos + tGroup[i - 1].nNumEndpoints) : 0;
        tGroup[i].num[0] = nNumH;
        i += 1;
      }
    }
  }
  if (numT !== nNewGroupNumber) fail();
  if (!nNewGroupNumber) {
    if (!numGroupsNoH) fail();
    return finishEmpty();
  }
  const tGroupNumber = new Array(nNewGroupNumber * 4).fill(0);
  for (let i = 0; i < nNewGroupNumber; i += 1) tGroupNumber[i] = i;
  for (let i = 0; i < numAtoms; i += 1) {
    let j = at[i].endpoint;
    if (j) {
      j = (at[i].endpoint = nTautomerGroupNumber[j]) - 1;
      if (j >= 0) {
        if (nCurrEndpointAtNoPos[j] >= tGroup[j].nFirstEndpointAtNoPos + tGroup[j].nNumEndpoints) fail();
        nEndpointAtomNumber[nCurrEndpointAtNoPos[j]++] = i;
      } else {
        nNumEndpoints -= 1;
      }
    }
  }
  tgi.num_t_groups = nNewGroupNumber;
  tgi.nNumEndpoints = nNumEndpoints;
  tgi.nEndpointAtomNumber = nEndpointAtomNumber;
  tgi.tGroupNumber = tGroupNumber;
  return nNumEndpoints + (1 + T_NUM_NO_ISOTOPIC) * nNewGroupNumber + 1;
}

/**
 * Create_INChI's tautomeric (mobile-H) normalisation of one component:
 * remove_terminal_HDT, add_DT_to_num_H, MarkRingSystemsInp,
 * mark_alt_bonds_and_taut_groups and CountTautomerGroups.
 * `inpAt` is the component as GetOneComponent extracts it (it is not changed).
 */
function normalizeComponentAtoms(inpAt, bTautFlags, bTautFlagsDone) {
  const numInpAt = inpAt.length;
  const at = cloneAtoms(inpAt);
  const numAtoms = removeTerminalHDT(numInpAt, at, (bTautFlags & TG_FLAG_FIX_TERM_H_CHRG_BUG) ? 1 : 0);
  const numRemovedH = numInpAt - numAtoms;
  addDTtoNumH(numAtoms, at);
  markRingSystemsInp(at, numAtoms, 0);
  const tgi = newTGroupInfo();
  tgi.bIgnoreIsotopic = 0;
  tgi.bTautFlags = bTautFlags;
  tgi.bTautFlagsDone = bTautFlagsDone;
  tgi.tni.nNumRemovedExplicitH = numRemovedH;
  const numTautAt = markAltBondsAndTautGroups(at, numAtoms, tgi);
  const bDeleted = numTautAt === 1 && at[0].at_type === ATT_PROTON && tgi.tni.nNumRemovedProtons === 1;
  const inpEndpoint = new Array(numTautAt);
  for (let i = 0; i < numTautAt; i += 1) inpEndpoint[i] = at[i].endpoint;
  const removedH = [];
  for (let i = numAtoms; i < numInpAt; i += 1) removedH.push({ neighbor: at[i].neighbor[0], origIndex: at[i].orig_at_number - 1 });
  const lenTaut = countTautomerGroups(at, numTautAt, tgi);
  return { at, numAtoms: numTautAt, tgi, bDeleted, lenTaut, inpEndpoint, removedH };
}

// ---------------------------------------------------------------------------
// The whole structure (runichi3.c PreprocessOneStructure, runichi.c
// CreateOneStructureINChI): preprocessing, the component split, and each
// component's normalisation
// ---------------------------------------------------------------------------

/**
 * PreprocessOneStructure, for the standard InChI's options: fix_odd_things
 * (with remove_ion_pairs), salt and metal disconnection (detected; the
 * disconnections themselves are not ported and throw), the component split.
 * Returns { at, numComponents, bTautFlagsDone }.
 */
function preprocessStructure(orig) {
  const at = cloneAtoms(orig);
  const n = at.length;
  let done = 0;
  if (fixOddThings(n, at, STD_TAUT_FLAGS & 0x00040000, 1) > 0) done |= TG_FLAG_FIX_ODD_THINGS_DONE;
  if (disconnectSaltsCount(at, n) > 0 && disconnectSalts(at, n) > 0) done |= TG_FLAG_DISCONNECT_SALTS_DONE;
  const bDisconnectCoord = bMayDisconnectMetals(at, n);
  let { numComponents } = markDisconnectedComponents(at, n);
  const iso = bNumHeterAtomHasIsotopicH(at, n);
  if (iso & 1) done |= TG_FLAG_FOUND_ISOTOPIC_H_DONE;
  if (iso & 2) done |= TG_FLAG_FOUND_ISOTOPIC_ATOM_DONE;
  if (bDisconnectCoord) {
    markDisconnectedComponents(at, n);
    if (disconnectMetals(at, n) > 0) {
      done |= TG_FLAG_DISCONNECT_COORD_DONE;
      ({ numComponents } = markDisconnectedComponents(at, n));
      if (removeIonPairs(n, at) > 0) done |= TG_FLAG_FIX_ODD_THINGS_DONE;
    }
  }
  return { at, numComponents, bTautFlagsDone: done };
}

/**
 * The normalised structure of every component, in the library's component
 * numbering (largest first), each with the atoms InChI's canonicalisation
 * reads. `inputIndex` maps a component atom to the input atom.
 */
function normalizeStructure(orig) {
  const prep = preprocessStructure(orig);
  const comps = [];
  let protons = 0;
  for (let c = 1; c <= prep.numComponents; c += 1) {
    const inpAt = extractConnectedComponent(prep.at, prep.at.length, c);
    const r = normalizeComponentAtoms(inpAt, STD_TAUT_FLAGS, prep.bTautFlagsDone);
    protons += r.tgi.tni.nNumRemovedProtons;
    comps.push(r);
  }
  return { prep, comps, protons };
}

/** the canonicalisation's view of one normalised component (component-local indices) */
function componentView(r) {
  const atoms = [];
  for (let i = 0; i < r.numAtoms; i += 1) {
    const a = r.at[i];
    atoms.push({
      z: a.el_number,
      neighbors: a.neighbor.slice(0, a.valence),
      bondTypes: a.bond_type.slice(0, a.valence),
      numH: a.endpoint ? 0 : a.num_H,
      totalH: a.num_H,
      hTotal: a.num_H,
      inpEndpoint: r.inpEndpoint[i],
      isoH: a.num_iso_H.slice(),
      endpoint: a.endpoint,
      charge: a.charge,
      chemBondsValence: a.chem_bonds_valence,
      radical: a.radical,
      cPoint: a.c_point,
      input: a.orig_at_number - 1,
    });
  }
  const tgroups = [];
  const tgi = r.tgi;
  for (let g = 0; g < tgi.num_t_groups; g += 1) {
    const t = tgi.t_group[g];
    const endpoints = [];
    for (let k = 0; k < t.nNumEndpoints; k += 1) endpoints.push(tgi.nEndpointAtomNumber[t.nFirstEndpointAtNoPos + k]);
    tgroups.push({ numH: t.num[0], numMinus: t.num[1], endpoints });
  }
  let charge = 0;
  for (const a of atoms) charge += a.charge;
  return { atoms, tgroups, charge, removedH: r.removedH.slice() };
}

function collect(comps, protons) {
  const components = [];
  for (const r of comps) {
    if (r.bDeleted) continue;
    const comp = componentView(r);
    components.push({ atoms: comp.atoms.map((a) => a.input), comp, charge: comp.charge });
  }
  return { components, protons };
}

/**
 * The InChI library's normalisation of a molecule as RDKit's MolToInchi hands
 * it over:
 *
 *   mol = { atoms: [{ z, charge, isotope, implicitH, radical }],
 *           bonds: [{ a, b, order }] }
 *
 * `implicitH` -1 lets the library compute the hydrogens (what RDKit sends for
 * C N O F Cl Br I), any other value is RDKit's GetTotalNumHs(); `isotope` is
 * the mass number (0 for none; or pass RDKit's own `isoMass`); `radical` is
 * what RDKit sends, always 0; bonds are RDKit's Kekulé bonds in its bond
 * order, a < b. Returns, per component as the library splits them (its own
 * numbering: largest first, then by the first atom), in INPUT atom indices,
 *
 *   { components: [{ atoms: [input atom], charge,
 *       comp: { atoms: [{ z, neighbors, bondTypes, numH, totalH, isoH,
 *                         endpoint, charge, input }],
 *               tgroups: [{ numH, numMinus, endpoints }] } }],
 *     protons }
 *
 * where `neighbors` are component-local in the library's order, `numH` is the
 * non-mobile hydrogen count (0 on an endpoint: its H are its group's),
 * `totalH` the sp_ATOM num_H the canonicalisation also sees, `endpoint` 0 or
 * the 1-based t-group, `bondTypes` the normalised bond types (8 tautomeric, 9
 * alternating non-stereo, 4 alternating), `charge` the component's /q and
 * `protons` the /p layer. A lone proton is dropped into `protons`, as the
 * library drops it. Throws where the library refuses the molecule
 * (unrecognised bond type, unknown element) and on the few branches not
 * ported (see the header).
 */
export function inchiNormalize(mol) {
  const orig = extractStructure(mol);
  const { comps, protons } = normalizeStructure(orig);
  return collect(comps, protons);
}

function inpAtomsFrom(atoms) {
  return atoms.map((s, i) => {
    const a = newInpAtom();
    a.elname = s.elname ?? elementSymbolOf(s.z);
    a.el_number = s.z ?? getPeriodicTableNumber(a.elname);
    a.valence = s.neighbors.length;
    for (let j = 0; j < a.valence; j += 1) {
      a.neighbor[j] = s.neighbors[j];
      a.bond_type[j] = s.bondTypes[j];
    }
    a.chem_bonds_valence = s.chemBondsValence ?? s.bondTypes.reduce((x, y) => x + y, 0);
    a.num_H = s.numH;
    a.num_iso_H = (s.isoH ?? [0, 0, 0]).slice();
    a.iso_atw_diff = s.isoAtwDiff ?? 0;
    a.charge = s.charge | 0;
    a.radical = s.radical | 0;
    a.orig_at_number = i + 1;
    return a;
  });
}

/**
 * The same pipeline from an already-built inp_ATOM-like structure (what the
 * restoration side has when it re-InChIfies a restored molecule):
 *   atoms = [{ z, neighbors, bondTypes (1-3), numH, isoH?, isoAtwDiff?, charge, radical? }]
 * with symmetric neighbour lists in the order the library would hold them.
 * Runs the whole-structure preprocessing and every component; same output
 * as inchiNormalize.
 */
export function inchiNormalizeInp(atoms) {
  const { comps, protons } = normalizeStructure(inpAtomsFrom(atoms));
  return collect(comps, protons);
}

/**
 * Only the per-component core (remove_terminal_HDT .. CountTautomerGroups) on
 * one connected component in the inchiNormalizeInp form, with the standard
 * flags; `bTautFlagsDone` carries the preprocessing's isotope flags
 * (0x4000 isotopic H on a heteroatom, 0x8000 any isotopic atom).
 */
export function inchiNormalizeComponent(atoms, bTautFlagsDone = 0) {
  const inp = inpAtomsFrom(atoms);
  for (const a of inp) a.component = 1;
  const r = normalizeComponentAtoms(inp, STD_TAUT_FLAGS, bTautFlagsDone);
  return { comp: componentView(r), protons: r.tgi.tni.nNumRemovedProtons, deleted: r.bDeleted };
}

/** the same normalisation, written in the oracle dump's TY format (for the differential test) */
export function inchiNormalizeDump(mol) {
  const orig = extractStructure(mol);
  const { comps } = normalizeStructure(orig);
  const out = [];
  for (const r of comps) {
    out.push(`TY ${r.numAtoms}`);
    for (let i = 0; i < r.numAtoms; i += 1) {
      const a = r.at[i];
      const nb = [];
      for (let j = 0; j < a.valence; j += 1) nb.push(`${a.neighbor[j]}:${a.bond_type[j]}`);
      out.push(` s ${i} o=${a.orig_at_number} el=${a.el_number} v=${a.valence} H=${a.num_H} iso=${a.num_iso_H.join(",")} ch=${a.charge} rad=${a.radical} ep=${a.endpoint} nb=${nb.join(",")}`);
    }
    const t = r.tgi;
    out.push(` tg n=${t.num_t_groups} prot=${t.tni.nNumRemovedProtons} flags=${t.tni.bNormalizationFlags.toString(16)}`);
    for (let g = 0; g < t.num_t_groups; g += 1) {
      const tg = t.t_group[g];
      const ep = [];
      for (let k = 0; k < tg.nNumEndpoints; k += 1) ep.push(t.nEndpointAtomNumber[tg.nFirstEndpointAtNoPos + k]);
      out.push(` g ${g} num=${tg.num[0]},${tg.num[1]} id=${tg.nGroupNumber} ep=${ep.join(",")}`);
    }
    out.push(` del=${r.bDeleted ? 1 : 0}`);
  }
  return out.join("\n");
}

/**
 * The input structure exactly as ExtractOneStructure builds it from RDKit's
 * hand-over, in the inchiNormalizeInp form: neighbour lists in the library's
 * order, the hydrogens SetNumImplicitH settles on.
 */
export function inchiInputAtoms(mol) {
  return extractStructure(mol).map((a) => ({
    z: a.el_number,
    neighbors: a.neighbor.slice(0, a.valence),
    bondTypes: a.bond_type.slice(0, a.valence),
    numH: a.num_H,
    isoH: a.num_iso_H.slice(),
    isoAtwDiff: a.iso_atw_diff,
    charge: a.charge,
    radical: a.radical,
  }));
}

/**
 * The restoration's re-InChIfication of one restored component
 * (MakeInChIOutOfStrFromINChI2), reduced to what the proton balance reads
 * from its first component's INChI_Aux: nNumRemovedProtons,
 * bNormalizationFlags and nNumberOfTGroups. `atoms` in the inchiNormalizeInp
 * form. Throws when the component falls apart into several (which of them
 * the library calls the first is its canonical sort, not ported here).
 */
export function inchiReInchify(atoms) {
  const { comps } = normalizeStructure(inpAtomsFrom(atoms));
  if (comps.length !== 1) throw new Error("inchi-norm: a restored component that re-InChIfies as several is not ported");
  const t = comps[0].tgi;
  return { removedProtons: t.tni.nNumRemovedProtons, flags: t.tni.bNormalizationFlags, numTGroups: t.num_t_groups };
}

// what the restoration's proton balance (shared/chem/inchi-protons.js) shares with the normalisation
export {
  newInpAtom, getAtomChargeType, markAtType, getEndpointValence, isCenterpointElem,
  AaTypMask, ArTypMask, PR_SIMPLE_TYP, PR_SIMPLE_MSK, AA_HARD_TYP_CO, AA_HARD_MSK_CO,
  ATT_ATOM_N, ATBIT_NP_H, ATTOT_TOT_CHARGE, ATTOT_ARRAY_LEN, FLAG_PROTON_AC_HARD_ADDED,
  BOND_TYPE_SINGLE, BOND_TYPE_DOUBLE,
};

/**
 * MakeOneInChIOutOfStrFromINChI's normalisation of one restored component
 * (the restoration's own comparison, ichirvr1.c): fix_odd_things on the
 * component, then Create_INChI's per-component core - no ion-pair, salt or
 * metal step. `atoms` in the inchiNormalizeInp form, endpoints not carried.
 * Returns the component view plus `removedProtons`; each t-group's `numH` is
 * num[0] (mobile H and (-) together) and `numMinus` num[1], as CountTautomerGroups
 * leaves them.
 */
export function inchiReInchifyComponent(atoms) {
  const inp = inpAtomsFrom(atoms);
  for (const a of inp) a.component = 1;
  fixOddThings(inp.length, inp, 1, 1);
  let done = 0;
  const iso = bNumHeterAtomHasIsotopicH(inp, inp.length);
  if (iso & 1) done |= TG_FLAG_FOUND_ISOTOPIC_H_DONE;
  if (iso & 2) done |= TG_FLAG_FOUND_ISOTOPIC_ATOM_DONE;
  const r = normalizeComponentAtoms(inp, STD_TAUT_FLAGS, done);
  const view = componentView(r);
  view.removedProtons = r.tgi.tni.nNumRemovedProtons;
  view.flags = r.tgi.tni.bNormalizationFlags;
  return view;
}
