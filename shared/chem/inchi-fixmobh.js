/**
 * The InChI library's FixMobileHRestoredStructure (ichirvr5.c, InChI 1.07.3)
 * with what it reads: FillOutCMP2MHINCHI (ichirvr4.c), RunBnsTestOnce and
 * EvaluateChargeChanges (ichirvr1.c), GetChargeFlowerUpperEdge and
 * GetPlusMinusVertex.
 *
 * NormalizeAndCompare re-InChIfies each restored component and compares its
 * mobile-H layer with the original InChI's; where they differ this moves a
 * charge or a proton and tries again. Its proton moves are what the /p
 * balance knows as nNumRemovedProtonsByRevrs.
 *
 * The library is an ORACLE here, never a dependency (docs/SMILES.md); this is
 * a port, integer and in its order, for the C++ twin in colabfold-cuda's
 * cpp/featurise/inchi_order.h. Ported are the cases the library reaches on
 * the RDKit and CCD corpora - 01 (-N= takes the (-) of -O(-) as an H) and 04
 * (an endpoint -NH- becomes -N(-)-) - with every condition evaluated as the
 * library evaluates it. A case not ported THROWS when its condition holds:
 * cases 01 (first form), 02, 03, 05 and the two charge loops after them.
 */

import { balancedNetworkSearch } from "./inchi-bns.js";
import { runBnsRestoreOnce, copyBnsToAtom } from "./inchi-restore.js";
import { inchiReInchifyComponent } from "./inchi-norm.js";

const NO_VERTEX = -2;
const FORBIDDEN_TEMP = 2; // BNS_EDGE_FORBIDDEN_TEMP, NormalizeAndCompare's forbidden_edge_mask
const TGRF_MINUS_FIRST = 1;
const MAX_DIFF_FIXH = 256;
const MAX_DIFF_MOBH = 256;

const VT_ATOM = 0x1;
const VT_TGROUP = 0x4;
const VT_C_GROUP = 0x10;
const VT_SUPER_TGROUP = 0x20;
const VT_C_NEGATIVE = 0x100;
const IS_C_GR = (t) => (t & (VT_SUPER_TGROUP | VT_C_GROUP)) === VT_C_GROUP;
const ANY_VERT_TYPE = (t) => (t & (VT_ATOM | VT_TGROUP | VT_C_GROUP)) && !(t & VT_SUPER_TGROUP);
const TCG_PLUS = 16;
const TCG_MINUS = 17;

const notPorted = (what) => new Error(`inchi-fixmobh: ${what} is not ported`);

// ---------------------------------------------------------------------------
// RunBnsTestOnce and EvaluateChargeChanges (ichirvr1.c)
// ---------------------------------------------------------------------------

const VF_USED_IN = 1;
const VF_USED_OUT = 2;
const VF_USED_ALL = 3;
const emptyVF = () => ({ type: 0, v: NO_VERTEX, eIn: NO_VERTEX, eOut: NO_VERTEX, deltaIn: 0, deltaOut: 0, bUsed: 0 });

/** GetDeltaChargeFromVF */
function deltaChargeFromVF(net, pVA, numAtoms, vf) {
  const ieIn1 = (!(vf.bUsed & VF_USED_IN) && vf.eIn >= 0 && vf.deltaIn) ? vf.eIn + 1 : NO_VERTEX;
  const ieOut1 = (!(vf.bUsed & VF_USED_OUT) && vf.eOut >= 0 && vf.deltaOut) ? vf.eOut + 1 : NO_VERTEX;
  if (!(vf.type & VT_C_GROUP) || (vf.type & VT_SUPER_TGROUP) || (ieIn1 === NO_VERTEX && ieOut1 === NO_VERTEX)) return 0;
  let v = NO_VERTEX;
  for (let i = 0; i < numAtoms; i += 1) {
    const e = (vf.type & VT_C_NEGATIVE) ? pVA[i].nCMinusGroupEdge : pVA[i].nCPlusGroupEdge;
    if (e === ieIn1 || e === ieOut1) { v = i; break; }
  }
  if (v === NO_VERTEX) return 0;
  let initCharge = pVA[v].cInitCharge;
  let plusFlow = 0;
  let minusFlow = 0;
  const eCPlus = pVA[v].nCPlusGroupEdge - 1;
  const eCMinus = pVA[v].nCMinusGroupEdge - 1;
  if (eCPlus >= 0) plusFlow = net.edges[eCPlus].cap - net.edges[eCPlus].flow;
  if (eCMinus >= 0) minusFlow = -net.edges[eCMinus].flow;
  initCharge += plusFlow + minusFlow;
  let deltaCharge = 0;
  if (!(vf.bUsed & VF_USED_OUT) && (vf.eOut === eCPlus || vf.eOut === eCMinus)) {
    deltaCharge -= vf.deltaOut;
    vf.bUsed |= VF_USED_OUT;
  }
  if (!(vf.bUsed & VF_USED_IN) && (vf.eIn === eCPlus || vf.eIn === eCMinus)) {
    deltaCharge -= vf.deltaIn;
    vf.bUsed |= VF_USED_IN;
  }
  if (!initCharge && deltaCharge) return 1;
  if (initCharge && initCharge + deltaCharge === 0) return -1;
  return 0;
}

/** EvaluateChargeChanges over the one recorded path: its nDeltaCharge */
function evaluateChargeChanges(net, pVA, numAtoms, path, start, end, delta0) {
  const vf = [emptyVF(), emptyVF(), emptyVF(), emptyVF()];
  let v1 = start;
  let v2 = NO_VERTEX;
  let delta = delta0;
  let iPrev = 0;
  let numDeltaCharge = 0;
  if (ANY_VERT_TYPE(net.vertices[v1].type)) {
    vf[2].type = net.vertices[v1].type;
    vf[2].v = v1;
    iPrev = 2;
  }
  const n = path.length;
  for (let i = 0; i < n; i += 1, delta = -delta, v1 = v2) {
    const ie = path[i];
    const edge = net.edges[ie];
    if (iPrev) {
      vf[2].eOut = ie;
      vf[2].deltaOut = delta;
    }
    v2 = edge.n12 ^ v1;
    const t2 = net.vertices[v2].type;
    if ((ANY_VERT_TYPE(t2) || i === n - 1) && (vf[0].type & VT_C_GROUP) && vf[0].bUsed !== VF_USED_ALL) {
      numDeltaCharge += deltaChargeFromVF(net, pVA, numAtoms, vf[0]);
    }
    if (ANY_VERT_TYPE(t2)) {
      vf[0] = vf[1]; vf[1] = vf[2]; vf[2] = { ...vf[3] };
      vf[2].v = v2;
      vf[2].type = t2;
      vf[2].eIn = ie;
      vf[2].deltaIn = delta;
      iPrev = 2;
    } else if (i === n - 1) {
      vf[0] = vf[1]; vf[1] = vf[2]; vf[2] = { ...vf[3] };
      iPrev = 1;
    } else {
      iPrev = 0;
    }
    if (iPrev && (vf[1].type & VT_ATOM)) {
      const v = vf[1].v;
      let initCharge = pVA[v].cInitCharge;
      let plusFlow = 0;
      let minusFlow = 0;
      const eCPlus = pVA[v].nCPlusGroupEdge - 1;
      const eCMinus = pVA[v].nCMinusGroupEdge - 1;
      if (eCPlus >= 0) plusFlow = net.edges[eCPlus].cap - net.edges[eCPlus].flow;
      if (eCMinus >= 0) minusFlow = -net.edges[eCMinus].flow;
      initCharge += plusFlow + minusFlow;
      let deltaCharge = 0;
      if (vf[0].type & VT_TGROUP) { /* nDeltaH, not read here */ } else if ((vf[0].type & VT_C_GROUP) && !(vf[0].bUsed & VF_USED_OUT)) {
        if (vf[0].eOut === eCPlus || vf[0].eOut === eCMinus) {
          deltaCharge -= vf[0].deltaOut;
          vf[0].bUsed |= VF_USED_OUT;
        }
      }
      if (vf[2].type & VT_TGROUP) { /* nDeltaH */ } else if ((vf[2].type & VT_C_GROUP) && !(vf[2].bUsed & VF_USED_IN)) {
        if (vf[2].eIn === eCPlus || vf[2].eIn === eCMinus) {
          deltaCharge -= vf[2].deltaIn;
          vf[2].bUsed |= VF_USED_IN;
        }
      }
      if (!initCharge && deltaCharge) numDeltaCharge += 1;
      else if (initCharge && initCharge + deltaCharge === 0) numDeltaCharge -= 1;
      vf[1].bUsed = VF_USED_ALL;
    }
  }
  for (let j = 0; j < 3; j += 1) numDeltaCharge += deltaChargeFromVF(net, pVA, numAtoms, vf[j]);
  if (v2 !== end) throw new Error("inchi-fixmobh: BNS_PROGRAM_ERR in EvaluateChargeChanges");
  return numDeltaCharge;
}

/** RunBnsTestOnce: one augmenting path found and not taken. */
function runBnsTestOnce(net, pVA, numAtoms) {
  net.altPath = [];
  net.altStart = NO_VERTEX;
  net.altEnd = NO_VERTEX;
  net.altDelta = 0;
  const delta = balancedNetworkSearch(net, false);
  const path = net.altPath;
  delete net.altPath;
  if (delta > 0) {
    const deltaCharge = evaluateChargeChanges(net, pVA, numAtoms, path, net.altStart, net.altEnd, net.altDelta);
    return { ret: delta, first: net.altStart, last: net.altEnd, deltaCharge };
  }
  return { ret: delta, first: NO_VERTEX, last: NO_VERTEX, deltaCharge: 0 };
}

/** GetChargeFlowerUpperEdge */
function chargeFlowerUpperEdge(net, nChargeEdge) {
  if (nChargeEdge < 0) return NO_VERTEX;
  const pe = net.edges[nChargeEdge];
  let vc = pe.n1;
  if (!IS_C_GR(net.vertices[vc].type)) vc ^= pe.n12;
  const v0 = vc ^ pe.n12;
  const pv0 = net.vertices[v0];
  if (pv0.type & VT_ATOM) return NO_VERTEX;
  const pe1 = [];
  const v1 = [];
  let i = 0;
  let j = 0;
  for (; i < pv0.edges.length && j < 3; i += 1) {
    pe1[j] = pv0.edges[i];
    v1[j] = net.edges[pe1[j]].n12 ^ v0;
    const t = net.vertices[v1[j]].type;
    if (vc !== v1[j] && !(t & VT_ATOM) && !IS_C_GR(t)) j += 1;
  }
  if (j !== 2 || i !== pv0.edges.length) return NO_VERTEX;
  let i0;
  let i1;
  const deg = (k) => net.vertices[v1[k]].edges.length;
  if (deg(1) === 2 && deg(0) === 3) { i0 = 1; i1 = 0; } else if (deg(0) === 2 && deg(1) === 3) { i0 = 0; i1 = 1; } else return NO_VERTEX;
  const vt = v1[i1];
  let k = 0;
  for (const e of net.vertices[vt].edges) {
    const v = net.edges[e].n12 ^ vt;
    if (v === v0) k += 1;
    if (v === v1[i0]) k += 2;
    if (net.vertices[v].type & VT_ATOM) k += 4;
  }
  if (k !== 7) return NO_VERTEX;
  return pe1[i0];
}

/** GetPlusMinusVertex, including its `neighbor12 ^ eMinusSuper` (an edge index, not a vertex) */
function plusMinusVertex(built, numAtoms, checkPlus, checkMinus) {
  const { net, pTCG, nGroup } = built;
  let vPM1 = NO_VERTEX;
  let vPM2 = NO_VERTEX;
  let k = nGroup[TCG_PLUS];
  if (k >= 0) {
    const ePlus = pTCG[k].forwardEdge;
    const vPlus = pTCG[k].vertex;
    if (ePlus > 0 && vPlus >= numAtoms && !(net.edges[ePlus].forbidden && checkPlus)) vPM1 = net.edges[ePlus].n12 ^ vPlus;
  }
  k = nGroup[TCG_MINUS];
  if (k >= 0) {
    const eMinus = pTCG[k].forwardEdge;
    if (eMinus > 0 && pTCG[k].vertex >= numAtoms && !(net.edges[eMinus].forbidden && checkMinus)) vPM2 = net.edges[eMinus].n12 ^ eMinus;
  }
  if ((checkPlus && vPM1 === NO_VERTEX) || (checkMinus && vPM2 === NO_VERTEX)) return NO_VERTEX;
  return vPM1 !== NO_VERTEX ? vPM1 : vPM2;
}

// ---------------------------------------------------------------------------
// FillOutCMP2MHINCHI (ichirvr4.c)
// ---------------------------------------------------------------------------

/**
 * `ti` is the original InChI's mobile groups (pStruct->ti: num0 = H and (-),
 * num1 = (-), endpoints), `at2` the restored atoms, `rev` the restored
 * component's own normalisation (inchiReInchifyComponent).
 */
function fillOutCmp2mh(ti, fixedH, at2, pVA, rev, chargeInChI) {
  const c = {
    nNumTgInChI: ti.length, nNumTgRevrs: rev.tgroups.length, bHasDifference: 0,
    nNumTgNInChI: 0, nNumTgOInChI: 0, nNumTgNHInChI: 0, nNumTgNH2InChI: 0, nNumTgNMinusInChI: 0,
    nNumTgNHMinusInChI: 0, nNumTgOHInChI: 0, nNumTgOMinusInChI: 0, nNumTgDBNHInChI: 0,
    nNumTgDBNMinusInChI: 0, nNumTgDBNInChI: 0, nNumTgDBOInChI: 0,
    nNumTgNRevrs: 0, nNumTgORevrs: 0, nNumTgNHRevrs: 0, nNumTgNH2Revrs: 0, nNumTgNMinusRevrs: 0,
    nNumTgNHMinusRevrs: 0, nNumTgOHRevrs: 0, nNumTgOMinusRevrs: 0, nNumTgDBNHRevrs: 0,
    nNumTgDBNMinusRevrs: 0, nNumTgDBNRevrs: 0, nNumTgDBORevrs: 0,
    nNumTgDiffH: 0, nNumTgDiffMinus: 0, nNumTgHInChI: 0, nNumTgMInChI: 0, nNumTgHRevrs: 0, nNumTgMRevrs: 0,
    nNumDiffMobH: 0, nNumEndpInChI: 0, nNumEndpRevrs: 0, len_c2at: 0,
    nChargeMobHInChI: 0, nChargeMobHRevrs: 0,
  };
  c.bHasDifference |= c.nNumTgInChI !== c.nNumTgRevrs ? 1 : 0;
  const count = (side, endpoints) => {
    for (const iat of endpoints) {
      const isN = pVA[iat].cNumValenceElectrons === 5 && pVA[iat].cPeriodicRowNumber === 1 ? 1 : 0;
      const isO = pVA[iat].cNumValenceElectrons === 6 ? 1 : 0;
      if (isN + isO !== 1) throw new Error("inchi-fixmobh: RI_ERR_SYNTAX (a mobile-H endpoint that is neither N nor O)");
      c[`nNumTgN${side}`] += isN;
      c[`nNumTgO${side}`] += isO;
      const a = at2[iat];
      if (a.chemBondsValence === a.valence) {
        if (isN) {
          c[`nNumTgNH${side}`] += a.charge === 0 && a.numH === 1 ? 1 : 0;
          c[`nNumTgNH2${side}`] += a.charge === 0 && a.numH === 2 ? 1 : 0;
          c[`nNumTgNMinus${side}`] += a.charge === -1 && a.numH === 0 ? 1 : 0;
          c[`nNumTgNHMinus${side}`] += a.charge === -1 && a.numH === 1 ? 1 : 0;
        } else {
          c[`nNumTgOH${side}`] += a.charge === 0 && a.numH === 1 ? 1 : 0;
          c[`nNumTgOMinus${side}`] += a.charge === -1 && a.numH === 0 ? 1 : 0;
        }
      } else if (a.chemBondsValence === a.valence + 1) {
        if (isN) {
          c[`nNumTgDBNH${side}`] += a.charge === 0 && a.numH === 1 ? 1 : 0;
          c[`nNumTgDBNMinus${side}`] += a.charge === -1 && a.numH === 0 ? 1 : 0;
          c[`nNumTgDBN${side}`] += a.charge === 0 && a.numH === 0 ? 1 : 0;
        } else {
          c[`nNumTgDBO${side}`] += a.charge === 0 && a.numH === 0 ? 1 : 0;
        }
      }
    }
  };
  for (const g of ti) count("InChI", g.endpoints);
  for (const g of rev.tgroups) count("Revrs", g.endpoints);
  // One_ti: MakeOneInChIOutOfStrFromINChI adds num[1] to num[0] once more
  const revNum0 = (g) => g.numH + g.numMinus;
  let i = 0;
  for (; i < ti.length && i < rev.tgroups.length; i += 1) {
    const hI = ti[i].num0 - ti[i].num1;
    const mI = ti[i].num1;
    const hR = revNum0(rev.tgroups[i]) - rev.tgroups[i].numMinus;
    const mR = rev.tgroups[i].numMinus;
    c.bHasDifference |= hI !== hR ? 1 : 0;
    c.bHasDifference |= mI !== mR ? 1 : 0;
    if (ti[i].endpoints.length === rev.tgroups[i].endpoints.length) {
      if (hI !== hR) c.nNumTgDiffH += 1;
      if (mI !== mR) c.nNumTgDiffMinus += 1;
    }
    c.bHasDifference |= ti[i].endpoints.length !== rev.tgroups[i].endpoints.length ? 1 : 0;
    c.nNumTgHInChI += hI; c.nNumTgMInChI += mI; c.nNumTgHRevrs += hR; c.nNumTgMRevrs += mR;
  }
  for (let k = i; k < ti.length; k += 1) {
    c.nNumTgHInChI += ti[k].num0 - ti[k].num1;
    c.nNumTgMInChI += ti[k].num1;
    c.bHasDifference |= 1;
  }
  for (let k = i; k < rev.tgroups.length; k += 1) {
    const g = rev.tgroups[k];
    c.nNumTgHRevrs += revNum0(g) - g.numMinus;
    c.nNumTgMRevrs += g.numMinus;
    c.bHasDifference |= 1;
  }
  let j = 0;
  for (let a = 0; a < at2.length; a += 1) {
    const endptInChI = at2[a].endpoint;
    const endptRevrs = rev.atoms[a].endpoint;
    const mobHInChI = fixedH[a];
    const mobHRevrs = rev.atoms[a].numH;
    if ((!endptInChI !== !endptRevrs) || mobHInChI !== mobHRevrs) {
      if (j >= MAX_DIFF_FIXH) throw new Error("inchi-fixmobh: RI_ERR_PROGR (MAX_DIFF_FIXH)");
      c.bHasDifference |= (!endptInChI !== !endptRevrs) ? 1 : 0;
      c.nNumDiffMobH += (mobHInChI !== mobHRevrs && !endptRevrs && !endptInChI) ? 1 : 0;
      c.bHasDifference |= mobHInChI !== mobHRevrs ? 1 : 0;
      j += 1;
    }
    c.nNumEndpInChI += endptInChI !== 0 ? 1 : 0;
    c.nNumEndpRevrs += endptRevrs !== 0 ? 1 : 0;
  }
  c.nChargeMobHInChI = chargeInChI;
  c.nChargeMobHRevrs = rev.charge;
  c.bHasDifference |= c.nChargeMobHInChI !== c.nChargeMobHRevrs ? 1 : 0;
  c.len_c2at = j;
  return c;
}

// ---------------------------------------------------------------------------
// FixMobileHRestoredStructure (ichirvr5.c)
// ---------------------------------------------------------------------------

/**
 * One restored component through FixMobileHRestoredStructure. `comp` is the
 * parsed component, `at` the atoms the network was built from (changed in
 * place: case 01 adds an H), `built` the network after the restoration's
 * searches, `sbParity` the stereo-bond marks (stereoMarks). Returns the
 * restored atoms (CopyBnsToAtom) and nNumRemovedProtonsByRevrs.
 */
export function fixMobileHRestored(comp, at, built, sbParity) {
  const { net, pVA, pTCG } = built;
  const numAtoms = at.length;
  const FM = FORBIDDEN_TEMP;
  let byRevrs = 0;
  // pStruct->ti, which cases 03/04 change
  const ti = comp.groups.map((g) => ({ num0: g.hydrogens + g.minus, num1: g.minus, endpoints: g.endpoints.slice() }));
  let at2;
  let pc2i;
  const makeOne = () => {
    at2 = structuredClone(at);
    copyBnsToAtom(built, at2);
    const rev = inchiReInchifyComponent(at2.map((a) => ({
      z: a.z, neighbors: a.neighbor.slice(0, a.valence), bondTypes: a.bondType.slice(0, a.valence),
      chemBondsValence: a.chemBondsValence, numH: a.numH, charge: a.charge, radical: a.radical,
    })));
    pc2i = fillOutCmp2mh(ti, comp.fixedH, at2, pVA, rev, comp.charge);
    return rev;
  };
  const done = () => ({ at2, byRevrs });
  let rev = makeOne();

  // the edge lists
  const allChargeEdges = [];
  for (let i = 0; i < numAtoms; i += 1) {
    let e = pVA[i].nCMinusGroupEdge - 1;
    if (e >= 0 && !net.edges[e].forbidden) allChargeEdges.push(e);
    e = pVA[i].nCPlusGroupEdge - 1;
    if (e >= 0 && !net.edges[e].forbidden) {
      allChargeEdges.push(e);
      let k;
      if (pVA[i].cNumValenceElectrons === 5 && !pVA[i].cMetal && NO_VERTEX !== (k = chargeFlowerUpperEdge(net, e))) {
        if (!net.edges[k].forbidden && net.edges[k].flow) allChargeEdges.push(k);
      }
    }
  }
  const setMask = (list) => { for (const e of list) net.edges[e].forbidden |= FM; };
  const removeMask = (list) => { for (const e of list) net.edges[e].forbidden &= ~FM; };
  const someTautRevrs = () => pc2i.nNumTgInChI === 1
    && (pc2i.nNumEndpRevrs < pc2i.nNumEndpInChI || pc2i.nNumTgRevrs > 1);

  // case 01, first form
  if (someTautRevrs() && pc2i.nNumTgDBNMinusRevrs + pc2i.nNumTgNHMinusRevrs === 0 && pc2i.nNumTgOMinusInChI
      && !((pTCG[0].restoreFlags ?? 0) & TGRF_MINUS_FIRST)) throw notPorted("FixMobileHRestoredStructure case 01 (TGRF_MINUS_FIRST)");

  // case 01: restored -N= takes an H, -N< loses its (+)
  if (someTautRevrs() && pc2i.nNumTgDBNMinusRevrs + pc2i.nNumTgNHMinusRevrs === 0 && pc2i.nNumTgOMinusInChI === 0) {
    const sbN = [];
    const dbN = [];
    const curEdges = [];
    let cur = 0;
    for (let iat = 0; iat < numAtoms; iat += 1) {
      const a = at2[iat];
      if (!(pVA[iat].cNumValenceElectrons === 5 && pVA[iat].cPeriodicRowNumber === 1 && !a.endpoint && !a.charge && !a.radical)) continue;
      let e;
      if (dbN.length < MAX_DIFF_MOBH && !a.numH && a.valence === 2 && a.chemBondsValence === 3 && !sbParity[iat]
          && (e = pVA[iat].nCMinusGroupEdge - 1) >= 0 && !net.edges[e].forbidden && net.edges[e].cap && !net.edges[e].flow) {
        dbN.push(iat);
      } else if (dbN.length < MAX_DIFF_MOBH && a.numH === 1 && a.valence === 1 && a.chemBondsValence === 2 && !sbParity[iat]
          && (e = pVA[iat].nCMinusGroupEdge - 1) >= 0 && !net.edges[e].forbidden && net.edges[e].cap && !net.edges[e].flow) {
        dbN.push(iat);
      } else if (sbN.length < MAX_DIFF_MOBH && !a.numH && a.valence === 3 && a.chemBondsValence === 3
          && (e = pVA[iat].nCPlusGroupEdge - 1) >= 0 && !net.edges[e].forbidden && net.edges[e].cap && net.edges[e].flow) {
        sbN.push(iat);
        if (!curEdges.includes(e)) curEdges.push(e);
      }
    }
    if (dbN.length && sbN.length) {
      setMask(allChargeEdges);
      removeMask(curEdges);
      for (let i = 0; i < dbN.length && !cur; i += 1) {
        const iat = dbN[i];
        const k1 = net.vertices[iat].edges[0];
        let e = NO_VERTEX;
        if (net.edges[k1].flow) e = k1;
        else if (net.edges[net.vertices[iat].edges[1]].flow) e = net.vertices[iat].edges[1];
        if (e === NO_VERTEX) continue;
        const ieMinus = pVA[iat].nCMinusGroupEdge - 1;
        const peMinus = net.edges[ieMinus];
        const pe = net.edges[e];
        if (!pe.flow) continue;
        const v1 = pe.n1;
        const v2 = pe.n12 ^ v1;
        pe.forbidden |= FM;
        peMinus.forbidden &= ~FM;
        pe.flow -= 1;
        net.vertices[v1].flow -= 1;
        net.vertices[v2].flow -= 1;
        const t = runBnsTestOnce(net, pVA, numAtoms);
        if (t.ret === 1 && ((t.last === v1 && t.first === v2) || (t.last === v2 && t.first === v1)) && t.deltaCharge === 2) {
          const r = runBnsRestoreOnce(net);
          if (r > 0) {
            cur += 1;
            const m1 = peMinus.n1;
            const m2 = peMinus.n12 ^ m1;
            peMinus.cap -= 1;
            peMinus.flow -= 1;
            net.vertices[m1].cap -= 1;
            net.vertices[m1].flow -= 1;
            net.vertices[m2].cap -= 1;
            net.vertices[m2].flow -= 1;
            at[iat].numH += 1;
            byRevrs -= 1;
          }
        } else {
          pe.forbidden &= ~FM;
          peMinus.forbidden |= FM;
          pe.flow += 1;
          net.vertices[v1].flow += 1;
          net.vertices[v2].flow += 1;
        }
      }
      removeMask(allChargeEdges);
      if (cur) {
        rev = makeOne();
        if (!pc2i.bHasDifference) return done();
      }
    }
  }

  // cases 03 and 04
  if (someTautRevrs() && pc2i.nNumTgMInChI === 0 && pc2i.nNumTgNInChI && pc2i.nNumTgOInChI) {
    let cur = 0;
    let bAction = 0;
    for (let itg = 0; itg < built.numTGroups && !cur; itg += 1) {
      const pTg = net.vertices[pTCG[itg].vertex];
      for (let i = 0; i < pTg.edges.length && !cur; i += 1) {
        const eTg = pTg.edges[i];
        const peTg = net.edges[eTg];
        const vEndp = peTg.n1;
        let eTg2 = -1;
        let peCent1;
        let peCent2;
        let vEndp2 = NO_VERTEX;
        if (pVA[vEndp].cNumValenceElectrons === 6 && peTg.cap) {
          for (let j1 = 0; j1 < at2[vEndp].valence && eTg2 < 0; j1 += 1) {
            peCent1 = net.edges[net.vertices[vEndp].edges[j1]];
            const vCent = peCent1.n12 ^ vEndp;
            if (at2[vCent].endpoint || !peCent1.cap || peCent1.flow + (peTg.cap === peTg.flow ? 1 : 0) !== 1) continue;
            for (let j2 = 0; j2 < at2[vCent].valence; j2 += 1) {
              peCent2 = net.edges[net.vertices[vCent].edges[j2]];
              vEndp2 = peCent2.n12 ^ vCent;
              let jj;
              if (!peCent2.cap || peCent2.flow + peCent1.flow !== 1 || at2[vEndp2].endpoint !== itg + 1
                  || pVA[vEndp2].cNumValenceElectrons !== 5 || 0 > (jj = pVA[vEndp2].nTautGroupEdge - 1)
                  || net.edges[jj].forbidden || peCent2.flow + (net.edges[jj].cap === net.edges[jj].flow ? 1 : 0) !== 1) continue;
              eTg2 = jj;
              break;
            }
          }
        }
        if (eTg2 >= 0) throw notPorted("FixMobileHRestoredStructure case 03 (-OH-C=N- to O=C-NH-)");
      }
    }
    if (0 === pc2i.nNumTgNHInChI + pc2i.nNumTgNH2InChI && pc2i.nNumTgOHInChI && !cur) {
      throw notPorted("FixMobileHRestoredStructure case 03 (an attachment moved to N)");
    } else if (pc2i.nNumTgNHInChI + pc2i.nNumTgNH2InChI && pc2i.nNumTgOInChI && !cur) {
      // case 04: an endpoint -NHn becomes -N(-)-
      for (let itg = 0; itg < built.numTGroups && !cur; itg += 1) {
        const pTg = net.vertices[pTCG[itg].vertex];
        for (let i = 0; i < pTg.edges.length && !cur; i += 1) {
          const peTg = net.edges[pTg.edges[i]];
          const vEndp2 = peTg.n1;
          if (pVA[vEndp2].cNumValenceElectrons === 5 && pVA[vEndp2].cPeriodicRowNumber === 1
              && at2[vEndp2].valence === at2[vEndp2].chemBondsValence && peTg.flow && peTg.flow === peTg.cap) {
            cur += 1;
            const g = pTCG[itg];
            g.tgNumH -= 1;
            g.tgNumMinus += 1;
            g.restoreFlags = (g.restoreFlags ?? 0) | TGRF_MINUS_FIRST;
            g.setMinus = vEndp2 + 1;
            ti[itg].num1 += 1;
            byRevrs += 1;
            bAction |= 8;
          }
        }
      }
    }
    if (cur) {
      rev = makeOne();
      if (rev.tgroups.length === 1 && rev.tgroups[0].numMinus) {
        // this method did not work: roll back the NH -> N(-) replacement
        const g = pTCG[0];
        if (bAction & (8 | 2)) {
          g.tgNumH += 1;
          g.tgNumMinus -= 1;
          g.restoreFlags = (g.restoreFlags ?? 0) & ~TGRF_MINUS_FIRST;
          g.setMinus = 0;
          ti[0].num1 -= 1;
          byRevrs -= 1;
        } else {
          throw new Error("inchi-fixmobh: RI_ERR_PROGR (case 03/04 roll-back)");
        }
        rev = makeOne();
      }
      if (!pc2i.bHasDifference) return done();
    }
  }

  // case 05
  if (someTautRevrs() && pc2i.nNumTgMInChI === 0 && (pc2i.nNumTgNInChI || pc2i.nNumTgOInChI)
      && NO_VERTEX !== plusMinusVertex(built, numAtoms, 1, 1)) throw notPorted("FixMobileHRestoredStructure case 05");
  if (pc2i.nNumDiffMobH && pc2i.nChargeMobHRevrs > pc2i.nChargeMobHInChI) {
    throw notPorted("FixMobileHRestoredStructure's (+) removal on fixed-H differences");
  }
  if (pc2i.len_c2at && pc2i.nChargeMobHRevrs > pc2i.nChargeMobHInChI) {
    throw notPorted("FixMobileHRestoredStructure's charge move on fixed-H differences");
  }
  return done();
}
