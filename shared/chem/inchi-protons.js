/**
 * The InChI library's proton balance on a restored structure (InChI 1.07.3):
 * what GetStructFromINCHI does with a standard InChI's /p layer once every
 * component's bonds are restored.
 *
 *   AddProtonAndIsoHBalanceToMobHStruct (ichirvr7.c)  the protons left to place:
 *       /p minus what re-InChIfying each restored component removes again
 *   AddRemProtonsInRestrStruct (ichirvr4.c)           component after component
 *   AddRemoveProtonsRestr (ichi_bns.c)                where in a component
 *   MakeProtonComponent (ichirvr4.c)                  bare protons (InChI=1S/p+1)
 *
 * The library is an ORACLE here, never a dependency (docs/SMILES.md); this is
 * a port of its arithmetic, integer and in its order, for the C++ twin in
 * colabfold-cuda's cpp/featurise/inchi_order.h.
 *
 * nNumRemovedProtonsByRevrs - the protons FixMobileHRestoredStructure moved
 * while restoring a component - comes from inchi-fixmobh.js. Not ported: the
 * Fixed-H and reconnected (/r) layers, which a standard InChI does not have,
 * and isotopic protons (AddRemIsoProtonsInRestrStruct; an /i layer is
 * refused upstream).
 */

import {
  inchiReInchify, newInpAtom, getAtomChargeType, markAtType, getEndpointValence, isCenterpointElem,
  AaTypMask, ArTypMask, PR_SIMPLE_TYP, PR_SIMPLE_MSK, AA_HARD_TYP_CO, AA_HARD_MSK_CO,
  ATT_ATOM_N, ATBIT_NP_H, ATTOT_TOT_CHARGE, ATTOT_ARRAY_LEN, FLAG_PROTON_AC_HARD_ADDED,
  BOND_TYPE_SINGLE, BOND_TYPE_DOUBLE,
} from "./inchi-norm.js";

const ALLENE_ELEMENTS = ["C", "Si", "Ge"]; // bCanAtomBeMiddleAllene / bCanAtomBeTerminalAllene, uncharged

/**
 * RestoreAtomConnectionsSetStereo's stereo marks on one component: every /b
 * end gets an sb_parity, every /t atom a p_parity - except an allene centre,
 * whose parity goes on its two terminal atoms as sb_parity. Any parity
 * (+, -, ?, u) is a mark. Counted before the stereo atoms' hydrogens are made
 * explicit, so valence + /h hydrogens is the library's valence + num_H.
 */
export function stereoMarks(comp) {
  const n = comp.atoms.length;
  const valence = new Array(n).fill(0);
  const neighbor = [];
  for (let i = 0; i < n; i += 1) neighbor.push([]);
  for (const [a, b] of comp.bonds) {
    valence[a] += 1; valence[b] += 1;
    neighbor[a].push(b); neighbor[b].push(a);
  }
  for (const nb of neighbor) nb.sort((x, y) => x - y);
  const sbParity = new Array(n).fill(0);
  const pParity = new Array(n).fill(0);
  const allene = (i) => ALLENE_ELEMENTS.includes(comp.atoms[i]);
  for (const c of comp.stereoCentres ?? []) {
    const v = c.atom;
    if (valence[v] === 2 && comp.fixedH[v] === 0 && allene(v)) {
      const jv = neighbor[v][0];
      const jn = neighbor[v][1];
      if (valence[jv] + comp.fixedH[jv] === 3 && allene(jv) && valence[jn] + comp.fixedH[jn] === 3 && allene(jn)) {
        sbParity[jv] = 1;
        sbParity[jn] = 1;
        continue;
      }
    }
    pParity[v] = 1;
  }
  for (const sb of comp.stereoBonds ?? []) {
    sbParity[sb.a] = 1;
    sbParity[sb.b] = 1;
  }
  return { sbParity, pParity };
}

/** a restored atom (inchi-restore.js's form) as the library's inp_ATOM, hydrogens disconnected */
function inpAtomOf(a, sbParity, pParity) {
  const x = newInpAtom();
  x.el_number = a.z;
  x.valence = a.valence;
  for (let j = 0; j < a.valence; j += 1) {
    x.neighbor[j] = a.neighbor[j];
    x.bond_type[j] = a.bondType[j];
  }
  x.chem_bonds_valence = a.chemBondsValence;
  x.num_H = a.numH;
  x.charge = a.charge;
  x.radical = a.radical;
  x.endpoint = a.endpoint;
  x.sb_parity[0] = sbParity;
  x.p_parity = pParity;
  return x;
}

/** bHasChargedNeighbor */
function hasChargedNeighbor(at, iat) {
  for (let i = 0; i < at[iat].valence; i += 1) if (at[at[iat].neighbor[i]].charge) return 1;
  return 0;
}

/**
 * AddRemoveProtonsRestr: place up to |numProt.v| protons on (numProt.v > 0) or
 * off (< 0) one component; numProt.v is left with what could not be placed.
 * Returns the number of atoms changed. The library's `mask && AaTypMask[...]`
 * (a logical, not a bitwise, and) is kept.
 */
export function addRemoveProtonsRestr(at, numAtoms, numProt, nNumProtAddedByRestr, bNormalizationFlags, numTg) {
  const totals = new Array(ATTOT_ARRAY_LEN).fill(0);
  const mask = { v: 0 };
  let numSuccess = 0;
  let type;
  markAtType(at, numAtoms, totals);
  let maxJAa = 0;
  while (AaTypMask[2 * maxJAa]) maxJAa += 1;
  let maxJAr = 0;
  while (ArTypMask[2 * maxJAr]) maxJAr += 1;

  if (numProt.v < 0 && totals[ATTOT_TOT_CHARGE] - nNumProtAddedByRestr <= 0) {
    for (let i = 0; i < numAtoms && numProt.v; i += 1) {
      if (at[i].sb_parity[0] || at[i].p_parity || at[i].charge || !at[i].num_H || at[i].radical
          || hasChargedNeighbor(at, i)) continue;
      at[i].charge -= 1; at[i].num_H -= 1;
      type = getAtomChargeType(at, i, null, mask, 0);
      at[i].charge += 1; at[i].num_H += 1;
      if (type) {
        let ok = 0;
        for (let j = 0; j < maxJAa; j += 1) {
          if ((ok = ((type & AaTypMask[2 * j]) && (mask.v && AaTypMask[2 * j + 1])) ? 1 : 0)) break;
        }
        if (ok) {
          getAtomChargeType(at, i, totals, mask, 1);
          at[i].charge -= 1; at[i].num_H -= 1;
          getAtomChargeType(at, i, totals, mask, 0);
          numProt.v += 1;
          numSuccess += 1;
        }
      }
    }
  }

  if (numProt.v < 0 && numTg && totals[ATTOT_TOT_CHARGE] - nNumProtAddedByRestr <= 0) {
    for (let i = 0; i < numAtoms; i += 1) {
      if (!at[i].endpoint || at[i].sb_parity[0] || at[i].p_parity || at[i].radical || at[i].charge
          || hasChargedNeighbor(at, i)) continue;
      if (at[i].valence !== 1 || at[i].bond_type[0] !== BOND_TYPE_DOUBLE || at[i].num_H
          || getEndpointValence(at[i].el_number) !== 2) continue;
      const centp = at[i].neighbor[0];
      if (at[centp].sb_parity[0] || at[centp].p_parity || !isCenterpointElem(at[centp].el_number)) continue;
      for (let k = 0; k < at[centp].valence; k += 1) {
        if (at[centp].bond_type[k] !== BOND_TYPE_SINGLE) continue;
        const endp2 = at[centp].neighbor[k];
        if (at[endp2].endpoint !== at[i].endpoint || !at[endp2].num_H || at[endp2].charge
            || at[endp2].sb_parity[0] || at[endp2].p_parity
            || at[endp2].valence !== at[endp2].chem_bonds_valence
            || at[endp2].chem_bonds_valence + at[endp2].num_H !== 3
            || getEndpointValence(at[endp2].el_number) !== 3) continue;
        let i0 = 0;
        while (i0 < at[centp].valence && i !== at[centp].neighbor[i0]) i0 += 1;
        let k0 = 0;
        while (k0 < at[endp2].valence && centp !== at[endp2].neighbor[k0]) k0 += 1;
        if (i0 === at[centp].valence || k0 === at[endp2].valence) throw new Error("inchi-protons: RI_ERR_PROGR");
        getAtomChargeType(at, i, totals, mask, 1);
        getAtomChargeType(at, endp2, totals, mask, 1);
        at[i].bond_type[0] -= 1;
        at[centp].bond_type[i0] -= 1;
        at[i].chem_bonds_valence -= 1;
        at[i].charge -= 1;
        at[endp2].bond_type[k0] += 1;
        at[centp].bond_type[k] += 1;
        at[endp2].chem_bonds_valence += 1;
        at[endp2].num_H -= 1;
        numProt.v += 1;
        numSuccess += 1;
        getAtomChargeType(at, i, totals, mask, 0);
        getAtomChargeType(at, endp2, totals, mask, 0);
      }
    }
  }

  if (numProt.v > 0) {
    for (let i = 0; i < numAtoms && numProt.v && totals[ATTOT_TOT_CHARGE] - nNumProtAddedByRestr >= 0; i += 1) {
      if (at[i].sb_parity[0] || at[i].p_parity || at[i].num_H || at[i].charge !== -1 || at[i].radical
          || hasChargedNeighbor(at, i)) continue;
      at[i].charge += 1; at[i].num_H += 1;
      type = getAtomChargeType(at, i, null, mask, 0);
      at[i].charge -= 1; at[i].num_H -= 1;
      if (type) {
        let ok = 0;
        for (let j = 0; j < maxJAr; j += 1) {
          if ((ok = ((type & ArTypMask[2 * j]) && (mask.v && ArTypMask[2 * j + 1])) ? 1 : 0)) break;
        }
        if (ok) {
          getAtomChargeType(at, i, totals, mask, 1);
          at[i].charge += 1; at[i].num_H += 1;
          getAtomChargeType(at, i, totals, mask, 0);
          numProt.v -= 1;
          numSuccess += 1;
        }
      }
    }
    for (let i = 0; i < numAtoms && numProt.v; i += 1) {
      if (at[i].sb_parity[0] || at[i].p_parity || at[i].charge || at[i].radical
          || hasChargedNeighbor(at, i)) continue;
      at[i].num_H += 1; at[i].charge += 1;
      type = getAtomChargeType(at, i, null, mask, 0);
      const ok = (PR_SIMPLE_TYP & type) && (PR_SIMPLE_MSK & mask.v);
      at[i].num_H -= 1; at[i].charge -= 1;
      if (ok) {
        getAtomChargeType(at, i, totals, mask, 1);
        at[i].num_H += 1; at[i].charge += 1;
        getAtomChargeType(at, i, totals, mask, 0);
        numProt.v -= 1;
        numSuccess += 1;
      }
    }
  }

  if (numProt.v < 0 && (bNormalizationFlags & FLAG_PROTON_AC_HARD_ADDED) && numTg === 1
      && totals[ATTOT_TOT_CHARGE] - nNumProtAddedByRestr <= 0) {
    let acceptors = 0;
    let donors = 0;
    for (let i = 0; i < numAtoms; i += 1) {
      if (!at[i].endpoint || at[i].radical || at[i].sb_parity[0] || at[i].p_parity
          || hasChargedNeighbor(at, i)) continue;
      type = getAtomChargeType(at, i, null, mask, 0);
      if ((type & AA_HARD_TYP_CO) && (mask.v & AA_HARD_MSK_CO)) acceptors += 1;
      else if (type === ATT_ATOM_N && mask.v === ATBIT_NP_H && !at[i].charge
          && at[i].valence === at[i].chem_bonds_valence) donors += 1;
    }
    const numMax = Math.min(acceptors, donors);
    for (let i = 0, done = 0; i < numAtoms && done < numMax && numProt.v < 0; i += 1) {
      if (!at[i].endpoint || at[i].radical || at[i].sb_parity[0] || at[i].p_parity
          || hasChargedNeighbor(at, i)) continue;
      type = getAtomChargeType(at, i, null, mask, 0);
      if (type === ATT_ATOM_N && mask.v === ATBIT_NP_H && !at[i].charge
          && at[i].valence === at[i].chem_bonds_valence) {
        getAtomChargeType(at, i, totals, mask, 1);
        at[i].num_H -= 1; at[i].charge -= 1;
        getAtomChargeType(at, i, totals, mask, 0);
        numProt.v += 1;
        done += 1;
        numSuccess += 1;
      }
    }
  }
  return numSuccess;
}

/** a restored component in inchiNormalizeInp's form, for its re-InChIfication */
function reInchifyInput(out) {
  return out.map((a) => ({
    z: a.z,
    neighbors: a.neighbor.slice(0, a.valence),
    bondTypes: a.bondType.slice(0, a.valence),
    chemBondsValence: a.chemBondsValence,
    numH: a.numH,
    charge: a.charge,
    radical: a.radical,
  }));
}

/**
 * The /p layer on a restored structure, run for every InChI as the library
 * runs it (a component's re-InChIfication can remove protons the /p layer
 * does not list). `restored[k]` is component k's atoms as inchi-restore.js
 * leaves them (z, valence, neighbor, bondType, chemBondsValence, numH,
 * charge, radical, endpoint), changed in place; `byRevrs[k]` is its
 * nNumRemovedProtonsByRevrs (inchi-fixmobh.js). Returns the number of bare
 * protons (H+) to add as a last component, which the library makes only when
 * the InChI has no other component.
 * `trace`, when given, receives what the library's own trace would print.
 */
export function restoreProtons(parsed, restored, byRevrs, trace = null) {
  const comps = parsed.components;
  let numProt = parsed.protons;
  const info = [];
  for (let k = 0; k < comps.length; k += 1) {
    // AddProtonAndIsoHBalanceToMobHStruct: what re-InChIfying removes again
    const r = inchiReInchify(reInchifyInput(restored[k]));
    info.push(r);
    if (trace) trace.push(`BAL k=${k} total=${numProt} byNorm=${r.removedProtons} byRevrs=${byRevrs[k]}`);
    numProt -= r.removedProtons;
  }
  if (!numProt) return 0;
  const box = { v: numProt };
  for (let k = 0; k < comps.length && box.v; k += 1) {
    const out = restored[k];
    const n = out.length;
    if (!n) continue;
    const marks = stereoMarks(comps[k]);
    const at = out.map((a, i) => inpAtomOf(a, marks.sbParity[i] ?? 0, marks.pParity[i] ?? 0));
    if (trace) trace.push(`PROT comp=${k} num_prot=${box.v} added_by_revrs=${-byRevrs[k]} flags=${info[k].flags.toString(16)} num_tg=${info[k].numTGroups}`, ...dump("PB", at));
    const ret = addRemoveProtonsRestr(at, n, box, -byRevrs[k], info[k].flags, info[k].numTGroups);
    if (trace) trace.push(`PA ret=${ret} num_prot=${box.v}`, ...dump("PAT", at));
    for (let i = 0; i < n; i += 1) {
      const a = out[i];
      a.numH = at[i].num_H;
      a.charge = at[i].charge;
      a.chemBondsValence = at[i].chem_bonds_valence;
      for (let j = 0; j < a.valence; j += 1) a.bondType[j] = at[i].bond_type[j];
    }
  }
  // MakeProtonComponent: only the deleted (proton) component of an InChI with no formula
  if (box.v > 0 && comps.length === 0) return box.v;
  return 0;
}

function dump(tag, at) {
  const lines = [`${tag} ${at.length}`];
  at.forEach((a, i) => {
    const nb = [];
    for (let j = 0; j < a.valence; j += 1) nb.push(`${a.neighbor[j]}:${a.bond_type[j]}`);
    lines.push(` a ${i} el=${a.el_number} v=${a.valence} cbv=${a.chem_bonds_valence} H=${a.num_H} ch=${a.charge} rad=${a.radical} ep=${a.endpoint} sb=${a.sb_parity[0]} p=${a.p_parity} nb=${nb.join(",")}`);
  });
  return lines;
}
