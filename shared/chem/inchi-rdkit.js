/**
 * What RDKit's `MolFromInchi` does to the InChI library's restored structure
 * before anyone sees it (External/INCHI-API/inchi.cpp, RDKit 2026.03.6):
 * `InchiToMol` adds the atoms in the library's order with their hydrogens as
 * explicit counts, every bond once from its lower atom, and then `cleanUp`
 * rewrites the valences RDKit will not sanitise - a neutral five-valent
 * nitrogen becomes the zwitterion RDKit writes (`N(=O)=O` -> `[N+](=O)[O-]`),
 * a four-valent N(-) gives up a double bond, and so on.
 *
 * 🔴 NOT RDKIT (an ORACLE here, docs/SMILES.md): a port of `cleanUp` and the
 * `_Valence*CleanUp*` rules it dispatches to, with the two pieces of RDKit
 * they lean on - `findAlternatingBonds` and `SubstructMatch` over a query of
 * at most seven atoms - re-derived. The S, Cl and Br rules are not ported:
 * a structure that would reach one throws, rather than come back unchanged.
 *
 * The C++ twin is colabfold-cuda's cpp/featurise/inchi_order.h.
 */

const SINGLE = 1;
const DOUBLE = 2;
const TRIPLE = 3;
const UNSPECIFIED = 0;

/**
 * mol = {atoms: [{z, charge, hs, radical}], bonds: [{a, b, type}]}; the
 * bonds in RDKit's order. Rewritten in place.
 */
export function inchiCleanUp(mol) {
  const n = mol.atoms.length;
  const atomBonds = Array.from({ length: n }, () => []);
  mol.bonds.forEach((b, k) => { atomBonds[b.a].push(k); atomBonds[b.b].push(k); });
  const other = (k, i) => (mol.bonds[k].a === i ? mol.bonds[k].b : mol.bonds[k].a);
  const ctx = { mol, atomBonds, other };
  const valence = (i) => atomBonds[i].reduce((s, k) => s + mol.bonds[k].type, 0) + mol.atoms[i].hs;
  for (let i = 0; i < n; i += 1) {
    const atom = mol.atoms[i];
    switch (atom.z) {
      case 7: {
        if (valence(i) === 4) {
          if (valence4NCleanUp1(ctx, i)) continue;
          if (atom.charge === -1 && valence4NCleanUp2(ctx, i)) continue;
          continue;
        }
        if (atom.charge) continue;
        if (valence(i) === 5) {
          void (valence5NCleanUp6(ctx, i) || valence5NCleanUp7(ctx, i)
            || valence5NCleanUp8(ctx, i) || valence5NCleanUp9(ctx, i)
            || valence5NCleanUpA(ctx, i) || valence5NCleanUp1(ctx, i)
            || valence5NCleanUp2(ctx, i) || valence5NCleanUp3(ctx, i)
            || valence5NCleanUp4(ctx, i) || valence5NCleanUp5(ctx, i, 8)
            || valence5NCleanUp5(ctx, i, 16) || valence5NCleanUp5(ctx, i, 9)
            || valence5NCleanUp5(ctx, i, 17) || valence5NCleanUpB(ctx, i));
        }
        break;
      }
      case 17: {
        const v = valence(i);
        if (v === 8 || v === 5 || v === 3) throw new Error(`inchi-rdkit: Cl valence ${v} clean-up is not ported`);
        break;
      }
      case 16: {
        const v = valence(i);
        if (v === 7 || v === 8) throw new Error(`inchi-rdkit: S valence ${v} clean-up is not ported`);
        break;
      }
      case 35: {
        if (valence(i) === 3 && atom.charge === 0 && atomBonds[i].length === 1
            && mol.atoms[other(atomBonds[i][0], i)].z === 34) {
          mol.bonds[atomBonds[i][0]].type = SINGLE;
        }
        break;
      }
      default:
        break;
    }
  }
  return mol;
}

/**
 * findAlternatingBonds: depth first from `current` through bonds alternating
 * nextType, then the other of SINGLE/DOUBLE, to an atom of element `z` and
 * charge `charge` reached by `endType`, at most `maxLen` bonds. Returns the
 * target and fills `path` (a stack: the LAST bond of the path on top... as
 * RDKit pushes it: the bond into the target first, the bond out of the start
 * last).
 */
function findAlternatingBonds(ctx, current, z, charge, nextType, endType, len, maxLen, lastBond, path, visited) {
  const { mol, atomBonds, other } = ctx;
  if (lastBond === null) { visited.clear(); path.length = 0; }
  visited.add(current);
  if (lastBond !== null && mol.atoms[current].z === z && mol.bonds[lastBond].type === endType
      && mol.atoms[current].charge === charge) {
    if (path.length === 0 || path.length > len) {
      path.length = 0;
      path.push(lastBond);
      return current;
    }
    return -1;
  }
  if (maxLen <= len) return -1;
  let target = -1;
  for (const k of atomBonds[current]) {
    const nb = other(k, current);
    if (visited.has(nb)) continue;
    const type = mol.bonds[k].type;
    if (type === nextType) {
      const following = nextType === SINGLE ? DOUBLE : SINGLE;
      const t = findAlternatingBonds(ctx, nb, z, charge, following, endType, len + 1, maxLen, k, path, visited);
      if (t >= 0) target = t;
    } else if (endType !== SINGLE && endType !== DOUBLE && type === endType) {
      const t = findAlternatingBonds(ctx, nb, z, charge, UNSPECIFIED, endType, len + 1, 0, k, path, visited);
      if (t >= 0) target = t;
    }
  }
  if (target >= 0) {
    if (lastBond !== null) path.push(lastBond);
    return target;
  }
  return -1;
}

/** Flip every bond of a path between SINGLE and DOUBLE (RDKit pops its stack: top first). */
function flipPath(ctx, path) {
  for (let s = path.length - 1; s >= 0; s -= 1) {
    const b = ctx.mol.bonds[path[s]];
    b.type = b.type === DOUBLE ? SINGLE : DOUBLE;
  }
}
const bondBetween = (ctx, x, y) => ctx.atomBonds[x].find((k) => ctx.other(k, x) === y);

/**
 * SubstructMatch(mol, query) with RDKit's defaults (uniquify): the distinct
 * atom sets, each as the first mapping found. query = {atoms: [z],
 * bonds: [[i, j, type]]}; a query atom matches on atomic number alone, a
 * query bond of UNSPECIFIED type matches any bond.
 */
function substructMatches(ctx, query) {
  const { mol, atomBonds, other } = ctx;
  const qn = query.atoms.length;
  const qAdj = Array.from({ length: qn }, () => []);
  for (const [i, j, type] of query.bonds) { qAdj[i].push([j, type]); qAdj[j].push([i, type]); }
  const seen = new Set();
  const out = [];
  const map = new Array(qn).fill(-1);
  const used = new Set();
  const bondOk = (x, y, type) => {
    const k = atomBonds[x].find((b) => other(b, x) === y);
    if (k === undefined) return false;
    return type === UNSPECIFIED || mol.bonds[k].type === type;
  };
  const extend = (qi) => {
    if (qi === qn) {
      const key = map.slice().sort((a, b) => a - b).join(",");
      if (!seen.has(key)) { seen.add(key); out.push(map.slice()); }
      return;
    }
    for (let t = 0; t < mol.atoms.length; t += 1) {
      if (used.has(t) || mol.atoms[t].z !== query.atoms[qi]) continue;
      let ok = true;
      for (const [qj, type] of qAdj[qi]) {
        if (qj < qi && !bondOk(map[qj], t, type)) { ok = false; break; }
      }
      if (!ok) continue;
      map[qi] = t; used.add(t);
      extend(qi + 1);
      used.delete(t); map[qi] = -1;
    }
  };
  extend(0);
  return out;
}

function valence4NCleanUp1(ctx, i) {
  const a = ctx.mol.atoms[i];
  if (a.z !== 7 || a.charge !== -1) return false;
  a.z = 50; a.charge = 0;
  const m = substructMatches(ctx, { atoms: [6, 7, 50, 7, 7],
    bonds: [[0, 1, SINGLE], [1, 2, DOUBLE], [2, 3, DOUBLE], [3, 4, SINGLE], [4, 0, DOUBLE]] });
  if (m.length !== 1) { a.z = 7; a.charge = -1; return false; }
  const [q0, q1, q2, q3, q4] = m[0];
  const set = (x, y, t) => { ctx.mol.bonds[bondBetween(ctx, x, y)].type = t; };
  set(q0, q1, DOUBLE); set(q1, q2, SINGLE); set(q2, q3, SINGLE); set(q3, q4, DOUBLE); set(q4, q0, SINGLE);
  a.z = 7; a.charge = -1;
  return true;
}

function valence4NCleanUp2(ctx, i) {
  const path = [];
  const t = findAlternatingBonds(ctx, i, 7, 0, DOUBLE, DOUBLE, 0, 1, null, path, new Set());
  if (t < 0) return false;
  ctx.mol.bonds[path[path.length - 1]].type = SINGLE;
  ctx.mol.atoms[i].charge = 0;
  ctx.mol.atoms[t].charge = -1;
  return true;
}

const isN5 = (ctx, i) => {
  const a = ctx.mol.atoms[i];
  const v = ctx.atomBonds[i].reduce((s, k) => s + ctx.mol.bonds[k].type, 0) + a.hs;
  return a.z === 7 && a.charge === 0 && v === 5;
};

function valence5NCleanUp6(ctx, i) {
  if (!isN5(ctx, i)) return false;
  const a = ctx.mol.atoms[i];
  a.z = 50;
  const m = substructMatches(ctx, { atoms: [6, 6, 50, 6, 6, 7, 6],
    bonds: [[0, 1, SINGLE], [1, 2, DOUBLE], [2, 3, DOUBLE], [3, 4, UNSPECIFIED], [4, 5, SINGLE],
      [5, 0, DOUBLE], [2, 6, SINGLE]] });
  if (m.length !== 1) { a.z = 7; return false; }
  const q = m[0];
  const set = (x, y, t) => { ctx.mol.bonds[bondBetween(ctx, q[x], q[y])].type = t; };
  set(0, 1, DOUBLE); set(1, 2, SINGLE); set(4, 5, DOUBLE); set(5, 0, SINGLE);
  a.z = 7; a.charge = 1;
  return true;
}

function valence5NCleanUp7(ctx, i) {
  const path = [];
  const target = findAlternatingBonds(ctx, i, 8, 0, DOUBLE, DOUBLE, 0, 5, null, path, new Set());
  if (target < 0) return false;
  if (!isN5(ctx, i)) return false;
  const a = ctx.mol.atoms[i];
  a.z = 50;
  const m = substructMatches(ctx, { atoms: [6, 6, 50, 7, 6, 8, 6],
    bonds: [[0, 1, UNSPECIFIED], [1, 2, DOUBLE], [2, 3, DOUBLE], [3, 4, SINGLE], [4, 5, SINGLE],
      [5, 0, SINGLE], [2, 6, SINGLE]] });
  if (m.length !== 1) { a.z = 7; return false; }
  const q = m[0];
  ctx.mol.bonds[bondBetween(ctx, q[1], q[2])].type = SINGLE;
  flipPath(ctx, path);
  ctx.mol.atoms[target].charge = -1;
  a.z = 7;
  return true;
}

function valence5NCleanUp8(ctx, i) {
  if (!isN5(ctx, i)) return false;
  const a = ctx.mol.atoms[i];
  a.z = 50;
  const m = substructMatches(ctx, { atoms: [6, 7, 6, 7, 7, 50],
    bonds: [[0, 1, SINGLE], [1, 2, DOUBLE], [2, 3, SINGLE], [3, 4, DOUBLE], [4, 0, SINGLE], [5, 0, DOUBLE]] });
  if (m.length !== 1) { a.z = 7; return false; }
  const q = m[0];
  const set = (x, y, t) => { ctx.mol.bonds[bondBetween(ctx, q[x], q[y])].type = t; };
  set(1, 2, SINGLE); set(2, 3, DOUBLE); set(3, 4, SINGLE); set(4, 0, DOUBLE); set(5, 0, SINGLE);
  ctx.mol.atoms[q[1]].charge = -1;
  a.z = 7; a.charge = 1;
  return true;
}

function valence5NCleanUp9(ctx, i) {
  if (!isN5(ctx, i)) return false;
  const a = ctx.mol.atoms[i];
  a.z = 50;
  const m = substructMatches(ctx, { atoms: [6, 7, 7, 6, 6, 50],
    bonds: [[0, 1, SINGLE], [1, 2, DOUBLE], [2, 3, SINGLE], [3, 4, DOUBLE], [4, 0, SINGLE], [5, 0, DOUBLE]] });
  if (m.length !== 1) { a.z = 7; return false; }
  const q = m[0];
  const set = (x, y, t) => { ctx.mol.bonds[bondBetween(ctx, q[x], q[y])].type = t; };
  set(0, 1, DOUBLE); set(1, 2, SINGLE); set(5, 0, SINGLE);
  ctx.mol.atoms[q[2]].charge = -1;
  a.z = 7; a.charge = 1;
  return true;
}

function valence5NCleanUpA(ctx, i) {
  if (!isN5(ctx, i)) return false;
  const matches = substructMatches(ctx, { atoms: [7, 7], bonds: [[0, 1, DOUBLE]] });
  if (!matches.length) return false;
  let best = null;
  for (const [m0, m1] of matches) {
    if (m0 === i || m1 === i) continue;
    ctx.mol.atoms[m0].z = 50; ctx.mol.atoms[m1].z = 50;
    const path = [];
    const t = findAlternatingBonds(ctx, i, 50, 0, DOUBLE, DOUBLE, 0, 9, null, path, new Set());
    if (t >= 0 && (best === null || path.length < best.length)) best = path.slice();
    ctx.mol.atoms[m0].z = 7; ctx.mol.atoms[m1].z = 7;
  }
  if (best && best.length) {
    flipPath(ctx, best);
    ctx.mol.atoms[i].charge = 1;
    return true;
  }
  return false;
}

function valence5NCleanUp1(ctx, i) {
  const path = [];
  const t = findAlternatingBonds(ctx, i, 7, 1, DOUBLE, DOUBLE, 0, 5, null, path, new Set());
  if (t < 0) return false;
  ctx.mol.atoms[t].charge = 0;
  flipPath(ctx, path);
  ctx.mol.atoms[i].charge = 1;
  return true;
}

function valence5NCleanUp2(ctx, i) {
  const path = [];
  const t = findAlternatingBonds(ctx, i, 7, -1, TRIPLE, SINGLE, 0, 2, null, path, new Set());
  if (t < 0) return false;
  const top = path[path.length - 1];
  const bond = ctx.mol.bonds[top];
  bond.type = SINGLE;
  ctx.mol.atoms[bond.a === i ? bond.b : bond.a].charge = -1;
  path.pop();
  ctx.mol.bonds[path[path.length - 1]].type = DOUBLE;
  ctx.mol.atoms[t].charge = 0;
  return true;
}

function valence5NCleanUp3(ctx, i) {
  const path = [];
  const t = findAlternatingBonds(ctx, i, 7, 0, DOUBLE, DOUBLE, 0, 1, null, path, new Set());
  if (t < 0) return false;
  const path2 = [];
  const t2 = findAlternatingBonds(ctx, i, 8, 0, DOUBLE, DOUBLE, 0, 1, null, path2, new Set());
  if (t2 < 0) {
    ctx.mol.atoms[t].charge = -1;
    ctx.mol.bonds[path[path.length - 1]].type = SINGLE;
    ctx.mol.atoms[i].charge = 1;
  }
  return true;
}

function valence5NCleanUp4(ctx, i) {
  const found = [];
  for (const k of ctx.atomBonds[i]) {
    const nb = ctx.other(k, i);
    if (ctx.mol.atoms[nb].z === 14 && ctx.mol.atoms[nb].charge === -1 && ctx.mol.bonds[k].type === DOUBLE) {
      if (found.length >= 2) return false;
      found.push([nb, k]);
    }
  }
  if (found.length !== 2) return false;
  for (const [nb, k] of found) { ctx.mol.atoms[nb].charge = 0; ctx.mol.bonds[k].type = SINGLE; }
  return true;
}

function valence5NCleanUp5(ctx, i, z) {
  const visited = new Set();
  const pathU = [];
  const pathC = [];
  const unchargedO = findAlternatingBonds(ctx, i, z, 0, DOUBLE, DOUBLE, 0, 7, null, pathU, visited);
  const chargedO = findAlternatingBonds(ctx, i, z, 1, DOUBLE, DOUBLE, 0, 7, null, pathC, visited);
  if (unchargedO < 0 && chargedO < 0) return false;
  const path = unchargedO < 0 ? pathC : pathU;
  if (unchargedO >= 0 && chargedO >= 0) {
    ctx.mol.atoms[chargedO].charge = 0;
    ctx.mol.atoms[chargedO].hs = 0;
  }
  ctx.mol.atoms[i].charge = 1;
  flipPath(ctx, path);
  if (unchargedO >= 0 && chargedO >= 0) ctx.mol.atoms[unchargedO].hs = 1;
  else if (unchargedO >= 0) ctx.mol.atoms[unchargedO].charge = -1;
  else ctx.mol.atoms[chargedO].charge = 0;
  return true;
}

function valence5NCleanUpB(ctx, i) {
  const path = [];
  const t = findAlternatingBonds(ctx, i, 6, 0, DOUBLE, DOUBLE, 0, 1, null, path, new Set());
  if (t < 0) return false;
  ctx.mol.atoms[t].charge = -1;
  ctx.mol.bonds[path[path.length - 1]].type = SINGLE;
  ctx.mol.atoms[i].charge = 1;
  return true;
}
