/**
 * The InChI library's balanced network search (ichi_bns.c), ported.
 *
 * 🔴 THIS IS NOT THE InChI LIBRARY AND DOES NOT LOAD IT. The library is an
 * ORACLE here (docs/SMILES.md). Its structure restoration (InChI -> molecule)
 * decides every bond order, hydrogen and charge of the molecule it returns
 * with W. Kocay and D. Stone's balanced network search ("An Algorithm for
 * Balanced Flows", J. Comb. Math. Comb. Comput. 19 (1995) 3-31), and WHICH
 * augmenting path it finds first - breadth first from the source, vertices
 * and edges in their index order - is what puts an amide's hydrogen on its
 * oxygen. So the search is ported line for line (InChI 1.07.3, MIT licence,
 * BalancedNetworkSearch and its helpers), with its vertex numbering
 * (s = 0, t = 1, x_i = 2i + 2, y_i = 2i + 3) and its flow conventions.
 *
 * The C++ twin is colabfold-cuda's cpp/featurise/inchi_order.h.
 */

export const NO_VERTEX = -2;
const BLOSSOM_BASE = -1;
const TREE_NOT_IN_M = 0;
const TREE_IN_2 = 1;
const TREE_IN_2BLOSS = 2;
const TREE_IN_1 = 3;
const PATH_MARK = 0x4000;
const FLOW_MASK = 0x3fff;
export const BNS_ERROR = -9999;
export const MAX_ALTP = 16;

const prim = (v) => v ^ 1;

/**
 * A balanced network: `vertices[i] = {cap, flow, type, edges: [edge index]}`
 * (cap and flow of the edge to s or t), `edges[k] = {n1, n12, cap, flow,
 * forbidden}` with n12 = neighbour1 ^ neighbour2.
 */
export class Network {
  constructor() {
    this.vertices = [];
    this.edges = [];
  }

  addVertex(cap, flow, type = 0) {
    this.vertices.push({ cap, flow, cap0: cap, flow0: flow, type, edges: [] });
    return this.vertices.length - 1;
  }

  addEdge(a, b, cap, flow) {
    const e = this.edges.length;
    this.edges.push({ n1: Math.min(a, b), n12: a ^ b, cap, flow, cap0: cap, flow0: flow,
      forbidden: 0 });
    this.vertices[a].edges.push(e);
    this.vertices[b].edges.push(e);
    return e;
  }

  other(e, v) { return this.edges[e].n12 ^ v; }
}

function degreeOf(net, v) {
  const i = (v >> 1) - 1;
  if (i >= 0) return net.vertices[i].cap > 0 ? net.vertices[i].edges.length + 1 : 0;
  return net.vertices.length;
}

function neighbourOf(net, v, neigh) {
  const i = v - 2;
  if (i >= 0) {
    if (neigh) {
      const ie = net.vertices[i >> 1].edges[neigh - 1];
      const e = net.edges[ie];
      if (!(e.cap & FLOW_MASK) || e.forbidden) return [NO_VERTEX, ie];
      return [(i ^ (2 * e.n12 + 1)) + 2, ie];
    }
    const n = v & 1;
    return [n, -(n + 1)];
  }
  if (!(net.vertices[neigh].cap & FLOW_MASK)) return [NO_VERTEX, 0];
  const n = 2 * neigh + 2 + (v & 1);
  return [n, -(n + 1)];
}

function secondVertex(net, se) {
  const [u, ie] = se;
  if (ie >= 0) return ((u - 2) ^ (2 * net.edges[ie].n12 + 1)) + 2;
  if (u <= 1) return -(1 + ie);
  return u % 2;
}

/** [edge object, backward, s_or_t] for the directed edge u -> v. */
function edgePointer(net, u, v, iuv) {
  const i = (u >> 1) - 1;
  const j = (v >> 1) - 1;
  if (i >= 0) {
    if (j >= 0) {
      if ((u + v) % 2) return [net.edges[iuv], u & 1, 0];
    } else if (v >= 0 && !((u + v) % 2)) {
      return [net.vertices[i], !(v & 1) ? 1 : 0, v + 3];
    }
  } else if (j >= 0 && u >= 0 && !((u + v) % 2)) {
    return [net.vertices[j], u & 1, u + 1];
  }
  throw new Error("inchi-bns: wrong edge");
}

function rescap(net, u, v, iuv) {
  const [e, back] = edgePointer(net, u, v, iuv);
  const f = e.flow & FLOW_MASK;
  return back ? f : e.cap - f;
}

function rescapMark(net, u, v, iuv) {
  const [e, back] = edgePointer(net, u, v, iuv);
  let f = e.flow & FLOW_MASK;
  if (!back) f = e.cap - f;
  if (e.flow & PATH_MARK) {
    net.notSimple += 1;
    f = Math.trunc(f / 2);
  } else {
    e.flow |= PATH_MARK;
  }
  return f;
}

function augmentEdge(net, u, v, iuv, deltaIn, reverse, change) {
  const [e, back, sOrT] = edgePointer(net, u, v, iuv);
  let delta = back ? -deltaIn : deltaIn;
  let f = (e.flow & FLOW_MASK) + delta;
  if (!delta) {
    e.flow &= ~PATH_MARK;
    return f;
  }
  if (f < 0 || f > e.cap) throw new Error("inchi-bns: flow out of range");
  if (!change) f -= delta;
  e.flow = (e.flow & ~(PATH_MARK | FLOW_MASK)) + f;
  // the ALTP record (RunBnsTestOnce reads the path): the edges between
  // vertices in path order, only while a caller asks for them
  if (!sOrT && net.altPath) net.altPath.push(iuv);
  if (sOrT) {
    const atom = (x) => (x >> 1) - 1;
    if (reverse) {
      if (sOrT === 1) net.altEnd = atom(v);
      else if (sOrT === 4) { net.altStart = atom(u); net.altDelta = delta; }
    } else if (sOrT === 1) { net.altStart = atom(v); net.altDelta = delta; }
    else if (sOrT === 4) net.altEnd = atom(u);
  }
  return f;
}

function findBase(u, base) {
  if (base[u] === NO_VERTEX) return NO_VERTEX;
  if (base[u] === BLOSSOM_BASE) return u;
  const b = findBase(base[u], base);
  base[u] = b;
  return b;
}

function pathToS(x, sw, base) {
  const path = [x];
  while (x !== 0) {
    x = findBase(sw[x][0], base);
    path.push(x);
    if (path.length > 100000) throw new Error("inchi-bns: path");
  }
  return path;
}

function makeBlossom(net, st, u, v, iuv, bu, bv) {
  const { sw, base, tree, scanQ } = st;
  const pu = pathToS(bu, sw, base);
  const pv = pathToS(bv, sw, base);
  let i = pu.length - 1;
  let j = pv.length - 1;
  while (i >= 0 && j >= 0 && pu[i] === pv[j]) { i -= 1; j -= 1; }
  i += 1;
  let w = pu[i];
  let z = sw[w][0];
  let izw = sw[w][1];
  while (w !== 0 && rescap(net, z, w, izw) >= 2) {
    i += 1;
    w = pu[i];
    z = sw[w][0];
    izw = sw[w][1];
  }
  const mark = (x, m) => { if (tree[x] < m) tree[x] = m; };
  for (let k = i - 1; k >= 0; k -= 1) {
    const zz = pu[k];
    base[zz] = w;
    base[prim(zz)] = w;
    if (!(tree[prim(zz)] >= TREE_IN_2BLOSS)) {
      sw[prim(zz)] = [prim(v), iuv];
      scanQ.push(prim(zz));
      mark(prim(zz), TREE_IN_2BLOSS);
    }
  }
  for (let k = j; k >= 0; k -= 1) {
    const zz = pv[k];
    base[zz] = w;
    base[prim(zz)] = w;
    if (!(tree[prim(zz)] >= TREE_IN_2BLOSS)) {
      sw[prim(zz)] = [u, iuv];
      scanQ.push(prim(zz));
      mark(prim(zz), TREE_IN_2BLOSS);
    }
  }
  if (!(tree[prim(w)] >= TREE_IN_2BLOSS)) {
    sw[prim(w)] = [u, iuv];
    scanQ.push(prim(w));
    mark(prim(w), TREE_IN_2BLOSS);
  }
  return w;
}

function findPathCap(net, sw, x, y, deltaIn) {
  let delta = deltaIn;
  const w = sw[y][0];
  const z = secondVertex(net, sw[y]);
  const cap = rescapMark(net, w, z, sw[y][1]);
  if (cap < delta) delta = cap;
  if (w !== x) delta = Math.min(findPathCap(net, sw, x, w, delta), delta);
  if (z !== y) delta = Math.min(findPathCap(net, sw, prim(y), prim(z), delta), delta);
  return delta;
}

function pullFlow(net, sw, x, y, delta, reverse, change) {
  const w = sw[y][0];
  const z = secondVertex(net, sw[y]);
  const iwz = sw[y][1];
  if (reverse) {
    if (z !== y) pullFlow(net, sw, prim(y), prim(z), delta, 1 - reverse, change);
    augmentEdge(net, w, z, iwz, delta, reverse, change);
    if (w !== x) pullFlow(net, sw, x, w, delta, reverse, change);
  } else {
    if (w !== x) pullFlow(net, sw, x, w, delta, reverse, change);
    augmentEdge(net, w, z, iwz, delta, reverse, change);
    if (z !== y) pullFlow(net, sw, prim(y), prim(z), delta, 1 - reverse, change);
  }
}

/**
 * BalancedNetworkSearch: one augmenting path, breadth first from s. Returns
 * the augmentation (0 when none exists). `change` false finds the path and
 * leaves the flows as they were.
 */
export function balancedNetworkSearch(net, change = true) {
  const n2 = 2 * net.vertices.length + 2;
  const st = {
    sw: new Array(n2),
    base: new Array(n2).fill(NO_VERTEX),
    tree: new Array(n2).fill(TREE_NOT_IN_M),
    scanQ: [0],
  };
  for (let i = 0; i < n2; i += 1) st.sw[i] = [NO_VERTEX, 0];
  const { sw, base, tree, scanQ } = st;
  base[1] = 0;
  base[0] = BLOSSOM_BASE;
  tree[0] = TREE_IN_1;
  net.notSimple = 0;
  const mark = (x, m) => { if (tree[x] < m) tree[x] = m; };
  for (let k = 0; k < scanQ.length; k += 1) {
    const u = scanQ[k];
    let bu = findBase(u, base);
    const degree = degreeOf(net, u);
    for (let i = 0; i < degree; i += 1) {
      const [v, iuv] = neighbourOf(net, u, i);
      if (v === NO_VERTEX) continue;
      const isTreeEdge = sw[u][0] === v && secondVertex(net, sw[u]) === u;
      if (isTreeEdge) continue;
      const rc = rescap(net, u, v, iuv);
      if (rc <= 0) continue;
      const bv = findBase(v, base);
      if (bv === NO_VERTEX) {
        scanQ.push(v);
        mark(v, TREE_IN_1);
        mark(prim(v), TREE_IN_2);
        sw[v] = [u, iuv];
        base[prim(v)] = v;
        base[v] = BLOSSOM_BASE;
      } else if (tree[prim(v)] >= TREE_IN_2BLOSS
        && !(sw[prim(u)][0] === prim(v) && secondVertex(net, sw[prim(u)]) === prim(u))
        && bu !== bv) {
        const w = makeBlossom(net, st, u, v, iuv, bu, bv);
        bu = w;
        if (prim(w) === 1) {
          const delta = findPathCap(net, sw, 0, 1, 10000);
          pullFlow(net, sw, 0, 1, delta, 0, change);
          return delta;
        }
      }
    }
  }
  return 0;
}

/** RunBalancedNetworkSearch: up to MAX_ALTP augmentations; their sum. */
export function runBalancedNetworkSearch(net, change = true) {
  let sum = 0;
  for (let pass = 0; pass < MAX_ALTP; pass += 1) {
    const delta = balancedNetworkSearch(net, change);
    if (delta > 0) sum += Math.abs(delta);
    else break;
  }
  return sum;
}
