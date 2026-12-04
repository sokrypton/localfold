/**
 * inchiRoundTrip(smiles): RDKit's
 *
 *     Chem.MolFromInchi(Chem.MolToInchi(Chem.MolFromSmiles(smiles)))
 *
 * without RDKit or the InChI library (both ORACLES, docs/SMILES.md), for
 * BioEmu2's SMILES ligands (bioemu2_features.py `smiles_template`). The
 * generation half - the molecule RDKit hands the library (inchi-order.js
 * `inchiInput`), its normalisation (inchi-norm.js), the canonical numbering
 * (inchi-canon.js) - produces what a standard InChI says, in canonical
 * numbering, without writing the string; the restoration half
 * (inchi-order.js `restoreParsed`) rebuilds the molecule from it as the
 * library and RDKit's InchiToMol do; the BioEmu2 names come off RDKit's
 * CanonicalRankAtoms of it (canon-rank.js), exactly as the featuriser loops.
 *
 * The C++ twin is colabfold-cuda's cpp/featurise/inchi_order.h.
 */

import { inchiInput, restoreParsed, rdkitMoleculeOf, bioemu2Names, tagsFor, stereoOfParsed } from "./inchi-order.js";
import { inchiNormalize } from "./inchi-norm.js";
import { canonicalNumbering, orderComponents } from "./inchi-canon.js";
import { ELEMENT_SYMBOLS } from "../af3/featurise/ccd-component.js";

const symbolOf = (z) => {
  const s = ELEMENT_SYMBOLS[z - 1];
  return s.length === 1 ? s : s[0] + s.slice(1).toLowerCase();
};

/**
 * The standard InChI's content for a SMILES, as parseInchi would return it,
 * plus `order`: for each canonical atom (components concatenated) its input
 * (SMILES, RDKit-order) atom.
 */
export function inchiLayers(smiles) {
  const input = inchiInput(smiles);
  if (input.atoms.some((a) => a.isotope)) throw new Error("inchi-roundtrip: isotopes are not ported");
  const norm = inchiNormalize({ atoms: input.atoms, bonds: input.bonds });
  const stereo0D = stereo0DOf(input);
  const components = [];
  const orders = [];
  const order = [];
  for (const c of norm.components) {
    // an endpoint whose group did not survive (CountTautomerGroups) is an
    // ordinary atom with its own hydrogens
    const comp = { ...c.comp, atoms: c.comp.atoms.map((a) => (a.endpoint > c.comp.tgroups.length
      ? { ...a, endpoint: 0, numH: a.totalH } : a)) };
    const n = comp.atoms.length;
    const local = new Map(c.atoms.map((x, i) => [x, i]));
    // an explicit [H] the library removed is atom atoms.length + k to the stereo
    (c.comp.removedH ?? []).forEach((h, k) => local.set(h.origIndex, c.comp.atoms.length + k));
    comp.atoms = comp.atoms.map((a, i) => ({ ...a, hTotal: a.totalH, inpEndpoint: c.comp.atoms[i].endpoint }));
    comp.stereo0D = [];
    for (const s0 of stereo0D) {
      if (!s0.neighbor.every((x) => local.has(x))) continue;
      if (s0.central !== undefined && !local.has(s0.central)) continue;   // a centre in another component
      comp.stereo0D.push({ ...s0, central: s0.central === undefined ? undefined : local.get(s0.central),
        neighbor: s0.neighbor.map((x) => local.get(x)) });
    }
    const can = canonicalNumbering(comp);
    const at = new Array(n);
    for (let i = 0; i < n; i += 1) at[can.rank[i] - 1] = i;
    const out = {
      atoms: at.map((i) => symbolOf(comp.atoms[i].z)),
      bonds: [],
      fixedH: at.map((i) => (comp.atoms[i].endpoint ? 0 : comp.atoms[i].numH)),
      groups: [],
      charge: c.charge,
      stereoBonds: (can.stereoBonds ?? []).map((b) => ({ a: b.rankA - 1, b: b.rankB - 1, parity: b.parity })),
      stereoCentres: (can.stereoCentres ?? []).map((t) => ({ atom: t.rank - 1, parity: t.parity })),
      inverted: !!can.inverted,
      compInv2Abs: can.compInv2Abs ?? 0,
    };
    for (let i = 0; i < n; i += 1) {
      for (const j of comp.atoms[i].neighbors) {
        if (i < j) out.bonds.push([can.rank[i] - 1, can.rank[j] - 1]);
      }
    }
    const tg = comp.tgroups.map((g, k) => ({ g, k }));
    tg.sort((x, y) => can.tgroupRank[x.k] - can.tgroupRank[y.k]);
    out.groups = tg.map(({ g }) => ({
      hydrogens: g.numH, minus: g.numMinus,
      endpoints: g.endpoints.map((e) => can.rank[e] - 1).sort((x, y) => x - y),
    }));
    components.push(out);
    orders.push(at.map((i) => c.atoms[i]));
  }
  // the library writes components in CompINChI2 order, not in input order
  const sorted = orderComponents(components);
  for (const k of sorted) order.push(...orders[k]);
  return { components: sorted.map((k) => components[k]), protons: norm.protons, layers: {}, order, input };
}

/**
 * {atoms: [{element, charge}], bonds: [{from, to, order}], order, bioemu2:
 * {names, element, charge, bonds}} - the round trip's molecule in its own
 * atom order (InChI's canonical numbering), each atom's SMILES atom in
 * `order` (-1 for a hydrogen the round trip adds as an atom), and the
 * BioEmu2 template.
 */
export function inchiRoundTrip(smiles) {
  const layers = inchiLayers(smiles);
  const mol = restoreParsed(layers);
  const st = stereoOfParsed(layers);
  const view = rdkitMoleculeOf(mol, tagsFor(mol, st.centres), st.doubles);
  const n = view.heavyCount;
  const atoms = [];
  for (let i = 0; i < n; i += 1) atoms.push({ element: view.atoms[i].element, charge: view.atoms[i].charge });
  const bonds = view.bonds.filter((b) => b.a < n && b.b < n)
    .map((b) => ({ from: b.a, to: b.b, order: b.aromatic ? 4 : b.type }));
  const order = [];
  for (let i = 0; i < n; i += 1) order.push(i < layers.order.length ? layers.order[i] : -1);
  const heavy = [];
  for (let i = 0; i < n; i += 1) if (view.atoms[i].element !== 1) heavy.push(i);
  const index = new Map(heavy.map((i, k) => [i, k]));
  return {
    atoms, bonds, order, view, mol,
    bioemu2: {
      names: bioemu2Names(view),
      element: heavy.map((i) => view.atoms[i].element),
      charge: heavy.map((i) => view.atoms[i].charge),
      bonds: bonds.filter((b) => index.has(b.from) && index.has(b.to)).map((b) => [index.get(b.from), index.get(b.to)]),
    },
  };
}

/**
 * MolToInchi's stereo0D for RDKit's molecule: a tetrahedral entry per tagged
 * centre (neighbours in RDKit's order, the centre itself first when it has
 * three; CW is EVEN at four explicit neighbours, CCW at three) and a
 * double-bond entry [L, a, b, R] per E/Z bond, ODD when L and R are cis.
 */
function stereo0DOf(input) {
  const { graph, view } = input;
  const n = view.heavyCount;
  const out = [];
  for (let i = 0; i < n; i += 1) {
    const tag = view.atoms[i].tag;
    if (tag !== 1 && tag !== 2) continue;
    const nb = view.atomBonds[i].map((b) => (view.bonds[b].a === i ? view.bonds[b].b : view.bonds[b].a))
      .filter((x) => x < n);
    const total = view.atomBonds[i].length;
    if (total < 3 || total > 4) continue;
    const neighbor = nb.length === 3 ? [i, ...nb] : nb;
    const parity = nb.length === 4 ? (tag === 1 ? "even" : "odd") : (tag === 2 ? "even" : "odd");
    out.push({ type: "t", central: i, neighbor, parity });
  }
  const around = graph.atoms.map(() => []);
  graph.bonds.forEach((b) => { around[b.from].push(b.to); around[b.to].push(b.from); });
  const flip = (d) => (d === "/" ? "\\" : "/");
  const going = (x, y) => {
    const b = graph.bonds.find((q) => (q.from === x && q.to === y) || (q.from === y && q.to === x));
    if (!b || !b.direction) return null;
    return b.from === x ? b.direction : flip(b.direction);
  };
  view.bonds.forEach((b) => {
    if (b.stereo !== 2 && b.stereo !== 3) return;
    if (b.a >= n || b.b >= n) return;
    const a = Math.min(b.a, b.b);
    const c = Math.max(b.a, b.b);
    const L = around[a].find((x) => x !== c && going(x, a) !== null);
    const R = around[c].find((x) => x !== a && going(c, x) !== null);
    if (L === undefined || R === undefined) throw new Error("inchi-roundtrip: a double bond's E/Z without marks");
    const cis = going(L, a) !== going(c, R);
    out.push({ type: "b", neighbor: [L, a, c, R], parity: cis ? "odd" : "even" });
  });
  return out;
}
