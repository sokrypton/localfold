/**
 * The layers of a standard InChI that its structure restoration reads.
 *
 * 🔴 NOT THE InChI LIBRARY (an ORACLE here, docs/SMILES.md). This reads the
 * string the InChI library writes - formula, connections, hydrogens, charge,
 * protons and stereo - into canonical numbering, so that a restoration ported
 * from it (shared/chem/inchi-restore.js) can be tested against the library's
 * own strings, one layer at a time. The C++ twin is colabfold-cuda's
 * cpp/featurise/inchi_order.h.
 */

const ELEMENT = /([A-Z][a-z]?)(\d*)/g;

/** One component's formula: element symbols in written (Hill) order, H counted apart. */
function parseFormula(text) {
  const atoms = [];
  let hydrogens = 0;
  for (const [, symbol, count] of text.matchAll(ELEMENT)) {
    const n = count === "" ? 1 : Number(count);
    if (symbol === "H") hydrogens += n;
    else for (let k = 0; k < n; k += 1) atoms.push(symbol);
  }
  return { atoms, hydrogens };
}

/** "2*a;b" style component lists, expanded to `count` entries. */
function expandComponents(text, count) {
  const out = [];
  if (text === undefined) return new Array(count).fill("");
  for (const part of text.split(";")) {
    const m = part.match(/^(\d+)\*(.*)$/);
    if (m) for (let k = 0; k < Number(m[1]); k += 1) out.push(m[2]);
    else out.push(part);
  }
  while (out.length < count) out.push("");
  return out;
}

function parseConnections(text) {
  const bonds = [];
  const stack = [];
  let prev = null;
  let i = 0;
  while (i < text.length) {
    const c = text[i];
    if (c >= "0" && c <= "9") {
      let j = i;
      while (j < text.length && text[j] >= "0" && text[j] <= "9") j += 1;
      const n = Number(text.slice(i, j)) - 1;
      if (prev !== null) bonds.push([prev, n]);
      prev = n;
      i = j;
      continue;
    }
    if (c === "(") stack.push(prev);
    else if (c === ",") prev = stack[stack.length - 1];
    else if (c === ")") prev = stack.pop();
    i += 1;
  }
  return bonds;
}

function parseAtomList(text) {
  const out = [];
  for (const part of text.split(",")) {
    if (part === "") continue;
    const m = part.match(/^(\d+)-(\d+)$/);
    if (m) for (let k = Number(m[1]); k <= Number(m[2]); k += 1) out.push(k - 1);
    else out.push(Number(part) - 1);
  }
  return out;
}

/** "/h" of one component: fixed H per atom and the mobile groups. */
function parseHydrogens(text, n) {
  const fixedH = new Array(n).fill(0);
  const groups = [];
  let rest = text;
  // mobile groups "(H2,3,4)", "(H-,12,17)", "(H3-2,1,2,3)"
  rest = rest.replace(/\(H(\d*)(-(\d*))?,([0-9,]+)\)/g, (_, h, minus, m, list) => {
    groups.push({
      hydrogens: h === "" ? 1 : Number(h),
      minus: minus === undefined ? 0 : (m === "" ? 1 : Number(m)),
      endpoints: list.split(",").map((x) => Number(x) - 1),
    });
    return "";
  });
  // "3-7H,2H2,1,4H3": a list then H<count>
  for (const m of rest.matchAll(/([0-9,\-]+)H(\d*)/g)) {
    const count = m[2] === "" ? 1 : Number(m[2]);
    for (const a of parseAtomList(m[1])) fixedH[a] += count;
  }
  return { fixedH, groups };
}

/**
 * A standard InChI as components in canonical order. Each component:
 * {atoms: [symbol], hydrogens, bonds: [[a, b]] (0-based, component-local),
 * fixedH: [count], groups: [{hydrogens, minus, endpoints}], charge,
 * stereo: {b, t, m, s}}; plus the whole string's `protons` (/p).
 */
export function parseInchi(inchi) {
  const body = inchi.replace(/^InChI=1S?\//, "");
  // a bare proton is "InChI=1S/p+1": no formula, only the /p layer
  const layers = body.split("/");
  if (layers[0].startsWith("p")) layers.unshift("");
  const formula = layers[0];
  const comps = [];
  if (formula !== "") {
    for (const part of formula.split(".")) {
      const m = part.match(/^(\d+)([A-Z].*)$/);
      const times = m ? Number(m[1]) : 1;
      const f = parseFormula(m ? m[2] : part);
      for (let k = 0; k < times; k += 1) comps.push({ ...f, atoms: f.atoms.slice() });
    }
  }
  const layer = {};
  for (const l of layers.slice(1)) {
    const key = l[0];
    if (!(key in layer)) layer[key] = l.slice(1);
  }
  const n = comps.length;
  const c = expandComponents(layer.c, n);
  const h = expandComponents(layer.h, n);
  const q = expandComponents(layer.q, n);
  const b = expandComponents(layer.b, n);
  const t = expandComponents(layer.t, n);
  // /m is ONE character per component, '.' where it has no /t ("0..",
  // "11..." for two copies of a 2* component)
  const mm = layer.m === undefined ? [] : layer.m.split("");
  comps.forEach((comp, i) => {
    comp.bonds = parseConnections(c[i] ?? "");
    const hy = parseHydrogens(h[i] ?? "", comp.atoms.length);
    comp.fixedH = hy.fixedH;
    comp.groups = hy.groups;
    comp.charge = q[i] ? Number(q[i]) : 0;
    comp.stereo = { b: b[i] ?? "", t: t[i] ?? "", m: mm[i] ?? "" };
    comp.inverted = mm[i] === "1";
    comp.stereoBonds = (b[i] ?? "").split(",").filter((x) => x).map((x) => {
      const m = x.match(/^(\d+)-(\d+)([-+?u])$/);
      return { a: Number(m[1]) - 1, b: Number(m[2]) - 1, parity: m[3] };
    });
    comp.stereoCentres = (t[i] ?? "").split(",").filter((x) => x).map((x) => {
      const m = x.match(/^(\d+)([-+?u])$/);
      return { atom: Number(m[1]) - 1, parity: m[2] };
    });
  });
  return {
    components: comps,
    protons: layer.p ? Number(layer.p) : 0,
    stereoS: layer.s ?? "",
    layers: layer,
  };
}
