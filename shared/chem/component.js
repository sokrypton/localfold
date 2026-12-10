/**
 * A SMILES string, as the object `parseCcdComponent` would have returned.
 *
 * 🔴 THIS IS THE WHOLE INTEGRATION AND IT IS DELIBERATELY ONE FUNCTION. A
 * ligand reaches AF3's featuriser as
 * `{code, atoms: [{name, element, charge, x, y, z, leaving}], bonds: [{from,
 * to, order}]}` and as nothing else - the atomised tokens, `ref_pos`, the bond
 * matrix, the bond-order plane boltz2 reads, the chirality centres and
 * `bond-geometry.js`'s scoring all come off that one object. So SMILES support
 * is not a second featuriser or a second code path through the model: it is a
 * second way of producing this object, and everything downstream cannot tell
 * which one it got. `smilesComponent` is that producer.
 *
 * 🔴 AND ONLY AS MUCH CHEMISTRY AS THE MODELS READ. There is no canonical
 * SMILES here, no fingerprints, no descriptors, no substructure search, no
 * conformer ensemble and no force field - none of it reaches a model input.
 * What does: the element, the formal charge, the bonds with their orders, one
 * reference conformer, and the right enantiomer.
 */

import { canonicalRankAtoms } from "./canon-rank.js";
import { parseSmiles } from "./smiles.js";
import { rdkitBondOrders } from "./rdkit-view.js";
import { chiralCentres, doubleBondStereo } from "./stereo.js";
import {
  distanceBounds, smoothBounds, embedBounds, refineCoordinates, planarQuadruples,
  linearTriples,
} from "./conformer.js";
import { ELEMENT_SYMBOLS } from "../af3/featurise/ccd-component.js";

/**
 * Build a component from a SMILES string.
 *
 * @param {string} smiles
 * @param {object} [options]
 * @param {string} [options.code] what to call it; defaults to `LIG`
 * @param {number} [options.seed] overrides the seed derived from the string
 * @param {number} [options.attempts] how many embeddings to try
 * @param {(bounds: object, seed: number) => Float64Array} [options.embed]
 *   an alternative embedder
 * @param {(bounds: object, starts: Float64Array[], options: object) =>
 *   Promise<{coordinates: Float64Array, error: number}[]>} [options.refine]
 *   an alternative refiner - this is the seam `conformer.js` uses, so
 *   the GPU path is a parameter rather than a branch inside the chemistry, and
 *   the differential gate can run both over one set of bounds
 * @returns {{code: string, atoms: object[], bonds: object[], smiles: string,
 *            conformerError: number, attempts: number}}
 */
export async function smilesComponent(smiles, options = {}) {
  const graph = parseSmiles(smiles);
  const code = options.code ?? "LIG";
  // 🔴 THE GEOMETRY FOLLOWS THE PERCEIVED AROMATICITY, NOT THE LETTER CASE: a
  // Kekule SMILES (PubChem's) is the same molecule (colabfold-cpp 287d0b9)
  const orders = rdkitBondOrders(graph);
  graph.bonds.forEach((bond, k) => {
    if (orders[k] !== 4) return;
    bond.aromatic = true;
    graph.atoms[bond.from].aromatic = true;
    graph.atoms[bond.to].aromatic = true;
  });

  const bounds = distanceBounds(graph);
  const contradictions = smoothBounds(bounds);
  if (contradictions > 0) {
    // 🔴 REPORTED, NOT CLAMPED. A lower bound above its upper means the
    // geometry rules contradict each other for that pair, which is a bug in
    // the rules - quietly swapping them places the atom somewhere arbitrary
    // and the conformer comes out merely odd rather than obviously wrong.
    throw new Error(`${code}: ${contradictions} distance bound`
      + `${contradictions === 1 ? "" : "s"} contradict themselves after`
      + " smoothing; this molecule's geometry rules disagree");
  }

  const centres = chiralCentres(graph);
  const planar = planarQuadruples(graph, bounds.rings);
  const linear = linearTriples(graph, bounds.sigma, bounds.pi);
  const seed = options.seed ?? hashOf(smiles);
  const embed = options.embed ?? embedBounds;

  // 🔴 SEVERAL ATTEMPTS, BECAUSE ONE EMBEDDING CAN LAND IN A LOCAL MINIMUM IT
  // CANNOT DESCEND OUT OF - most often with a ring threaded through another
  // ring, which no amount of gradient will undo. Each attempt is a different
  // draw from the same bounds, and the best is kept. The seed makes the SET of
  // attempts reproducible, which is what matters: `ref_pos` is an input
  // feature and a ligand whose reference conformer moves between runs makes
  // the whole fold irreproducible.
  // 🔴 THE ATTEMPT COUNT IS ADAPTIVE, BECAUSE A FIXED ONE IS EITHER WASTEFUL OR
  // WRONG AND CANNOT BE BOTH RIGHT. Glycerol satisfies its bounds on the first
  // start and ATP does not: at four attempts ATP came back with an error of
  // 0.314 and a purine ring bent to 176 degrees where it should be 118, while
  // six attempts reach 0.013 and the cost of the extra two is milliseconds. So
  // the loop stops when the bounds are met rather than after a number chosen
  // for the average molecule - small ones pay for one start, hard ones get as
  // many as the budget allows.
  const attempts = options.attempts ?? 16;
  const enough = options.enough ?? 1e-3;
  const starts = [];
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    starts.push(embed(bounds, seed + attempt * 7919));
  }

  // 🔴 THE REFINEMENT IS THE SEAM, NOT THE EMBEDDING, AND THE MEASUREMENT IS
  // WHAT MOVED IT. At 100 atoms the CPU path spends 27.6 ms refining against
  // 7.9 embedding, 3.4 building bounds and 2.6 smoothing them - so the O(N^3)
  // triangle smoothing, which is the part that LOOKS like the expensive one,
  // is 6% of it. `conformer.js` refines every attempt in one dispatch.
  let best = null;
  if (options.refine !== undefined) {
    const refined = await options.refine(bounds, starts, { planar, linear, chiral: centres });
    for (const one of refined) if (best === null || one.error < best.error) best = one;
  } else {
    for (const start of starts) {
      const one = refineCoordinates(start, bounds, centres, { ...options, planar, linear });
      if (best === null || one.error < best.error) best = one;
      // ...and an attempt that satisfies the bounds ends it, which the device
      // path cannot do because its attempts are one dispatch. The threshold is
      // "good enough" rather than "converged": an error of 1e-3 spread over
      // hundreds of pairs is thousandths of an angstrom each, and holding out
      // for 1e-6 makes every large molecule run the whole budget for a
      // difference nothing downstream can see.
      if (best.error < enough) break;
    }
  }

  const atoms = graph.atoms.map((atom, index) => ({
    name: "",                                        // filled in below
    element: atom.element,
    charge: atom.charge,
    x: round(best.coordinates[index * 3]),
    y: round(best.coordinates[index * 3 + 1]),
    z: round(best.coordinates[index * 3 + 2]),
    // 🔴 A SMILES LIGAND HAS NO LEAVING ATOMS. `leaving` marks the atom a
    // residue gives up on forming a peptide bond, which is a property of a
    // dictionary entry describing a free amino acid. A ligand drawn as a
    // structure is already the thing being folded. `polymerResidue` reads this
    // field, so it is present and false rather than absent.
    leaving: false,
  }));
  nameAtoms(atoms, graph);
  // a stereocentre, as a CCD entry's pdbx_stereo_config marks one (rf3's chirality features: featurise.js
  // chiralKeysOf - colabfold-cpp 198ac57)
  for (const centre of centres) atoms[centre.atom].stereo = true;

  return {
    code,
    atoms,
    // each heavy atom's name as Boltz-2, IntelliFold-2 and ESMFold2 name it - SYMBOL + (RDKit canonical rank + 1)
    // (canon-rank.js) - kept beside the AF3-style names above for the featuriser of a family that reads them
    // (dialect canonicalSmilesNames; shared/af3 applies them, so it need not import shared/chem)
    canonicalNames: canonicalRankAtoms(smiles).heavyAtomNames,
    // an aromatic ring's bonds AROMATIC (4) - what a CCD component's pdbx_aromatic_flag gives and
    // AF3's bond-order feature takes - not their Kekule 1s and 2s, so a SMILES ligand and its
    // dictionary twin hand the model the same bond orders
    // ...and a RING-CLOSURE bond from the atom that closes the ring to the one that opened it, as
    // RDKit creates it (C1CC1: (0,1) (1,2) (2,0); but C=1CCCC1, a bond order at the opening digit,
    // begins at the opener: (0,4)) and so as AlphaFold 3's SMILES path lists it - the
    // direction is a feature for a model that does not symmetrise its bonds (AF3's kitchen-sink job:
    // its SMILES ligand's three ring bonds came out reversed against the reference's batch)
    // ...and AROMATIC only where RDKit's aromaticity model PERCEIVES it, the bond orders every
    // genuine featuriser reads off `Chem.MolFromSmiles`: a bond between aromatic atoms of two
    // different rings (9yv2's pyrrole-pyrazole link, any aryl-aryl bond written without `-`) is
    // SINGLE, where taking the written case had typed it AROMATIC
    bonds: graph.bonds.map((bond, k) => ({
      from: bond.ring && !bond.fromOpener ? bond.to : bond.from,
      to: bond.ring && !bond.fromOpener ? bond.from : bond.to,
      order: orders[k],
    })),
    smiles,
    conformerError: best.error,
    attempts,
    stereo: {
      centres: centres.length,
      doubleBonds: doubleBondStereo(graph).length,
    },
  };
}

const round = (value) => Math.round(value * 1000) / 1000;

/**
 * Give every atom a name, the way a CCD component does.
 *
 * 🔴 THE NAMES MATTER MORE THAN THEY LOOK. `bond-geometry.js` scores a ligand
 * by atom ORDER rather than by name for exactly one reason - rosettafold3
 * renames atomised atoms to their element and keying on "C1" then reports a
 * missing ligand - but the PDB this port writes out carries these names, and
 * that file is what a reader opens. Element-plus-counter is the dictionary's
 * own convention (`C1`, `C2`, `N1`, `O1`), so a SMILES ligand's output looks
 * like every other ligand's.
 *
 * 🔴 AND A NAME IS FOUR CHARACTERS IN A PDB. An atom past the 999th of one
 * element would overflow the column; a ligand that large is refused in
 * `component.js`'s caller rather than silently renamed.
 */
function nameAtoms(atoms, graph) {
  // AlphaFold 3's own rule for a molecule with no dictionary names
  // (rdkit_utils.assign_atom_names_from_graph): the element in upper case and its
  // count so far - C1, C2, ..., CL1 - every atom numbered, a lone sulfur S1 and
  // not S. The names are a model input (ref_atom_name_chars), so the dictionary's
  // habit of leaving a lone atom unnumbered read one character apart on AF3's
  // streptavidin/biotin job.
  const counts = new Map();
  atoms.forEach((atom, index) => {
    const symbol = (ELEMENT_SYMBOLS[graph.atoms[index].element - 1] ?? "X").toUpperCase();
    const next = (counts.get(symbol) ?? 0) + 1;
    counts.set(symbol, next);
    atom.name = `${symbol}${next}`;
  });
}

/**
 * A stable hash of the SMILES, used as the conformer seed.
 *
 * 🔴 DERIVED FROM THE STRING SO IT TRAVELS. The same ligand must give the same
 * reference conformer on every machine and in every session, or a fold is not
 * reproducible and the difference surfaces as an unexplained seed effect
 * somewhere far away. FNV-1a, because it needs to be stable rather than good.
 */
export function hashOf(text) {
  let hash = 0x811c9dc5;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash || 1;
}

/**
 * A residue name for the nth DISTINCT SMILES ligand in one job.
 *
 * 🔴 THREE CHARACTERS, BECAUSE THAT IS THE PDB'S COLUMN. `webgpu/af3/fold.js`
 * writes the residue name with `.padEnd(3)` into a fixed-width field, so a
 * four-character name runs into the chain id - and `LIG2` truncated back to
 * `LIG` would put the collision straight back. LIG, LG2 to LG9, then L10
 * upwards: ninety-nine distinct structures in one job.
 *
 * 🔴 AND IT LIVES HERE BECAUSE TWO CALLERS NEEDED IT AND ONLY ONE HAD IT. The
 * page assigned distinct names and `tools/gpu/fold.js` took a single
 * `--smiles-code` for every ligand, so a CLI fold of a benzene and an
 * ethylene glycol wrote ten atoms into ONE residue with `C1` and `C2`
 * appearing twice - a file no reader and no bond checker can make sense of.
 * One rule, one definition; the repository's standing complaint about a
 * convention written down in two places.
 */
export function ligandName(index) {
  if (index === 0) return "LIG";
  if (index < 9) return `LG${index + 1}`;
  if (index < 99) return `L${index + 1}`;
  throw new Error("at most 99 distinct SMILES ligands in one job");
}

/**
 * Names for a list of SMILES, sharing a name between identical strings.
 *
 * Identical structures are genuinely ONE entity and must share a name;
 * `featuriseProtein` then gives them successive sym_ids, which is the same
 * rule it applies to a repeated sequence.
 */
export function nameSmilesLigands(strings) {
  const named = new Map();
  return strings.map((text) => {
    if (!named.has(text)) named.set(text, ligandName(named.size));
    return named.get(text);
  });
}

const RDKIT_ORGANIC = new Set([5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 52, 53]);

/**
 * A dictionary component's bonds typed by RDKit's aromaticity, as Boltz-2's mols/ hold them (the dialect's
 * `rdkitCcdBonds`): the CCD's pdbx_aromatic_flag is N on guanine's six-ring, uracil, a pyridone, where RDKit calls
 * them aromatic. A component with an atom outside RDKit's organic set (a metal complex) is returned unchanged
 * (colabfold-cpp c2b9fb3: chem.h rdkitAromatic).
 */
export function rdkitAromatic(component) {
  const index = new Map();
  const atoms = [];
  for (const atom of component.atoms) {
    if (!RDKIT_ORGANIC.has(atom.element)) return component;
    index.set(atom.name, atoms.length);
    atoms.push({ symbol: ELEMENT_SYMBOLS[atom.element - 1], element: atom.element, aromatic: false,
                 charge: Math.trunc(atom.charge), isotope: 0, hydrogens: 0, chirality: null, mapClass: 0, bracket: false });
  }
  const bonds = [];
  for (const [x, y, order] of component.graph.bonds) {
    const hx = !index.has(x), hy = !index.has(y);                // (hydrogens)
    if (!hx && !hy) {
      bonds.push({ from: index.get(x), to: index.get(y), order: order === "DOUB" ? 2 : order === "TRIP" ? 3 : 1,
                   direction: null, ring: false, side: [0, 0] });
    } else if (!hx || !hy) atoms[index.get(hx ? y : x)].hydrogens += 1;
  }
  const orders = rdkitBondOrders({ atoms, bonds });
  return { ...component, bonds: component.bonds.map((bond, k) => ({ ...bond, order: orders[k] })) };
}
