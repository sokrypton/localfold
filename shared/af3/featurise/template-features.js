/**
 * The six template GEOMETRY features, from a template's dense atoms.
 *
 * These are what `cpu/af3/trunk/template.js` used to refuse to compute, and
 * the reason it refused was good: with no template all six are identically
 * zero, so nothing here could tell a correct implementation from a wrong one.
 * `tools/oracle/dump_af3_trunk.py --template <pdb>` now produces a reference
 * with a real one in it, which is what makes this file writable.
 *
 * They are separate from the embedder because they are ARITHMETIC OVER
 * COORDINATES and nothing else - no weights, no channels, no layer norm - so
 * they can be checked against the oracle's captured template arrays directly,
 * before any of the embedding is involved. A wrong unit vector and a wrong
 * projection look identical once they have been summed into 64 channels.
 *
 * Transcribed from `construct_input` in
 * alphafold3/src/alphafold3/model/network/template_modules.py, whose feature
 * ORDER is the index in `template_pair_embedding_{i}`:
 *
 *     0  distogram of pseudo-beta positions, 39 bins, x the mask
 *     1  pseudo-beta mask, 2D
 *     2  template aatype along j        (in the embedder, not here)
 *     3  template aatype along i        (in the embedder, not here)
 *     4  unit vector x, x the backbone mask
 *     5  unit vector y
 *     6  unit vector z
 *     7  backbone mask, 2D
 *     8  the query pair, layer-normed   (in the embedder, not here)
 */

/** Dense atom slots per residue in AF3's protein layout. */
export const NUM_DENSE = 24;

/**
 * 🔴 AF2 AND AF3 COMPUTE THE SAME SIX FEATURES IN TWO ATOM LAYOUTS, and that
 * is worth stating because it is not obvious from either source. Checked line
 * by line against both:
 *
 *   * the frame is `from_two_vectors(C - CA, N - CA)` with the translation at
 *     CA in BOTH. AF3 reaches it through the side-chain table's group 0 and
 *     undoes the reversed convention by naming its locals `c, b, a`; AF2's
 *     `make_transform_from_reference(a=N, b=CA, c=C)` computes
 *     `from_two_vectors(c - b, a - b)`. Same thing, spelled twice.
 *   * the distogram is 39 bins over 3.25-50.75 A in both.
 *   * `restype_order` 0-19 IS AF3's aatype 0-19, with 20 unknown and 21 gap in
 *     both - so the residue codes need no translation between them. Only the
 *     one-hot WIDTH differs: AF2 embeds 22 classes and AF3 31.
 *
 * What differs is where a residue's atoms live. AF3 uses a 24-slot dense
 * layout, `conformerFor`'s own order; AF2 uses atom37, whose first three are
 * also N, CA, C - so the backbone slots coincide at (2, 1, 0) and only the
 * pseudo-beta moves, CB being slot 4 of the dense layout and slot 3 of
 * atom37.
 *
 * 🔴 THE ALPHABET AF2 WRITES ON DISK IS NOT THE ONE ITS MODEL READS. hhsearch
 * produces `template_aatype` in HHBLITS order - `A=0, C=1, D=3` - and
 * `fix_templates_aatype` in AF2's data transforms maps it to restype order
 * BEFORE the model sees it. So a template built from a structure, as this
 * repository builds them, goes straight to restype order and never touches
 * HHBLITS; a template read from an hhsearch hit would have to be converted,
 * and the two orderings share every letter, so getting it wrong produces a
 * different, entirely plausible protein.
 */
export const AF3_DENSE = { slots: 24, pseudoBeta: 4, backbone: [2, 1, 0] };
export const AF2_ATOM37 = { slots: 37, pseudoBeta: 3, backbone: [2, 1, 0] };

/**
 * 🔴 AND AF2-MONOMER MASKS DIFFERENTLY FROM BOTH, WHICH IS THE THIRD DIALECT.
 * AF3 and AF2-multimer multiply the distogram by the pseudo-beta mask and the
 * unit vectors by the backbone mask, each feature by its own. The monomer
 * masks NOTHING per feature: it concatenates all 88 channels and multiplies
 * the whole vector by the BACKBONE mask at the end - so its distogram survives
 * at a pair whose pseudo-beta is missing but whose backbone is not, where the
 * other two zero it.
 *
 * The distogram is therefore left unmasked here and the caller applies the
 * backbone mask, which is what `maskDistogram: false` says.
 */
/**
 * PDB atom name of each slot in AF2's 37-atom representation, in the
 * reference's own `atom_order`. Slots 0-4 are the backbone plus C-beta.
 *
 * 🔴 IT LIVES BESIDE THE LAYOUT IT DESCRIBES. It was in the ProteinMPNN
 * mirror's constants, which is where ProteinMPNN happened to need it first -
 * and importing it from here created an `af3 <-> design` cycle that
 * `test/no-import-cycles.test.js` refused. The table is AF2's, and
 * `AF2_ATOM37_MONOMER` below indexes into it:
 * `pseudoBeta: 3` is CB and `backbone: [2, 1, 0]` is C, CA, N.
 */
export const ATOM37 = [
  "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG", "CD", "CD1", "CD2", "ND1",
  "ND2", "OD1", "OD2", "SD", "CE", "CE1", "CE2", "CE3", "NE", "NE1", "NE2", "OE1", "OE2", "CH2",
  "NH1", "NH2", "OH", "CZ", "CZ2", "CZ3", "NZ", "OXT"
];

export const AF2_ATOM37_MONOMER = {
  slots: 37, pseudoBeta: 3, backbone: [2, 1, 0], maskDistogram: false,
};

/** Distogram bins, from AF3's DistogramFeaturesConfig. */
export const DGRAM_BINS = 39;
export const DGRAM_MIN = 3.25;
export const DGRAM_MAX = 50.75;

/**
 * Which dense slot carries each residue type's pseudo-beta atom.
 *
 * 🔴 CB FOR EVERYTHING BUT GLYCINE, WHICH HAS NONE AND TAKES CA. That is the
 * whole of the protein half of this table - slot 4 is CB, slot 1 is CA, and
 * aatype 7 is glycine - and getting it wrong puts one residue in twenty a
 * bond-length away from where AF3 puts it, which is a distogram bin at short
 * range and nothing at long range. AF3's own
 * `protein_data_processing.RESTYPE_PSEUDOBETA_INDEX`, in the residue order
 * ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR
 * VAL UNK - A G C U DA DG DC DT N.
 */
export const PSEUDO_BETA_SLOT = [
  4, 4, 4, 4, 4, 4, 4, 1, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
  0, 0, 22, 23, 14, 14, 21, 22, 13, 13, 0,
];

/**
 * The three dense slots forming each residue type's backbone frame, as
 * (C, CA, N).
 *
 * 🔴 (C, CA, N) AND NOT (N, CA, C), which is the order the same three atoms
 * take everywhere else in this repository. AF3's comment says why: the
 * side-chain frame convention is (C, CA, N) and the backbone one is (N, CA, C),
 * and `make_backbone_rigid` reads the SIDE-CHAIN table's group 0 - so it names
 * its locals `c, b, a` to undo the swap. Reading this table as (N, CA, C)
 * gives a frame reflected through its own CA, and a unit vector that is
 * plausible, smoothly varying, and mirrored.
 */
export const BACKBONE_SLOTS = [
  [2, 1, 0], [2, 1, 0], [2, 1, 0], [2, 1, 0], [2, 1, 0], [2, 1, 0], [2, 1, 0],
  [2, 1, 0], [2, 1, 0], [2, 1, 0], [2, 1, 0], [2, 1, 0], [2, 1, 0], [2, 1, 0],
  [2, 1, 0], [2, 1, 0], [2, 1, 0], [2, 1, 0], [2, 1, 0], [2, 1, 0],
  [0, 0, 0], [0, 0, 0],
  [12, 8, 6], [12, 8, 6], [12, 8, 6], [12, 8, 6],
  [12, 8, 6], [12, 8, 6], [12, 8, 6], [12, 8, 6],
  [0, 0, 0],
];

export const slotOf = (table, code) => (code >= 0 && code < table.length ? table[code] : table[20]);

/**
 * A layout's per-residue tables. AF3 varies both by residue type (a nucleotide
 * has different slots); AF2's atom37 is one layout for every amino acid, and
 * glycine is the only special case either has.
 */
const layoutFor = (layout) => (layout === AF2_ATOM37 || layout === AF2_ATOM37_MONOMER
  ? {
    slots: 37,
    // Glycine has no CB and takes CA, which is the whole of AF2's table.
    pseudoBeta: (code) => (code === 7 ? 1 : AF2_ATOM37.pseudoBeta),
    backbone: () => AF2_ATOM37.backbone,
  }
  : {
    slots: NUM_DENSE,
    pseudoBeta: (code) => slotOf(PSEUDO_BETA_SLOT, code),
    backbone: (code) => slotOf(BACKBONE_SLOTS, code),
  });

/**
 * Pseudo-beta positions and their mask.
 *
 * @param {ArrayLike<number>} aatype [tokens]
 * @param {ArrayLike<number>} positions [tokens, 24, 3], already masked
 * @param {ArrayLike<number>} mask [tokens, 24]
 * @param {number} tokens
 * @returns {{positions: Float32Array, mask: Float32Array}} [tokens, 3], [tokens]
 */
export function pseudoBeta(aatype, positions, mask, tokens, layout = AF3_DENSE) {
  const table = layoutFor(layout);
  const out = new Float32Array(tokens * 3);
  const present = new Float32Array(tokens);
  for (let token = 0; token < tokens; token += 1) {
    const slot = table.pseudoBeta(aatype[token]);
    const base = (token * table.slots + slot) * 3;
    out[token * 3] = positions[base];
    out[token * 3 + 1] = positions[base + 1];
    out[token * 3 + 2] = positions[base + 2];
    present[token] = mask[token * table.slots + slot] > 0 ? 1 : 0;
  }
  return { positions: out, mask: present };
}

/**
 * The 39-bin distogram of a set of positions.
 *
 * 🔴 A PAIR CLOSER THAN 3.25 A IS IN NO BIN AT ALL. AF3 builds this as
 * `(d2 > lower) * (d2 < upper)` over `lower = linspace(3.25, 50.75, 39)^2`, so
 * a distance below the first break fails the first test and every other one -
 * the row is all zero rather than falling into bin 0. That is not the usual
 * clamped bucketisation and writing the usual one puts every close contact,
 * which is every pair the model cares most about, one bin too high.
 *
 * The last bin catches everything past 50.75 A, because its upper break is
 * 1e8 rather than the next value.
 *
 * @param {ArrayLike<number>} positions [tokens, 3]
 * @param {number} tokens
 * @returns {Uint8Array} [tokens, tokens, 39], one-hot
 */
export function distogram(positions, tokens) {
  const lower = new Float64Array(DGRAM_BINS);
  for (let bin = 0; bin < DGRAM_BINS; bin += 1) {
    const edge = DGRAM_MIN + (DGRAM_MAX - DGRAM_MIN) * (bin / (DGRAM_BINS - 1));
    lower[bin] = edge * edge;
  }
  const out = new Uint8Array(tokens * tokens * DGRAM_BINS);
  for (let i = 0; i < tokens; i += 1) {
    for (let j = 0; j < tokens; j += 1) {
      const dx = positions[i * 3] - positions[j * 3];
      const dy = positions[i * 3 + 1] - positions[j * 3 + 1];
      const dz = positions[i * 3 + 2] - positions[j * 3 + 2];
      const d2 = dx * dx + dy * dy + dz * dz;
      const base = (i * tokens + j) * DGRAM_BINS;
      for (let bin = 0; bin < DGRAM_BINS; bin += 1) {
        const upper = bin + 1 < DGRAM_BINS ? lower[bin + 1] : 1e8;
        if (d2 > lower[bin] && d2 < upper) { out[base + bin] = 1; break; }
      }
    }
  }
  return out;
}

/**
 * Each residue's backbone frame, and which residues have one.
 *
 * The rotation is Gram-Schmidt on (C - CA) and (N - CA), which is AF3's
 * `Rot3Array.from_two_vectors(frame[2] - frame[1], frame[0] - frame[1])` with
 * its `c, b, a` naming resolved: e1 along the first vector, e2 the part of the
 * second orthogonal to it, e3 their cross product.
 *
 * @returns {{rotations: Float32Array, translations: Float32Array,
 *            mask: Float32Array}} [tokens, 9] row-major, [tokens, 3], [tokens]
 */
export function backboneFrames(aatype, positions, mask, tokens, layout = AF3_DENSE) {
  const table = layoutFor(layout);
  const rotations = new Float32Array(tokens * 9);
  const translations = new Float32Array(tokens * 3);
  const present = new Float32Array(tokens);
  const at = (token, slot, axis) => positions[(token * table.slots + slot) * 3 + axis];
  for (let token = 0; token < tokens; token += 1) {
    const [c, b, a] = table.backbone(aatype[token]);
    present[token] = (mask[token * table.slots + a] > 0 && mask[token * table.slots + b] > 0
      && mask[token * table.slots + c] > 0) ? 1 : 0;
    for (let axis = 0; axis < 3; axis += 1) translations[token * 3 + axis] = at(token, b, axis);

    // e1 along C - CA; e2 the part of N - CA orthogonal to it; e3 = e1 x e2.
    const e1 = [at(token, c, 0) - at(token, b, 0), at(token, c, 1) - at(token, b, 1),
                at(token, c, 2) - at(token, b, 2)];
    const v2 = [at(token, a, 0) - at(token, b, 0), at(token, a, 1) - at(token, b, 1),
                at(token, a, 2) - at(token, b, 2)];
    const n1 = Math.hypot(e1[0], e1[1], e1[2]) || 1;
    for (let axis = 0; axis < 3; axis += 1) e1[axis] /= n1;
    const dot = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
    const e2 = [v2[0] - dot * e1[0], v2[1] - dot * e1[1], v2[2] - dot * e1[2]];
    const n2 = Math.hypot(e2[0], e2[1], e2[2]) || 1;
    for (let axis = 0; axis < 3; axis += 1) e2[axis] /= n2;
    const e3 = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0]];
    // 🔴 THE COLUMNS ARE THE AXES, so the matrix maps frame coordinates to
    // world ones and its TRANSPOSE is what takes a world point into the frame -
    // which is the direction the unit vector needs. Storing it the other way
    // round gives a rotation that is still orthonormal and still smooth.
    const row = token * 9;
    for (let axis = 0; axis < 3; axis += 1) {
      rotations[row + axis * 3] = e1[axis];
      rotations[row + axis * 3 + 1] = e2[axis];
      rotations[row + axis * 3 + 2] = e3[axis];
    }
  }
  return { rotations, translations, mask: present };
}

/**
 * All six geometry features for one template slot.
 *
 * 🔴 THE UNIT VECTOR IS `R_i^-1 (t_j - t_i)`: "where is j, seen from i". The
 * FRAME belongs to the row index and the POINT to the column, which is the one
 * thing here that cannot be read off the source without care - AF3 writes it
 * `rigid[:, None].inverse().apply_to_point(points)`, and it is the broadcast
 * that decides: `rigid[:, None]` is (N, 1) and `points` is (N,), so axis 0
 * comes from the frames and axis 1 from the points.
 *
 * Written the other way round it is the exact TRANSPOSE - still unit length,
 * still smooth, still masked correctly, and wrong. Measured against AF3's own
 * `make_backbone_rigid` on a 16-residue template: the transposed reading
 * scores relRMS 1.5 against the reference and the correct one 1.3e-7, while
 * the distogram and both masks are bit-exact either way. That is the whole
 * error, and it is invisible to every check that does not have a real
 * template in it - which is every check this repository had.
 *
 * 🔴 AND EVERY MASK IS MULTIPLIED BY multichainMask2d. A template covers ONE
 * chain, so a distance between two chains of the query is not something it
 * knows - and left unmasked it is a real number computed from two structures
 * that were never in the same frame.
 *
 * @param {object} template `aatype` [tokens], `atomPositions` [tokens, 24, 3],
 *   `atomMask` [tokens, 24]
 * @param {ArrayLike<number>} multichainMask2d [tokens, tokens]
 * @param {number} tokens
 * @returns {{distogram: Uint8Array, pseudoBetaMask2d: Float32Array,
 *            unitVector: Float32Array, backboneMask2d: Float32Array}}
 *   `unitVector` is [tokens, tokens, 3], already masked.
 */
export function templateGeometry(template, multichainMask2d, tokens, layout = AF3_DENSE, options = {}) {
  const { aatype, atomMask } = template;
  const slots = layoutFor(layout).slots;
  // 🔴 THE POSITIONS ARE MASKED FIRST, which AF3 does as
  // `dense_atom_positions *= dense_atom_mask[..., None]` before anything reads
  // them. An unresolved atom's coordinates are whatever the featuriser left
  // there, and they reach the distogram through the pseudo-beta gather even
  // though its mask is zero - the mask only zeroes the OUTPUT, and a bin index
  // computed from a stale coordinate is still a bin index.
  const positions = new Float32Array(tokens * slots * 3);
  for (let slot = 0; slot < tokens * slots; slot += 1) {
    const keep = atomMask[slot] > 0 ? 1 : 0;
    positions[slot * 3] = template.atomPositions[slot * 3] * keep;
    positions[slot * 3 + 1] = template.atomPositions[slot * 3 + 1] * keep;
    positions[slot * 3 + 2] = template.atomPositions[slot * 3 + 2] * keep;
  }

  const beta = pseudoBeta(aatype, positions, atomMask, tokens, layout);
  const dgram = distogram(beta.positions, tokens);
  const frames = backboneFrames(aatype, positions, atomMask, tokens, layout);

  const pseudoBetaMask2d = new Float32Array(tokens * tokens);
  const backboneMask2d = new Float32Array(tokens * tokens);
  const unitVector = new Float32Array(tokens * tokens * 3);
  for (let i = 0; i < tokens; i += 1) {
    for (let j = 0; j < tokens; j += 1) {
      const pair = i * tokens + j;
      const chain = multichainMask2d[pair];
      pseudoBetaMask2d[pair] = beta.mask[i] * beta.mask[j] * chain;
      const backbone = frames.mask[i] * frames.mask[j] * chain;
      backboneMask2d[pair] = backbone;

      // ...j's translation, expressed in i's frame. See the note above.
      const dx = frames.translations[j * 3] - frames.translations[i * 3];
      const dy = frames.translations[j * 3 + 1] - frames.translations[i * 3 + 1];
      const dz = frames.translations[j * 3 + 2] - frames.translations[i * 3 + 2];
      const row = i * 9;
      const x = frames.rotations[row] * dx + frames.rotations[row + 3] * dy
        + frames.rotations[row + 6] * dz;
      const y = frames.rotations[row + 1] * dx + frames.rotations[row + 4] * dy
        + frames.rotations[row + 7] * dz;
      const z = frames.rotations[row + 2] * dx + frames.rotations[row + 5] * dy
        + frames.rotations[row + 8] * dz;
      // 🔴 NORMALISED WITH AN EPSILON, and the diagonal is why: i == j is the
      // zero vector, whose norm is zero, and AF3's `Vec3Array.normalized()`
      // divides by `max(norm, 1e-6)` rather than by the norm. Without that the
      // whole diagonal is NaN and the NaN reaches the pair representation
      // through a weight, which turns the entire fold into NaN two blocks
      // later with nothing pointing back here.
      const norm = Math.max(Math.sqrt(x * x + y * y + z * z), 1e-6);
      unitVector[pair * 3] = (x / norm) * backbone;
      unitVector[pair * 3 + 1] = (y / norm) * backbone;
      unitVector[pair * 3 + 2] = (z / norm) * backbone;
    }
  }

  // 🔴 CHAI-1's DISTOGRAM IS ITS OWN (af3-any-model template_modules.py, from chai-lab's TemplateDistogramGenerator):
  // 38 classes from how many of linspace(3.25, 50.75, 38)[1:] the distance (+1e-10) is past, and a MASK class 38
  // wherever the pair is not covered - a one-hot there, where AF3 feeds an all-zero row
  if (options.chai === true) {
    const out = new Float32Array(tokens * tokens * DGRAM_BINS);
    for (let i = 0; i < tokens; i += 1) {
      for (let j = 0; j < tokens; j += 1) {
        const pair = i * tokens + j;
        let cls = 38;
        if (pseudoBetaMask2d[pair] > 0) {
          let sq = 1e-10;
          for (let k = 0; k < 3; k += 1) {
            const d = beta.positions[i * 3 + k] - beta.positions[j * 3 + k];
            sq += d * d;
          }
          const distance = Math.fround(Math.sqrt(sq));
          cls = 0;
          for (let e = 1; e < 38; e += 1) if (distance > Math.fround(3.25 + (47.5 * e) / 37)) cls += 1;
        }
        out[pair * DGRAM_BINS + cls] = 1;
      }
    }
    return { distogram: out, pseudoBetaMask2d, unitVector, backboneMask2d };
  }
  // The distogram is masked last, exactly as AF3 does: `dgram *= mask[..., None]`
  // - unless the dialect says otherwise. See AF2_ATOM37_MONOMER.
  const maskDistogram = layout.maskDistogram !== false;
  const masked = new Float32Array(tokens * tokens * DGRAM_BINS);
  for (let pair = 0; pair < tokens * tokens; pair += 1) {
    if (maskDistogram && pseudoBetaMask2d[pair] === 0) continue;
    for (let bin = 0; bin < DGRAM_BINS; bin += 1) {
      masked[pair * DGRAM_BINS + bin] = dgram[pair * DGRAM_BINS + bin];
    }
  }
  return { distogram: masked, pseudoBetaMask2d, unitVector, backboneMask2d };
}

/**
 * Which pairs a template slot is allowed to speak about.
 *
 * 🔴 AF3 MASKS ACROSS CHAINS, AND THE REASON IS PROVENANCE, NOT MODELLING. Its
 * `Template` is documented as one protein chain, and a complex's chains are
 * templated by SEPARATE searches - so the coordinates for chain A and chain B
 * were never in one frame and a distance between them is a number computed
 * from two unrelated structures. Masking is the only correct thing to do with
 * it.
 *
 * 🔴 BUT IT IS NOT ALWAYS TRUE, AND THAT IS WORTH UNLOCKING. When both chains
 * come from ONE file - a real co-crystal, or a complex this page predicted -
 * they ARE in one frame, and the cross-chain distances are exactly the
 * interface geometry a binder method wants. So spanning is a property of where
 * the coordinates came from, which is why it is a flag on the SLOT rather than
 * a setting on the model: a slot built from one structure may span, and two
 * slots built from two structures may not, in the same fold.
 *
 * Measured on a two-chain query with a template on each chain: masking as AF3
 * does reproduces it to relRMS 5.5e-7, and leaving the cross-chain pairs open
 * scores 1.09 - so this is most of the module's answer, not a correction.
 *
 * @param {ArrayLike<number>} asymId [tokens], one id per chain
 * @param {number} tokens
 * @param {{coverage?: ArrayLike<number>, spanChains?: boolean}} [options]
 *   `coverage` is 1 where THIS slot has a residue; spanning opens only the
 *   pairs it covers at both ends, because a pair with one end outside the
 *   template is still two frames apart.
 * @returns {Float32Array} [tokens, tokens]
 */
export function multichainMaskFor(asymId, tokens, options = {}) {
  const { coverage, spanChains = false } = options;
  const mask = new Float32Array(tokens * tokens);
  for (let i = 0; i < tokens; i += 1) {
    for (let j = 0; j < tokens; j += 1) {
      const same = asymId[i] === asymId[j];
      const spanned = spanChains && coverage !== undefined
        && coverage[i] > 0 && coverage[j] > 0;
      mask[i * tokens + j] = same || spanned ? 1 : 0;
    }
  }
  return mask;
}

/**
 * Which query tokens a slot actually has a residue at.
 *
 * Derived from the atom mask rather than carried alongside it, because two
 * statements of the same thing drift and this one cannot: a token with no
 * atoms contributes nothing to any feature whatever a coverage array says.
 *
 * @param {{atomMask: ArrayLike<number>}} template
 * @param {number} tokens
 * @returns {Float32Array}
 */
export function coverageOf(template, tokens, layout = AF3_DENSE) {
  const slots = layoutFor(layout).slots;
  const covered = new Float32Array(tokens);
  for (let token = 0; token < tokens; token += 1) {
    for (let slot = 0; slot < slots; slot += 1) {
      if (template.atomMask[token * slots + slot] > 0) { covered[token] = 1; break; }
    }
  }
  return covered;
}

/** Floats per pair in the packed geometry buffer. */
export const GEOMETRY_STRIDE = 6;

/**
 * The six geometry features, packed for upload.
 *
 * 🔴 THE BIN IS STORED PLUS ONE, SO A ZEROED BUFFER IS AN EMPTY SLOT. AF3 puts
 * a pair closer than 3.25 A in NO bin at all rather than in bin 0, and an
 * empty template slot has no geometry whatsoever - both are "nothing here".
 * Storing the raw index would make them indistinguishable from bin 0, which is
 * the shortest-distance bin and the one carrying the strongest signal. With
 * the offset, an empty slot binds a buffer of zeros and the shader needs no
 * flag, no second pipeline and no branch on which slot it is running.
 *
 * @param {{distogram: Float32Array, pseudoBetaMask2d: Float32Array,
 *          unitVector: Float32Array, backboneMask2d: Float32Array}} geometry
 * @param {number} tokens
 * @returns {Float32Array} pairs * GEOMETRY_STRIDE
 */
export function packTemplateGeometry(geometry, tokens) {
  const pairs = tokens * tokens;
  const packed = new Float32Array(pairs * GEOMETRY_STRIDE);
  const bins = geometry.distogram.length / pairs;
  for (let pair = 0; pair < pairs; pair += 1) {
    let bin = -1;
    for (let index = 0; index < bins; index += 1) {
      if (geometry.distogram[pair * bins + index] !== 0) { bin = index; break; }
    }
    const base = pair * GEOMETRY_STRIDE;
    packed[base] = bin + 1;
    packed[base + 1] = geometry.pseudoBetaMask2d[pair];
    packed[base + 2] = geometry.unitVector[pair * 3];
    packed[base + 3] = geometry.unitVector[pair * 3 + 1];
    packed[base + 4] = geometry.unitVector[pair * 3 + 2];
    packed[base + 5] = geometry.backboneMask2d[pair];
  }
  return packed;
}

/**
 * Boltz-2's 109 template channels, which are NOT AlphaFold 3's 108.
 *
 * 🔴 THE TWO FUSED MODELS DO NOT SHARE A FEATURE SET. protenix2's 108 are
 * AF3's own six features concatenated - 39 distogram + 1 pseudo-beta mask + 32
 * restype_i + 32 restype_j + 3 unit vector + 1 frame mask - and every one of
 * them is something `templateGeometry` already computes. Boltz-2's 109 are a
 * different construction at four points, and each one is load-bearing:
 *
 *   - **38 distogram bins, not 39**, over CB-CB with edges `linspace(3.25,
 *     50.75, 37)` and the index the COUNT of edges the distance exceeds.
 *   - **the unit vector is a SIGN, not a unit vector.** Boltz normalises with
 *     `torch.norm(v, dim=-1)` where `v` is `(..., 3, 1)`, so `dim=-1` is the
 *     SIZE-1 axis and the division is by `abs()` per component - the feature is
 *     the element-wise sign of `R_j^T (ca_i - t_j)`, in {-1, 0, 1}. The trained
 *     weights depend on it, so it is replicated rather than corrected.
 *   - **the restype token is `aatype + 2`**, over 33 classes, and 0 wherever the
 *     residue has no atoms - Boltz's vocabulary, not AF3's.
 *   - **`restype_i` varies along i here**, where protenix2's varies along j.
 *     The two conventions are opposite and the tensors are named the same.
 *
 * The frame is Boltz's `compute_frame(N, CA, C)`: `e1 = norm(C - CA)`, `e2 =
 * norm(N - CA orthogonalised against e1)`, `e3 = e1 x e2`, translation CA -
 * read out of the SIDE-CHAIN table's group 0, whose atom order is (C, CA, N).
 * That is the same table and the same swap `BACKBONE_SLOTS` documents above.
 *
 * @param {{aatype: ArrayLike<number>, atomPositions: ArrayLike<number>,
 *          atomMask: ArrayLike<number>}} template
 * @param {ArrayLike<number>} asymMask2d [tokens * tokens]
 * @param {number} tokens
 * @returns {Float32Array} tokens * tokens * 109
 */
/**
 * RoseTTAFold3's template features: 66 columns, and NOT a geometry embedding.
 *
 * 🔴 IT IS DISTANCE-DISTRIBUTION CONDITIONING, NOT A TEMPLATE IN THE OTHER
 * MODELS' SENSE. boltz2's 109 columns and protenix2's 108 carry a distogram,
 * restype one-hots, a unit vector and a frame mask; rf3's 66 are a CA-CA
 * distance histogram, a coverage flag and a noise level, and nothing else. It
 * rides the same fused forward and the same weight scopes - `z_proj`, `a_proj`,
 * two `tmpl_pairformer` blocks, `v_norm`, `u_proj` - which is exactly why a
 * shape check cannot tell the three apart: only `a_proj`'s first dimension can,
 * and it is 66 here against 108 and 109.
 *
 * 🔴 AND ITS BINS ARE TWO ARITHMETIC SEQUENCES, NOT ONE. `DEFAULT_DISTOGRAM_BINS`
 * is `concat(arange(1.0, 4.0, 0.1), arange(4.0, 20.5, 0.5))` - 30 boundaries at
 * 0.1 A resolution from 1.0 to 3.9, then 33 at 0.5 A from 4.0 to 20.0, 63 in all
 * and so 64 bins. That is a CLOSE range: everything past 20 A lands in the last
 * bin, where AlphaFold 3's distogram runs to 50.75. The bin is the COUNT of
 * boundaries the distance exceeds, so a NaN maps to the last bin by mapping the
 * distance to a large number first.
 *
 * 🔴 AND THE NOISE LEVEL IS A CONSTANT HERE. `af3_noise_scale_to_noise_level(t)`
 * is `(log(t / 16) + 1.2) / 1.5`, and an EXACT template has noise_scale 0 - so
 * the reference feeds an epsilon, and the column is masked by `has_condition`
 * anyway. It exists because rf3 can also condition on a NOISED template, which
 * nothing here builds.
 *
 * @param {{aatype: ArrayLike<number>, atomPositions: ArrayLike<number>,
 *          atomMask: ArrayLike<number>}} template
 * @param {ArrayLike<number>} asymMask2d [tokens * tokens], 1 within a chain
 * @param {number} tokens
 * @returns {Float32Array} tokens * tokens * 66
 */
export const RF3_TEMPLATE_BINS = 64;
export const RF3_TEMPLATE_WIDTH = RF3_TEMPLATE_BINS + 2;

/** The 63 boundaries, in the reference's own two pieces. */
export function rosettafold3DistanceBoundaries() {
  const bounds = [];
  // arange(1.0, 4.0, 0.1) - thirty of them, and built by INDEX rather than by
  // repeated addition, which drifts: 1.0 + 0.1 * 29 is not the same float as
  // adding 0.1 twenty-nine times, and a boundary is a comparison.
  for (let at = 0; at < 30; at += 1) bounds.push(1.0 + at * 0.1);
  // arange(4.0, 20.5, 0.5) - thirty-three.
  for (let at = 0; at < 33; at += 1) bounds.push(4.0 + at * 0.5);
  return bounds;
}

export function rosettafold3TemplateFeatures(template, asymMask2d, tokens) {
  const { aatype, atomPositions, atomMask } = template;
  const slots = NUM_DENSE;
  const width = RF3_TEMPLATE_WIDTH;
  const bounds = rosettafold3DistanceBoundaries();

  // The token centre is CA, which is entry 1 of the backbone triple (C, CA, N).
  const ca = new Float32Array(tokens * 3);
  const caMask = new Float32Array(tokens);
  for (let token = 0; token < tokens; token += 1) {
    const bb = slotOf(BACKBONE_SLOTS, aatype[token]);
    const slot = bb[1];
    caMask[token] = atomMask[token * slots + slot];
    for (let axis = 0; axis < 3; axis += 1) {
      ca[token * 3 + axis] = atomPositions[(token * slots + slot) * 3 + axis];
    }
  }

  // ...and the noise level, which is one number for the whole tensor: RF3 inference conditions every template token at
  // noise scale 1e-5 (rf3/inference_engines/rf3.py:251,309-311; configs/inference_engine/rf3.yaml:17) and the pair
  // feature is the JOINT scale sqrt(ns_i^2 + ns_j^2) through AF3's noise-level transform
  // (rf3/model/layers/pairformer_layers.py:730-734) - colabfold-cpp 64e8370
  const noiseLevel = (Math.log(Math.sqrt(2) * 1e-5 / 16) + 1.2) / 1.5;

  const output = new Float32Array(tokens * tokens * width);
  for (let i = 0; i < tokens; i += 1) {
    for (let j = 0; j < tokens; j += 1) {
      // 🔴 INTRA-CHAIN ONLY, AND THE FLAG MASKS THE WHOLE FEATURE. `has_cond`
      // is both a column and the multiplier on every other column, so an
      // uncovered pair contributes exactly nothing - which is what lets the
      // forward run unconditionally with no template at all.
      const has = caMask[i] * caMask[j] * asymMask2d[i * tokens + j];
      const base = (i * tokens + j) * width;
      if (!(has > 0)) continue;
      let squared = 1e-10;
      for (let axis = 0; axis < 3; axis += 1) {
        const d = ca[i * 3 + axis] - ca[j * 3 + axis];
        squared += d * d;
      }
      const distance = Number.isFinite(squared) ? Math.sqrt(squared) : 1e9;
      let bin = 0;
      for (let at = 0; at < bounds.length; at += 1) if (distance > bounds[at]) bin += 1;
      output[base + bin] = has;
      output[base + RF3_TEMPLATE_BINS] = has;
      output[base + RF3_TEMPLATE_BINS + 1] = noiseLevel * has;
    }
  }
  return output;
}

export function boltz2TemplateFeatures(template, asymMask2d, tokens) {
  const { aatype, atomPositions, atomMask } = template;
  const slots = NUM_DENSE;
  const BINS = 38, RESTYPES = 33, WIDTH = BINS + 1 + 3 + 1 + RESTYPES * 2;
  const { positions: cb, mask: cbMask } = pseudoBeta(aatype, atomPositions, atomMask, tokens);

  // The per-residue frame and whether it exists.
  const rotation = new Float32Array(tokens * 9);
  const translation = new Float32Array(tokens * 3);
  const frameMask = new Float32Array(tokens);
  const covered = new Float32Array(tokens);
  const ca = new Float32Array(tokens * 3);
  for (let token = 0; token < tokens; token += 1) {
    let any = 0;
    for (let slot = 0; slot < slots; slot += 1) any += atomMask[token * slots + slot];
    covered[token] = any > 0 ? 1 : 0;
    const bb = slotOf(BACKBONE_SLOTS, aatype[token]);       // (C, CA, N)
    const at = (slot, axis) => atomPositions[(token * slots + slot) * 3 + axis];
    frameMask[token] = atomMask[token * slots + bb[0]] * atomMask[token * slots + bb[1]]
      * atomMask[token * slots + bb[2]];
    const v1 = [0, 1, 2].map((axis) => at(bb[0], axis) - at(bb[1], axis));   // C - CA
    const v2 = [0, 1, 2].map((axis) => at(bb[2], axis) - at(bb[1], axis));   // N - CA
    const norm = (v) => Math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) + 1e-10;
    const e1 = v1.map((x) => x / norm(v1));
    const dot = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
    const u2 = v2.map((x, axis) => x - e1[axis] * dot);
    const e2 = u2.map((x) => x / norm(u2));
    const e3 = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0]];
    // rot[:, d, k] = e_k[d] - the columns are e1, e2, e3.
    for (let d = 0; d < 3; d += 1) {
      rotation[token * 9 + d * 3] = e1[d];
      rotation[token * 9 + d * 3 + 1] = e2[d];
      rotation[token * 9 + d * 3 + 2] = e3[d];
    }
    for (let axis = 0; axis < 3; axis += 1) {
      translation[token * 3 + axis] = at(bb[1], axis);
      ca[token * 3 + axis] = at(bb[1], axis);
    }
  }

  const edges = Array.from({ length: 37 }, (_, i) => 3.25 + (50.75 - 3.25) * i / 36);
  const features = new Float32Array(tokens * tokens * WIDTH);
  const restypeAt = BINS + 1 + 3 + 1;
  for (let i = 0; i < tokens; i += 1) {
    for (let j = 0; j < tokens; j += 1) {
      const pair = i * tokens + j;
      const base = pair * WIDTH;
      const asym = asymMask2d[pair];
      let squared = 1e-10;
      for (let axis = 0; axis < 3; axis += 1) {
        squared += (cb[i * 3 + axis] - cb[j * 3 + axis]) ** 2;
      }
      const distance = Math.sqrt(squared);
      let bin = 0;
      for (const edge of edges) if (distance > edge) bin += 1;
      features[base + bin] = asym;
      features[base + BINS] = cbMask[i] * cbMask[j] * asym;
      // R_j^T (ca_i - t_j), then its element-wise SIGN. See the note above.
      for (let k = 0; k < 3; k += 1) {
        let value = 0;
        for (let d = 0; d < 3; d += 1) {
          value += rotation[j * 9 + d * 3 + k] * (ca[i * 3 + d] - translation[j * 3 + d]);
        }
        features[base + BINS + 1 + k] = Math.sign(value) * asym;
      }
      features[base + BINS + 4] = frameMask[i] * frameMask[j] * asym;
      const ti = covered[i] ? aatype[i] + 2 : 0;
      const tj = covered[j] ? aatype[j] + 2 : 0;
      if (ti >= 0 && ti < RESTYPES) features[base + restypeAt + ti] = 1;
      if (tj >= 0 && tj < RESTYPES) features[base + restypeAt + RESTYPES + tj] = 1;
    }
  }
  return features;
}

/**
 * RoseTTAFold3's chiral centres, and the improper dihedral each one wants.
 *
 * 🔴 IT IS THE ONLY REFLECTION-ASYMMETRIC SIGNAL IN THE NETWORK, and on a plain
 * protein it is not a no-op: 6MRR's 68 residues carry **213** centres in
 * af3-any-model's own batch. Everything else the model sees is invariant under
 * a mirror, so without this a D-amino acid is as good an answer as an L one -
 * upstream's own note records it asserting the L enantiomer over eleven D
 * residues.
 *
 * 🔴 AND THE RULE IS TWO CLASSES AND A FIXED QUADRUPLE, not CCD stereochemistry.
 * Read off the reference's batch rather than derived: every centre is a PIVOT
 * with three substituents emitted in three permutations,
 *
 *     (pivot, x, y, z) -> +T     (pivot, x, z, y) -> -T     (pivot, y, z, x) -> +T
 *
 * with `T = asin(1 / sqrt(3))`, and there are exactly two pivots:
 *
 *   - CA, substituents (N, C, CB) - every residue that HAS a CB, i.e. every
 *     one but glycine;
 *   - CB, substituents (CA, slot 5, slot 6) - ISOLEUCINE and THREONINE only,
 *     the two standard residues whose CB is itself a stereocentre.
 *
 * 62 non-glycines x 3 plus 9 (five ILE, four THR) x 3 = 213, which is the
 * count in the dump exactly.
 *
 * @returns {{centers: Int32Array, angles: Float32Array, count: number}}
 *   `centers` is [count * 4] FLAT atom indices into the dense (token, slot)
 *   grid, which is what the gradient consumes.
 */
export const CHIRAL_ANGLE = Math.asin(1 / Math.sqrt(3));
/** ILE and THR, whose CB carries a second stereocentre. See the note above. */
const CB_STEREOCENTRE_AATYPES = new Set([9, 16]);

export function chiralCentres(aatype, atomMask, tokens, dense = NUM_DENSE, keys = null, refPos = null) {
  const centers = [];
  const angles = [];
  // 🔴 THE FEATURISER's KEYS WHEN IT GIVES THEM (featuriseProtein `chiralKeys`: every CCD stereocentre - a nucleotide's,
  // a glycan's, a ligand's - as RoseTTAFold3's featuriser builds them), each sign the conformer's: the signed volume of
  // its three neighbours about the centre, the sign genuine RoseTTAFold3's ideal dihedral takes on every one of 9yw4's,
  // 10zt's and 9yrb's keys (atomworks chirals.py get_rf2aa_chiral_features)
  if (keys !== null && keys !== undefined && refPos !== null && refPos !== undefined) {
    for (let at = 0; at < keys.length; at += 4) {
      const [c, i, j, k] = [keys[at], keys[at + 1], keys[at + 2], keys[at + 3]];
      const p = (n, d) => refPos[n * 3 + d] - refPos[c * 3 + d];
      const volume = p(i, 0) * (p(j, 1) * p(k, 2) - p(j, 2) * p(k, 1))
        - p(i, 1) * (p(j, 0) * p(k, 2) - p(j, 2) * p(k, 0))
        + p(i, 2) * (p(j, 0) * p(k, 1) - p(j, 1) * p(k, 0));
      centers.push(c, i, j, k);
      angles.push(Math.sign(volume) * CHIRAL_ANGLE);
    }
    return { centers: Int32Array.from(centers), angles: Float32Array.from(angles), count: angles.length };
  }
  const emit = (base, pivot, x, y, z) => {
    // 🔴 EVERY ATOM OF THE QUADRUPLE HAS TO BE REAL. A centre naming a slot the
    // residue does not fill would take its gradient against a zero coordinate,
    // which is a force toward the origin rather than a missing term.
    for (const slot of [pivot, x, y, z]) if (!(atomMask[base + slot] > 0)) return;
    for (const [a, b, c, sign] of [[x, y, z, 1], [x, z, y, -1], [y, z, x, 1]]) {
      centers.push(base + pivot, base + a, base + b, base + c);
      angles.push(sign * CHIRAL_ANGLE);
    }
  };
  for (let token = 0; token < tokens; token += 1) {
    const base = token * dense;
    emit(base, 1, 0, 2, 4);                     // CA: (N, C, CB)
    if (CB_STEREOCENTRE_AATYPES.has(aatype[token])) emit(base, 4, 1, 5, 6);
  }
  return { centers: Int32Array.from(centers), angles: Float32Array.from(angles),
           count: angles.length };
}
