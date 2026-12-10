/**
 * Where a template comes from, and how it lines up with the chain it is shown
 * against.
 *
 * One field takes all three sources, because they are one question - "which
 * structure" - and two widgets asking it would be two things to keep in step:
 *
 *     1abc      a PDB entry          files.rcsb.org
 *     1abc_A    ...and which chain
 *     P00533    a UniProt accession  AlphaFold DB
 *     (a file)  whatever was dropped
 *
 * 🔴 THE LEGACY PDB FORMAT IS ASKED FOR FIRST, WHICH IS A REAL LIMIT AND NOT AN
 * OVERSIGHT. shared/af3/featurise/template-input.js reads fixed columns, and an entry too
 * large for them - more than 62 chains or 99999 atoms - has no `.pdb` at the
 * RCSB and falls through to the mmCIF this cannot parse. That is rare for a
 * single template chain and the error says so rather than producing a template
 * of nothing.
 *
 * 🔴 AND A TEMPLATE THAT COVERS NOTHING IS AN ERROR, NOT AN EMPTY TEMPLATE. An
 * empty slot is not neutral - the aatype features are read whether or not there
 * is geometry, so a slot covering zero residues is the GAP token everywhere,
 * which is a claim rather than an absence. Better to refuse.
 */
import { alignTemplatePositions } from "./align.js";
import {
  GAP_AATYPE, chainResidues, chosenAltLocs, filterByConfidence, finishResidue, identityMap, isStandardAmino, keepsHetero,
  residueCode, templateSlot, templateSlotAtom37,
} from "../shared/af3/featurise/template-input.js";
import { ONE_LETTER } from "../webgpu/af3/fold.js";
import { BACKBONE_SLOTS, NUM_DENSE, slotOf } from "../shared/af3/featurise/template-features.js";
import { parseCIFPolySeq, parseCIFAtoms } from "../shared/input/mmcif-atoms.js";

const RCSB = "https://files.rcsb.org/download";
const AFDB_API = "https://alphafold.ebi.ac.uk/api/prediction";

/**
 * What a source string names.
 *
 * 🔴 THE GUESS IS THE FALLBACK NOW, NOT THE RULE. Four characters is a PDB
 * entry and anything else an accession - ../mpnn's fetchPDB does the same and
 * it is right most of the time - but "most of the time" is a bad property for
 * something that decides which server is asked. The page names the kind
 * explicitly from its dropdown, and this is what a caller that has not.
 *
 * @param {string} text `1abc`, `1abc_A`, `P00533`, `P00533_A`
 * @param {"pdb"|"afdb"} [kind] which database, when the caller knows
 * @returns {{id: string, chain: string|undefined, kind: "pdb"|"afdb"}}
 */
export function parseSource(text, kind) {
  const trimmed = text.trim();
  const [id, chain] = trimmed.split(/[_:]/, 2);
  return {
    id: id.toUpperCase(),
    chain: chain === undefined || chain === "" ? undefined : chain,
    kind: kind ?? (id.length === 4 ? "pdb" : "afdb"),
  };
}

/**
 * Which file AlphaFold DB is currently serving for an accession.
 *
 * 🔴 THE VERSION IS IN THE FILENAME AND IT MOVES. This used to build
 * `AF-<id>-F1-model_v4.pdb` directly, which worked until AlphaFold DB's v6
 * release retired v4 - and then every AlphaFold DB template on the page was a
 * 404 naming a URL nobody had chosen. A pinned version is a fact about a
 * database that has already changed three times; asking is one request and does
 * not need revisiting. The failure it leaves is the honest one: an accession
 * AlphaFold DB does not hold answers with nothing rather than with a file that
 * exists at some other version.
 *
 * @returns {Promise<string>} the .pdb URL for the latest version
 */
async function afdbUrl(id, get, signal) {
  const response = await get(`${AFDB_API}/${id}`, { signal });
  if (!response.ok) {
    throw new Error(`${response.status} asking AlphaFold DB about ${id}`);
  }
  const entries = await response.json();
  const url = Array.isArray(entries) ? entries[0]?.pdbUrl : undefined;
  if (typeof url !== "string") {
    throw new Error(`AlphaFold DB has no structure for ${id}`);
  }
  return url;
}

/**
 * The structure text for a source, and where it came from.
 *
 * @param {string} text
 * @param {{signal?: AbortSignal, fetch?: typeof fetch, kind?: "pdb"|"afdb"}} [options]
 * @returns {Promise<{text: string, url: string, kind: string, chain?: string}>}
 */
export async function fetchStructure(text, options = {}) {
  const { id, chain, kind } = parseSource(text, options.kind);
  const get = options.fetch ?? globalThis.fetch;
  const urls = kind === "pdb"
    // ...`.pdb` FIRST, unlike ../mpnn's fetchPDB, which prefers the mmCIF. See
    // the note at the top: this reader is fixed-column.
    ? [`${RCSB}/${id}.pdb`, `${RCSB}/${id}.cif`]
    : [await afdbUrl(id, get, options.signal)];
  let last;
  for (const url of urls) {
    try {
      const response = await get(url, { signal: options.signal });
      if (response.ok) return { text: await response.text(), url, kind, chain };
      last = new Error(`${response.status} for ${url}`);
    } catch (error) {
      last = error;
    }
  }
  throw last ?? new Error(`could not fetch ${text}`);
}

/**
 * The protein chains a fetched structure holds, and how many residues each
 * resolves - what the popup shows after Fetch, so the chain is a choice made
 * looking at the file rather than a suffix guessed before it.
 *
 * Read by the SAME two readers `buildTemplate` uses, so a count here is the
 * count a fold will see.
 *
 * @param {string} text a PDB or mmCIF
 * @returns {{chain: string, residues: number}[]} in file order
 */
export function structureChains(text) {
  const cif = /^\s*(data_|#|loop_|_)/m.test(text.slice(0, 4096)) && text.includes("_atom_site.");
  const ids = [];
  if (cif) {
    for (const atom of parseCIFAtoms(text)) {
      if (!atom.hetero && !ids.includes(atom.chain)) ids.push(atom.chain);
    }
  } else {
    for (const line of text.split("\n")) {
      if (line.startsWith("ATOM  ") && line.length > 21 && !ids.includes(line[21])) ids.push(line[21]);
    }
  }
  const chains = [];
  for (const chain of ids) {
    let residues = 0;
    try {
      const read = cif ? residuesFromCif(text, chain) : chainResidues(text, chain);
      // ...amino acids only (MSE among them): a template takes a protein chain,
      // and a DNA strand in the same entry is not one to offer.
      residues = read.residues.filter((residue) => isStandardAmino(residue.resName)
        || residue.resName === "MSE").length;
    } catch {
      continue;
    }
    if (residues > 0) chains.push({ chain, residues });
  }
  return chains;
}

/**
 * Line a structure's residues up with a query chain.
 *
 * 🔴 TWO CASES WITH DIFFERENT FAILURE MODES, AND THE SAFE ONE IS THE DEFAULT.
 * When the chain has no sequence yet, the structure's own is used and the map
 * is the identity over what the file resolved - nothing to get wrong. When the
 * chain already has a sequence the two must be ALIGNED, and an alignment can be
 * wrong in ways that still produce a template: a construct with a tag shifts
 * every residue, and fitting index for index across the shift swings the whole
 * thing. So an alignment is only used when it is asked for.
 *
 * @param {{residues: object[], sequence: string}} structure
 * @param {string} query the chain's sequence, or "" to take the structure's
 * @returns {{map: Map<number, number>, sequence: string, identical: boolean}}
 */
export function mapToQuery(structure, query) {
  if (query.length === 0) {
    return { map: identityMap(structure), sequence: structure.sequence, identical: true };
  }
  if (query === structure.sequence) {
    return { map: identityMap(structure), sequence: query, identical: true };
  }
  // 🔴 alignTemplatePositions, NOT correspondence. correspondence short-circuits to the
  // identity whenever the two are the SAME LENGTH, which is right for a point
  // mutation and wrong here: a template of the same length as the query is not
  // the same protein, and taking it index for index would map every residue to
  // whatever happens to sit at its number.
  const map = new Map();
  // (BLOSUM62 with affine gaps, as BLAST and MMseqs2 score it - colabfold-cpp 512da51)
  for (const [queryIndex, templateIndex] of alignTemplatePositions(query, structure.sequence)) {
    map.set(queryIndex, templateIndex);
  }
  return { map, sequence: query, identical: false };
}

// [queryIndex, templateIndex] pairs from 0. 🔴 A TEMPLATE INDEX COUNTS THE CHAIN'S FULL SEQUENCE, as AF3
// reads it - its label_seq_id less one, unresolved residues included - not the residues the file has
// coordinates for: a template with a disordered loop would otherwise pair every residue after it with
// the wrong one. A residue the index names but the file does not resolve has nothing to give and is
// left out; a file with no label_seq_id (a PDB) counts its residues in order. An index past either end
// is the job's mistake and is refused.
function explicitMap(mapping, structure, query) {
  const byLabel = new Map();
  structure.residues.forEach((residue, at) => {
    if (Number.isInteger(residue.labelSeq)) byLabel.set(residue.labelSeq - 1, at);
  });
  const labelled = byLabel.size > 0;
  const map = new Map();
  for (const [queryIndex, templateIndex] of mapping) {
    if (query !== "" && queryIndex >= query.length) {
      throw new Error(`template mapping: query index ${queryIndex} is past the ${query.length}-residue chain`);
    }
    if (structure.counted > 0 && templateIndex >= structure.counted) {
      throw new Error(`template mapping: template index ${templateIndex} is past its ${structure.counted} residues`
        + " (this mmCIF lists no sequence, so templateIndices count the residues present, from 0)");
    }
    if (labelled) {
      if (byLabel.has(templateIndex)) map.set(queryIndex, byLabel.get(templateIndex));
      continue;
    }
    if (templateIndex >= structure.residues.length) {
      throw new Error(`template mapping: template index ${templateIndex} is past its`
        + ` ${structure.residues.length} residues`);
    }
    map.set(queryIndex, templateIndex);
  }
  return { map, sequence: query || structure.sequence, identical: false };
}

/**
 * A template slot for one chain, from a fetched or dropped structure.
 *
 * @param {object} options
 * @param {string} options.text the structure file
 * @param {string} [options.chain] which chain of it
 * @param {string} [options.query] the chain's sequence; "" takes the structure's
 * @param {number} options.tokens the whole complex's token count
 * @param {number} [options.offset] this chain's first token
 * @param {(residue: number) => number} [options.tokenOf] which token a residue
 *   of this chain occupies; see templateSlot. A modified residue is several
 *   tokens, so an offset alone is not enough once a chain carries one.
 * @param {number} [options.minConfidence] drop residues below this pLDDT.
 *   🔴 NO LONGER SET FROM THE PAGE. It was a box beside the source, defaulting
 *   to 70 for AlphaFold DB because a predicted structure has every residue and
 *   no way to say it did not see one - so a disordered tail arrives as
 *   geometry. It stays here because that reasoning still holds and the filter
 *   is a line of code, but a number from 0 to 100 is a modelling choice the
 *   dropdown cannot explain in the space it has, and nothing on screen said
 *   what the default had done. A caller that wants it passes it.
 * @param {[number, number][]} [options.mapping] query to template residue pairs (from 0), as a job's
 *   queryIndices / templateIndices give them, in place of the alignment
 * @param {boolean} [options.spanChains]
 * @param {"dense"|"atom37"} [options.layout] which slot layout to build.
 *   🔴 THE TWO ARE NOT INTERCHANGEABLE AND NEITHER THROWS ON THE OTHER.
 *   "dense" (the default) is AF3's `[tokens, 24, 3]` grid in each residue's
 *   OWN conformer order; "atom37" is AlphaFold 2's fixed table, where slot 0
 *   is N, 1 is CA, 2 is C, 3 is CB and 4 is O whatever the residue. They are
 *   the same rank and similar widths, so handing one to the other reads the
 *   wrong atoms and returns a plausible template. See AF2_ATOM37_MONOMER.
 * @returns {{slot: object, sequence: string, coverage: object}}
 */
export function buildTemplate(options) {
  // 🔴 THE FORMAT IS SNIFFED, because the two sources hand over different ones:
  // the RCSB and AlphaFold DB give fixed-column PDB and the MMseqs2 template
  // endpoint gives mmCIF. Guessing from the URL would be one more thing to
  // keep in step with the fetch.
  // (AlphaFold 2's layout reads an arginine as the file has it - finishResidue)
  const readPolicy = { ...(options.policy ?? {}), ...(options.layout === "atom37" ? { arginines: false } : {}) };
  const structure = /^\s*(data_|#|loop_|_)/m.test(options.text.slice(0, 4096))
    && options.text.includes("_atom_site.")
    ? residuesFromCif(options.text, options.chain, readPolicy)
    : chainResidues(options.text, options.chain, readPolicy);
  // (chai-1 drops a hit holding any residue outside its standard codes - MSE among them - before featurising)
  if (options.policy?.modified === "drop_hit"
      && structure.residues.some((residue) => residue.resName !== undefined && residue.resName !== "UNK"
                                 && !isStandardAmino(residue.resName))) {
    return null;
  }
  if (structure.residues.length === 0) {
    throw new Error(options.chain === undefined
      ? "that structure has no protein chain this can read"
      : `that structure has no chain ${options.chain}`);
  }
  // an explicit mapping (a job's queryIndices / templateIndices) in place of the alignment
  const { map, sequence, identical } = options.mapping
    ? explicitMap(options.mapping, structure, options.query ?? "")
    : mapToQuery(structure, options.query ?? "");
  const kept = filterByConfidence(map, structure, options.minConfidence ?? 0,
                                  (residue) => residue.confidence);
  const chainLength = (options.query ?? "").length || structure.residues.length;
  const buildSlot = options.layout === "atom37" ? templateSlotAtom37 : templateSlot;
  const slot = buildSlot({
    structure, tokens: options.tokens, map: kept,
    offset: options.offset ?? 0, tokenOf: options.tokenOf, policy: options.policy ?? {},
  });
  if (slot.covered === 0) {
    throw new Error("that template covers none of the chain"
      + (options.minConfidence ? ` above pLDDT ${options.minConfidence}` : ""));
  }
  // 🔴 RF3 CONDITIONS EVERY TOKEN ON ITS CENTRE ATOM (rf3/data/ground_truth_template.py:41,63-66), and an atomised
  // residue's tokens are its atoms: each takes that atom's template coordinate, in the slot its features read
  // (BACKBONE_SLOTS[aatype][1]); an atom the template lacks stays unset (colabfold-cpp templates.h atomizedCenters)
  if (options.atomizedCenters !== undefined && options.atomizedCenters !== null) {
    const at = options.tokenOf ?? ((residue) => residue + (options.offset ?? 0));
    for (const [queryIndex, templateIndex] of kept) {
      const first = at(queryIndex);
      const residue = structure.residues[templateIndex];
      if (first < 0 || first >= options.tokens || residue === undefined) continue;
      for (const span of options.atomizedCenters) {
        if (span.from !== first || span.oneToken === true) continue;
        const restype = slot.aatype[first];
        const center = slotOf(BACKBONE_SLOTS, restype)[1];
        for (let a = 0; a < span.count; a += 1) {
          const token = first + a;
          slot.aatype[token] = restype;
          slot.atomMask.fill(0, token * NUM_DENSE, (token + 1) * NUM_DENSE);
          slot.atomPositions.fill(0, token * NUM_DENSE * 3, (token + 1) * NUM_DENSE * 3);
          // (the shared reader names MSE's selenium SD; an atomised MSE's token is still SE)
          const position = residue.atoms.get(span.atoms[a].name)
            ?? (residue.resName === "MSE" && span.atoms[a].name === "SE" ? residue.atoms.get("SD") : undefined);
          if (position === undefined) continue;
          slot.atomMask[token * NUM_DENSE + center] = 1;
          slot.atomPositions.set(position, (token * NUM_DENSE + center) * 3);
        }
      }
    }
  }
  slot.spanChains = options.spanChains === true;
  return {
    slot,
    sequence,
    coverage: {
      residues: slot.covered,
      of: chainLength,
      atoms: slot.atoms,
      dropped: map.size - kept.size,
      aligned: !identical,
      chain: structure.chain,
    },
  };
}

/**
 * An mmCIF chain in the shape `templateSlot` reads.
 *
 * 🔴 THE PARSER IS THE MPNN MIRROR'S, NOT A FOURTH ONE. `chainResidues` reads
 * fixed-column PDB, which is what the RCSB and AlphaFold DB hand over; the
 * MMseqs2 template endpoint hands over mmCIF, and `parseCIFAtoms` already
 * reads it - including the alternate-location and first-model rules that make
 * a naive `_atom_site` loop wrong. Three parsers in this repository is enough.
 *
 * @param {string} text an mmCIF
 * @param {string} [chain] auth_asym_id; the first one found if absent
 * @returns {{chain: string, residues: object[], sequence: string}}
 */
export function residuesFromCif(text, chain, policy = {}) {
  // 🔴 MSE IS A HETATM AND IS A RESIDUE. See HETERO_RESIDUES in
  // shared/af3/featurise/template-input.js: dropping every heteroatom takes a
  // selenomethionine out of the middle of a chain, and keeping every one makes
  // the waters into residues.
  // (and a modified amino acid - its CCD parent standard - in the polymer: see keepsHetero in template-input.js)
  const labelled = (atom) => Number.isInteger(atom.labelSeq);
  const parsed = parseCIFAtoms(text);
  // (AF3 counts unresolved residues only where the file lists its sequence; otherwise a chain's i-th residue is its
  // number i - colabfold-cpp 2580d57, alphafold3 structure/parsing.py:1212-1225)
  const rank = new Map();
  if (!text.includes("_entity_poly_seq.") && !text.includes("_pdbx_poly_seq_scheme.")) {
    for (const atom of parsed) {
      if (!labelled(atom)) continue;
      if (!rank.has(atom.chain)) rank.set(atom.chain, new Map());
      const ranks = rank.get(atom.chain), key = `${atom.labelSeq}\u0000${atom.iCode ?? ""}`;
      if (!ranks.has(key)) ranks.set(key, ranks.size + 1);
      atom.labelSeq = ranks.get(key);
    }
  }
  const atoms = parsed.filter((atom) =>
    (!atom.hetero || atom.resName === "MSE" || (keepsHetero(atom.resName) && atom.labelSeq !== undefined
                                               && Number.isInteger(atom.labelSeq)))
    && Number.isFinite(atom.x));
  // (an atom at occupancy 0 is still a template atom, as AlphaFold 3 has it - its template atom mask is 1 for every atom
  // present - and occupancy only chooses between alternate locations; colabfold-cpp#3, twin of templates.h)
  const wanted = chain ?? atoms[0]?.chain;
  const keyOf = (atom) => `${atom.resSeq}${atom.iCode}`;
  const keep = chosenAltLocs(atoms.filter((atom) => atom.chain === wanted)
    .map((atom) => ({ key: keyOf(atom), altLoc: atom.altLoc, occupancy: atom.occupancy })), policy.altloc === "first");
  const byNumber = new Map();
  const order = [];
  for (const atom of atoms) {
    if (atom.chain !== wanted) continue;
    if (atom.altLoc !== "" && keep.get(keyOf(atom)) !== atom.altLoc) continue;
    const number = keyOf(atom);
    if (!byNumber.has(number)) {
      const residue = {
        number,
        labelSeq: atom.labelSeq,
        code: residueCode(atom.resName),
        resName: atom.resName,
        atoms: new Map(),
        // An experimental structure states no per-residue confidence, and a
        // floor of zero is the only honest reading of that.
        confidence: 0,
        atomCount: 0,
      };
      byNumber.set(number, residue);
      order.push(residue);
    }
    const residue = byNumber.get(number);
    if (!residue.atoms.has(atom.name)) residue.atoms.set(atom.name, [atom.x, atom.y, atom.z]);
  }
  order.forEach((residue) => finishResidue(residue, { arginines: policy.arginines !== false }));
  // (AF3, policy.wholeSequence: the chain's unresolved residues too, from its entity's _entity_poly_seq - each with its
  // restype and no atoms, numbered by label_seq_id so a job's templateIndices reach it; the resolved residues keep their
  // order. cpp templates.h residuesFromCif is the twin.)
  if (policy.wholeSequence === true && order.length > 0 && order.every((residue) => Number.isInteger(residue.labelSeq))) {
    const entity = atoms.find((atom) => atom.chain === wanted && atom.entity !== "")?.entity;
    const sequence = entity === undefined ? undefined : parseCIFPolySeq(text).get(entity);
    if (sequence !== undefined) {
      const have = new Set(order.map((residue) => residue.labelSeq));
      for (const [num, monId] of sequence) {
        if (have.has(num)) continue;
        order.push({ number: `seqres:${num}`, labelSeq: num, code: residueCode(monId), resName: monId,
                     atoms: new Map(), confidence: 0, atomCount: 0 });
      }
      order.sort((a, b) => a.labelSeq - b.labelSeq);
    }
  }
  return {
    chain: wanted,
    residues: order,
    sequence: order.map((residue) => residue.code).join(""),
    // (an mmCIF that lists no sequence: how many residues its chain has, which a templateIndex counts - else 0)
    counted: rank.get(wanted)?.size ?? 0,
  };
}

/** One line a reader can act on: what was used, and what was not. */
export function describeCoverage(coverage) {
  const percent = coverage.of === 0 ? 0
    : Math.round((coverage.residues / coverage.of) * 100);
  const parts = [`chain ${coverage.chain}: ${coverage.residues} of ${coverage.of}`
    + ` residues (${percent}%), ${coverage.atoms} atoms`];
  if (coverage.dropped > 0) parts.push(`${coverage.dropped} below the pLDDT floor`);
  // Worth saying out loud: an alignment is the case that can be wrong in a way
  // that still produces a template.
  if (coverage.aligned) parts.push("aligned to the sequence you typed");
  return parts.join(" · ");
}

/**
 * 🔴 A CHAIN THE MULTIMER'S SLOT DOES NOT COVER IS RESTYPE 0, NOT GAP: AlphaFold-Multimer's own pipeline pads it so
 * (msa_pairing._pad_templates) and ColabFold's mock template is all alanine (colabfold 1.6.3 batch.py:134-143). The
 * page had kept it gaps, as the native exporter used to (colabfold-cpp 80ecd6b; tools/native-ref/af2/export_input.mjs
 * `--template-pad`). Only a whole untemplated chain - a templated chain's unaligned residues stay gaps.
 *
 * @param {{aatype: Int32Array}} slot  changed in place
 * @param {number[]} chainLengths
 * @param {Set<number>} templated  the chains a template covers
 */
export function padUntemplatedChains(slot, chainLengths, templated) {
  let offset = 0;
  chainLengths.forEach((length, at) => {
    if (!templated.has(at)) slot.aatype.fill(0, offset, offset + length);
    offset += length;
  });
  return slot;
}

/**
 * AlphaFold 2 multimer's one template slot, from per-chain atom37 slots that
 * `buildTemplate` wrote at each chain's offset over the same token axis.
 *
 * The chains are disjoint by construction, so a token is taken from whichever
 * slot covers it; the rest stay gap and masked, as each slot already is.
 *
 * @param {{slot: object, coverage: object}[]} built
 * @param {number} tokens
 */
export function mergeAtom37Templates(built, tokens) {
  const slots = 37;
  const aatype = new Int32Array(tokens).fill(GAP_AATYPE);
  const atomPositions = new Float32Array(tokens * slots * 3);
  const atomMask = new Float32Array(tokens * slots);
  for (const { slot } of built) {
    for (let token = 0; token < tokens; token += 1) {
      if (slot.aatype[token] === GAP_AATYPE) continue;
      if (aatype[token] !== GAP_AATYPE) throw new Error(`two templates cover token ${token}`);
      aatype[token] = slot.aatype[token];
      atomMask.set(slot.atomMask.subarray(token * slots, (token + 1) * slots), token * slots);
      atomPositions.set(slot.atomPositions.subarray(token * slots * 3, (token + 1) * slots * 3),
                        token * slots * 3);
    }
  }
  const covered = built.reduce((sum, part) => sum + part.slot.covered, 0);
  const atoms = built.reduce((sum, part) => sum + part.slot.atoms, 0);
  return {
    slot: { aatype, atomPositions, atomMask, covered, atoms, spanChains: false },
    coverage: { residues: covered, of: tokens, atoms },
    parts: built,
  };
}
