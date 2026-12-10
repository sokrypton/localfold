/**
 * A chemical component from the PDB's dictionary, for ligands.
 *
 *     const gol = parseCcdComponent(await (await fetch(ccdUrl("GOL"))).text());
 *
 * AF3's own featuriser reads a 515 MB CCD pickle. A browser cannot, and does not
 * need to: a fold touches the handful of components its ligands name, and each
 * is a small mmCIF file the PDB serves individually. The 21 polymer components
 * stay baked in reference-conformers.js, because every fold needs them.
 *
 * 🔴 THE COLUMN ORDER IS READ, NEVER ASSUMED. An mmCIF loop declares its columns
 * and the PDB has added some over the years - `pdbx_backbone_atom_flag` and the
 * two terminal flags are recent, and they sit in the MIDDLE of the atom loop,
 * between the stereo config and the coordinates. Code that counted fields from
 * the left read the coordinates as flags the day those appeared.
 *
 * 🔴 NOR ARE THE CHARGES, ON SOME COMPONENTS. AF3 reads `GetFormalCharge()`
 * off the RDKit molecule it built the conformer from, and only falls back to
 * this file's `charge` column when no conformer could be generated
 * (features.py:1626). RDKit reperceives: heme's dictionary entry puts -1 on two
 * carboxylate oxygens and two porphyrin nitrogens, and AF3 records 0 for all
 * four. Without RDKit in the page the dictionary's value is the honest choice -
 * it is the published chemistry - but it is not always AF3's, and the checker
 * reports the difference rather than hiding it. It reaches the model through
 * one linear into the atom conditioning, alongside the element and the name.
 *
 * 🔴 AND THE IDEAL COORDINATES ARE NOT AF3's. AF3 builds a fresh conformer per
 * instance with RDKit - fixed bond lengths and angles, random torsions - so its
 * reference positions for GOL bear no resemblance to the dictionary's, while
 * the atom names and elements match exactly. This is the same thing
 * the 21 amino acids already do (see reference-conformers.js), it costs about
 * 0.01 A of structure, and it is why the checker compares BONDED DISTANCES
 * rather than coordinates. Using the dictionary's ideal conformer is therefore
 * correct in the only sense available.
 */

/** Where the PDB serves one component. */
export function ccdUrl(code) {
  const upper = code.trim().toUpperCase();
  if (!/^[A-Z0-9]{1,5}$/.test(upper)) {
    throw new Error(`${code} is not a CCD code: expected 1-5 letters or digits`);
  }
  return `https://files.rcsb.org/ligands/download/${upper}.cif`;
}

// a quoted value's quotes (an unquoted C1' keeps its prime)
function stripQuotes(value) {
  if (value === "" || (value[0] !== "'" && value[0] !== '"')) return value;
  let v = value.slice(1);
  if (v !== "" && (v.endsWith("'") || v.endsWith('"'))) v = v.slice(0, -1);
  return v;
}

// a line's values: a quoted one ends at the first such quote that a space follows ('C1'' is C1')
function cifFields(line) {
  const out = [];
  let i = 0;
  while (i < line.length) {
    const c = line[i];
    if (c === "'" || c === '"') {
      let close = line.indexOf(c, i + 1);
      while (close >= 0 && close < line.length - 1 && !/\s/.test(line[close + 1])) close = line.indexOf(c, close + 1);
      if (close >= 0) { out.push(line.slice(i, close + 1)); i = close + 1; continue; }
    }
    if (/\s/.test(c)) { i += 1; continue; }
    let j = i;
    while (j < line.length && !/\s/.test(line[j])) j += 1;
    out.push(line.slice(i, j));
    i = j;
  }
  return out;
}

/**
 * The column names of an mmCIF category and the rows under it.
 *
 * 🔴 A CATEGORY WITH ONE ROW IS NOT WRITTEN AS A LOOP, and that is how mmCIF
 * has always worked: `loop_` exists to avoid repeating item names, so a single
 * row is written as plain `_category.item value` pairs instead. Every monatomic
 * ion is such a category - MG, ZN, CL, K, FE2 - and reading only the looped
 * form found no atoms in any of them.
 *
 * It did not fail cleanly either. The item lines were taken for column headers,
 * their values discarded, and the "# #" line that follows was then accepted as
 * a two-field row - so MG parsed as one atom with no name, element zero and no
 * coordinates, and folded. A wrong answer, quietly.
 *
 * 🔴 A COMMENT OR A BLANK LINE DOES NOT END A LOOP, A ROW MAY RUN OVER
 * SEVERAL LINES, and a single-quoted 'C1'' is C1' - all valid mmCIF, and a userCCD written that way lost its remaining
 * atoms or bonds (colabfold-cpp e305c75, ccd.h loopOf). A row with the wrong number of values is refused rather than
 * ending the table. (files.rcsb.org ends ATP's atom loop with the line "# #": a comment.)
 */
export function loopOf(text, prefix) {
  const lines = text.split(/\r?\n/);
  const columns = [];
  const rows = [];
  // The unlooped form: item -> its value, gathered from the same lines that name the columns.
  const single = new Map();
  let fields = [];   // (the row so far: it may run over several lines)
  let inHeader = false;
  let inBody = false;
  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed.startsWith(`${prefix}.`)) {
      if (inBody) break;              // a second loop with the same prefix
      const [item, ...value] = trimmed.slice(prefix.length + 1).split(/\s+/);
      columns.push(item);
      if (value.length > 0 && value[0][0] !== "#") single.set(item, value.join(" "));
      inHeader = true;
      continue;
    }
    if (!inHeader || trimmed === "" || trimmed[0] === "#") continue;
    const keyword = trimmed.slice(0, 5).toUpperCase();
    if (keyword === "LOOP_") {
      if (inBody) break;
      continue;
    }
    if (trimmed[0] === "_" || keyword === "DATA_") break;
    if (single.size > 0) continue;
    for (const field of cifFields(trimmed)) {
      if (field[0] === "#") break;
      fields.push(stripQuotes(field));
    }
    inBody = true;
    if (fields.length > columns.length) break;
    if (fields.length === columns.length) { rows.push(fields); fields = []; }
  }
  if (fields.length > 0) {
    throw new Error(`${prefix} row ${rows.length + 1} does not have one value for each of the ${columns.length} columns`);
  }
  if (rows.length === 0 && single.size > 0) {
    rows.push(columns.map((item) => stripQuotes(single.get(item) ?? "")));
  }
  return { columns, rows };
}

/**
 * Parse one component's mmCIF into the fields AF3's featuriser needs.
 *
 * 🔴 HYDROGENS ARE DROPPED. AF3 tokenises a ligand one token per HEAVY atom -
 * a six-token glycerol, not fourteen - and its reference arrays carry no
 * hydrogens at all. Keeping them produces a batch of the wrong length whose
 * every downstream shape is still self-consistent.
 *
 * @returns {{code: string, atoms: {name: string, element: number, charge: number,
 *            x: number, y: number, z: number}[],
 *           bonds: {from: number, to: number, order: number}[]}}
 */
/**
 * The components a job's `userCCD` defines (each `data_` block one, named by its
 * `_chem_comp.id`, as parseCcdComponent reads it), upper-cased - the codes AlphaFold 3
 * takes from it whatever their characters.
 *
 * @param {string} text
 * @returns {string[]}
 */
export function userCcdCodes(text) {
  return text.split(/^(?=data_)/m).filter((b) => b.trim().startsWith("data_"))
    .map((block) => block.match(/_chem_comp\.id\s+(\S+)/)?.[1]?.replace(/['"]/g, ""))
    .filter((code) => code !== undefined).map((code) => code.toUpperCase());
}

export function parseCcdComponent(text) {
  const code = text.match(/_chem_comp\.id\s+(\S+)/)?.[1]?.replace(/['"]/g, "");
  if (code === undefined) throw new Error("this mmCIF has no _chem_comp.id");

  const atomLoop = loopOf(text, "_chem_comp_atom");
  const at = (row, name) => {
    const index = atomLoop.columns.indexOf(name);
    return index < 0 ? undefined : row[index];
  };
  // The ideal conformer is the one with no crystal contacts in it. A component
  // occasionally lacks it, and then the model coordinates are what there is.
  //
  // 🔴 PER ATOM, NOT PER COLUMN, AND AN ION HAS NEITHER. The choice used to be
  // made once from whether the ideal COLUMNS existed, but a component can carry
  // the columns and leave them as "?" - which every monatomic ion does, because
  // a single atom has no conformer to describe. MG has the columns and no
  // values in them, so a protein with one magnesium failed the whole fold with
  // "MG has no usable x coordinate".
  //
  // 🔴 AND THE ORIGIN IS THE RIGHT ANSWER FOR EXACTLY ONE ATOM, not for a
  // missing coordinate in general. A conformer is only defined up to a rigid
  // motion and the diffusion head places the component itself, so for a lone
  // atom every point is equally correct and the origin is one of them. For a
  // component with several atoms a zero would be a WRONG geometry rather than
  // an arbitrary one - it would collapse that atom onto the others - so that
  // stays an error.
  const monatomic = atomLoop.rows.filter(
    (row) => !["H", "D"].includes((at(row, "type_symbol") ?? "").toUpperCase())).length === 1;
  // 🔴 AND ONE FRAME FOR THE WHOLE COMPONENT. AF3 takes the model coordinates for EVERY atom when any
  // ideal one is "?" (features.py's '?' in pos) - mixing ideal and model atoms puts two frames in
  // one conformer - and they are a CRYSTAL frame, TAC's 20-35 A from the origin, where AF3 itself
  // feeds an RDKit conformer about it and `ref_pos` is an atom feature as well as an offset. So
  // model coordinates are centred on their heavy atoms (AF3's tetracycline example: worst
  // ref_pos 46.8 A against its batch before).
  const heavy = atomLoop.rows.filter(
    (row) => !["H", "D"].includes((at(row, "type_symbol") ?? "").toUpperCase()));
  const ideal = heavy.every((row) => ["x", "y", "z"].every(
    (axis) => Number.isFinite(Number.parseFloat(at(row, `pdbx_model_Cartn_${axis}_ideal`)))));
  // 🔴 AND THE IDEAL COORDINATES ARE CENTRED TOO: about 250 entries (B12, everolimus, rifaximin's by 147 A) lie far
  // from the origin, and Boltz-2 and Chai-1, which embed the absolute position, distorted them (colabfold-cpp
  // 8d873e0; chai_lab all_atom_residue_tokenizer.py:558)
  const centre = { x: 0, y: 0, z: 0 };
  if (!monatomic) {
    for (const axis of ["x", "y", "z"]) {
      let sum = 0;
      for (const row of heavy) sum += Number.parseFloat(at(row, ideal ? `pdbx_model_Cartn_${axis}_ideal` : `model_Cartn_${axis}`));
      centre[axis] = sum / heavy.length;
    }
  }
  const coordinate = (row, axis) => {
    const column = ideal ? `pdbx_model_Cartn_${axis}_ideal` : `model_Cartn_${axis}`;
    const parsed = Number.parseFloat(at(row, column));
    if (monatomic) return 0;
    if (Number.isFinite(parsed)) return Math.round((parsed - centre[axis]) * 1000) / 1000;
    throw new Error(`${code} has no usable ${axis} coordinate`);
  };

  const byName = new Map();
  const atoms = [];
  for (const row of atomLoop.rows) {
    const symbol = (at(row, "type_symbol") ?? "").toUpperCase();
    if (symbol === "H" || symbol === "D") continue;
    const name = at(row, "atom_id") ?? "";
    byName.set(name, atoms.length);
    atoms.push({
      name,
      element: ELEMENT_SYMBOLS.indexOf(symbol) + 1,
      charge: Number.parseFloat(at(row, "charge") ?? "0") || 0,
      // 🔴 A LEAVING ATOM IS PRESENT IN THE COMPONENT AND ABSENT FROM THE
      // POLYMER. The dictionary describes a free amino acid, so a modified
      // residue carries the OXT it would lose on forming a peptide bond -
      // SEP has eleven heavy atoms here and AF3 gives it TEN tokens in the
      // middle of a chain and eleven at the C-terminus. The flag is kept
      // rather than acted on, because which end a residue sits at is not a
      // property of the component. See polymerResidue below.
      leaving: (at(row, "pdbx_leaving_atom_flag") ?? "N").toUpperCase() === "Y",
      // (a CCD stereocentre - RoseTTAFold3's chiral features read them: featurise.js chiralKeysOf)
      stereo: ["R", "S"].includes((at(row, "pdbx_stereo_config") ?? "N").toUpperCase()),
    });
    Object.assign(atoms[atoms.length - 1], {
      x: coordinate(row, "x"), y: coordinate(row, "y"), z: coordinate(row, "z"),
    });
  }
  if (atoms.length === 0) throw new Error(`${code} has no heavy atoms`);

  const bondLoop = loopOf(text, "_chem_comp_bond");
  const bondAt = (row, name) => {
    const index = bondLoop.columns.indexOf(name);
    return index < 0 ? undefined : row[index];
  };
  const bonds = [];
  for (const row of bondLoop.rows) {
    const from = byName.get(bondAt(row, "atom_id_1"));
    const to = byName.get(bondAt(row, "atom_id_2"));
    if (from === undefined || to === undefined) continue;   // a bond to a hydrogen
    // 🔴 AN AROMATIC FLAG WINS OVER THE VALUE ORDER, AS IN AF3's `_ccd_bond_orders` (code 4): a
    // guanine's imidazole is written SING/DOUB with pdbx_aromatic_flag Y, and the reference's bond
    // order for those five bonds is AROMATIC - what boltz2's bond-type plane reads.
    const aromatic = (bondAt(row, "pdbx_aromatic_flag") ?? "N").toUpperCase() === "Y";
    bonds.push({ from, to, order: aromatic ? 4 : (BOND_ORDERS[bondAt(row, "value_order") ?? "SING"] ?? 1) });
  }
  // 🔴 THE PARENT IS THE DICTIONARY'S, NOT THE SEQUENCE'S. AF3 replaces the residue with the
  // component and takes its restype from `mon_nstd_parent_comp_id`, so a modification on a
  // position whose letter is another residue still reads as its own parent - AlphaFold 3's own
  // modified_rna example puts 2'-O-methylguanosine on a C, and its tokens are G's.
  const named = text.match(/_chem_comp\.mon_nstd_parent_comp_id\s+(\S+)/)?.[1]?.replace(/['"]/g, "");
  const parent = named === undefined || named === "?" || named === "." ? null : named.split(",")[0].toUpperCase();
  // 🔴 A GLYCAN IS WHAT THE DICTIONARY'S TYPE SAYS IT IS: AF3's chemical_component_sets_gen.py calls a component a
  // glycan when `_chem_comp.type` has the word "saccharide" in it ("D-saccharide, beta linking"), and drops such a
  // ligand residue's O1 unless O1 is itself bonded (glycanO1Leaving). The value is usually QUOTED, with a comma in it.
  const type = text.match(/_chem_comp\.type\s+(?:"([^"]*)"|'([^']*)'|(\S+))/);
  const glycan = type !== null && /\bsaccharide\b/.test((type[1] ?? type[2] ?? type[3]).toLowerCase());
  // (its one-letter code, which IntelliFold reads through the PROTEIN table whatever the chain: modifiedProteinLetter)
  const letter = text.match(/_chem_comp\.one_letter_code\s+(\S+)/)?.[1]?.replace(/['"]/g, "");
  const oneLetter = letter === undefined || letter === "?" || letter === "." ? null : letter.toUpperCase();
  // (the whole bond graph, HYDROGENS INCLUDED, for rf3's charge on an atom a declared bond forms on: atomworks counts
  // the bonds it still has, a hydrogen's among them - declaredBondCharge in featurise)
  const graph = {
    names: atomLoop.rows.map((row) => at(row, "atom_id") ?? ""),
    elements: atomLoop.rows.map((row) => at(row, "type_symbol") ?? ""),
    leaving: atomLoop.rows.map((row) => (at(row, "pdbx_leaving_atom_flag") ?? "N").toUpperCase() === "Y"),
    bonds: bondLoop.rows.map((row) => [bondAt(row, "atom_id_1"), bondAt(row, "atom_id_2"),
                                       (bondAt(row, "value_order") ?? "SING").toUpperCase()]),
  };
  // (its _chem_comp.type as cifValue reads it - the first word, unquoted, upper-cased - for the Protenix family's
  // restype: ccdRestype in featurise.js)
  const typeWord = text.match(/_chem_comp\.type\s+(\S+)/)?.[1]?.replace(/['"]/g, "").toUpperCase() ?? "";
  const ccdType = typeWord === "?" || typeWord === "." ? "" : typeWord;
  return { code, atoms, bonds, parent, glycan, oneLetter, graph, type: ccdType };
}

/**
 * Several components as ONE ligand chain - a glycan written as AlphaFold 3's
 * `ccdCodes: ["NAG", "NAG", "BMA", "MAN", "MAN"]`. AF3 makes each component a
 * residue of one chain: its atoms are tokens numbered by component (residue
 * 1..5), each component its own reference conformer, every heavy atom kept but
 * a glycan's O1 (glycanO1Leaving, in featurise), its own bonds inside it,
 * and the links between components left to the job's bondedAtomPairs.
 *
 * @returns the parseCcdComponent shape, plus `residues: {code, from, count}[]`
 */
export function ligandChain(components) {
  if (components.length === 1) return components[0];
  const atoms = [];
  const bonds = [];
  const residues = [];
  for (const component of components) {
    const from = atoms.length;
    residues.push({ code: component.code, from, count: component.atoms.length, glycan: component.glycan === true,
                    graph: component.graph, type: component.type ?? "", oneLetter: component.oneLetter ?? null });
    atoms.push(...component.atoms);
    for (const bond of component.bonds) bonds.push({ ...bond, from: bond.from + from, to: bond.to + from });
  }
  return { code: components.map((c) => c.code).join("-"), atoms, bonds, residues };
}

// A parent component's one-letter code in its chain's alphabet (SER -> S, DC -> C, G -> G), or null
const AMINO_LETTERS = { ALA: "A", ARG: "R", ASN: "N", ASP: "D", CYS: "C", GLN: "Q", GLU: "E", GLY: "G",
  HIS: "H", ILE: "I", LEU: "L", LYS: "K", MET: "M", PHE: "F", PRO: "P", SER: "S", THR: "T", TRP: "W",
  TYR: "Y", VAL: "V" };
export function parentLetter(parent, kind) {
  if (parent === null || parent === undefined) return null;
  if (kind === "protein") return AMINO_LETTERS[parent] ?? null;
  if (kind === "dna") return { DA: "A", DC: "C", DG: "G", DT: "T" }[parent] ?? null;
  return ["A", "C", "G", "U"].includes(parent) ? parent : null;
}

/**
 * A component as it appears INSIDE a polymer chain, with its leaving atoms
 * resolved and its bonds renumbered to match.
 *
 * 🔴 THE OXT COMES BACK ONLY AT A C-TERMINUS, which is what AF3 does: a
 * phosphoserine is ten tokens in the middle of a chain and eleven at the end,
 * the extra one an OXT sitting where the dictionary puts it - between O and the
 * modification's own atoms - rather than appended. Every other leaving atom
 * goes, since it is exactly the atom the peptide bond replaced.
 *
 * 🔴 AND THE BONDS ARE RENUMBERED, because they index the atom list. Dropping
 * an atom without remapping them silently rewires the residue: SEP's bonds
 * would move one place along from OXT onwards, which is a molecule that does
 * not exist and reads as a plausible one.
 *
 * @param {{code: string, atoms: object[], bonds: object[]}} component
 * @param {boolean} isCTerminal
 */
export function polymerResidue(component, isTerminal, terminalAtom = "OXT") {
  // the leaving atom a terminal residue keeps: a protein's OXT at its C-terminus, a nucleotide's OP3
  // at its 5' end (a modified base drops its OP3 mid-chain, as its parent nucleotide does)
  const keep = component.atoms.map(
    (atom) => !atom.leaving || (isTerminal && atom.name === terminalAtom));
  const renumbered = [];
  let next = 0;
  for (let index = 0; index < component.atoms.length; index += 1) {
    renumbered.push(keep[index] ? next++ : -1);
  }
  return {
    code: component.code,
    parent: component.parent ?? null,
    oneLetter: component.oneLetter ?? null,
    type: component.type ?? "",
    graph: component.graph,
    // 🔴 EACH KEPT ATOM REMEMBERS ITS INDEX IN THE COMPONENT, because a
    // one-token modified residue is laid out by that index and NOT compacted.
    // AF3 leaves the removed atom's dense slot EMPTY: a phosphoserine in the
    // middle of a chain reads N,CA,CB,OG,C,O,_,P,O1P,O2P,O3P with a hole at 6
    // where its OXT was. Compacting puts P in slot 6 and shifts every atom
    // after it, which is one wrong element and four wrong name characters
    // against the reference's batch - and, in the model, a phosphate whose
    // atoms are in the wrong places.
    atoms: component.atoms.filter((_, index) => keep[index])
      .map((atom, kept) => ({ ...atom,
        componentSlot: keep.reduce((at, k, index) =>
          (at >= 0 ? at : (k && renumbered[index] === kept ? index : -1)), -1) })),
    bonds: component.bonds
      .filter((bond) => renumbered[bond.from] >= 0 && renumbered[bond.to] >= 0)
      .map((bond) => ({ ...bond, from: renumbered[bond.from], to: renumbered[bond.to] })),
  };
}

/**
 * AF3's element numbering: the atomic number, so carbon is 6.
 *
 * 🔴 ONE-BASED BY POSITION IN THIS LIST, which is the same thing only because
 * the list starts at hydrogen and omits nothing. It is written out rather than
 * computed so that a gap would be visible.
 */
export const ELEMENT_SYMBOLS = [
  "H", "HE", "LI", "BE", "B", "C", "N", "O", "F", "NE",
  "NA", "MG", "AL", "SI", "P", "S", "CL", "AR", "K", "CA",
  "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI", "CU", "ZN",
  "GA", "GE", "AS", "SE", "BR", "KR", "RB", "SR", "Y", "ZR",
  "NB", "MO", "TC", "RU", "RH", "PD", "AG", "CD", "IN", "SN",
  "SB", "TE", "I", "XE", "CS", "BA", "LA", "CE", "PR", "ND",
  "PM", "SM", "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB",
  "LU", "HF", "TA", "W", "RE", "OS", "IR", "PT", "AU", "HG",
  "TL", "PB", "BI", "PO", "AT", "RN", "FR", "RA", "AC", "TH",
  "PA", "U", "NP", "PU", "AM", "CM", "BK", "CF", "ES", "FM",
  "MD", "NO", "LR",
];

const BOND_ORDERS = { SING: 1, DOUB: 2, TRIP: 3, QUAD: 4, AROM: 1 };
