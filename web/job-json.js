/**
 * The job, as AlphaFold 3's own JSON - written and, now, read.
 *
 * WHY BOTH HALVES LIVE IN ONE FILE. The archive has written a
 * `*_job_request.json` since it existed, and the README tells the reader to
 * drop the .zip back on the page "to fold again" - which restored the
 * ALIGNMENTS and nothing else: the sequence, the ligands, the modifications
 * and the seed all had to be retyped. A format written in one file and read in
 * another drifts, and the two bugs this week were both a field that reached the
 * fold and not the file (the templates, then the modifications). Writer and
 * reader beside each other is what makes a round-trip gate possible at all.
 *
 * 🔴 "THE AlphaFold 3 FORMAT" IS TWO FORMATS, AND CONFLATING THEM IS THE TRAP.
 *
 *   - the SERVER dialect, `dialect: "alphafoldserver"`, `version: 3`: seeds are
 *     STRINGS, a chain is `proteinChain: {sequence, count}`, and a template is
 *     the single flag `useStructureTemplate: true` with no way to say WHICH.
 *     This is what the archive writes, because the archive is the server's file
 *     for file - see web/fold-archive.js.
 *   - the OPEN-SOURCE dialect, no `dialect` key, `version` 1-3: seeds are
 *     INTEGERS, a chain is `protein: {id: "A", sequence}` where `id` may be a
 *     LIST meaning copies, and it can carry the alignment and the template
 *     structure inline.
 *
 * Both are read. The server one is written, because that is the one the
 * archive's own justification rests on - EXCEPT for a job carrying a SMILES
 * ligand, which the server dialect cannot express at all: its ligand entry
 * takes `ligand`, `ion` and `count` and there is no field for a structure.
 * Such a job is written in the open dialect instead.
 *
 * 🔴 AND THE FIRST VERSION WROTE IT AS A CCD CODE, UPPER-CASED, WHICH IS A
 * DIFFERENT MOLECULE. The writer's last branch was a catch-all `else` that
 * turned every non-polymer row into `{ligand: {ligand: value.toUpperCase()}}`,
 * so a benzene folded as `c1ccccc1` was recorded in the archive as
 * `C1CCCCC1` - CYCLOHEXANE - labelled as a dictionary code. A long SMILES then
 * throws on read-back, which is survivable; a SHORT one does not. `C` is a
 * valid SMILES for methane and a valid CCD code for cytidine monophosphate, so
 * a methane fold would have round-tripped silently into a nucleotide. The
 * archive is the file a reader hands back to reproduce a fold, and this is
 * exactly the failure its own comments describe twice over - a request that
 * "describes a DIFFERENT job".
 *
 * 🔴 AND WHAT THIS PAGE CANNOT RUN IS REFUSED BY NAME, NEVER IGNORED. A JSON
 * carrying `bondedAtomPairs`, a SMILES ligand or a user CCD describes a fold
 * this page does not do, and reading it as far as the sequence would fold
 * something adjacent to what was asked for and say nothing - the same failure
 * as a modified residue that reaches the model and not the request file. The
 * error names the field, because "unsupported job" sends the reader looking.
 */
import { parseSmiles } from "../shared/chem/smiles.js";
import { CONSTRAINT_TYPES, NUCLEIC_TYPES, entitiesProblem, parseBond, parseCrosslink, parsePocket, parseContact }
  from "./entities.js";
import { crosslinker } from "../shared/chem/crosslinkers.js";
import { userCcdCodes } from "../shared/af3/featurise/ccd-component.js";
import { cleanSequence } from "./sequence.js";

/**
 * The request that produced this fold, in the server's own dialect.
 *
 * 🔴 COPIES STAY A COUNT. `expandEntities` turns two copies into two chains
 * because that is what the model is given, but the server's request says
 * `count: 2` on one entry - and a request that listed the same sequence twice
 * would come back from the server as a different job than the one that ran.
 */
export function jobRequestJson({ name, seed, entities }) {
  // 🔴 THE DIALECT FOLLOWS THE JOB, BECAUSE ONE OF THEM CANNOT HOLD IT. The
  // server dialect has no SMILES field, so a job with one is written open.
  // Everything else still writes the server dialect, which is what the
  // archive's justification rests on and what every existing fixture expects.
  // 🔴 A CONTACT FORCES THE OPEN DIALECT TOO, for the same reason a SMILES
  // ligand does: the server's has no field for it. `bondedAtomPairs` is an
  // open-dialect key, so a job carrying one cannot be written in the other
  // without dropping the bond - and a covalent inhibitor saved unbonded is the
  // archive describing a different fold.
  // ...and so does a ligand of several components, which the server's single
  // `ligand` code cannot hold.
  if ((entities ?? []).some((entity) => (entity.type === "smiles" || entity.type === "bond"
    || entity.type === "crosslink" || CONSTRAINT_TYPES.includes(entity.type)
    || (entity.type === "ligand" && (entity.value ?? "").includes(",")))
    && (entity.value ?? "").trim() !== "")) {
    return openDialectJson({ name, seed, entities });
  }
  const sequences = [];
  for (const entity of entities ?? []) {
    const value = (entity.value ?? "").trim();
    if (value === "") continue;
    // A bond is not a chain; it is written as `bondedAtomPairs`.
    if (entity.type === "bond") continue;
    const count = Math.max(1, Number(entity.copies) || 1);
    if (entity.type === "protein") {
      // 🔴 A MODIFIED RESIDUE IS PART OF THE JOB, NOT A RENDERING OF IT. The
      // request is what a reader hands back to reproduce the fold, and one
      // that lists the parent sequence alone describes a DIFFERENT job - the
      // same mistake as dropping the templates line. The server's dialect
      // names them `ptmType`/`ptmPosition`, with the CCD code prefixed, so
      // they are written the way the server would read them back.
      const modifications = (entity.modifications ?? [])
        .filter((modification) => (modification.code ?? "").trim() !== "")
        .map((modification) => ({
          ptmType: `CCD_${modification.code.trim().toUpperCase()}`,
          ptmPosition: modification.position,
        }));
      sequences.push({ proteinChain: { sequence: cleanSequence(value), count,
        // ...absent rather than empty, because `modifications: []` is a claim
        // that the chain was checked and carries none, and every unmodified
        // fold this page has ever written says nothing at all.
        ...(modifications.length === 0 ? {} : { modifications }),
        useStructureTemplate: (entity.template?.kind ?? "none") !== "none" } });
    } else if (entity.type === "dna" || entity.type === "rna") {
      // (a modified base is the job too, as a modified residue is - the server's
      // modificationType / basePosition, the code prefixed)
      const modifications = (entity.modifications ?? [])
        .filter((modification) => (modification.code ?? "").trim() !== "")
        .map((modification) => ({
          modificationType: `CCD_${modification.code.trim().toUpperCase()}`,
          basePosition: modification.position,
        }));
      sequences.push({ [`${entity.type}Sequence`]: { sequence: cleanSequence(value), count,
        ...(modifications.length === 0 ? {} : { modifications }) } });
    } else if (entity.type === "smiles") {
      // Unreachable: the whole file went open above. Here so that adding a
      // row type never falls into the catch-all again.
      refuse("a SMILES ligand cannot be written in the server dialect");
    } else {
      sequences.push({ ligand: { ligand: value.toUpperCase(), count } });
    }
  }
  return `${JSON.stringify([{
    name,
    // A string, as the server writes it, and an array because a job may carry
    // several seeds. This page folds one at a time.
    modelSeeds: [String(seed ?? 0)],
    sequences,
    dialect: "alphafoldserver",
    version: 3,
  }], null, 2)}\n`;
}

/**
 * The job as AlphaFold 3's own open-source JSON, which is what run_alphafold.py
 * and the CUDA backend's exporters read (python/localfold/worker.py) - the server dialect's reader
 * there takes version 1 only, and this page writes 3.
 */
export function jobInputJson({ name, seed, entities }) {
  // ...as ONE object: a JSON list is how that reader recognises the SERVER
  // dialect, so the archive's `[{...}]` is refused there as a malformed one.
  return `${JSON.stringify(JSON.parse(openDialectJson({ name, seed, entities }))[0], null, 2)}\n`;
}

/**
 * The same job in the open-source dialect, for a fold the server's cannot hold.
 *
 * 🔴 COPIES ARE AN `id` LIST HERE, NOT A `count`, and the ids must be unique
 * across the whole file - they are chain labels, and two entities sharing one
 * is a different complex. `copiesOf` reads the list's LENGTH, so a wrong
 * length folds a monomer where a dimer was asked for.
 */
function openDialectJson({ name, seed, entities }) {
  let next = 0;
  const idsFor = (count) => {
    const ids = [];
    for (let copy = 0; copy < count; copy += 1) {
      // A, B, ... Z, AA, AB - the mmCIF convention, and enough for any page fold.
      let label = "";
      let at = next;
      next += 1;
      do { label = String.fromCharCode(65 + (at % 26)) + label; at = Math.floor(at / 26) - 1; }
      while (at >= 0);
      ids.push(label);
    }
    return ids;
  };

  const sequences = [];
  for (const entity of entities ?? []) {
    const value = (entity.value ?? "").trim();
    if (value === "") continue;
    // A bond is not a chain; it is written as `bondedAtomPairs`. A constraint is written as `constraints`, a
    // crosslink as `crosslinks`.
    if (entity.type === "bond" || entity.type === "crosslink" || CONSTRAINT_TYPES.includes(entity.type)) continue;
    const id = idsFor(Math.max(1, Number(entity.copies) || 1));
    if (entity.type === "protein") {
      const modifications = (entity.modifications ?? [])
        .filter((modification) => (modification.code ?? "").trim() !== "")
        .map((modification) => ({
          ptmType: modification.code.trim().toUpperCase(),
          ptmPosition: modification.position,
        }));
      sequences.push({ protein: { id, sequence: cleanSequence(value),
        ...(modifications.length === 0 ? {} : { modifications }) } });
    } else if (entity.type === "dna" || entity.type === "rna") {
      const modifications = (entity.modifications ?? [])
        .filter((modification) => (modification.code ?? "").trim() !== "")
        .map((modification) => ({
          modificationType: modification.code.trim().toUpperCase(),
          basePosition: modification.position,
        }));
      sequences.push({ [entity.type]: { id, sequence: cleanSequence(value),
        ...(modifications.length === 0 ? {} : { modifications }) } });
    } else if (entity.type === "smiles") {
      // 🔴 NOT UPPER-CASED. Case is meaning in a SMILES and this is the whole
      // reason this branch exists.
      sequences.push({ ligand: { id, smiles: value } });
    } else {
      sequences.push({ ligand: { id, ccdCodes: value.toUpperCase().split(",").map((c) => c.trim()) } });
    }
  }
  // 🔴 THE BONDS, AS `[chain, residue, atom]` PAIRS - and the chain letters
  // have to be the ones `idsFor` just handed out, or the file names chains that
  // are not in it. They agree because both walk the entity list in order and
  // the reader sorts polymers before ligands, which is the same order
  // `expandEntities` numbers them in.
  const bondedAtomPairs = [];
  for (const entity of entities ?? []) {
    if (entity.type !== "bond") continue;
    const parsed = parseBond(entity.value);
    if (parsed === null) continue;
    const side = (end) => [end.chain, end.residue, end.atom ?? ""];
    bondedAtomPairs.push([side(parsed.from), side(parsed.to)]);
  }
  // ...and the constraints, af3-any-model's `constraints` (docs/input.md there), with the same letters
  const constraints = [];
  const token = (end) => (end.atom === null ? [end.chain, end.residue] : [end.chain, end.residue, end.atom]);
  for (const entity of entities ?? []) {
    if (entity.type === "pocket") {
      const parsed = parsePocket(entity.value);
      if (parsed !== null) {
        constraints.push({ pocket: { binder: parsed.binder, contacts: parsed.contacts.map(token),
                                     maxDistance: parsed.maxDistance } });
      }
    } else if (entity.type === "contact") {
      const parsed = parseContact(entity.value);
      if (parsed !== null) {
        constraints.push({ contact: { token1: token(parsed.token1), token2: token(parsed.token2),
                                      maxDistance: parsed.maxDistance } });
      }
    }
  }
  // ...and the crosslinks, af3x's `crosslinks`: one entry per crosslinker, its pairs in row order
  const crosslinks = [];
  for (const entity of entities ?? []) {
    if (entity.type !== "crosslink") continue;
    const parsed = parseCrosslink(entity.value);
    if (parsed === null) continue;
    let entry = crosslinks.find((c) => c.name === parsed.name);
    if (entry === undefined) crosslinks.push(entry = { name: parsed.name, residue_pairs: [] });
    entry.residue_pairs.push([[parsed.from.chain, parsed.from.residue], [parsed.to.chain, parsed.to.residue]]);
  }
  return `${JSON.stringify([{
    name,
    // 🔴 INTEGERS HERE WHERE THE SERVER DIALECT WANTS STRINGS.
    modelSeeds: [Number(seed ?? 0)],
    sequences,
    ...(bondedAtomPairs.length === 0 ? {} : { bondedAtomPairs }),
    ...(constraints.length === 0 ? {} : { constraints }),
    ...(crosslinks.length === 0 ? {} : { crosslinks }),
    // 🔴 AND THE DIALECT IS NAMED EXPLICITLY, THOUGH THE HEADER ABOVE SAYS THE
    // OPEN ONE HAS NO `dialect` KEY. Upstream's rule - which `checkVersion`
    // implements - is that a job carries BOTH `dialect` and `version` or
    // NEITHER, and neither means the SERVER dialect at its version 1. So a
    // file with `version: 1` and no dialect is not an open-dialect file at
    // all; it is a malformed server one, and the reader says so. Written
    // without the key this round-tripped straight into a refusal.
    dialect: "alphafold3",
    version: 2,
  }], null, 2)}\n`;
}

/** A refusal that names the field, so the reader knows what to remove. */
function refuse(message) {
  throw new Error(message);
}

/** `CCD_SEP` and `SEP` both mean SEP; anything else is not a CCD code. */
function ptmCode(type, where) {
  const raw = String(type ?? "").trim().toUpperCase();
  const code = raw.startsWith("CCD_") ? raw.slice(4) : raw;
  if (!/^[A-Z0-9]{1,5}$/.test(code)) {
    refuse(`${where}: "${type}" is not a CCD code`);
  }
  return code;
}

/**
 * 🔴 A SEQUENCE ENTRY HAS EXACTLY ONE KEY, AND AN UNKNOWN ONE IS A REFUSAL.
 * `{"protein": ...}` and `{"proteinChain": ...}` are the two dialects' names
 * for the same thing; a file using a key this page has never heard of is a
 * newer format or a different program, and skipping the entry would fold a
 * subset of the complex that was asked for - quietly, since the remaining
 * chains fold perfectly well on their own.
 */
const ENTRY_TYPES = {
  proteinChain: { type: "protein", dialect: "alphafoldserver" },
  dnaSequence: { type: "dna", dialect: "alphafoldserver" },
  rnaSequence: { type: "rna", dialect: "alphafoldserver" },
  // 🔴 AN ION IS ITS OWN ENTRY IN THE SERVER'S DIALECT. `{"ion": {"ion": "MG"}}`
  // is how AlphaFold Server spells a magnesium - `Ligand.from_alphafoldserver_dict`
  // takes `ligand` or `ion` and treats them alike - and reading only `ligand`
  // refused every real server job with a metal in it, which is half of what the
  // ligand menu here exists for. The example corpus could not catch this: all
  // fourteen of those files are the OTHER dialect.
  ion: { type: "ligand", dialect: "alphafoldserver" },
  // 🔴 `ligand` IS THE ONE KEY BOTH DIALECTS USE, and they mean different
  // bodies by it: `{"ligand": "GOL", "count": 1}` on the server against
  // `{"id": "B", "ccdCodes": ["GOL"]}` in the open-source one. Which set of
  // fields is legal therefore comes from the BODY, not from the entry key -
  // resolved in readEntry.
  ligand: { type: "ligand", dialect: null },
  protein: { type: "protein", dialect: "alphafold3" },
  dna: { type: "dna", dialect: "alphafold3" },
  rna: { type: "rna", dialect: "alphafold3" },
};

/**
 * The keys each kind of entry may carry, copied from AlphaFold 3's own
 * `folding_input.py`.
 *
 * 🔴 AN UNKNOWN KEY IS REFUSED, BECAUSE ALPHAFOLD 3 REFUSES IT. Every one of
 * these classes calls `_validate_keys` and raises on anything else, so being
 * lenient here is not being generous - it is folding a job the reference
 * implementation would not have run, from a file whose extra key was probably a
 * typo for one that matters. `glycans` and `maxTemplateDate` are in the
 * server's list AND refused by name below, exactly as upstream does it.
 */
const ALLOWED_KEYS = {
  alphafoldserver: {
    protein: ["sequence", "glycans", "modifications", "count",
              "maxTemplateDate", "useStructureTemplate"],
    dna: ["sequence", "modifications", "count"],
    rna: ["sequence", "modifications", "count"],
    ligand: ["ligand", "ion", "count"],
  },
  alphafold3: {
    protein: ["id", "sequence", "modifications", "description", "unpairedMsa",
              "unpairedMsaPath", "pairedMsa", "pairedMsaPath", "templates"],
    dna: ["id", "sequence", "modifications", "description"],
    rna: ["id", "sequence", "modifications", "description", "unpairedMsa",
          "unpairedMsaPath"],
    ligand: ["id", "ccdCodes", "smiles", "description"],
  },
};

/** The keys a template entry may carry, likewise from folding_input.py. */
const TEMPLATE_KEYS = ["mmcif", "mmcifPath", "queryIndices", "templateIndices"];

function checkKeys(body, allowed, where) {
  const unknown = Object.keys(body).filter((key) => !allowed.includes(key));
  if (unknown.length > 0) {
    refuse(`${where}: ${unknown.join(", ")} is not a field of this entry`
      + ` - AlphaFold 3 takes ${allowed.join(", ")}`);
  }
}

/**
 * The chain letters an entry declared, in order, or [] for the server dialect.
 *
 * 🔴 KEPT ONLY SO `bondedAtomPairs` CAN BE RESOLVED. A letter is not part of
 * the job otherwise - `expandEntities` numbers chains by position and the
 * server dialect has no letters at all - so this is carried on the entity and
 * dropped the moment the bonds are mapped, rather than becoming a second
 * source of truth about what a chain is called.
 */
function idsOf(body) {
  if (Array.isArray(body.id)) return body.id.map(String);
  return body.id === undefined ? [] : [String(body.id)];
}

/**
 * 🔴 A CHAIN ID IS UPPER-CASE ASCII LETTERS AND NAMES ONE CHAIN, AlphaFold 3's
 * rule (`re.fullmatch(r'[A-Z]+', id)` and no duplicate, google-deepmind/
 * alphafold3 f43dfb8). Read leniently, a duplicate made `bondedAtomPairs`
 * resolve to whichever chain carried the id LAST - a bond to the wrong chain,
 * in silence. File order, so the first offender is the one named; the
 * sentences are colabfold-cpp's too (featurise/job.h), byte for byte.
 */
function checkChainIds(entities) {
  const seen = new Set();
  for (const entity of entities) {
    for (const id of entity.ids ?? []) {
      if (!/^[A-Z]+$/.test(id)) {
        refuse(`chain id "${id}" is not upper-case letters A-Z, which AlphaFold 3 requires`);
      }
      if (seen.has(id)) {
        refuse(`chain id "${id}" names two chains, and AlphaFold 3 refuses a duplicate id`);
      }
      seen.add(id);
    }
  }
}

/** How many copies an entry asks for: a `count`, or the length of an id list. */
function copiesOf(body, where) {
  if (body.count !== undefined) {
    const count = Number(body.count);
    if (!Number.isInteger(count) || count < 1) refuse(`${where}: count ${body.count}`);
    return count;
  }
  // 🔴 `id` IS COPIES IN THE OPEN-SOURCE DIALECT. `{"id": ["A", "B"]}` is two
  // copies of one chain, which is the only place that dialect says how many -
  // read as a name it would fold a monomer where a dimer was asked for.
  if (Array.isArray(body.id)) return Math.max(1, body.id.length);
  return 1;
}

/** The alignment fields, which this page can only answer one way. */
function readAlignment(body, where, state) {
  for (const field of ["unpairedMsaPath", "pairedMsaPath"]) {
    if (body[field] !== undefined && body[field] !== null) {
      refuse(`${where}: ${field} points at a file beside the JSON, which a page`
        + " cannot read - paste the alignment or use the upload box");
    }
  }
  // 🔴 AN EMPTY STRING IS NOT AN ABSENT FIELD. AlphaFold 3 reads `""` as "run
  // this chain with no alignment" and an absent field as "search for one" -
  // opposite instructions, and the difference between a single-sequence fold
  // and a several-minute search. It is the same absent-is-not-zero rule the
  // archive's B-factor column follows.
  const read = (field) => {
    const value = body[field];
    if (value === undefined || value === null) return null;
    if (typeof value !== "string") refuse(`${where}: ${field} is A3M text`);
    if (value.trim() === "") { state.sawEmpty = true; return ""; }
    return value;
  };
  // ...and an alignment carried inline is kept, per entry, and handed back
  // per chain copy in fold order (see jobFromJson's `alignments`)
  return { unpaired: read("unpairedMsa"), paired: read("pairedMsa") };
}

/**
 * The template an entry asks for, as an entity's `template`, or undefined.
 *
 * 🔴 THE TWO DIALECTS ASK DIFFERENT QUESTIONS. The server's flag says "search
 * for one", which is exactly our `search` kind. The open-source one hands over
 * the mmCIF itself, which is our `upload` kind - but it also carries
 * `queryIndices`/`templateIndices`, an explicit residue-by-residue mapping that
 * this page does not take: it aligns the template itself. Honouring the
 * structure and dropping the mapping folds the same template against a
 * different correspondence, so the mapping is refused rather than ignored.
 */
function readTemplates(body, where) {
  if (body.useStructureTemplate === true) return { kind: "search" };
  const templates = body.templates;
  if (templates === undefined || templates === null) return undefined;
  if (!Array.isArray(templates)) refuse(`${where}: templates is not a list`);
  if (templates.length === 0) return undefined;
  if (templates.length > 1) {
    refuse(`${where}: ${templates.length} templates, and this page takes one`
      + " per chain");
  }
  const [template] = templates;
  if (template.mmcifPath !== undefined && template.mmcifPath !== null) {
    refuse(`${where}: mmcifPath points at a file beside the JSON, which a page`
      + " cannot read - inline the mmCIF or pick a template on the row");
  }
  checkKeys(template, TEMPLATE_KEYS, `${where} template`);
  // 🔴 AN EXPLICIT RESIDUE MAPPING IS THE JOB'S, AND IS USED AS GIVEN: queryIndices[k] (into the
  // query) pairs with templateIndices[k] (into the template chain's residues, in file order), both
  // from 0 - in place of the alignment this page would otherwise compute, which could pair the
  // residues differently from what the file asks for.
  const hasQuery = template.queryIndices !== undefined && template.queryIndices !== null;
  const hasTemplate = template.templateIndices !== undefined && template.templateIndices !== null;
  let mapping;
  if (hasQuery || hasTemplate) {
    const q = template.queryIndices;
    // AlphaFold < 3.0.4 wrote an empty map as `templateIndices: null`, and
    // AlphaFold 3 reads it as [] (google-deepmind/alphafold3 2546145) - which
    // pairs with an empty queryIndices and with nothing else.
    const t = template.templateIndices === null && Array.isArray(q) && q.length === 0
      ? [] : template.templateIndices;
    if (!Array.isArray(q) || !Array.isArray(t) || q.length !== t.length) {
      refuse(`${where}: queryIndices and templateIndices are two lists of one length`);
    }
    if (![...q, ...t].every((v) => Number.isInteger(v) && v >= 0)) {
      refuse(`${where}: queryIndices and templateIndices hold whole numbers from 0`);
    }
    mapping = q.map((query, k) => [query, t[k]]);
  }
  const mmcif = template.mmcif;
  if (typeof mmcif !== "string" || mmcif.trim() === "") {
    refuse(`${where}: a template with no mmcif in it`);
  }
  return { kind: "upload", text: mmcif, filename: "template.cif", source: "",
           ...(mapping === undefined ? {} : { mapping }) };
}

/** One `sequences` entry, as an entity. */
function readEntry(entry, index, state) {
  const keys = Object.keys(entry ?? {});
  if (keys.length !== 1) {
    refuse(`sequences[${index}] has ${keys.length} keys, and an entry names one`
      + " kind of chain");
  }
  const [key] = keys;
  const entryType = ENTRY_TYPES[key];
  if (entryType === undefined) {
    refuse(`sequences[${index}]: "${key}" is not a chain kind this page reads`);
  }
  const { type } = entryType;
  const body = entry[key] ?? {};
  const where = `sequences[${index}] (${key})`;
  const dialect = entryType.dialect
    ?? (body.ligand !== undefined || body.ion !== undefined
        ? "alphafoldserver" : "alphafold3");
  checkKeys(body, ALLOWED_KEYS[dialect][type], where);
  // 🔴 REFUSED BY NAME, THE WAY UPSTREAM REFUSES THEM. Both are in the server's
  // allowed set and both raise in folding_input.py: a glycan is chemistry this
  // page does not build, and a template date CHANGES WHICH TEMPLATE IS FOUND,
  // so honouring the sequence and dropping the date folds a different job.
  if (body.glycans !== undefined && body.glycans !== null) {
    refuse(`${where}: \`glycans\` is not supported in this dialect, upstream`
      + " included");
  }
  if (body.maxTemplateDate !== undefined && body.maxTemplateDate !== null) {
    refuse(`${where}: \`maxTemplateDate\` chooses which template is found, and`
      + " this page has no such control");
  }
  const copies = copiesOf(body, where);

  if (type === "ligand") {
    // 🔴 A `smiles` LIGAND IS FOLDED NOW, WHERE THIS USED TO REFUSE IT. The
    // refusal read "`smiles` names a ligand by structure, and this page folds
    // ligands by CCD code", which was true: a ligand reached the featuriser as
    // `parseCcdComponent`'s output and nothing else could produce one.
    // `shared/chem/` produces one. It is its own row type rather than a flag on
    // this one, because a CCD code is upper-cased and upper-casing a SMILES
    // changes the molecule - `c1ccccc1` is benzene, `C1CCCCC1` is cyclohexane.
    if (body.smiles !== undefined && body.smiles !== null) {
      if (body.ccdCodes !== undefined && body.ccdCodes !== null) {
        refuse(`${where}: a ligand with both \`smiles\` and \`ccdCodes\` names`
          + " itself twice, and this page cannot tell which was meant");
      }
      const smiles = String(body.smiles).trim();
      if (smiles === "") refuse(`${where}: an empty \`smiles\``);
      // Parsed here so the message names the character it could not read,
      // rather than arriving as a failed fold.
      try {
        parseSmiles(smiles);
      } catch (error) {
        refuse(`${where}: \`smiles\` ${error.message}`);
      }
      return { type: "smiles", value: smiles, copies, modifications: [], ids: idsOf(body) };
    }
    // 🔴 THE SERVER'S OWN SPELLING CARRIES A `CCD_` PREFIX, WHICH UPSTREAM
    // STRIPS. `Ligand.from_alphafoldserver_dict` does `removeprefix('CCD_')`,
    // so `"ligand": "CCD_ATP"` is ATP - kept whole it becomes a five-letter
    // code this page would go and fetch a component for, and not find.
    const named = body.ligand ?? body.ion;
    const codes = body.ccdCodes ?? (named === undefined ? [] : [named]);
    const list = Array.isArray(codes) ? codes : [codes];
    if (list.length === 0) refuse(`${where}: a ligand with no code`);
    // 🔴 SEVERAL CODES IN ONE ENTRY IS ONE CHAIN OF SEVERAL COMPONENTS, not
    // several ligands: AF3 makes each code a residue of one chain (a glycan),
    // bonded by the job's bondedAtomPairs. Splitting them into separate rows
    // would fold the same atoms as separate molecules, so the row keeps them
    // together, comma-separated, and the featuriser builds the chain
    // (shared/af3/featurise/ccd-component.js, ligandChain).
    const code = list.map((one) => String(one).trim().toUpperCase().replace(/^CCD_/, "")).join(",");
    // The codes the job's userCCD defines, which need not look like the dictionary's.
    const userCodes = code.split(",").filter((one) => state.userCodes.includes(one));
    return { type: "ligand", value: code, copies, modifications: [], ids: idsOf(body),
             ...(userCodes.length ? { userCodes } : {}) };
  }

  const sequence = body.sequence;
  if (typeof sequence !== "string" || sequence.trim() === "") {
    refuse(`${where}: no sequence`);
  }
  const modifications = [];
  for (const modification of body.modifications ?? []) {
    // The open-source dialect names a base modification differently from a
    // protein one (modificationType / basePosition), so the field is read
    // either way.
    const code = ptmCode(modification.ptmType ?? modification.modificationType,
                         where);
    const position = Number(modification.ptmPosition ?? modification.basePosition);
    if (!Number.isInteger(position)) {
      refuse(`${where}: modification ${code} has no whole-number position`);
    }
    modifications.push({ code, position });
  }
  const inlineMsa = readAlignment(body, where, state);
  const template = type === "protein" ? readTemplates(body, where) : undefined;
  return { type, value: sequence.trim().toUpperCase(), copies, modifications,
           ids: idsOf(body), inlineMsa,
           ...(template === undefined ? {} : { template }) };
}

/**
 * 🔴 THE TWO DIALECTS NUMBER THEIR VERSIONS SEPARATELY, AND UPSTREAM AND THE
 * SERVER DISAGREE ABOUT ONE OF THEM. `folding_input.py` has
 * `ALPHAFOLDSERVER_JSON_VERSION = 1` and RAISES on anything else - while the
 * real AlphaFold Server writes `"version": 3` in the archive it hands you, as
 * `tools/fixtures/fold_2026_09_01_10_17.zip` does. So the reference archive is
 * refused by the reference parser, which is upstream's own split and not one
 * this page invented. Both are read here, because both are files people have.
 * The open-source dialect's own `JSON_VERSIONS` is (1, 2, 3, 4).
 *
 * 🔴 AND A VERSION WE HAVE NOT SEEN IS REFUSED RATHER THAN ASSUMED. A later
 * one may give a field we already read a different meaning, which is precisely
 * the failure that cannot be noticed from the outside.
 */
const KNOWN_VERSIONS = { alphafoldserver: [1, 3], alphafold3: [1, 2, 3, 4] };

function checkVersion(job, dialect) {
  const hasDialect = job.dialect !== undefined && job.dialect !== null;
  const hasVersion = job.version !== undefined && job.version !== null;
  // Upstream's rule exactly: both, or neither (in which case it is the
  // server's dialect at its own version 1).
  if (hasDialect !== hasVersion) {
    refuse("a job carries both `dialect` and `version` or neither, and this"
      + ` one has only \`${hasDialect ? "dialect" : "version"}\``);
  }
  if (!hasVersion) return;
  const known = KNOWN_VERSIONS[dialect];
  if (!known.includes(Number(job.version))) {
    refuse(`version ${job.version} of the ${dialect} dialect is not one this`
      + ` page reads (${known.join(", ")})`);
  }
}

/**
 * An AlphaFold 3 job JSON, in either dialect, as this page's entity list.
 *
 * @returns {{name: string|undefined, seed: number|undefined,
 *            entities: object[], dialect: string, singleSequence: boolean,
 *            notes: string[]}}
 *   `notes` are things the file said that this page answered differently and
 *   the reader should know about - never things it ignored.
 */
/**
 * The templates an AlphaFold 3 job carries inline (a protein chain's `templates`), lifted OUT of
 * the parsed job - which the page's reader then reads without them - as `[slot k] -> [{text,
 * chain, label, mapping?}]`: chain i's k-th template in slot k, up to four a chain, `chain` the
 * polymer chain copy it belongs to. The native exporters build them (tools/native-ref/af3/export-model.mjs,
 * tools/native-ref/af2/export_input.mjs); cuda/cpp/featurise/job.h `jobFromJson(..., &lifted)` is the twin.
 *
 * @param {object | object[]} raw the parsed job (or list of jobs, the first read), changed in place
 * @returns {object[][]}
 */
export function liftJobTemplates(raw) {
  const jobs = Array.isArray(raw) ? raw : [raw];
  const lifted = [];
  let polymerCopy = 0;
  for (const entry of jobs[0]?.sequences ?? []) {
    const [kind, body] = Object.entries(entry)[0] ?? [];
    if (!["protein", "rna", "dna"].includes(kind) || body === undefined) continue;
    const copies = Array.isArray(body.id) ? body.id.length : 1;
    for (let c = 0; c < copies; c += 1) {
      for (const [k, t] of (Array.isArray(body.templates) ? body.templates : []).slice(0, 4).entries()) {
        if (typeof t.mmcif !== "string") throw new Error(`template ${k} of chain ${polymerCopy}: give the mmCIF inline`);
        const q = t.queryIndices;
        // AlphaFold < 3.0.4's empty map, `templateIndices: null`, reads as [] (alphafold3 2546145)
        const ti = t.templateIndices === null && Array.isArray(q) && q.length === 0 ? [] : t.templateIndices;
        if ((q === undefined) !== (ti === undefined) || (q && (q.length !== ti.length))) {
          throw new Error(`template ${k} of chain ${polymerCopy}: queryIndices and templateIndices are two lists of one length`);
        }
        (lifted[k] ??= []).push({ text: t.mmcif, chain: polymerCopy, label: `job template ${k}`,
                                  ...(q === undefined ? {} : { mapping: q.map((v, i) => [v, ti[i]]) }) });
      }
      polymerCopy += 1;
    }
    delete body.templates;
  }
  return lifted;
}

export function jobFromJson(text) {
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    throw new Error(`that is not JSON: ${error.message}`);
  }
  // Both dialects appear as a bare object and as a list of jobs in the wild.
  const jobs = Array.isArray(parsed) ? parsed : [parsed];
  if (jobs.length === 0) refuse("that file holds no jobs");
  const notes = [];
  if (jobs.length > 1) {
    // 🔴 SAID, NOT SILENTLY DROPPED. Folding the first of several jobs is one
    // of the things that was asked for; doing it without a word is what turns
    // a five-job file into a one-structure answer nobody questions.
    notes.push(`${jobs.length} jobs in the file; loaded the first`);
  }
  const job = jobs[0] ?? {};
  // `userCCD` (components the job defines itself, as mmCIF) is RETURNED, not refused here: the
  // native exporter resolves ligand codes against it before the RCSB, and the page - which would
  // have to hold the chemistry as state nobody can see - refuses it where it applies a job.
  // A path to a file beside the JSON is still refused: nothing here can read it.
  if (job.userCCDPath !== undefined && job.userCCDPath !== null) {
    refuse("userCCDPath points at a file beside the JSON, which this reader cannot open"
      + " - inline it as userCCD");
  }
  if (job.userCCD !== undefined && job.userCCD !== null && typeof job.userCCD !== "string") {
    refuse("userCCD is mmCIF text");
  }
  const state = { singleSequence: false, sawEmpty: false,
                  userCodes: typeof job.userCCD === "string" ? userCcdCodes(job.userCCD) : [] };
  // 🔴 ABSENT MEANS THE SERVER'S, WHICH IS UPSTREAM'S RULE AND NOT AN OBVIOUS
  // ONE: a job with neither `dialect` nor `version` is read by folding_input.py
  // as `alphafoldserver` at version 1. Defaulting the other way put such a file
  // under the open-source version table, where its version would be checked
  // against the wrong list.
  if (job.dialect !== undefined && job.dialect !== null
      && job.dialect !== "alphafoldserver" && job.dialect !== "alphafold3") {
    refuse(`dialect "${job.dialect}" is not one this page reads`
      + " (alphafoldserver, alphafold3)");
  }
  const dialect = job.dialect === "alphafold3" ? "alphafold3" : "alphafoldserver";
  checkVersion(job, dialect);
  const entries = job.sequences;
  if (!Array.isArray(entries) || entries.length === 0) {
    refuse("no `sequences` in that job");
  }
  const entities = entries.map((entry, index) => readEntry(entry, index, state));
  checkChainIds(entities);
  // 🔴 POLYMERS BEFORE LIGANDS, because expandEntities numbers chains in list
  // order and the featuriser appends ligand tokens after every polymer token.
  // A file listing its ligand first is perfectly legal and would otherwise
  // claim a chain index the polymers still use.
  // 🔴 AND A SMILES LIGAND IS A LIGAND: keyed on `ligand` alone the sort moved
  // AF3's kitchen-sink SMILES (its last entry, chain Z) ahead of every CCD
  // ligand, where AlphaFold 3 keeps the file's order.
  const isLigand = (entity) => entity.type === "ligand" || entity.type === "smiles";
  entities.sort((left, right) => Number(isLigand(left)) - Number(isLigand(right)));

  // 🔴 THE BONDS A JOB DECLARES, WHICH THREE OF AlphaFold 3's OWN FOURTEEN
  // EXAMPLES CARRY. `bondedAtomPairs` names each end as
  // `[chainId, residueNumber, atomName]`, and a chain ID is a LETTER where
  // this page numbers chains by position - so the letters every entry declared
  // are mapped here, once, and dropped.
  //
  // 🔴 THE NUMBERING MUST MATCH `expandEntities`, which walks the entity list
  // and puts polymers in `chains` and ligands in `ligandCodes` - two arrays -
  // so a chain's asymId is its index among POLYMER copies and a ligand's is
  // `chains.length` plus its index among LIGAND copies. That is also the order
  // featuriseProtein assigns `asym` in, which is what makes one number enough.
  const asymOfId = new Map();
  let polymerChains = 0;
  for (const entity of entities) {
    if (entity.type === "ligand" || entity.type === "smiles") continue;
    for (const id of entity.ids ?? []) asymOfId.set(id, polymerChains++);
    if ((entity.ids ?? []).length === 0) polymerChains += entity.copies;
  }
  let ligandAt = polymerChains;
  for (const entity of entities) {
    if (entity.type !== "ligand" && entity.type !== "smiles") continue;
    for (const id of entity.ids ?? []) asymOfId.set(id, ligandAt++);
    if ((entity.ids ?? []).length === 0) ligandAt += entity.copies;
  }

  const bonds = [];
  for (const [index, pair] of (job.bondedAtomPairs ?? []).entries()) {
    const where = `bondedAtomPairs[${index}]`;
    if (!Array.isArray(pair) || pair.length !== 2) {
      refuse(`${where}: a bond is two atoms`);
    }
    const end = (side, which) => {
      if (!Array.isArray(side) || side.length !== 3) {
        refuse(`${where} ${which}: an atom is [chain, residue, atom]`);
      }
      const [chain, residue, atom] = side;
      const asym = asymOfId.get(String(chain));
      if (asym === undefined) {
        refuse(`${where} ${which}: no chain "${chain}" in this job`
          + ` (it has ${[...asymOfId.keys()].join(", ") || "none named"})`);
      }
      if (!Number.isInteger(residue) || residue < 1) {
        refuse(`${where} ${which}: residue ${residue} is not a position`);
      }
      return { asym, residue, atom: String(atom) };  // asym only sorts ligands
    };
    bonds.push({ from: end(pair[0], "from"), to: end(pair[1], "to") });
  }
  // 🔴 A POLYMER-TO-POLYMER BOND IS EACH MODEL'S OWN RULE, AND SAYING SO IS THE POINT. AlphaFold 3 extracts token
  // bonds only where one side is a ligand (`get_polymer_ligand_and_ligand_ligand_bonds`), so a disulfide between two
  // cysteines is absent from its `token_bonds`; Boltz-2 reads every declared bond, Protenix and OpenDDE those between
  // residues not adjacent (af3-any-model 964990e). So every bond becomes a bond row, the featuriser applies the
  // family's rule (`declaredPolymerBonds`), and the load says which models will not read a polymer-polymer one.
  const ligandAsyms = new Set([...asymOfId.entries()]
    .filter(([, asym]) => asym >= polymerChains).map(([, asym]) => asym));
  const reaching = bonds;
  const polymerPolymer = bonds.filter((bond) =>
    !ligandAsyms.has(bond.from.asym) && !ligandAsyms.has(bond.to.asym)).length;
  if (polymerPolymer > 0) {
    notes.push(`${polymerPolymer} of ${bonds.length} bonded pairs join two polymer residues:`
      + " Boltz-2 and ESMFold2 read them, Protenix and OpenDDE where the residues are not adjacent,"
      + " and the other models do not (as their own featurisers)");
  }

  const seeds = job.modelSeeds ?? [];
  const list = Array.isArray(seeds) ? seeds : [seeds];
  if (list.length > 1) {
    notes.push(`${list.length} seeds in the file; folding the first`);
  }
  let seed;
  if (list.length > 0) {
    const first = Number(list[0]);
    if (!Number.isFinite(first) || first < 0) refuse(`seed ${list[0]}`);
    seed = Math.floor(first);
  }
  // 🔴 THE FILE'S OWN ALIGNMENTS, per polymer chain COPY in the order the
  // entities expand to chains - the reader above reorders entities, so the
  // list is built from them and not from the file's order. Text where the file
  // carried one, "" where it asked for none, null where it said nothing.
  const polymers = entities.filter((entity) => entity.inlineMsa !== undefined);
  const perChain = { unpaired: [], paired: [] };
  for (const entity of polymers) {
    for (let c = 0; c < entity.copies; c += 1) {
      perChain.unpaired.push(entity.inlineMsa.unpaired);
      perChain.paired.push(entity.inlineMsa.paired);
    }
  }
  // 🔴 AN EMPTY unpairedMsa IS ONE CHAIN'S "NO SEARCH", NOT THE JOB'S. A designed binder beside a natural target is
  // marked so to keep the BINDER out of the search; reading one chain's "" as the whole job's put the dial at none and
  // the target went unsearched too (colabfold-cpp e69479e, AF3's msa_server.py:213 searches every chain whose field
  // is absent). Such a chain is the row's own "no MSA" now; only when every protein chain asks for none is the job
  // single sequence.
  const unsearched = (entity) => entity.type === "protein" && entity.inlineMsa?.unpaired === ""
    && !entity.inlineMsa.paired;
  const proteins = entities.filter((entity) => entity.type === "protein");
  const someSearched = proteins.some((entity) => !unsearched(entity));
  for (const entity of entities) {
    if (someSearched && unsearched(entity)) entity.msa = "none";
  }
  for (const entity of entities) delete entity.inlineMsa;
  const carried = [...perChain.unpaired, ...perChain.paired].some((text) => typeof text === "string" && text !== "");
  let alignments;
  if (carried) {
    alignments = perChain;
    const bare = perChain.unpaired.filter((text, i) => !text && !perChain.paired[i]).length;
    notes.push(`the file's own alignments for ${perChain.unpaired.length - bare} of ${perChain.unpaired.length} chains`
      + (bare === 0 ? "" : ` - the other ${bare} fold${bare === 1 ? "s" : ""} from ${bare === 1 ? "its" : "their"} own sequence`));
  } else if (state.sawEmpty && !someSearched) {
    state.singleSequence = true;
  } else if (state.sawEmpty) {
    const off = proteins.filter((entity) => entity.msa === "none").length;
    notes.push(`${off} protein ${off === 1 ? "entity asks" : "entities ask"} for no alignment and ${off === 1 ? "is" : "are"}`
      + " left out of the search");
  }
  if (state.singleSequence) {
    notes.push("the file asks for no alignment, so the MSA dial is set to none");
  }

  // 🔴 CHECKED WITH THE PAGE'S OWN VALIDATOR, NOT A SECOND ONE. A phosphoserine
  // on a tyrosine, a position past the end, twenty-one copies: every one of
  // these already has a message written for the row that would show it, and a
  // parallel set here would drift from the ones a typist sees.
  const problem = entitiesProblem(entities);
  if (problem !== null) refuse(problem);

  // 🔴 A BOND BECOMES A ROW, NOT A HIDDEN FIELD. The first version returned
  // `bonds` beside the entities and the page kept them in a variable - state
  // nobody could see, which is what the job NAME was built and then removed
  // for. A `bond` row sits in the list with the chains it names, so it is
  // visible, editable and deleted when the reader deletes it, and
  // `expandEntities` resolves the letters at fold time.
  //
  // 🔴 WRITTEN WITH THE PAGE'S LETTERS, NOT THE FILE'S. expandEntities reads a
  // contact's letter as a POSITION (A = 0 ... Z = 25, AA = 26), the labels the
  // viewer and the PDB carry; the file's own ids are arbitrary (AF3's kitchen-
  // sink job names its chains A, AA, C, ..., JJ, X, Y, Z) and the reader above
  // reorders entities, so writing the file's letter bonded the first HEM's CHA
  // to an ATP - the page's G - that has no such atom. Matching only by luck
  // when a job names its chains A, B, C in the page's order, as KRAS does.
  const pageLabel = (asym) => {
    let label = "";
    for (let at = asym; at >= 0; at = Math.floor(at / 26) - 1) label = String.fromCharCode(65 + (at % 26)) + label;
    return label;
  };
  const letterOf = new Map([...asymOfId.values()].map((asym) => [asym, pageLabel(asym)]));
  for (const bond of reaching) {
    const side = (end) => `${letterOf.get(end.asym) ?? "?"}${end.residue}`
      + (end.atom === undefined || end.atom === "" ? "" : `:${end.atom}`);
    entities.push({ type: "bond", value: `${side(bond.from)} - ${side(bond.to)}`,
                    copies: 1, modifications: [] });
  }
  // 🔴 THE CONSTRAINTS BECOME ROWS TOO, for the same reasons a bond does, with the page's letters. af3-any-model's
  // `constraints` (folding_input.py _parse_constraint): a pocket or a contact, each with a positive maxDistance;
  // `force` is boltz's sampler steering, which nothing here implements, so it is refused rather than dropped.
  const constraintEnd = (raw, where) => {
    if (!Array.isArray(raw) || (raw.length !== 2 && raw.length !== 3)) {
      refuse(`${where}: a token is [chain, residue] or [chain, residue, atom]`);
    }
    const asym = asymOfId.get(String(raw[0]));
    if (asym === undefined) refuse(`${where}: no chain "${raw[0]}" in this job`);
    if (!Number.isInteger(raw[1]) || raw[1] < 1) refuse(`${where}: residue ${raw[1]} is not a position`);
    return `${letterOf.get(asym)}${raw[1]}${raw.length === 3 ? `:${String(raw[2])}` : ""}`;
  };
  for (const [index, raw] of (job.constraints ?? []).entries()) {
    const where = `constraints[${index}]`;
    const kind = raw !== null && typeof raw === "object" ? Object.keys(raw) : [];
    if (kind.length !== 1 || (kind[0] !== "pocket" && kind[0] !== "contact")) {
      refuse(`${where}: expected {"pocket": {...}} or {"contact": {...}}`);
    }
    const body = raw[kind[0]] ?? {};
    checkKeys(body, kind[0] === "pocket" ? ["binder", "contacts", "maxDistance", "force"]
      : ["token1", "token2", "maxDistance", "force"], where);
    const d = body.maxDistance;
    if (typeof d !== "number" || !(d > 0)) refuse(`${where}: maxDistance must be a positive number of Angstrom`);
    if (body.force === true) {
      refuse(`${where}: force (steering the sampler toward the constraint) is not implemented here`);
    }
    if (kind[0] === "pocket") {
      const binder = asymOfId.get(String(body.binder));
      if (binder === undefined) refuse(`${where}: no binder chain "${body.binder}" in this job`);
      if (!Array.isArray(body.contacts) || body.contacts.length === 0) {
        refuse(`${where}: a pocket needs at least one contact residue`);
      }
      const contacts = body.contacts.map((end, k) => constraintEnd(end, `${where} contacts[${k}]`));
      entities.push({ type: "pocket", value: `${letterOf.get(binder)}: ${contacts.join(", ")} @ ${d}`,
                      copies: 1, modifications: [] });
    } else {
      entities.push({ type: "contact", copies: 1, modifications: [],
                      value: `${constraintEnd(body.token1, `${where} token1`)}`
                        + ` - ${constraintEnd(body.token2, `${where} token2`)} @ ${d}` });
    }
  }
  // 🔴 AND THE CROSSLINKS, af3x's `crosslinks`, one row per pair with the page's letters. A residue carries one: as
  // af3x (and af3-any-model's --remove_overlapping_crosslinks, its default) does, a pair touching a residue an
  // earlier pair used is dropped - and said, here, rather than in a log nobody reads.
  if (job.crosslinks !== undefined && job.crosslinks !== null) {
    if (!Array.isArray(job.crosslinks)) refuse("crosslinks: a list of {name, residue_pairs}");
    const used = new Set();
    const dropped = [];
    for (const [index, raw] of job.crosslinks.entries()) {
      const where = `crosslinks[${index}]`;
      if (raw === null || typeof raw !== "object") refuse(`${where}: expected {name, residue_pairs}`);
      checkKeys(raw, ["name", "residue_pairs"], where);
      if (typeof raw.name !== "string") refuse(`${where}: name is the crosslinker's name`);
      if (crosslinker(raw.name) === null) refuse(`${where}: unknown crosslinker ${raw.name}`);
      if (!Array.isArray(raw.residue_pairs)) refuse(`${where}: residue_pairs is a list of [[chain, residue], [chain, residue]]`);
      for (const [p, pair] of raw.residue_pairs.entries()) {
        const at = `${where}.residue_pairs[${p}]`;
        if (!Array.isArray(pair) || pair.length !== 2) refuse(`${at}: expected [[chain, residue], [chain, residue]]`);
        const ends = pair.map((end) => {
          if (!Array.isArray(end) || end.length !== 2 || !Number.isInteger(end[1]) || end[1] < 1) {
            refuse(`${at}: expected [[chain, residue], [chain, residue]]`);
          }
          const asym = asymOfId.get(String(end[0]));
          if (asym === undefined) refuse(`${at}: no chain "${end[0]}" in this job`);
          return `${letterOf.get(asym)}${end[1]}`;
        });
        if (ends.some((end) => used.has(end))) {
          dropped.push(`${raw.name} ${ends.join("-")}`);
          continue;
        }
        ends.forEach((end) => used.add(end));
        entities.push({ type: "crosslink", value: `${raw.name}: ${ends[0]} - ${ends[1]}`, copies: 1, modifications: [] });
      }
    }
    if (dropped.length > 0) {
      notes.push(`dropped ${dropped.length} crosslink${dropped.length === 1 ? "" : "s"} on a residue already`
        + ` crosslinked (${dropped.join(", ")})`);
    }
  }
  // ...and the letters go no further.
  for (const entity of entities) delete entity.ids;
  return { name: typeof job.name === "string" ? job.name : undefined,
           seed, entities, dialect, singleSequence: state.singleSequence, notes,
           ...(alignments === undefined ? {} : { alignments }),
           ...(typeof job.userCCD === "string" && job.userCCD.trim() !== "" ? { userCcd: job.userCCD } : {}) };
}
