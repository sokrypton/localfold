/**
 * What featuriseBioemu2 needs from outside a job: the CCD components it names,
 * each SMILES ligand's template, and each protein chain's alignment.
 *
 * One copy for the page (web/bioemu2-model.js) and the fold tool
 * (tools/gpu/fold-bioemu2.js), so the two cannot hand the featuriser different
 * inputs for the same job.
 */
import { ccdUrl } from "../af3/featurise/ccd-component.js";
import { STANDARD_COMPONENTS } from "../af3/featurise/standard-components.js";
import { smilesComponent } from "../chem/component.js";
import { inchiRoundTrip } from "../chem/inchi-roundtrip.js";
import { CROSSLINKER_COMPONENTS } from "../chem/crosslinkers.js";

/**
 * Every component a job names, fetched once: `local(code)` first (a URL or null -
 * the tools read tools/fixtures/ccd), then the PDB's own server.
 * @returns {Promise<(code: string) => string>} the featuriser's `ccd`
 */
export async function fetchComponents(job, { local = () => null, signal } = {}) {
  const codes = new Set();
  for (const chain of job.chains) {
    for (const m of chain.modifications ?? []) codes.add(m.code);
    for (const c of chain.ccdCodes ?? []) codes.add(c);
    if (chain.kind === "protein" && /X/.test(chain.sequence)) codes.add("UNK");
    if (chain.kind === "rna" && /N/.test(chain.sequence)) codes.add("N");
    if (chain.kind === "dna" && /N/.test(chain.sequence)) codes.add("DN");
  }
  const texts = new Map();
  // (a crosslinker's bridge, XL-<name>, is built in and is no PDB entry: the featuriser reads it itself)
  await Promise.all([...codes].filter((code) => STANDARD_COMPONENTS[code] === undefined
                                         && CROSSLINKER_COMPONENTS[code] === undefined).map(async (code) => {
    const nearby = local(code);
    let response = nearby ? await fetch(nearby, { signal }) : null;
    if (response === null || !response.ok) response = await fetch(ccdUrl(code), { signal });
    if (!response.ok) throw new Error(`No chemical component ${code} at the PDB (${response.status})`);
    texts.set(code, await response.text());
  }));
  return (code) => texts.get(code);
}

const SYMBOLS = ["H", "HE", "LI", "BE", "B", "C", "N", "O", "F", "NE", "NA", "MG", "AL", "SI", "P", "S", "CL", "AR",
  "K", "CA", "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI", "CU", "ZN", "GA", "GE", "AS", "SE", "BR", "KR", "RB",
  "SR", "Y", "ZR", "NB", "MO", "TC", "RU", "RH", "PD", "AG", "CD", "IN", "SN", "SB", "TE", "I"];

/**
 * Each SMILES ligand's template as BioEmu2 builds it (af3-any-model's bioemu2_features.py smiles_template): the
 * molecule RDKit's InChI round trip returns - MolFromInchi(MolToInchi(MolFromSmiles(smiles))), so InChI's canonical
 * atom order, its normalised charges and bonds - named as smiles_template names it (inchi-roundtrip.js, which holds
 * all of that to RDKit and to af3-any-model's own template). The coordinates are this port's conformer (shared/chem),
 * each round-trip atom on its SMILES atom (`order`), centred on their mean: BioEmu2 embeds an unseeded RDKit conformer,
 * a random draw no port reproduces. colabfold-cpp's bioemu2_export.h smilesTemplate is the twin.
 */
export async function smilesTemplates(job) {
  const out = {};
  for (const chain of job.chains) {
    if (chain.smiles == null) continue;
    const component = await smilesComponent(chain.smiles);
    const trip = inchiRoundTrip(chain.smiles);
    const heavy = [];
    trip.atoms.forEach((atom, i) => { if (atom.element !== 1) heavy.push(i); });
    const placed = heavy.map((i, k) => {
      const from = trip.order[i];
      const atom = from >= 0 ? component.atoms[from] : undefined;
      if (atom === undefined || atom.element !== trip.bioemu2.element[k]) {
        throw new Error(`BioEmu2: SMILES ${chain.smiles}: the InChI round trip's atom ${i} has no matching SMILES atom`);
      }
      return atom;
    });
    const n = placed.length;
    const mean = [0, 0, 0];
    for (const a of placed) { mean[0] += a.x / n; mean[1] += a.y / n; mean[2] += a.z / n; }
    const coords = new Float32Array(n * 3);
    placed.forEach((a, i) => {
      coords[i * 3] = a.x - mean[0]; coords[i * 3 + 1] = a.y - mean[1]; coords[i * 3 + 2] = a.z - mean[2];
    });
    out[chain.id] = { names: trip.bioemu2.names, element: trip.bioemu2.element, charge: trip.bioemu2.charge, coords,
                      bonds: trip.bioemu2.bonds };
  }
  return out;
}

/**
 * A merged, row-aligned A3M over several protein chains, split back into one A3M a chain.
 *
 * The page's search, paste and upload paths all end in ONE text over the concatenated chains; BioEmu2 reads each
 * chain's own alignment (Boltz-1's rows lined up by index), so the columns go back to their chains: a match column
 * (upper case or '-') advances the chain's position, an insertion (lower case) belongs to the residue before it.
 */
export function splitA3mByChains(a3m, lengths) {
  const out = lengths.map(() => []);
  let header = null;
  for (const raw of a3m.split(/\r?\n/)) {
    const line = raw.trim();
    if (line === "") continue;
    if (line.startsWith(">")) { header = line; continue; }
    if (line.startsWith("#")) continue;
    const pieces = lengths.map(() => "");
    let chain = 0;
    let column = 0;
    for (const c of line) {
      const insertion = c >= "a" && c <= "z";
      if (!insertion) {
        while (chain < lengths.length - 1 && column >= lengths[chain]) { chain += 1; column = 0; }
        column += 1;
      }
      pieces[chain] += c;
    }
    pieces.forEach((piece, at) => out[at].push(`${header ?? ">row"}\n${piece}`));
  }
  return out.map((rows) => `${rows.join("\n")}\n`);
}
