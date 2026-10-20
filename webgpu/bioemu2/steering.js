/**
 * What a steered BioEmu2 fold needs besides its features: the potentials' tables and specs.
 *
 * One function for the page (web/app.js) and the fold tool (tools/gpu/fold-bioemu2.js), so the two steer with the
 * same tables. The tables are shared/bioemu2/steering-tables.js's, with the ligand tier built from the CCD
 * (ligand-tables.js - an approximation of the vendor's RDKit tier, docs/BIOEMU2.md), then potentials.js's
 * hostTables for the active specs: the vendor's defaults, or a `--potentials` file's (potentials-yaml.js).
 *
 * 🔴 THE BOND-GEOMETRY REFERENCE IS FETCHED, NEVER SHIPPED: stereo_chemistry.yaml is CCP4 MON_LIB (LGPL), read from
 * BioEmu2's own repository at the commit this port follows (STEREO_URL), once a page. A fetch that fails is an
 * error naming the URL - a steered fold without its geometry tables would steer nothing and look like it had.
 */
import { steeringTables, parseStereoTables, STEREO_URL } from "../../shared/bioemu2/steering-tables.js";
import { hostTables, potentialSpecs, DEFAULT_SPECS } from "../../shared/bioemu2/potentials.js";
import { parseSimpleYaml } from "../../shared/bioemu2/potentials-yaml.js";

export const BIOEMU2_SAMPLERS = Object.freeze({
  edm: "EDM (unsteered)",
  edm_gd: "Steered: gradient guidance (edm_gd)",
  edm_fk: "Steered: guidance + Feynman-Kac resampling (edm_fk)",
});
/** Why edm_fkc is not offered, in the words a status line or a disabled option shows. */
export const EDM_FKC_UNAVAILABLE = "edm_fkc differentiates the potentials THROUGH the denoiser, and no backend here has the denoiser's backward pass yet";

let stereoPromise;
/** The parsed stereochemistry tables, fetched from `url` (STEREO_URL by default) once. */
export function stereoTables(url = STEREO_URL) {
  stereoPromise ??= (async () => {
    let response;
    try {
      response = await fetch(url);
    } catch (cause) {
      throw new Error(`could not fetch BioEmu2's bond-geometry tables from ${url} (${cause.message}); steering needs them`);
    }
    if (!response.ok) throw new Error(`could not fetch BioEmu2's bond-geometry tables from ${url} (HTTP ${response.status})`);
    return parseStereoTables(await response.text());
  })();
  stereoPromise.catch(() => { stereoPromise = undefined; });
  return stereoPromise;
}

/**
 * @param preset "edm_gd" | "edm_fk"
 * @param featurised featuriseBioemu2's {features, topology}
 * @param ccd the featuriser's component reader
 * @param options `potentials` (a --potentials file's text, or null for the defaults), `stereoUrl`
 * @returns {{preset, tables, specs, ligandSteered, potentialCount}}
 */
export async function bioemu2Steering(preset, { features, topology }, ccd, { potentials = null, stereoUrl } = {}) {
  if (preset === "edm_fkc") throw new Error(EDM_FKC_UNAVAILABLE);
  if (!["edm_gd", "edm_fk"].includes(preset)) throw new Error(`BioEmu2 sampler ${preset}: want edm, edm_gd or edm_fk`);
  const specs = potentials === null || potentials.trim() === "" ? DEFAULT_SPECS : potentialSpecs(parseSimpleYaml(potentials));
  const stereo = await stereoTables(stereoUrl);
  const raw = steeringTables(topology, stereo, { asymId: features.asym_id, entityId: features.entity_id }, { ccd });
  return { preset, tables: hostTables(raw, specs), specs, ligandSteered: raw.ligandSteered, potentialCount: specs.length };
}
