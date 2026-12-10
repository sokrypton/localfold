/**
 * MarinFold on the page: Helico's Contacts row, the bundle's registry entry, the live map's arithmetic and the archive.
 *
 * The page itself is a DOM module (web/app.js cannot be imported here), so its wiring is read out of the source, as
 * test/model-family.test.js does; web/marinfold-model.js's pure parts and web/fold-archive.js are run.
 */
import { strict as assert } from "node:assert";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";

import { MARINFOLD_BUNDLE, MODEL_BUNDLES, FOLDING_FAMILIES } from "../shared/bundles/manifests/index.js";
import { marinfoldContactsJson } from "../shared/marinfold/prompt.js";
import { readContactFile } from "../shared/af3/featurise/helico-contacts.js";
import { MARINFOLD_ENSEMBLE, scoreFromContactsJson, topPairs } from "../web/marinfold-model.js";
import { buildFoldArchive } from "../web/fold-archive.js";

const app = readFileSync(new URL("../web/app.js", import.meta.url), "utf8");
const page = readFileSync(new URL("../index.html", import.meta.url), "utf8");

/** a small symmetric map with a distinct value at every pair */
function map(L) {
  const score = new Float32Array(L * L);
  for (let i = 0; i < L; i += 1) {
    for (let j = i + 1; j < L; j += 1) {
      const v = Math.fround(((i * 31 + j * 17) % 97) / 97 + 1e-3 * (i + j));
      score[i * L + j] = v;
      score[j * L + i] = v;
    }
  }
  return score;
}

describe("the Contacts row", () => {
  it("offers MarinFold, selected, and a custom file", () => {
    const select = page.match(/<select id="helico-contacts-source"[\s\S]*?<\/select>/)?.[0];
    assert.ok(select !== undefined, "no #helico-contacts-source select");
    assert.match(select, /<option value="marinfold" selected>MarinFold \(predicted\)<\/option>/);
    assert.match(select, /<option value="file">Custom file<\/option>/);
    // the file box is the custom file's, hidden until it is chosen
    assert.match(page, /<input type="file" id="helico-contacts-file" hidden/);
  });

  it("has a live map panel outside the viewer, which is hidden until a fold lands", () => {
    const panel = page.indexOf('id="marinfoldPanel"');
    const viewer = page.indexOf('id="viewer-container"');
    assert.ok(panel > 0 && viewer > panel);
    assert.match(page, /<canvas id="marinfoldCanvas"/);
    assert.match(page, /id="marinfoldCaption"/);
  });

  it("is carried by the session and named on the status line", () => {
    assert.match(app, /"helico-contacts-source", "helico-contacts-top"/);
    assert.match(app, /contacts: MarinFold \$\{top\}, \$\{contacts\.ensemble \?\? MARINFOLD_ENSEMBLE\} realisations/);
  });

  it("runs MarinFold before Helico's weights are awaited, and hands the featuriser its file", () => {
    const run = app.indexOf("marinfold = await predictHelicoContacts(");
    const weights = app.indexOf("const weights = await (modelLoad ?? loadAf3Weights());");
    assert.ok(run > 0 && weights > run);
    assert.match(app, /Object\.assign\(contacts, \{ path: "MarinFold", text: result\.json/);
  });

  it("asks a native fold for --contacts=mfold rather than sending a file", () => {
    assert.match(app, /request\.helicoContacts = \{ source: "marinfold", top: helicoContacts\.top, ensemble: MARINFOLD_ENSEMBLE \}/);
    const worker = readFileSync(new URL("../python/localfold/worker.py", import.meta.url), "utf8");
    assert.match(worker, /"--contacts=mfold"/);
  });
});

describe("MarinFold's bundle", () => {
  it("is Helico's contact predictor, published at a pinned commit, and never a folding model", () => {
    assert.equal(MODEL_BUNDLES.helico.contactPredictor, "marinfold");
    assert.equal(MARINFOLD_BUNDLE.model, "marinfold");
    // a pinned commit, never `main`: a shard changing under the manifest read beside it folds noise
    assert.match(MARINFOLD_BUNDLE.remote, /^https:\/\/huggingface\.co\/sokrypton\/localfold\/resolve\/[0-9a-f]{40}\/marinfold-int4\/$/);
    assert.ok(MARINFOLD_BUNDLE.directory.endsWith("/"));
    assert.ok(!FOLDING_FAMILIES.includes("marinfold"));
    assert.ok(!("marinfold" in MODEL_BUNDLES));   // (no generated manifest module yet: see the entry's comment)
  });
});

describe("the map's arithmetic", () => {
  it("averages 8 realisations by default, as cf-mfold's --ensemble the page asks for", () => {
    assert.equal(MARINFOLD_ENSEMBLE, 8);
  });

  it("ranks the top pairs exactly as the contacts.json Helico reads", () => {
    const L = 20;
    const score = map(L);
    const json = marinfoldContactsJson(score, L, { ensemble: 8 });
    const pairs = readContactFile("MarinFold", json).slice(0, L).map((p) => [p.resA - 1, p.resB - 1]);
    assert.deepEqual(topPairs(score, L, L), pairs);
  });

  it("reads a contacts.json back into the map a native fold returns", () => {
    const L = 15;
    const score = map(L);
    const back = scoreFromContactsJson(marinfoldContactsJson(score, L, { ensemble: 8 }));
    assert.equal(back.L, L);
    assert.equal(back.ensemble, 8);
    for (let i = 0; i < L; i += 1) {
      for (let j = 0; j < L; j += 1) {
        const want = Math.abs(i - j) >= 6 ? score[i * L + j] : 0;
        assert.ok(Math.abs(back.score[i * L + j] - want) <= 1e-5 * Math.max(1, want), `${i},${j}`);
      }
    }
    assert.equal(scoreFromContactsJson("not json"), null);
    assert.equal(scoreFromContactsJson('{"pairs": []}'), null);
  });
});

describe("the archive", () => {
  const archive = (extraFiles) => buildFoldArchive({
    stem: "helico_1", model: "Helico", settings: { seed: 0 },
    entities: [{ type: "protein", value: "MKTAYIAKQR", copies: 1 }],
    prediction: { pdb: "END\n", chainLengths: [10], confidence: {} },
    ...(extraFiles === undefined ? {} : { extraFiles }),
  });

  it("carries marinfold_contacts.json where MarinFold predicted the map, and nothing new otherwise", () => {
    const text = marinfoldContactsJson(map(10), 10, { ensemble: 8 });
    assert.equal(archive({ "marinfold_contacts.json": text }).get("marinfold_contacts.json"), text);
    assert.ok(!archive().has("marinfold_contacts.json"));
    assert.deepEqual([...archive({ "marinfold_contacts.json": text }).keys()].filter((k) => k !== "marinfold_contacts.json"),
                     [...archive().keys()]);
  });

  it("is written from the prediction by the page", () => {
    assert.match(app, /extraFiles: \{ "marinfold_contacts\.json": pred\.marinfoldContacts \}/);
    assert.match(app, /marinfoldContacts: marinfold\.json/);
  });
});
