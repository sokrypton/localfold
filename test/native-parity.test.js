import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { updateScoresCard } from "../app/scores-card.js";
import { jobMeta } from "../app/fold-session.js";
import { hasMappedTemplate as mapped, restoreTemplateUploads } from "../app/fold-keys.js";
import { buildFoldArchive, templatesFromArchive } from "../js/fold/output/fold-archive.js";
import { safeJobName } from "../js/fold/output/prediction-results.js";
import { chainLetter } from "../js/fold/input/entities.js";
import { actualSteps, esmfold2StepsFor } from "../js/fold/esmfold2/model.js";

const read = path => readFileSync(new URL(path, import.meta.url), "utf8");
const app = read("../app/app.js");

const archive = Function("buildFoldArchive", "safeJobName", "holdsAlignment",
  `return ${app.match(/function archiveFor[^]*?\n}/)[0]}`)(buildFoldArchive, safeJobName, () => false);
const restore = Function("templatesFromArchive",
  `return ${app.match(/function archivedTemplates[^]*?\n}/)[0]}`)(templatesFromArchive);
const ui = read("../app/entity-ui.js");
const edit = Function(`return ${ui.match(/function templateEdited[^]*?\n}/)[0]}`)();
const upload = { kind: "upload", text: "data_x", source: "A", mapping: [[4, 0]] };

for (const [change, count] of [[{}, 1], [{ source: "B" }, 2], [{ text: "data_y" }, 2], [{ mapping: [] }, 2]]) {
  test(`restored copies distinguish ${JSON.stringify(change)}`, () => {
    const row = { templates: [upload] };
    restoreTemplateUploads(row, [upload, { ...upload, filename: "copy.cif", ...change }]);
    assert.equal(row.template, upload);
    if (count === 1) assert.ok(!("templates" in row));
    else assert.equal(row.templates.length, count);
  });
}

for (const handler of ["kindMenu", "source", "fetchNow", "chainMenu", "file", "chain"]) {
  test(`${handler} edit drops archived mappings`, () => {
    const start = handler === "fetchNow" ? "const fetchNow =" : `${handler}.addEventListener(`;
    const body = ui.slice(ui.indexOf(start)).split(/\n +\}/)[0];
    assert.match(body, /templateEdited\(entity\)/);
    const row = { template: { ...upload }, templates: [upload, { ...upload, mapping: [] }] };
    edit(row);
    assert.ok(!("templates" in row));
    assert.equal(mapped(row), false);
  });
}
const basic = { stem: "fold", pdb: "END\n", chainLengths: [5], entities: [{ type: "protein", value: "AAAAA" }] };

for (const [fields, expected] of [
  [{ rankingScore: -99.204, multimerScore: .8 }, -99.2], [{ rankingScore: 0 }, 0],
  [{ hasClash: true }, undefined], [{ hasClash: true, multimerScore: -99 }, -99],
  [{ hasClash: false }, .8],
]) test(`archived ranking ${JSON.stringify(fields)}`, () => {
  const files = archive({ ...basic, confidence: { ptm: .8, iptm: .8, ...fields } });
  const text = files.get("fold_summary_confidences_0.json");
  const summary = JSON.parse(text);
  assert.equal(summary.ranking_score, expected);
  assert.equal(summary.has_clash, fields.hasClash);
  assert.equal(text, JSON.stringify(summary, null, 2) + "\n");
});

for (const missing of [false, true]) test(`same-chain mappings, missing file ${missing}`, () => {
  const templates = [{ chain: 0, text: "data_x", mapping: [[4, 0]] }, { chain: 0 },
    { chain: 0, text: "data_y", mapping: [] }, { chain: 0, text: "data_z" }];
  const meta = jobMeta({ prediction: { templates } });
  for (const key of ["mapping", "chainId"]) assert.ok(!(key in meta.templates[3]));
  const files = archive({ ...basic, templates: meta.templates, confidence: { ptm: .8 } });
  const text = files.get("templates/fold_templates.json");
  const entries = JSON.parse(text);
  assert.equal(text, JSON.stringify(entries, null, 1));
  if (missing) files.delete(entries[0].file);
  const restored = restore(files);
  assert.deepEqual(restored.map(t => t.mapping), [[[4, 0]], [], undefined].slice(Number(missing)));
  assert.ok(!("mapping" in restored.at(-1)));
});

for (const key of ["mapping", "queryIndices", "templateIndices"]) {
  for (const plural of [false, true]) test(`mapped ${plural ? "templates" : "template"} ${key}`, () => {
    for (const [kind, value, expected] of [["upload", [], true], ["none", [], false], ["upload", null, false]]) {
      const template = { kind, text: "data_x", [key]: value };
      assert.equal(mapped(plural ? { templates: [template] } : { template }), expected);
    }
  });
}
for (const mapping of [[], [[4, 0]]]) test(`archive preserves ${JSON.stringify(mapping)} and clash`, () => {
  const templates = [{ chain: 0, text: "data_x", mapping }];
  const confidence = { ptm: .8, iptm: .8, rankingScore: -99.2, multimerScore: -99.2, hasClash: true };
  const meta = jobMeta({ stem: "fold", prediction: { templates, confidence, chainLengths: [5] } });
  const files = archive({ ...meta, pdb: "END\n", chainLengths: [5], entities: [{ type: "protein", value: "AAAAA" }] });
  assert.deepEqual(JSON.parse(files.get("templates/fold_templates.json"))[0].mapping, mapping);
  const summary = JSON.parse(files.get("fold_summary_confidences_0.json"));
  assert.equal(summary.ranking_score, -99.2);
  assert.equal(summary.has_clash, true);
});

for (const [fields, expected] of [
  [{ rankingScore: -99.2, hasClash: true, multimerScore: .8 }, "-99.20"],
  [{ rankingScore: 0, hasClash: false }, "0.00"], [{}, "0.80"], [{ hasClash: true }, undefined],
]) test(`native ranking ${expected}`, t => {
  const nodes = {};
  globalThis.document = { getElementById: id => nodes[id] ??= { style: {} } };
  t.after(() => delete globalThis.document);
  updateScoresCard({ ptm: .8, iptm: .8, ...fields });
  assert.equal(nodes.metricMultimer?.textContent, expected);
  assert.equal(nodes.metricMultimerCell.style.display, expected === undefined ? "none" : "flex");
});

// app.js boots the viewer at import. Exercise its pure policy without a browser.
const preferred = Function(`return ${app.match(/function preferredSteps[^]*?\n}/)[0]}`)();
for (const family of ["ef2-fast-600m", "ef2-fast-300m"]) {
  for (const [asked, scheduled, evaluations] of [[undefined, 200, 138], [15, 15, 11], [64, 64, 45], [200, 200, 138]]) {
    test(`${family} schedule ${asked}`, () => {
      const steps = esmfold2StepsFor(asked ?? preferred(family, 15));
      assert.equal(steps, scheduled);
      assert.equal(actualSteps(`diffusion-${steps}`), evaluations);
    });
  }
}

for (const [index, expected] of [[25, "Z"], [26, "AA"], [27, "AB"], [702, "AAA"]]) {
  test(`BioEmu2 sequence chain ${index}`, () => {
    assert.match(read("../tools/native-ref/bioemu2/export_input.mjs"), /id: chainLetter\(i\)/);
    assert.equal(chainLetter(index), expected);
  });
}

for (const [kind, mapping, pluralKey] of [["upload", []], ["upload", [[4, 0]]], ["upload", null], ["none", []],
  ["upload", [], "mapping"], ["upload", [4], "queryIndices"], ["upload", [0], "templateIndices"], ["none", [], "mapping"]]) {
  test(`native ${kind} ${pluralKey ?? "single"} ${JSON.stringify(mapping)}`, t => {
    const template = { kind, text: "data_x", [pluralKey ?? "mapping"]: mapping };
    const entities = [{ type: "protein", value: "AAAAA", copies: 1,
      ...(pluralKey ? { templates: [{ kind: "none" }, template] } : { template }) }];
    const dir = mkdtempSync(join(tmpdir(), "template-"));
    t.after(() => rmSync(dir, { recursive: true }));
    const request = join(dir, "request.json");
    writeFileSync(request, JSON.stringify({ entities }));
    const result = spawnSync(process.execPath, ["tools/native-ref/resolve_templates.mjs", request, dir], { encoding: "utf8" });
    if (kind === "none" || mapping === null) assert.equal(result.status, 0, result.stderr);
    else {
      assert.notEqual(result.status, 0);
      assert.match(result.stderr, /cannot preserve explicit residue mappings/);
    }
  });
}

test("the page names the supported Protenix version", () => {
  assert.match(app, /wanted === "protenix1"[^]*?Only protenix2 is supported/);
  assert.match(app, /protenix_v2: "protenix2"/);
});
