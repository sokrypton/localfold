import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { createEntityList } from "../app/entity-ui.js";
import {
  af2TemplateKeyText, af3TemplateKeyEntry, esmfold2ModificationKeys,
  hasMappedTemplate as mapped, restoreTemplateUploads, templateSourceCommon,
} from "../app/fold-keys.js";
import { clearSession, jobMeta } from "../app/fold-session.js";
import { buildLinkField, linkParts, linkText } from "../app/link-builder.js";
import { updateScoresCard } from "../app/scores-card.js";
import { actualSteps, esmfold2StepsFor } from "../js/fold/esmfold2/model.js";
import {
  buildFoldArchive, buildTemplate, expandEntities, jobFromJson, rowChains,
  templatesFromArchive, tokenLayoutFrom,
} from "../js/fold/index.js";
import { safeJobName } from "../js/fold/output/prediction-results.js";
import { dialectFor, featuriserDialect } from "../js/shared/af3/dialect.js";
import { featuriseProtein } from "../js/shared/af3/featurise/featurise.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");
const app = read("../app/app.js");
const ui = read("../app/entity-ui.js");

const AA3 = { A: "ALA", C: "CYS", D: "ASP", E: "GLU", G: "GLY", K: "LYS", L: "LEU", M: "MET", S: "SER", V: "VAL" };
const BB = [["N", -0.6], ["CA", 0], ["C", 0.6], ["O", 1.2]];

function synthStruct(chains, fmt) {
  const rows = fmt === "cif"
    ? ["data_rt", "loop_", ..."_atom_site.group_PDB _atom_site.id _atom_site.label_atom_id _atom_site.label_comp_id _atom_site.label_asym_id _atom_site.label_seq_id _atom_site.Cartn_x _atom_site.Cartn_y _atom_site.Cartn_z _atom_site.B_iso_or_equiv _atom_site.type_symbol".split(" ")]
    : [];
  let n = 1;
  for (const [ch, seq] of chains) {
    for (let i = 0; i < seq.length; i += 1) {
      const res = AA3[seq[i]] ?? "ALA";
      const x = (i * 3.8).toFixed(3);
      for (const [at, dy] of BB) {
        rows.push(fmt === "cif"
          ? `ATOM ${n++} ${at} ${res} ${ch} ${i + 1} ${x} ${dy.toFixed(3)} 0.000 90.00 ${at[0]}`
          : `ATOM  ${String(n++).padStart(5)}  ${at.padEnd(3)} ${res} ${ch}${String(i + 1).padStart(4)}    ${x.padStart(8)}${dy.toFixed(3).padStart(8)}   0.000  1.00 85.00           ${at[0]}`);
      }
    }
    if (fmt === "pdb") rows.push("TER");
  }
  return `${rows.join("\n")}${fmt === "pdb" ? "\nEND\n" : "\n"}`;
}

function fakeEl(tag = "div") {
  const attrs = new Map();
  const on = new Map();
  const cls = new Set();
  const matches = (el, sel) => {
    if (!el || typeof el !== "object") return false;
    if (sel.startsWith(".")) {
      const want = sel.slice(1);
      return (el.className ?? "").split(/\s+/).includes(want) || el._cls?.has(want);
    }
    const attr = sel.match(/^\[([^=\]]+)="([^"]*)"\]$/);
    if (attr) return el.getAttribute?.(attr[1]) === attr[2];
    return el.tagName === sel.toUpperCase();
  };
  const walk = (root, sel, all) => {
    const out = [];
    for (const c of root.children ?? []) {
      if (matches(c, sel)) { if (!all) return c; out.push(c); }
      const nested = walk(c, sel, all);
      if (!all && nested) return nested;
      if (all) out.push(...nested);
    }
    return all ? out : null;
  };
  const el = {
    tagName: tag.toUpperCase(), className: "", style: {}, dataset: {}, value: "", textContent: "", innerHTML: "",
    hidden: false, disabled: false, scrollTop: 0, parent: null, _cls: cls,
    children: [], options: [], focus() {}, closest: () => null,
    get lastElementChild() { return this.children[this.children.length - 1] ?? null; },
    querySelector(sel) { return walk(this, sel, false); },
    querySelectorAll(sel) { return walk(this, sel, true); },
    setAttribute: (k, v) => attrs.set(k, String(v)),
    getAttribute: (k) => attrs.get(k),
    append(...ns) {
      for (const n of ns) {
        if (n && typeof n === "object") n.parent = el;
        this.children.push(n);
        if (n?.tagName === "OPTION") this.options.push(n);
      }
    },
    replaceChildren(...ns) {
      this.children = [];
      this.options = [];
      this.append(...ns);
    },
    remove() {
      if (this.parent) this.parent.children = this.parent.children.filter((c) => c !== this);
      this.parent = null;
    },
    addEventListener: (k, fn) => (on.get(k) ?? on.set(k, []).get(k)).push(fn),
    removeEventListener: (k, fn) => { const list = on.get(k); if (list) on.set(k, list.filter((f) => f !== fn)); },
    dispatchEvent: (ev) => {
      const event = { stopPropagation() {}, preventDefault() {}, ...ev };
      const results = [];
      for (const fn of on.get(event.type) ?? []) results.push(fn(event));
      return Promise.all(results);
    },
    insertBefore(n) { if (n && typeof n === "object") n.parent = el; this.children.unshift(n); },
    classList: {
      add: (...cs) => cs.forEach((c) => cls.add(c)),
      remove: (...cs) => cs.forEach((c) => cls.delete(c)),
      toggle: (c, b) => (b ? cls.add(c) : cls.delete(c)),
    },
  };
  return el;
}

const archive = Function("buildFoldArchive", "safeJobName", "holdsAlignment",
  `return ${app.match(/function archiveFor[^]*?\n}/)[0]}`)(buildFoldArchive, safeJobName, () => false);
const restore = Function("templatesFromArchive",
  `return ${app.match(/function archivedTemplates[^]*?\n}/)[0]}`)(templatesFromArchive);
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
  [{ rankingScore: -99.204, multimerScore: 0.8 }, -99.2], [{ rankingScore: 0 }, 0],
  [{ hasClash: true }, undefined], [{ hasClash: true, multimerScore: -99 }, -99],
  [{ hasClash: false }, 0.8],
]) {
  test(`archived ranking ${JSON.stringify(fields)}`, () => {
    const files = archive({ ...basic, confidence: { ptm: 0.8, iptm: 0.8, ...fields } });
    const text = files.get("fold_summary_confidences_0.json");
    const summary = JSON.parse(text);
    assert.equal(summary.ranking_score, expected);
    assert.equal(summary.has_clash, fields.hasClash);
    assert.equal(text, JSON.stringify(summary, null, 2) + "\n");
  });
}

for (const missing of [false, true]) {
  test(`same-chain mappings, missing file ${missing}`, () => {
    const templates = [{ chain: 0, text: "data_x", mapping: [[4, 0]] }, { chain: 0 },
      { chain: 0, text: "data_y", mapping: [] }, { chain: 0, text: "data_z" }];
    const meta = jobMeta({ prediction: { templates } });
    for (const key of ["mapping", "chainId"]) assert.ok(!(key in meta.templates[3]));
    const files = archive({ ...basic, templates: meta.templates, confidence: { ptm: 0.8 } });
    const text = files.get("templates/fold_templates.json");
    const entries = JSON.parse(text);
    assert.equal(text, JSON.stringify(entries, null, 1));
    if (missing) files.delete(entries[0].file);
    const restored = restore(files);
    assert.deepEqual(restored.map((t) => t.mapping), [[[4, 0]], [], undefined].slice(Number(missing)));
    assert.ok(!("mapping" in restored.at(-1)));
  });
}

for (const key of ["mapping", "queryIndices", "templateIndices"]) {
  for (const plural of [false, true]) {
    test(`mapped ${plural ? "templates" : "template"} ${key}`, () => {
      for (const [kind, value, expected] of [["upload", [], true], ["none", [], false], ["upload", null, false]]) {
        const template = { kind, text: "data_x", [key]: value };
        assert.equal(mapped(plural ? { templates: [template] } : { template }), expected);
      }
    });
  }
}

for (const mapping of [[], [[4, 0]]]) {
  test(`archive preserves ${JSON.stringify(mapping)} and clash`, () => {
    const templates = [{ chain: 0, text: "data_x", mapping }];
    const confidence = { ptm: 0.8, iptm: 0.8, rankingScore: -99.2, multimerScore: -99.2, hasClash: true };
    const meta = jobMeta({ stem: "fold", prediction: { templates, confidence, chainLengths: [5] } });
    const files = archive({ ...meta, pdb: "END\n", chainLengths: [5], entities: [{ type: "protein", value: "AAAAA" }] });
    assert.deepEqual(JSON.parse(files.get("templates/fold_templates.json"))[0].mapping, mapping);
    const summary = JSON.parse(files.get("fold_summary_confidences_0.json"));
    assert.equal(summary.ranking_score, -99.2);
    assert.equal(summary.has_clash, true);
  });
}

for (const [fields, expected] of [
  [{ rankingScore: -99.2, hasClash: true, multimerScore: 0.8 }, "-99.20"],
  [{ rankingScore: 0, hasClash: false }, "0.00"], [{}, "0.80"], [{ hasClash: true }, undefined],
]) {
  test(`native ranking ${expected}`, (t) => {
    const nodes = {};
    globalThis.document = { getElementById: (id) => nodes[id] ??= { style: {} } };
    t.after(() => delete globalThis.document);
    updateScoresCard({ ptm: 0.8, iptm: 0.8, ...fields });
    assert.equal(nodes.metricMultimer?.textContent, expected);
    assert.equal(nodes.metricMultimerCell.style.display, expected === undefined ? "none" : "flex");
  });
}

test("scores-card treats null/empty/NaN/Infinity as absent and guards ranking", (t) => {
  const nodes = Object.fromEntries(
    ["predictionScoresBox", "metricMeanPlddt", "metricPtm", "metricIptm", "metricIptmCell", "metricMultimer", "metricMultimerCell"]
      .map((id) => [id, { style: {}, textContent: "" }]),
  );
  const prev = globalThis.document;
  globalThis.document = { getElementById: (id) => nodes[id] ?? null };
  t.after(() => { globalThis.document = prev; });
  for (const [c, want] of [
    [{ meanPlddt: null, ptm: null, iptm: null }, ["-", "-", "none", "none", ""]],
    [{ meanPlddt: "", ptm: NaN, iptm: Infinity }, ["-", "-", "none", "none", ""]],
    [{ meanPlddt: 84.3, ptm: null, iptm: 0.72 }, ["84.3", "-", "flex", "none", ""]],
    [{ meanPlddt: 90.1, ptm: 0.8, iptm: 0.9 }, ["90.1", "0.80", "flex", "flex", "0.88"]],
  ]) {
    updateScoresCard(c);
    assert.deepEqual(
      [nodes.metricMeanPlddt.textContent, nodes.metricPtm.textContent, nodes.metricIptmCell.style.display, nodes.metricMultimerCell.style.display, nodes.metricMultimer.textContent],
      want,
    );
  }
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

test("the page names the supported Protenix version", () => {
  assert.match(app, /wanted === "protenix1"[^]*?Only protenix2 is supported/);
  assert.match(app, /protenix_v2: "protenix2"/);
});

test("link-builder labels modification rows, rejects suffix garbage & clearSession closes on throw", async (t) => {
  const prev = { document: globalThis.document, Option: globalThis.Option, indexedDB: globalThis.indexedDB };
  let closed = false;
  Object.assign(globalThis, {
    document: { createElement: fakeEl, createTextNode: (text) => ({ textContent: text }) },
    Option: function Option(text, value) { return Object.assign(fakeEl("option"), { text, value }); },
    indexedDB: {
      open: () => {
        const r = { result: { transaction() { throw new Error("boom"); }, close() { closed = true; } } };
        queueMicrotask(() => r.onsuccess?.());
        return r;
      },
    },
  });
  t.after(() => Object.assign(globalThis, prev));
  const rows = [{ type: "protein", value: "ACDESGKL", copies: 1 }, { type: "ligand", value: "GOL", copies: 1 }];
  for (const [type, val] of [["modification", "A5 SEP"], ["bond", "A2:SG - B1:C1"], ["contact", "A1 - B1 @ 8"], ["pocket", "B: A1 @ 6"], ["crosslink", "DSSO: A5 - A7"]]) {
    const field = buildLinkField({ type, value: val, copies: 1 }, () => rows, () => {});
    assert.ok(field.getAttribute("aria-label") && field.getAttribute("aria-label") !== "undefined");
    assert.equal(linkText(type, linkParts(type, val, rowChains(rows))), val);
  }
  const mod = { type: "modification", value: "A5 SEP", copies: 1 };
  const resInput = buildLinkField(mod, () => rows, () => {}).children[0].children[1];
  resInput.value = "5abc"; resInput.dispatchEvent({ type: "input" }); assert.equal(mod.value, "A SEP");
  resInput.value = "5"; resInput.dispatchEvent({ type: "input" }); assert.equal(mod.value, "A5 SEP");
  assert.deepEqual([await clearSession(), closed], [false, true]);
});

test("native-bridge ignores 403 /health and caches valid gpu-less /health", async (t) => {
  const prev = {
    document: globalThis.document, window: globalThis.window, location: globalThis.location,
    fetch: globalThis.fetch, setInterval: globalThis.setInterval, clearInterval: globalThis.clearInterval,
    localStorage: globalThis.localStorage,
  };
  const select = Object.assign(fakeEl("select"), { value: "ef2" });
  const head = fakeEl("div");
  const opt = Object.assign(fakeEl("option"), { value: "ef2", hidden: false, dataset: { nativeModel: "ef2" }, closest: () => select });
  select.options = [Object.assign(fakeEl("option"), { value: "af3" }), opt];
  let healthCalls = 0;
  let beatFn;
  Object.assign(globalThis, {
    location: { search: "?backend=native&t=tok", pathname: "/" },
    window: {},
    localStorage: { removeItem() {} },
    setInterval: (fn) => { beatFn = fn; return 1; },
    clearInterval: () => {},
    document: { body: head, createElement: fakeEl, createTextNode: (text) => ({ textContent: text }), querySelector: () => head, querySelectorAll: () => [opt] },
    fetch: async (url) => String(url).startsWith("/health")
      ? [{ ok: false, status: 403, json: async () => ({ error: "token" }) }, { ok: true, status: 200, json: async () => ({ ok: true, backends: ["native"], models: ["ef2"], gpu: {} }) }][Math.min(healthCalls++, 1)]
      : { ok: true, status: 200, json: async () => ({ events: [], n: 0, folding: false }) },
  });
  t.after(() => Object.assign(globalThis, prev));
  const tick = () => new Promise((r) => setTimeout(r, 15));
  const { installNativeBridge } = await import(`../app/native-bridge.js?rt=${Date.now()}`);
  installNativeBridge(); await tick(); assert.deepEqual([opt.hidden, select.value], [false, "ef2"]);
  beatFn(); await tick(); beatFn(); await tick(); assert.equal(healthCalls, 2);
});

test("ESMFold2 trunk cache key includes normalised chain and sorts canonically", () => {
  const modA = expandEntities([
    { type: "protein", value: "GWSAE", copies: 1, modifications: [{ code: "SEP", position: 3 }] },
    { type: "protein", value: "AVSCD", copies: 1 },
  ]).modifications;
  const modB = expandEntities([
    { type: "protein", value: "GWSAE", copies: 1 },
    { type: "protein", value: "AVSCD", copies: 1, modifications: [{ code: "SEP", position: 3 }] },
  ]).modifications;
  assert.deepEqual(esmfold2ModificationKeys(modA), ["0:SEP@3"]);
  assert.deepEqual(esmfold2ModificationKeys(modB), ["1:SEP@3"]);
  assert.notDeepEqual(esmfold2ModificationKeys(modA), esmfold2ModificationKeys(modB));
  assert.deepEqual(
    esmfold2ModificationKeys([{ chain: 1, code: "sep", position: 3 }, { chain: 0, code: "TPO", position: 2 }]),
    esmfold2ModificationKeys([{ chain: 0, code: "tpo", position: 2 }, { chain: 1, code: "SEP", position: 3 }]),
  );
  const ef2 = app.slice(app.indexOf("async function foldWithEsmfold2("), app.indexOf("\nlet lastBioemu2;"));
  assert.match(ef2, /modifications:\s*esmfold2ModificationKeys\(modifications\)/);
});

test("template mapping survives source reconstruction and keys AF3/AF2 caches while retaining Boltz-2 realign", () => {
  const cif = synthStruct([["A", "ACDESGKL"]], "cif");
  const openJob = JSON.stringify({
    name: "tpl-map", dialect: "alphafold3", version: 2, modelSeeds: [1],
    sequences: [{ protein: { id: "A", sequence: "ACDESGKL", templates: [{ mmcif: cif, queryIndices: [0, 1, 2], templateIndices: [2, 3, 4] }] } }],
  });
  const parsed = jobFromJson(openJob);
  const expanded = expandEntities(parsed.entities);
  const common = templateSourceCommon(expanded.templates[0]);
  assert.deepEqual(common.mapping, [[0, 2], [1, 3], [2, 4]]);
  assert.deepEqual(templateSourceCommon({ chain: 0, mapping: [] }).mapping, []);
  assert.equal("mapping" in templateSourceCommon({ chain: 0 }), false);

  const pdbWithSeqres = "SEQRES   1 A    8  ALA CYS ASP GLU SER GLY LYS LEU\n" + synthStruct([["A", "ACDESGKL"]], "pdb");
  const explicit = buildTemplate({ text: cif, chain: "A", query: "ACDESGKL", tokens: 8, mapping: common.mapping });
  const auto = buildTemplate({ text: cif, chain: "A", query: "ACDESGKL", tokens: 8 });
  const boltz = buildTemplate({ text: pdbWithSeqres, chain: "A", query: "ACDESGKL", tokens: 8, mapping: common.mapping, policy: { realign: "boltz_offset" } });
  assert.equal(explicit.slot.covered, 3);
  assert.equal(auto.slot.covered, 8);
  assert.equal(boltz.slot.covered, 8);

  const base = { chain: 0, kind: "upload", source: "t.cif", chainId: "A", text: cif };
  const hash = (s) => `h:${s.length}`;
  const af3Keys = [undefined, [], [[0, 2]], [[0, 3]]].map((mapping) =>
    JSON.stringify(af3TemplateKeyEntry(mapping === undefined ? base : { ...base, mapping }, hash)));
  assert.equal(new Set(af3Keys).size, 4);
  const af2Keys = [undefined, [], [[0, 2]], [[0, 3]]].map((mapping) =>
    af2TemplateKeyText([mapping === undefined ? base : { ...base, mapping }]));
  assert.equal(new Set(af2Keys).size, 4);

  const mixedPdb = synthStruct([["A", "ACDESGKL"]], "pdb").split("\n").map((line) => {
    if (!line.startsWith("ATOM")) return line;
    const resSeq = Number.parseInt(line.slice(22, 26), 10);
    return resSeq <= 2 ? `${line.slice(0, 60)} 20.00${line.slice(66)}` : line;
  }).join("\n");
  assert.equal(buildTemplate({ text: mixedPdb, chain: "A", query: "ACDESGKL", tokens: 8, minConfidence: 0 }).slot.covered, 8);
  assert.equal(buildTemplate({ text: mixedPdb, chain: "A", query: "ACDESGKL", tokens: 8, minConfidence: 50 }).slot.covered, 6);
  const baseConf = { chain: 0, kind: "upload", source: "mixed.pdb", chainId: "A", text: mixedPdb };
  assert.deepEqual(af3TemplateKeyEntry(baseConf, hash), af3TemplateKeyEntry({ ...baseConf, minConfidence: 0 }, hash));
  assert.notDeepEqual(af3TemplateKeyEntry({ ...baseConf, minConfidence: 0 }, hash), af3TemplateKeyEntry({ ...baseConf, minConfidence: 50 }, hash));
  assert.equal(af2TemplateKeyText([baseConf]), af2TemplateKeyText([{ ...baseConf, minConfidence: 0 }]));
  assert.notEqual(af2TemplateKeyText([{ ...baseConf, minConfidence: 0 }]), af2TemplateKeyText([{ ...baseConf, minConfidence: 50 }]));

  assert.match(app, /const common = templateSourceCommon\(template\)/);
  assert.match(app, /af3TemplateKeyEntry\(template,\s*cheapHash\)/);
  assert.match(app, /af2TemplateKeyText\(templateSources\)/);
});

test("entity-ui clears imported template.mapping on edits and guards out-of-order/failed uploads", async (t) => {
  const prev = { document: globalThis.document };
  const docListeners = new Map();
  globalThis.document = {
    createElement: fakeEl,
    createTextNode: (text) => ({ textContent: text }),
    addEventListener: (k, fn) => (docListeners.get(k) ?? docListeners.set(k, []).get(k)).push(fn),
    removeEventListener: (k, fn) => {
      const list = docListeners.get(k);
      if (list) docListeners.set(k, list.filter((f) => f !== fn));
    },
  };
  t.after(() => { globalThis.document = prev.document; });

  const pdb8 = synthStruct([["A", "ACDESGKL"]], "pdb");
  const pdb4 = synthStruct([["A", "ACDE"]], "pdb");
  const mappedPairs = [[0, 0], [1, 1], [5, 5]];
  const openPopup = (template) => {
    const container = fakeEl("div");
    const addBtn = fakeEl("button");
    const list = createEntityList(container, addBtn, {
      initial: [{ type: "protein", value: "ACDESGKL", copies: 1, template: { ...template } }],
    });
    container.querySelector(".entity-options").dispatchEvent({ type: "click" });
    return { container, list };
  };

  assert.throws(
    () => buildTemplate({ text: pdb4, chain: "A", query: "ACDESGKL", tokens: 8, mapping: mappedPairs }),
    /template index 5 is past its 4 residues/,
  );
  {
    const { container, list } = openPopup({ kind: "upload", filename: "8.pdb", text: pdb8, source: "A", mapping: mappedPairs });
    const fileInput = container.querySelector(".entity-template-file");
    fileInput.files = [{ name: "4.pdb", text: async () => pdb4 }];
    await fileInput.dispatchEvent({ type: "change" });
    const tpl = list.read()[0].template;
    assert.equal(tpl.mapping, undefined);
    const common = templateSourceCommon({ chain: 0, ...tpl });
    assert.equal("mapping" in common, false);
    const built = buildTemplate({ text: tpl.text, chain: tpl.source, query: "ACDESGKL", tokens: 8 });
    assert.equal(built.slot.covered, 4);
  }
  {
    const { container, list } = openPopup({ kind: "upload", filename: "8.pdb", text: pdb8, source: "A", mapping: mappedPairs });
    const chainInput = container.querySelector(".entity-template-chain");
    chainInput.value = "B";
    await chainInput.dispatchEvent({ type: "input" });
    assert.equal(list.read()[0].template.mapping, undefined);
  }
  {
    const { container, list } = openPopup({ kind: "upload", filename: "8.pdb", text: pdb8, source: "A", mapping: mappedPairs });
    const kindMenu = container.querySelector(".entity-template-kind");
    kindMenu.value = "pdb";
    await kindMenu.dispatchEvent({ type: "change" });
    assert.equal(list.read()[0].template.mapping, undefined);
  }
  {
    const { container, list } = openPopup({ kind: "pdb", source: "1abc_A", mapping: mappedPairs });
    const sourceInput = container.querySelector(".entity-template-source");
    sourceInput.value = "2def_A";
    await sourceInput.dispatchEvent({ type: "input" });
    assert.equal(list.read()[0].template.mapping, undefined);
  }
  {
    const { container, list } = openPopup({
      kind: "pdb", source: "1abc_A", mapping: mappedPairs,
      fetched: { id: "1ABC", kind: "pdb", text: pdb8, chains: [{ chain: "A", residues: 8 }, { chain: "B", residues: 4 }] },
    });
    const chainMenu = container.querySelector('[aria-label="Template chain"]');
    chainMenu.value = "B";
    await chainMenu.dispatchEvent({ type: "change" });
    assert.equal(list.read()[0].template.source, "1ABC_B");
    assert.equal(list.read()[0].template.mapping, undefined);
  }
  {
    const { container, list } = openPopup({ kind: "upload", filename: "8.pdb", text: pdb8, source: "A", mapping: mappedPairs });
    const seqBox = container.querySelector('[aria-label="protein sequence"]');
    seqBox.value = "acdesgkl \n";
    await seqBox.dispatchEvent({ type: "input" });
    assert.deepEqual(list.read()[0].template.mapping, mappedPairs);
    seqBox.value = "ACDE";
    await seqBox.dispatchEvent({ type: "input" });
    assert.equal(list.read()[0].template.mapping, undefined);
  }
  {
    const { container, list } = openPopup({ kind: "upload", filename: "8.pdb", text: pdb8, source: "A", mapping: mappedPairs });
    const seqBox = container.querySelector('[aria-label="protein sequence"]');
    seqBox.value = "ACDE";
    await seqBox.dispatchEvent({ type: "blur" });
    assert.equal(list.read()[0].template.mapping, undefined);
  }
  {
    const { container, list } = openPopup({ kind: "upload", filename: "8.pdb", text: pdb8, source: "A", mapping: mappedPairs });
    const fileInput = container.querySelector(".entity-template-file");
    let resolveA;
    let resolveB;
    const promiseA = new Promise((r) => { resolveA = r; });
    const promiseB = new Promise((r) => { resolveB = r; });
    fileInput.files = [{ name: "slow-A.pdb", text: () => promiseA }];
    const readA = fileInput.dispatchEvent({ type: "change" });
    assert.equal(list.read()[0].template.mapping, undefined);
    fileInput.files = [{ name: "fast-B.pdb", text: () => promiseB }];
    const readB = fileInput.dispatchEvent({ type: "change" });
    resolveB(pdb4);
    await readB;
    resolveA(pdb8);
    await readA;
    assert.equal(list.read()[0].template.filename, "fast-B.pdb");
    assert.equal(list.read()[0].template.text, pdb4);
  }
  {
    const { container, list } = openPopup({ kind: "upload", filename: "8.pdb", text: pdb8, source: "A", mapping: mappedPairs });
    const fileInput = container.querySelector(".entity-template-file");
    let rejectBad;
    const badPromise = new Promise((_, rej) => { rejectBad = rej; });
    fileInput.files = [{ name: "broken.pdb", text: () => badPromise }];
    const readBad = fileInput.dispatchEvent({ type: "change" });
    assert.equal(list.read()[0].template.text, undefined);
    rejectBad(new Error("permission denied"));
    await readBad;
    assert.equal(list.read()[0].template.statusError, true);
    assert.match(list.read()[0].template.status, /broken\.pdb.*permission denied/);

    const freshInput = container.querySelector(".entity-template-file");
    let rejectSlow;
    const slowFail = new Promise((_, rej) => { rejectSlow = rej; });
    freshInput.files = [{ name: "slow-bad.pdb", text: () => slowFail }];
    const readSlow = freshInput.dispatchEvent({ type: "change" });
    freshInput.files = [{ name: "good.pdb", text: async () => pdb4 }];
    await freshInput.dispatchEvent({ type: "change" });
    rejectSlow(new Error("late failure"));
    await readSlow;
    assert.equal(list.read()[0].template.filename, "good.pdb");
    assert.equal(list.read()[0].template.statusError, undefined);
  }
});

test("RF3 archive token layout uses outputAsymId rather than merged model asymId on covalent complexes", () => {
  const nag = {
    code: "NAG",
    atoms: [
      { name: "C1", element: 6, charge: 0, x: 0, y: 0, z: 0 },
      { name: "O5", element: 8, charge: 0, x: 1.4, y: 0, z: 0 },
    ],
    bonds: [{ from: 0, to: 1, order: 1 }],
  };
  const rf3 = featuriserDialect(dialectFor("rosettafold3"));
  const batch = featuriseProtein("GSNTAM", {
    ...rf3, ligands: [nag], chainIds: ["A", "B"],
    bonds: [{ from: { asym: 0, residue: 3, atom: "ND2" }, to: { asym: 1, residue: 1, atom: "C1" } }],
  });
  const corrupt = tokenLayoutFrom(batch.asymId, batch.residueIndex);
  assert.equal(corrupt.chainIds[2], "B");
  const fixed = tokenLayoutFrom(batch.outputAsymId ?? batch.asymId, batch.residueIndex);
  const polymerTokens = fixed.chainIds.length - 2;
  assert.ok(polymerTokens > 6);
  assert.ok(fixed.chainIds.slice(0, polymerTokens).every((c) => c === "A"));
  assert.deepEqual([...new Set(fixed.resIds.slice(0, polymerTokens))], [1, 2, 3, 4, 5, 6]);
  assert.deepEqual(fixed.chainIds.slice(polymerTokens), ["B", "B"]);

  const af3 = readFileSync(join(ROOT, "app/app.js"), "utf8");
  const fn = af3.slice(af3.indexOf("async function foldWithAf3("), af3.indexOf("async function foldWithEsmfold2("));
  assert.match(fn, /tokenLayoutFrom\(result\.batch\.outputAsymId \?\? result\.batch\.asymId,\s*result\.batch\.residueIndex\)/);
});
