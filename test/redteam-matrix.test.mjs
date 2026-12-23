/**
 * Parametrized Round-4 red-team matrix: sweeps programmatic PDB, mmCIF, JSON
 * and A3M inputs across models, dialects, chemistry, templates, constraints and
 * regression checks for app, native-ref, and Python worker/broker/folding fixes.
 */
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import {
  AF3_FAMILIES, ALL_ATOM_FAMILIES, BIOEMU2_FAMILIES, NATIVE_AF3_FAMILIES, SINGLE_SEQUENCE_FAMILIES,
  bioemu2ContactsFromRows, bioemu2DeclaredBonds, buildFoldArchive, buildTemplate, entitiesProblem,
  expandEntities, foldModificationRows, foldsAsSingleSequence, graphFamily, jobFromJson, jobInputJson,
  mergeAtom37Templates, mergeJobAlignments, modificationRows, msasFromArchive, parseA3m, readZip,
  rowChains, structureChains, templatesFromArchive, tokenLayoutFrom, writeZip,
} from "../js/fold/index.js";
import { jobRequestJson } from "../js/fold/input/job-json.js";
import { dialectFor, featuriserDialect } from "../js/shared/af3/dialect.js";
import { featuriseProtein } from "../js/shared/af3/featurise/featurise.js";
import {
  af2TemplateKeyText, af3TemplateKeyEntry, esmfold2ModificationKeys, templateSourceCommon,
} from "../app/fold-keys.js";
import { createEntityList } from "../app/entity-ui.js";
import { clearSession } from "../app/fold-session.js";
import { buildLinkField, linkParts, linkText } from "../app/link-builder.js";
import { updateScoresCard } from "../app/scores-card.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const PY_ENV = { ...process.env, PYTHONPATH: join(ROOT, "python") };
const AA3 = { A: "ALA", C: "CYS", D: "ASP", E: "GLU", G: "GLY", K: "LYS", L: "LEU", M: "MET", S: "SER", V: "VAL" };
const BB = [["N", -0.6], ["CA", 0], ["C", 0.6], ["O", 1.2]];

function synthStruct(chains, fmt) {
  const rows = fmt === "cif" ? ["data_rt", "loop_", ..."_atom_site.group_PDB _atom_site.id _atom_site.label_atom_id _atom_site.label_comp_id _atom_site.label_asym_id _atom_site.label_seq_id _atom_site.Cartn_x _atom_site.Cartn_y _atom_site.Cartn_z _atom_site.B_iso_or_equiv _atom_site.type_symbol".split(" ")] : [];
  let n = 1;
  for (const [ch, seq] of chains) {
    for (let i = 0; i < seq.length; i += 1) {
      const res = AA3[seq[i]] ?? "ALA", x = (i * 3.8).toFixed(3);
      for (const [at, dy] of BB) rows.push(fmt === "cif"
        ? `ATOM ${n++} ${at} ${res} ${ch} ${i + 1} ${x} ${dy.toFixed(3)} 0.000 90.00 ${at[0]}`
        : `ATOM  ${String(n++).padStart(5)}  ${at.padEnd(3)} ${res} ${ch}${String(i + 1).padStart(4)}    ${x.padStart(8)}${dy.toFixed(3).padStart(8)}   0.000  1.00 85.00           ${at[0]}`);
    }
    if (fmt === "pdb") rows.push("TER");
  }
  return `${rows.join("\n")}${fmt === "pdb" ? "\nEND\n" : "\n"}`;
}

function fakeEl(tag = "div") {
  const attrs = new Map(), on = new Map(), cls = new Set();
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
    setAttribute: (k, v) => attrs.set(k, String(v)), getAttribute: (k) => attrs.get(k),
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

describe("Red-team matrix: PDB/mmCIF templates, JSON dialects, A3M, archives & models", () => {
  const pdb = synthStruct([["A", "ACDESGKL"], ["B", "MVACDE"]], "pdb");
  const cif = synthStruct([["A", "ACDESGKL"], ["B", "MVACDE"]], "cif");

  for (const [label, text, chain, query, offset, minConfidence] of [
    ["PDB A", pdb, "A", "ACDESGKL", 0, 50], ["PDB B", pdb, "B", "MVACDE", 8, 50],
    ["mmCIF A", cif, "A", "ACDESGKL", 0, 0], ["mmCIF B", cif, "B", "MVACDE", 8, 0],
  ]) it(`builds template from ${label}`, () => {
    assert.deepEqual(structureChains(text).map((c) => c.chain), ["A", "B"]);
    const built = buildTemplate({ text, chain, query, offset, tokens: 14, minConfidence, layout: "atom37" });
    assert.equal(built.slot.covered, query.length);
    assert.ok(built.slot.atoms >= query.length * 4);
  });

  it("merges PDB + mmCIF atom37 templates across chains", () => {
    const a = buildTemplate({ text: pdb, chain: "A", query: "ACDESGKL", offset: 0, tokens: 14, minConfidence: 50, layout: "atom37" });
    const b = buildTemplate({ text: cif, chain: "B", query: "MVACDE", offset: 8, tokens: 14, minConfidence: 0, layout: "atom37" });
    assert.equal(mergeAtom37Templates([a, b], 14).slot.covered, 14);
  });

  for (const [name, entities, dialect] of [
    ["server dimer+PTM+ligand", [{ type: "protein", value: "ACDESGKL", copies: 2, modifications: [{ code: "SEP", position: 5 }] }, { type: "ligand", value: "ATP", copies: 1 }], "alphafoldserver"],
    ["open SMILES case", [{ type: "protein", value: "ACDESGKL", copies: 1 }, { type: "smiles", value: "c1ccccc1", copies: 1 }], "alphafold3"],
    ["open multi-CCD+nucleic", [{ type: "dna", value: "ACGT", copies: 1, modifications: [{ code: "5CM", position: 2 }] }, { type: "rna", value: "AUGC", copies: 1 }, { type: "ligand", value: "NAG,BMA", copies: 1 }], "alphafold3"],
    ["open bonds+constraints+xl", [
      { type: "protein", value: "ACDESGKL", copies: 1 }, { type: "ligand", value: "ZN", copies: 1 },
      { type: "bond", value: "A2:SG > B1:ZN", copies: 1 }, { type: "contact", value: "A1 - B1:ZN @ 6", copies: 1 },
      { type: "pocket", value: "B: A2, A5 @ 7", copies: 1 }, { type: "crosslink", value: "DSSO: A5 - A7", copies: 1 },
    ], "alphafold3"],
  ]) it(`round-trips job JSON (${name})`, () => {
    assert.equal(entitiesProblem(entities), null);
    const req = jobRequestJson({ name: "rt", seed: 7, entities }), back = jobFromJson(req);
    assert.deepEqual([JSON.parse(req)[0].dialect, back.seed, entitiesProblem(back.entities)], [dialect, 7, null]);
    if (entities.some((e) => e.type === "smiles")) assert.equal(back.entities.find((e) => e.type === "smiles")?.value, "c1ccccc1");
    const openText = jobInputJson({ name: "rt", seed: 7, entities }), { constraints } = expandEntities(entities);
    if (entities.some((e) => e.type === "pocket")) assert.throws(() => bioemu2ContactsFromRows(constraints, openText), /not pockets/);
    if (entities.some((e) => e.type === "contact")) assert.equal(bioemu2ContactsFromRows(constraints.filter((c) => c.kind === "contact"), openText)?.length, 1);
    if (entities.some((e) => e.type === "bond")) assert.ok(bioemu2DeclaredBonds(JSON.parse(openText)).length >= 1);
  });

  it("sweeps A3M, archive zip round-trip, modifications & model family routing", async () => {
    const a3mA = ">qA\nACDESGKL\n>h1\nACDE-GKL\n", a3mB = ">qB\nMVACDE\n>h2\nMVACDK\n";
    assert.deepEqual([parseA3m(a3mA).depth, foldsAsSingleSequence(">q\nACDE\n", "ACDE"), foldsAsSingleSequence(a3mA, "ACDESGKL")], [2, true, false]);
    assert.ok(mergeJobAlignments({ unpaired: [a3mA, a3mB], paired: [null, null] }, ["ACDESGKL", "MVACDE"], ["protein", "protein"]).alignment.unpaired.includes("ACDESGKLMVACDE"));
    const archive = buildFoldArchive({
      stem: "rt", model: "AlphaFold 3", sequence: "ACDESGKL", entities: [{ type: "protein", value: "ACDESGKL", copies: 1 }],
      prediction: { pdb, chainLengths: [8], confidence: { meanPlddt: 88.5, ptm: 0.81 } },
      msas: { unpaired: [a3mA], paired: [undefined] }, templates: [{ text: cif, chain: 0, chainId: "A", source: "s.cif" }], settings: { seed: 7 },
    });
    const files = await readZip(await writeZip(archive));
    assert.deepEqual([msasFromArchive(files).chains, templatesFromArchive(files).length], [1, 1]);
    for (const fam of [...AF3_FAMILIES, ...NATIVE_AF3_FAMILIES, ...SINGLE_SEQUENCE_FAMILIES, ...BIOEMU2_FAMILIES]) assert.equal(typeof graphFamily(fam), "string");
    assert.ok(ALL_ATOM_FAMILIES.length > 0);
    assert.equal(foldModificationRows(modificationRows([{ type: "protein", value: "ACDESGKL", copies: 2, modifications: [{ code: "SEP", position: 5 }] }]))[0].modifications[0].code, "SEP");
  });
});

describe("Red-team regressions: app, tools & Python backend fixes", () => {
  it("scores-card treats null/empty/NaN/Infinity as absent and guards ranking", () => {
    const nodes = Object.fromEntries(["predictionScoresBox", "metricMeanPlddt", "metricPtm", "metricIptm", "metricIptmCell", "metricMultimer", "metricMultimerCell"].map((id) => [id, { style: {}, textContent: "" }]));
    const prev = globalThis.document; globalThis.document = { getElementById: (id) => nodes[id] ?? null };
    try {
      for (const [c, want] of [
        [{ meanPlddt: null, ptm: null, iptm: null }, ["-", "-", "none", "none", ""]],
        [{ meanPlddt: "", ptm: NaN, iptm: Infinity }, ["-", "-", "none", "none", ""]],
        [{ meanPlddt: 84.3, ptm: null, iptm: 0.72 }, ["84.3", "-", "flex", "none", ""]],
        [{ meanPlddt: 90.1, ptm: 0.8, iptm: 0.9 }, ["90.1", "0.80", "flex", "flex", "0.88"]],
      ]) {
        updateScoresCard(c);
        assert.deepEqual([nodes.metricMeanPlddt.textContent, nodes.metricPtm.textContent, nodes.metricIptmCell.style.display, nodes.metricMultimerCell.style.display, nodes.metricMultimer.textContent], want);
      }
    } finally { globalThis.document = prev; }
  });

  it("link-builder labels modification rows, rejects suffix garbage & clearSession closes on throw", async () => {
    const prev = { document: globalThis.document, Option: globalThis.Option, indexedDB: globalThis.indexedDB };
    let closed = false;
    Object.assign(globalThis, {
      document: { createElement: fakeEl, createTextNode: (t) => ({ textContent: t }) },
      Option: function Option(text, value) { return Object.assign(fakeEl("option"), { text, value }); },
      indexedDB: { open: () => { const r = { result: { transaction() { throw new Error("boom"); }, close() { closed = true; } } }; queueMicrotask(() => r.onsuccess?.()); return r; } },
    });
    try {
      const rows = [{ type: "protein", value: "ACDESGKL", copies: 1 }, { type: "ligand", value: "GOL", copies: 1 }];
      for (const [type, val] of [["modification", "A5 SEP"], ["bond", "A2:SG - B1:C1"], ["contact", "A1 - B1 @ 8"], ["pocket", "B: A1 @ 6"], ["crosslink", "DSSO: A5 - A7"]]) {
        const field = buildLinkField({ type, value: val, copies: 1 }, () => rows, () => {});
        assert.ok(field.getAttribute("aria-label") && field.getAttribute("aria-label") !== "undefined");
        assert.equal(linkText(type, linkParts(type, val, rowChains(rows))), val);
      }
      const mod = { type: "modification", value: "A5 SEP", copies: 1 }, resInput = buildLinkField(mod, () => rows, () => {}).children[0].children[1];
      resInput.value = "5abc"; resInput.dispatchEvent({ type: "input" }); assert.equal(mod.value, "A SEP");
      resInput.value = "5"; resInput.dispatchEvent({ type: "input" }); assert.equal(mod.value, "A5 SEP");
      assert.deepEqual([await clearSession(), closed], [false, true]);
    } finally { Object.assign(globalThis, prev); }
  });

  it("native-bridge ignores 403 /health and caches valid gpu-less /health", async () => {
    const prev = { document: globalThis.document, window: globalThis.window, location: globalThis.location, fetch: globalThis.fetch, setInterval: globalThis.setInterval, clearInterval: globalThis.clearInterval, localStorage: globalThis.localStorage };
    const select = Object.assign(fakeEl("select"), { value: "ef2" }), head = fakeEl("div");
    const opt = Object.assign(fakeEl("option"), { value: "ef2", hidden: false, dataset: { nativeModel: "ef2" }, closest: () => select });
    select.options = [Object.assign(fakeEl("option"), { value: "af3" }), opt];
    let healthCalls = 0, beatFn;
    Object.assign(globalThis, {
      location: { search: "?backend=native&t=tok", pathname: "/" }, window: {}, localStorage: { removeItem() {} },
      setInterval: (fn) => { beatFn = fn; return 1; }, clearInterval: () => {},
      document: { body: head, createElement: fakeEl, createTextNode: (t) => ({ textContent: t }), querySelector: () => head, querySelectorAll: () => [opt] },
      fetch: async (url) => String(url).startsWith("/health")
        ? [{ ok: false, status: 403, json: async () => ({ error: "token" }) }, { ok: true, status: 200, json: async () => ({ ok: true, backends: ["native"], models: ["ef2"], gpu: {} }) }][Math.min(healthCalls++, 1)]
        : { ok: true, status: 200, json: async () => ({ events: [], n: 0, folding: false }) },
    });
    const tick = () => new Promise((r) => setTimeout(r, 15));
    try {
      const { installNativeBridge } = await import(`../app/native-bridge.js?rt=${Date.now()}`);
      installNativeBridge(); await tick(); assert.deepEqual([opt.hidden, select.value], [false, "ef2"]);
      beatFn(); await tick(); beatFn(); await tick(); assert.equal(healthCalls, 2);
    } finally { Object.assign(globalThis, prev); }
  });

  it("Python folding, server, worker & af2 export_input enforce input/state invariants", () => {
    const pyWork = mkdtempSync(join(tmpdir(), "lf-pywork-"));
    const py = [
      "import http.client, json, os, tempfile, threading; from pathlib import Path; from localfold import folding, server, worker",
      "def must(exc, fn, *a, match=None, **k):",
      " try: fn(*a, **k); raise AssertionError((a, k))",
      " except exc as err:",
      "  if match is not None and match not in str(err): raise AssertionError((match, str(err)))",
      "for b in (False,True,1,'12',[],[1,1]): must(ValueError, folding._flags, dict(seeds=b))",
      "with tempfile.TemporaryDirectory() as td:",
      " e=Path(td)/'cf-af3'; e.write_text('#!/bin/sh\\nexit 0\\n'); e.chmod(0o755)",
      " for bt in (True,False,'10',0,-1,float('nan'),float('inf')): must(ValueError, folding.ModelRunner, 'af3', td, bin_dir=td, timeout=bt)",
      "class FW(server.Worker):", " def fold(self,p,expected_gen=None): raise OSError('broken')",
      "w=FW(); assert not hasattr(w,'_next_seq'); assert w.stop() is True and w.seq==1",
      "h=server.serve(0,'tok','127.0.0.1',w,{},local=False); port=h.server_address[1]; threading.Thread(target=h.serve_forever,daemon=True).start()",
      "try:", " def post(raw,cl=None):",
      "  c=http.client.HTTPConnection('127.0.0.1',port,timeout=5); hdr={'X-LocalFold-Token':'tok','Content-Type':'application/json'}",
      "  if cl is not None: hdr['Content-Length']=str(cl); c.putrequest('POST','/in'); [c.putheader(k,v) for k,v in hdr.items()]; c.endheaders()",
      "  else: c.request('POST','/in',body=raw,headers=hdr)",
      "  r=c.getresponse(); r.read(); c.close(); return r.status",
      " assert all(post(b)==400 for b in ('[]','null','123','\"x\"')) and post('',-5)==400 and post(json.dumps({'op':'fold','payload':[1]}))==400",
      " assert post(json.dumps({'op':'fold','payload':{}}))==500 and server.FOLDING['on'] is False",
      "finally: h.shutdown(); h.server_close()",
      "wk=worker.Worker()",
      "with tempfile.TemporaryDirectory() as td:",
      " worker.WORK=td; sentinel=Path(td)/'keep.txt'; sentinel.write_text('untouched')",
      " for bj in (None,[],{'family':'af3'},{'family':'af3','job':''},{'family':'af3','job':123},{'family':'af3','job':'{bad'},{'family':'af3','job':'[]'},{'family':'af3','job':'{\"sequences\":\"bad\"}'},{'family':'af3','job':'{\"sequences\":[{\"protein\":{\"sequence\":1}}]}'},{'family':'af3','job':'{}','entities':'bad'}):",
      "  must(worker.Refused, wk.fold, bj)",
      " assert sentinel.read_text()=='untouched'",
      " seen=[]",
      " worker.model_weights=lambda m,l:['/w']; worker.binary=lambda p:'/b'; worker.featuriser=lambda n:'/stub/'+n",
      " worker.featurise=lambda cmd,*a,**k: seen.append(cmd); worker.local_ccd=lambda: []; wk.server_for=lambda *a,**k: object()",
      " lag_err='the propagation lag must be a positive number of nanoseconds'",
      " for bl in (0,'0',-1,float('nan'),'nan',float('inf'),'inf','bad',False,True):",
      "  must(worker.Refused, wk.bioemu2, {'bioemu2Frame':'ATOM\\n','job':'{}'}, {'bioemu2-mode':'propagate','bioemu2-lag':bl}, [], '/dev/null', 1, 1, None, [], None, match=lag_err)",
      " assert seen==[] and not (Path(td)/'frame.pdb').exists()",
      " for gl, want in ((1,'--lag-ns=1.0'),(2,'--lag-ns=2.0'),('2.5','--lag-ns=2.5'),(None,'--lag-ns=1.0')):",
      "  wk.bioemu2({'bioemu2Frame':'ATOM\\n','job':'{}'}, {'bioemu2-mode':'propagate','bioemu2-lag':gl}, [], '/dev/null', 1, 1, None, [], None)",
      "  assert want in seen[-1]",
      "for bn in ('pass-bad.pdb','pass-0-of-0.pdb','contacts-bad.u8','contacts-0-of-0.u8','frame-bad.pdb','frame-1-bad.pdb'): wk.stream(bn,'/none','af3','af3',10)",
      "print('PY_OK')",
    ].join("\n");
    try {
      assert.match(execFileSync("python3", ["-c", py], { env: { ...PY_ENV, LOCALFOLD_WORK: pyWork }, encoding: "utf8" }), /PY_OK/);
    } finally { rmSync(pyWork, { recursive: true, force: true }); }
    const dir = mkdtempSync(join(tmpdir(), "lf-rt-"));
    try {
      const wDir = join(dir, "w"), outDir = join(dir, "out"), pdbPath = join(dir, "t.pdb"), exporter = join(ROOT, "tools/native-ref/af2/export_input.mjs");
      mkdirSync(wDir, { recursive: true }); writeFileSync(pdbPath, synthStruct([["A", "ACDESGKL"]], "pdb"));
      writeFileSync(join(wDir, "model.idx"), "t c/atom37_to_atom14 0 777\nt c/atom37_mask 777 777\n");
      writeFileSync(join(wDir, "model.bin"), Buffer.alloc(777 * 2 * 4));
      assert.throws(() => execFileSync("node", [exporter, outDir, `--weights=${wDir}`, "--sequence=ACDESGKL", "--template-search-chains=abc"], { stdio: "pipe" }), /not a chain number/);
      execFileSync("node", [exporter, outDir, `--weights=${wDir}`, "--sequence=ACDESGKL", `--template=${pdbPath}@0`], { stdio: "pipe" });
      assert.ok(existsSync(join(outDir, "model.idx")));
    } finally { rmSync(dir, { recursive: true, force: true }); }
  });

  it("ESMFold2 trunk cache key includes normalised chain and sorts canonically (R5 #1)", () => {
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
    // Reordering identical modifications or changing sampler settings still hits the same key
    assert.deepEqual(
      esmfold2ModificationKeys([{ chain: 1, code: "sep", position: 3 }, { chain: 0, code: "TPO", position: 2 }]),
      esmfold2ModificationKeys([{ chain: 0, code: "tpo", position: 2 }, { chain: 1, code: "SEP", position: 3 }]),
    );
    const app = readFileSync(join(ROOT, "app/app.js"), "utf8");
    const ef2 = app.slice(app.indexOf("async function foldWithEsmfold2("), app.indexOf("\nlet lastBioemu2;"));
    assert.match(ef2, /modifications:\s*esmfold2ModificationKeys\(modifications\)/);
  });

  it("template mapping survives source reconstruction and keys AF3/AF2 caches while retaining Boltz-2 realign (R5 #2)", () => {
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

    // Explicit mapping changes built template vs auto-align, while Boltz-2 realign policy still overrides it
    const pdbWithSeqres = "SEQRES   1 A    8  ALA CYS ASP GLU SER GLY LYS LEU\n" + synthStruct([["A", "ACDESGKL"]], "pdb");
    const explicit = buildTemplate({ text: cif, chain: "A", query: "ACDESGKL", tokens: 8, mapping: common.mapping });
    const auto = buildTemplate({ text: cif, chain: "A", query: "ACDESGKL", tokens: 8 });
    const boltz = buildTemplate({ text: pdbWithSeqres, chain: "A", query: "ACDESGKL", tokens: 8, mapping: common.mapping, policy: { realign: "boltz_offset" } });
    assert.equal(explicit.slot.covered, 3);
    assert.equal(auto.slot.covered, 8);
    assert.equal(boltz.slot.covered, 8);

    // Both AF3 and AF2 template cache keys distinguish undefined vs [] vs different explicit mappings
    const base = { chain: 0, kind: "upload", source: "t.cif", chainId: "A", text: cif };
    const hash = (s) => `h:${s.length}`;
    const af3Keys = [undefined, [], [[0, 2]], [[0, 3]]].map((mapping) =>
      JSON.stringify(af3TemplateKeyEntry(mapping === undefined ? base : { ...base, mapping }, hash)));
    assert.equal(new Set(af3Keys).size, 4);
    const af2Keys = [undefined, [], [[0, 2]], [[0, 3]]].map((mapping) =>
      af2TemplateKeyText([mapping === undefined ? base : { ...base, mapping }]));
    assert.equal(new Set(af2Keys).size, 4);

    // Both AF3 and AF2 template cache keys distinguish minConfidence 0 vs 50 (where coverage changes 8 -> 6)
    const mixedPdb = synthStruct([["A", "ACDESGKL"]], "pdb").split("\n").map((line) => {
      if (!line.startsWith("ATOM")) return line;
      const resSeq = Number.parseInt(line.slice(22, 26), 10);
      return resSeq <= 2 ? `${line.slice(0, 60)} 20.00${line.slice(66)}` : line;
    }).join("\n");
    assert.equal(buildTemplate({ text: mixedPdb, chain: "A", query: "ACDESGKL", tokens: 8, minConfidence: 0 }).slot.covered, 8);
    assert.equal(buildTemplate({ text: mixedPdb, chain: "A", query: "ACDESGKL", tokens: 8, minConfidence: 50 }).slot.covered, 6);
    const baseConf = { chain: 0, kind: "upload", source: "mixed.pdb", chainId: "A", text: mixedPdb };
    assert.deepEqual(
      af3TemplateKeyEntry(baseConf, hash),
      af3TemplateKeyEntry({ ...baseConf, minConfidence: 0 }, hash),
    );
    assert.notDeepEqual(
      af3TemplateKeyEntry({ ...baseConf, minConfidence: 0 }, hash),
      af3TemplateKeyEntry({ ...baseConf, minConfidence: 50 }, hash),
    );
    assert.equal(
      af2TemplateKeyText([baseConf]),
      af2TemplateKeyText([{ ...baseConf, minConfidence: 0 }]),
    );
    assert.notEqual(
      af2TemplateKeyText([{ ...baseConf, minConfidence: 0 }]),
      af2TemplateKeyText([{ ...baseConf, minConfidence: 50 }]),
    );

    const app = readFileSync(join(ROOT, "app/app.js"), "utf8");
    assert.match(app, /const common = templateSourceCommon\(template\)/);
    assert.match(app, /af3TemplateKeyEntry\(template,\s*cheapHash\)/);
    assert.match(app, /af2TemplateKeyText\(templateSources\)/);
  });

  it("entity-ui clears imported template.mapping when template file, chain, source, or kind is replaced", async () => {
    const prev = { document: globalThis.document };
    const docListeners = new Map();
    globalThis.document = {
      createElement: fakeEl,
      createTextNode: (t) => ({ textContent: t }),
      addEventListener: (k, fn) => (docListeners.get(k) ?? docListeners.set(k, []).get(k)).push(fn),
      removeEventListener: (k, fn) => {
        const list = docListeners.get(k);
        if (list) docListeners.set(k, list.filter((f) => f !== fn));
      },
    };
    const pdb8 = synthStruct([["A", "ACDESGKL"]], "pdb");
    const pdb4 = synthStruct([["A", "ACDE"]], "pdb");
    const mapped = [[0, 0], [1, 1], [5, 5]];
    try {
      const openPopup = (template) => {
        const container = fakeEl("div"), addBtn = fakeEl("button");
        const list = createEntityList(container, addBtn, {
          initial: [{ type: "protein", value: "ACDESGKL", copies: 1, template: { ...template } }],
        });
        container.querySelector(".entity-options").dispatchEvent({ type: "click" });
        return { container, list };
      };

      // 1. Replacing an 8-residue mapped upload with a 4-residue upload clears mapping so buildTemplate succeeds
      assert.throws(
        () => buildTemplate({ text: pdb4, chain: "A", query: "ACDESGKL", tokens: 8, mapping: mapped }),
        /template index 5 is past its 4 residues/,
      );
      {
        const { container, list } = openPopup({ kind: "upload", filename: "8.pdb", text: pdb8, source: "A", mapping: mapped });
        const fileInput = container.querySelector(".entity-template-file");
        fileInput.files = [{ name: "4.pdb", text: async () => pdb4 }];
        await fileInput.dispatchEvent({ type: "change" });
        const tpl = list.read()[0].template;
        assert.equal(tpl.mapping, undefined);
        const common = templateSourceCommon({ chain: 0, ...tpl });
        assert.equal("mapping" in common, false);
        const built = buildTemplate({
          text: tpl.text, chain: tpl.source, query: "ACDESGKL", tokens: 8,
          ...(common.mapping === undefined ? {} : { mapping: common.mapping }),
        });
        assert.equal(built.slot.covered, 4);
      }

      // 2. Changing the upload chain clears mapping
      {
        const { container, list } = openPopup({ kind: "upload", filename: "8.pdb", text: pdb8, source: "A", mapping: mapped });
        const chainInput = container.querySelector(".entity-template-chain");
        chainInput.value = "B";
        await chainInput.dispatchEvent({ type: "input" });
        assert.equal(list.read()[0].template.mapping, undefined);
      }

      // 3. Changing the template kind clears mapping
      {
        const { container, list } = openPopup({ kind: "upload", filename: "8.pdb", text: pdb8, source: "A", mapping: mapped });
        const kindMenu = container.querySelector(".entity-template-kind");
        kindMenu.value = "pdb";
        await kindMenu.dispatchEvent({ type: "change" });
        assert.equal(list.read()[0].template.mapping, undefined);
      }

      // 4. Editing a PDB source input clears mapping
      {
        const { container, list } = openPopup({ kind: "pdb", source: "1abc_A", mapping: mapped });
        const sourceInput = container.querySelector(".entity-template-source");
        sourceInput.value = "2def_A";
        await sourceInput.dispatchEvent({ type: "input" });
        assert.equal(list.read()[0].template.mapping, undefined);
      }

      // 5. Switching the fetched multi-chain dropdown clears mapping
      {
        const { container, list } = openPopup({
          kind: "pdb", source: "1abc_A", mapping: mapped,
          fetched: { id: "1ABC", kind: "pdb", text: pdb8, chains: [{ chain: "A", residues: 8 }, { chain: "B", residues: 4 }] },
        });
        const chainMenu = container.querySelector('[aria-label="Template chain"]');
        assert.ok(chainMenu);
        chainMenu.value = "B";
        await chainMenu.dispatchEvent({ type: "change" });
        assert.equal(list.read()[0].template.source, "1ABC_B");
        assert.equal(list.read()[0].template.mapping, undefined);
      }

      // 6. Editing/shortening the polymer query sequence clears template.mapping, while non-sequence formatting keeps it
      {
        const { container, list } = openPopup({ kind: "upload", filename: "8.pdb", text: pdb8, source: "A", mapping: mapped });
        const seqBox = container.querySelector('[aria-label="protein sequence"]');
        seqBox.value = "acdesgkl \n";
        await seqBox.dispatchEvent({ type: "input" });
        assert.deepEqual(list.read()[0].template.mapping, mapped);

        seqBox.value = "ACDE";
        await seqBox.dispatchEvent({ type: "input" });
        assert.equal(list.read()[0].template.mapping, undefined);

        const built = buildTemplate({
          text: list.read()[0].template.text, chain: "A", query: "ACDE", tokens: 4,
        });
        assert.equal(built.slot.covered, 4);
      }

      // 7. Blur-only sequence shortening on a polymer row also clears template.mapping
      {
        const { container, list } = openPopup({ kind: "upload", filename: "8.pdb", text: pdb8, source: "A", mapping: mapped });
        const seqBox = container.querySelector('[aria-label="protein sequence"]');
        seqBox.value = "ACDE";
        await seqBox.dispatchEvent({ type: "blur" });
        assert.equal(list.read()[0].template.mapping, undefined);
      }

      // 8. Upload clears template.mapping immediately before file.text() resolves and uploadGen drops out-of-order slower reads
      {
        const { container, list } = openPopup({ kind: "upload", filename: "8.pdb", text: pdb8, source: "A", mapping: mapped });
        const fileInput = container.querySelector(".entity-template-file");
        let resolveA, resolveB;
        const promiseA = new Promise((r) => { resolveA = r; });
        const promiseB = new Promise((r) => { resolveB = r; });

        fileInput.files = [{ name: "slow-A.pdb", text: () => promiseA }];
        const readA = fileInput.dispatchEvent({ type: "change" });
        // Mapping must be cleared synchronously before file A's text() resolves
        assert.equal(list.read()[0].template.mapping, undefined);
        const genA = list.read()[0].template.uploadGen;
        assert.equal(genA, 1);

        // Select file B while file A is still reading; file B resolves first
        fileInput.files = [{ name: "fast-B.pdb", text: () => promiseB }];
        const readB = fileInput.dispatchEvent({ type: "change" });
        const genB = list.read()[0].template.uploadGen;
        assert.equal(genB, 2);

        resolveB(pdb4);
        await readB;
        assert.equal(list.read()[0].template.filename, "fast-B.pdb");
        assert.equal(list.read()[0].template.text, pdb4);

        // Slow file A resolves out-of-order and must NOT overwrite file B
        resolveA(pdb8);
        await readA;
        assert.equal(list.read()[0].template.filename, "fast-B.pdb");
        assert.equal(list.read()[0].template.text, pdb4);
        assert.equal(list.read()[0].template.mapping, undefined);
      }

      // 9. Failed chosen.text() rejects cleanly, clears stale text/filename/mapping, and stale rejection ignores newer upload
      {
        const { container, list } = openPopup({ kind: "upload", filename: "8.pdb", text: pdb8, source: "A", mapping: mapped });
        const fileInput = container.querySelector(".entity-template-file");
        let rejectBad;
        const badPromise = new Promise((_, rej) => { rejectBad = rej; });

        fileInput.files = [{ name: "broken.pdb", text: () => badPromise }];
        const readBad = fileInput.dispatchEvent({ type: "change" });
        // Stale template data must be cleared synchronously on new selection
        assert.equal(list.read()[0].template.text, undefined);
        assert.equal(list.read()[0].template.filename, undefined);
        assert.equal(list.read()[0].template.mapping, undefined);

        rejectBad(new Error("permission denied"));
        await readBad;
        const afterFail = list.read()[0].template;
        assert.equal(afterFail.text, undefined);
        assert.equal(afterFail.filename, undefined);
        assert.equal(afterFail.mapping, undefined);
        assert.equal(afterFail.statusError, true);
        assert.match(afterFail.status, /broken\.pdb.*permission denied/);

        // A stale rejection from an earlier upload must not clobber a newer successful upload
        const freshInput = container.querySelector(".entity-template-file");
        let rejectSlow;
        const slowFail = new Promise((_, rej) => { rejectSlow = rej; });
        freshInput.files = [{ name: "slow-bad.pdb", text: () => slowFail }];
        const readSlow = freshInput.dispatchEvent({ type: "change" });
        freshInput.files = [{ name: "good.pdb", text: async () => pdb4 }];
        await freshInput.dispatchEvent({ type: "change" });
        rejectSlow(new Error("late failure"));
        await readSlow;
        const afterGood = list.read()[0].template;
        assert.equal(afterGood.filename, "good.pdb");
        assert.equal(afterGood.text, pdb4);
        assert.equal(afterGood.statusError, undefined);
      }
    } finally {
      globalThis.document = prev.document;
    }
  });

  it("RF3 archive token layout uses outputAsymId rather than merged model asymId on covalent complexes (R5 #5)", () => {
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
    // Reproduce: RF3 atomises bonded N3 and merges its tokens into NAG's model asym unit, corrupting raw asymId
    const corrupt = tokenLayoutFrom(batch.asymId, batch.residueIndex);
    assert.equal(corrupt.chainIds[2], "B");
    // Fix: outputAsymId keeps every polymer token (including atomised N3) on chain A and only NAG's 2 tokens on chain B
    const fixed = tokenLayoutFrom(batch.outputAsymId ?? batch.asymId, batch.residueIndex);
    const polymerTokens = fixed.chainIds.length - 2;
    assert.ok(polymerTokens > 6);
    assert.ok(fixed.chainIds.slice(0, polymerTokens).every((c) => c === "A"));
    assert.deepEqual([...new Set(fixed.resIds.slice(0, polymerTokens))], [1, 2, 3, 4, 5, 6]);
    assert.deepEqual(fixed.chainIds.slice(polymerTokens), ["B", "B"]);

    const n = fixed.chainIds.length;
    const archive = buildFoldArchive({
      stem: "rf3_cov", model: "RoseTTAFold3", sequence: "GSNTAM",
      entities: [{ type: "protein", value: "GSNTAM", copies: 1 }, { type: "ligand", value: "NAG", copies: 1 }],
      prediction: {
        pdb: synthStruct([["A", "GSNTAM"]], "pdb"), chainLengths: [6], tokens: fixed,
        confidence: { plddt: new Float32Array(n).fill(90), meanPlddt: 90, ptm: 0.8, predictedAlignedError: new Float32Array(n * n).fill(1) },
      },
    });
    const fullKey = [...archive.keys()].find((k) => k.endsWith("_full_data_0.json"));
    const full = JSON.parse(archive.get(fullKey));
    assert.ok(full.token_chain_ids.slice(0, polymerTokens).every((c) => c === "A"));
    assert.deepEqual([...new Set(full.token_res_ids.slice(0, polymerTokens))], [1, 2, 3, 4, 5, 6]);
    assert.deepEqual(full.token_chain_ids.slice(polymerTokens), ["B", "B"]);

    const app = readFileSync(join(ROOT, "app/app.js"), "utf8");
    const af3 = app.slice(app.indexOf("async function foldWithAf3("), app.indexOf("async function foldWithEsmfold2("));
    assert.match(af3, /tokenLayoutFrom\(result\.batch\.outputAsymId \?\? result\.batch\.asymId,\s*result\.batch\.residueIndex\)/);
  });
});
