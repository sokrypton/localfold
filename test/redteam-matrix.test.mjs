/**
 * Parametrized Round-4 red-team matrix: sweeps programmatic PDB, mmCIF, JSON
 * and A3M inputs across models, dialects, chemistry, templates, constraints and
 * regression checks for app, native-ref, and Python worker/broker/folding fixes.
 */
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import {
  AF3_FAMILIES, ALL_ATOM_FAMILIES, BIOEMU2_FAMILIES, NATIVE_AF3_FAMILIES, SINGLE_SEQUENCE_FAMILIES,
  bioemu2ContactsFromRows, bioemu2DeclaredBonds, buildFoldArchive, buildTemplate, entitiesProblem,
  expandEntities, foldModificationRows, foldsAsSingleSequence, graphFamily, jobFromJson, jobInputJson,
  mergeAtom37Templates, mergeJobAlignments, modificationRows, msasFromArchive, parseA3m, readZip,
  rowChains, structureChains, templatesFromArchive, writeZip,
} from "../js/fold/index.js";
import { jobRequestJson } from "../js/fold/input/job-json.js";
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
  return {
    tagName: tag.toUpperCase(), style: {}, dataset: {}, value: "", textContent: "", hidden: false,
    children: [], options: [], focus() {}, querySelector: () => null, querySelectorAll: () => [], closest: () => null,
    setAttribute: (k, v) => attrs.set(k, String(v)), getAttribute: (k) => attrs.get(k),
    append(...ns) { this.children.push(...ns); for (const n of ns) if (n?.tagName === "OPTION") this.options.push(n); },
    replaceChildren(...ns) { this.children = [...ns]; this.options = ns.filter((n) => n?.tagName === "OPTION"); },
    addEventListener: (k, fn) => (on.get(k) ?? on.set(k, []).get(k)).push(fn),
    dispatchEvent: (ev) => { for (const fn of on.get(ev.type) ?? []) fn(ev); },
    insertBefore(n) { this.children.unshift(n); }, classList: { toggle: (c, b) => (b ? cls.add(c) : cls.delete(c)) },
  };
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
    const py = [
      "import http.client, json, tempfile, threading; from pathlib import Path; from localfold import folding, server, worker",
      "def must(exc, fn, *a, **k):",
      " try: fn(*a, **k); raise AssertionError((a, k))",
      " except exc: pass",
      "for b in (False,True,1,'12',[],[1,1]): must(ValueError, folding._flags, dict(seeds=b))",
      "with tempfile.TemporaryDirectory() as td:",
      " e=Path(td)/'cf-af3'; e.write_text('#!/bin/sh\\nexit 0\\n'); e.chmod(0o755)",
      " for bt in (True,False,'10',0,-1,float('nan'),float('inf')): must(ValueError, folding.ModelRunner, 'af3', td, bin_dir=td, timeout=bt)",
      "class FW(server.Worker):", " def fold(self,p): raise OSError('broken')",
      "w=FW(); assert (w._next_seq(),w._next_seq())==(0,1); w.stop(); assert w._next_seq()==3",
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
      "for bj in ({'family':'af3'},{'family':'af3','job':''},{'family':'af3','job':123}): must(worker.Refused, wk.fold, bj)",
      "worker.model_weights=lambda m,l:['/w']; worker.binary=lambda p:'/b'; wk.server_for=lambda *a,**k:object()",
      "with tempfile.TemporaryDirectory() as td:",
      " worker.WORK=td",
      " for bl in (0,'0',-1,'abc','inf','nan'): must(worker.Refused, wk.bioemu2, {'bioemu2Frame':'ATOM\\n','job':'{}'}, {'bioemu2-mode':'propagate','bioemu2-lag':bl}, [], '/dev/null', 1, 1, None, [], None)",
      "for bn in ('pass-bad.pdb','pass-0-of-0.pdb','contacts-bad.u8','contacts-0-of-0.u8','frame-bad.pdb','frame-1-bad.pdb'): wk.stream(bn,'/none','af3','af3',10)",
      "print('PY_OK')",
    ].join("\n");
    assert.match(execFileSync("python3", ["-c", py], { env: PY_ENV, encoding: "utf8" }), /PY_OK/);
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
});
