import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "../js/test/harness.js";
import { createEntityList } from "../app/entity-ui.js";
import { entitiesProblem } from "../js/fold/index.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const NODE_FLAGS = typeof Float16Array === "undefined" ? ["--js-float16array"] : [];

function installFakeDom() {
  class FakeElement {
    constructor(tag) {
      this.tagName = tag.toUpperCase();
      this.className = "";
      this.children = [];
      this.listeners = {};
      this.attributes = {};
      this.dataset = {};
      this.style = {};
      this.textContent = "";
      this.value = "";
      this.type = "";
      this.hidden = false;
      this.disabled = false;
      this.parentNode = null;
      this.classList = { toggle() {}, add() {}, remove() {}, contains() { return false; } };
    }
    set innerHTML(v) {
      if (v === "") this.children = [];
    }
    append(...nodes) {
      for (const n of nodes) {
        if (n && typeof n === "object") {
          n.parentNode = this;
          this.children.push(n);
        }
      }
    }
    replaceChildren(...nodes) {
      this.children = [];
      this.append(...nodes);
    }
    addEventListener(ev, fn) {
      (this.listeners[ev] ??= []).push(fn);
    }
    removeEventListener(ev, fn) {
      if (this.listeners[ev]) this.listeners[ev] = this.listeners[ev].filter((f) => f !== fn);
    }
    setAttribute(k, v) { this.attributes[k] = String(v); }
    removeAttribute(k) { delete this.attributes[k]; }
    remove() {
      if (this.parentNode) {
        this.parentNode.children = this.parentNode.children.filter((c) => c !== this);
      }
    }
    dispatch(ev) {
      for (const fn of this.listeners[ev] ?? []) fn({ target: this, stopPropagation() {} });
    }
    findAll(pred, out = []) {
      if (pred(this)) out.push(this);
      for (const c of this.children) c.findAll(pred, out);
      return out;
    }
  }
  const prevDoc = globalThis.document;
  const prevOption = globalThis.Option;
  globalThis.document = {
    createElement: (tag) => new FakeElement(tag),
    addEventListener() {},
    removeEventListener() {},
    body: new FakeElement("body"),
  };
  globalThis.Option = function Option(text = "", value = text) {
    const el = new FakeElement("option");
    el.textContent = String(text);
    el.value = String(value);
    return el;
  };
  return {
    FakeElement,
    restore() {
      globalThis.document = prevDoc;
      if (prevOption === undefined) delete globalThis.Option;
      else globalThis.Option = prevOption;
    },
  };
}

describe("entity-ui type-change state cleanup (W5L-05)", () => {
  it("clears hidden template, templates, msa, and unfolded modifications when leaving protein", () => {
    const dom = installFakeDom();
    try {
      const rows = new dom.FakeElement("div");
      const add = new dom.FakeElement("button");
      const list = createEntityList(rows, add);

      list.set([
        {
          type: "protein",
          copies: 1,
          value: "ACGTACGT",
          msa: "none",
          template: { kind: "pdb", source: "1CRN", chain: "A" },
          templates: [{ kind: "pdb", source: "1CRN", chain: "A" }],
          modifications: [{ position: 2, code: "SEP" }],
        },
        {
          type: "protein",
          copies: 1,
          value: "MKTAYIAK",
          modifications: [{ position: 3, code: "TPO" }],
        },
      ]);

      const typeSelects = rows.findAll((el) => el.className === "entity-type");
      typeSelects[0].value = "dna";
      typeSelects[0].dispatch("change");

      const read = list.read();
      expect(read[0].type).toBe("dna");
      expect(read[0].template).toBe(undefined);
      expect(read[0].templates).toBe(undefined);
      expect(read[0].msa).toBe(undefined);
      expect(read[0].modifications ?? []).toEqual([]);
      // Unrelated chain B's modification must remain intact.
      expect(read[1].modifications).toEqual([{ position: 3, code: "TPO" }]);
      expect(entitiesProblem(read)).toBe(null);
    } finally {
      dom.restore();
    }
  });

  it("does not self-delete on protein->modification and remaps sibling modifications on polymer->ligand", () => {
    const dom = installFakeDom();
    try {
      const rows = new dom.FakeElement("div");
      const add = new dom.FakeElement("button");
      const list = createEntityList(rows, add);

      list.set([{ type: "protein", copies: 1, value: "A2 SEP", modifications: [] }]);
      let typeSelects = rows.findAll((el) => el.className === "entity-type");
      typeSelects[0].value = "modification";
      typeSelects[0].dispatch("change");
      expect(list.read().length).toBe(1);
      expect(list.read()[0].type).toBe("modification");

      list.set([
        { type: "protein", copies: 1, value: "ACGTACGT", modifications: [{ position: 2, code: "SEP" }] },
        { type: "protein", copies: 1, value: "MKTAYIAK", modifications: [{ position: 3, code: "TPO" }] },
      ]);
      typeSelects = rows.findAll((el) => el.className === "entity-type");
      typeSelects[0].value = "ligand";
      typeSelects[0].dispatch("change");
      const read = list.read();
      expect(read.length).toBe(2);
      expect(read[0].type).toBe("ligand");
      expect(read[1].type).toBe("protein");
      expect(read[1].modifications).toEqual([{ position: 3, code: "TPO" }]);
    } finally {
      dom.restore();
    }
  });
});

function runExporterExpectError(scriptRelPath, extraArgs) {
  const work = mkdtempSync(join(tmpdir(), "lf-w5l06-"));
  try {
    const outDir = join(work, "out");
    let err = null;
    try {
      execFileSync(
        process.execPath,
        [...NODE_FLAGS, join(ROOT, scriptRelPath), outDir, ...extraArgs],
        { cwd: ROOT, stdio: "pipe", encoding: "utf8" },
      );
    } catch (caught) {
      err = caught;
    }
    expect(err !== null).toBe(true);
    return `${err.stdout ?? ""}\n${err.stderr ?? ""}`;
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

describe("native-ref exporter CLI validation parity (W5L-06)", () => {
  it("rejects malformed --template, --template-search-chains, and --modify in af3/export-model.mjs", () => {
    const work = mkdtempSync(join(tmpdir(), "lf-w5l06-tpl-"));
    try {
      const tpl = join(work, "t.pdb");
      writeFileSync(tpl, "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\nEND\n");
      const base = ["--no-weights", "--family=af3", "--sequence=ACDEF"];

      for (const bad of [
        `--template=${tpl}@0`,
        `--template=${tpl}:A@abc`,
        `--template=${tpl}:A@-1`,
        `--template=${tpl}:A@5`,
      ]) {
        const msg = runExporterExpectError("tools/native-ref/af3/export-model.mjs", [...base, bad]);
        expect(msg.includes("invalid --template")).toBe(true);
      }

      for (const bad of ["--template-search-chains=abc", "--template-search-chains=-1"]) {
        const msg = runExporterExpectError("tools/native-ref/af3/export-model.mjs", [...base, bad]);
        expect(msg.includes("invalid --template-search-chains")).toBe(true);
      }

      for (const bad of [
        "--modify=SEP",
        "--modify=SEP@abc",
        "--modify=SEP@0",
        "--modify=SEP@-1",
        "--modify=SEP@1@abc",
        "--modify=SEP@1@-1",
        "--modify=SEP@1@2",
      ]) {
        const msg = runExporterExpectError("tools/native-ref/af3/export-model.mjs", [...base, bad]);
        expect(msg.includes("invalid --modify")).toBe(true);
      }
    } finally {
      rmSync(work, { recursive: true, force: true });
    }
  });

  it("rejects malformed --modify in ef2/export_input.mjs", () => {
    for (const bad of [
      "--modify=SEP",
      "--modify=SEP@abc",
      "--modify=SEP@0",
      "--modify=SEP@-1",
      "--modify=SEP@1@abc",
      "--modify=SEP@1@-1",
      "--modify=SEP@1@2",
    ]) {
      const msg = runExporterExpectError("tools/native-ref/ef2/export_input.mjs", ["--sequence=ACDEF", bad]);
      expect(msg.includes("invalid --modify")).toBe(true);
    }
  });

  it("normalizes lowercase crosslinker CCD codes in af3/export-model.mjs", () => {
    const work = mkdtempSync(join(tmpdir(), "lf-w5l06-xlink-"));
    try {
      const outDir = join(work, "out");
      execFileSync(
        process.execPath,
        [
          ...NODE_FLAGS,
          join(ROOT, "tools", "native-ref", "af3", "export-model.mjs"),
          outDir,
          "--no-weights",
          "--family=af3",
          "--sequence=ACDEF",
          "--ligands=xl-dsso",
        ],
        { cwd: ROOT, stdio: "pipe", encoding: "utf8" },
      );
    } finally {
      rmSync(work, { recursive: true, force: true });
    }
  });
});
