import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { chainLetter } from "../js/fold/input/entities.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const AA3 = { A: "ALA", C: "CYS", D: "ASP", E: "GLU", G: "GLY", K: "LYS", L: "LEU", S: "SER" };
const BB = [["N", -0.6], ["CA", 0], ["C", 0.6], ["O", 1.2]];

function synthPdb(chain, seq) {
  const rows = [];
  let n = 1;
  for (let i = 0; i < seq.length; i += 1) {
    const res = AA3[seq[i]] ?? "ALA";
    const x = (i * 3.8).toFixed(3);
    for (const [at, dy] of BB) {
      rows.push(
        `ATOM  ${String(n++).padStart(5)}  ${at.padEnd(3)} ${res} ${chain}${String(i + 1).padStart(4)}    `
        + `${x.padStart(8)}${dy.toFixed(3).padStart(8)}   0.000  1.00 85.00           ${at[0]}`,
      );
    }
  }
  return `${rows.join("\n")}\nTER\nEND\n`;
}

test("af2/export_input.mjs validates --template-search-chains and accepts --template=<path>@0 without a chain suffix", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "lf-af2-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const wDir = join(dir, "w");
  const outDir = join(dir, "out");
  const pdbPath = join(dir, "t.pdb");
  const exporter = join(ROOT, "tools/native-ref/af2/export_input.mjs");
  mkdirSync(wDir, { recursive: true });
  writeFileSync(pdbPath, synthPdb("A", "ACDESGKL"));
  writeFileSync(join(wDir, "model.idx"), "t c/atom37_to_atom14 0 777\nt c/atom37_mask 777 777\n");
  writeFileSync(join(wDir, "model.bin"), Buffer.alloc(777 * 2 * 4));

  for (const bad of ["abc", "-1", "1.5"]) {
    assert.throws(
      () => execFileSync(process.execPath, [exporter, outDir, `--weights=${wDir}`, "--sequence=ACDESGKL", `--template-search-chains=${bad}`], { stdio: "pipe" }),
      /not a chain number/,
    );
  }
  execFileSync(process.execPath, [exporter, outDir, `--weights=${wDir}`, "--sequence=ACDESGKL", `--template=${pdbPath}@0`], { stdio: "pipe" });
  assert.ok(existsSync(join(outDir, "model.idx")));
});

for (const [index, expected] of [[25, "Z"], [26, "AA"], [27, "AB"], [702, "AAA"]]) {
  test(`bioemu2/export_input.mjs uses multi-letter chainLetter(${index}) -> ${expected}`, () => {
    const src = readFileSync(join(ROOT, "tools/native-ref/bioemu2/export_input.mjs"), "utf8");
    assert.match(src, /id:\s*chainLetter\(i\)/);
    assert.equal(chainLetter(index), expected);
  });
}

test("bioemu2/export_input.mjs exports >26 --sequence chains with AA/AB IDs instead of ASCII punctuation", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "lf-bioemu2-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const outDir = join(dir, "out");
  const exporter = join(ROOT, "tools/native-ref/bioemu2/export_input.mjs");
  const seq28 = Array.from({ length: 28 }, () => "AA").join(":");
  const res = spawnSync(process.execPath, [exporter, outDir, `--sequence=${seq28}`], { encoding: "utf8" });
  assert.equal(res.status, 0, res.stderr);
  const conf = JSON.parse(readFileSync(join(outDir, "confidence.template.json"), "utf8"));
  const chains = [...new Set(conf.token_chain_ids)];
  assert.equal(chains.length, 28);
  assert.equal(chains[25], "Z");
  assert.equal(chains[26], "AA");
  assert.equal(chains[27], "AB");
});

for (const [kind, mapping, pluralKey] of [
  ["upload", []], ["upload", [[4, 0]]], ["upload", null], ["none", []],
  ["upload", [], "mapping"], ["upload", [4], "queryIndices"], ["upload", [0], "templateIndices"], ["none", [], "mapping"],
]) {
  test(`resolve_templates.mjs handles ${kind} ${pluralKey ?? "single"} ${JSON.stringify(mapping)}`, (t) => {
    const template = { kind, text: "data_x", [pluralKey ?? "mapping"]: mapping };
    const entities = [{
      type: "protein", value: "AAAAA", copies: 1,
      ...(pluralKey ? { templates: [{ kind: "none" }, template] } : { template }),
    }];
    const dir = mkdtempSync(join(tmpdir(), "lf-tpl-"));
    t.after(() => rmSync(dir, { recursive: true, force: true }));
    const request = join(dir, "request.json");
    writeFileSync(request, JSON.stringify({ entities }));
    const script = join(ROOT, "tools/native-ref/resolve_templates.mjs");
    const result = spawnSync(process.execPath, [script, request, dir], { encoding: "utf8" });
    if (kind === "none" || mapping === null) {
      assert.equal(result.status, 0, result.stderr);
    } else {
      assert.notEqual(result.status, 0);
      assert.match(result.stderr, /cannot preserve explicit residue mappings/);
    }
  });
}
