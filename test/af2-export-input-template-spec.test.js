import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const EXPORTER = join(ROOT, "tools/native-ref/af2/export_input.mjs");

function makeMinimalWeights(dir) {
  const n = 21 * 37;
  const atom37ToAtom14 = new Int32Array(n);
  const atom37Mask = new Float32Array(n);
  atom37Mask.fill(1);
  const bin = Buffer.concat([
    Buffer.from(atom37ToAtom14.buffer),
    Buffer.from(atom37Mask.buffer),
  ]);
  writeFileSync(join(dir, "model.bin"), bin);
  writeFileSync(join(dir, "model.idx"), [
    "m meta/multimer 1",
    `i c/atom37_to_atom14 0 ${n}`,
    `t c/atom37_mask ${n} ${n}`,
  ].join("\n") + "\n");
}

function makeTinyPdb(path, chain = "A") {
  const lines = [
    `ATOM      1  N   ALA ${chain}   1       0.000   0.000   0.000  1.00 90.00           N`,
    `ATOM      2  CA  ALA ${chain}   1       1.458   0.000   0.000  1.00 90.00           C`,
    `ATOM      3  C   ALA ${chain}   1       2.009   1.420   0.000  1.00 90.00           C`,
    `ATOM      4  O   ALA ${chain}   1       1.251   2.390   0.000  1.00 90.00           O`,
    `ATOM      5  N   ALA ${chain}   2       3.320   1.540   0.000  1.00 90.00           N`,
    `ATOM      6  CA  ALA ${chain}   2       3.960   2.840   0.000  1.00 90.00           C`,
    `ATOM      7  C   ALA ${chain}   2       5.470   2.730   0.000  1.00 90.00           C`,
    `ATOM      8  O   ALA ${chain}   2       6.040   1.650   0.000  1.00 90.00           O`,
    `ATOM      9  N   ALA ${chain}   3       6.120   3.880   0.000  1.00 90.00           N`,
    `ATOM     10  CA  ALA ${chain}   3       7.560   3.920   0.000  1.00 90.00           C`,
    `ATOM     11  C   ALA ${chain}   3       8.050   5.350   0.000  1.00 90.00           C`,
    `ATOM     12  O   ALA ${chain}   3       7.260   6.290   0.000  1.00 90.00           O`,
    "END",
  ];
  writeFileSync(path, lines.join("\n") + "\n");
}

describe("AF2 export_input.mjs --template spec parsing", () => {
  it("accepts path@chain without a ':chain' suffix", () => {
    const tmp = mkdtempSync(join(tmpdir(), "af2-tpl-spec-"));
    try {
      const weights = join(tmp, "weights");
      const out = join(tmp, "out");
      const pdb = join(tmp, "tpl.pdb");
      mkdirSync(weights);
      makeMinimalWeights(weights);
      makeTinyPdb(pdb, "A");
      const stdout = execFileSync(process.execPath, [
        EXPORTER, out,
        "--sequence=AAA:AAA",
        `--weights=${weights}`,
        "--recycles=0",
        `--template=${pdb}@1`,
      ], { encoding: "utf8" });
      assert.match(stdout, /3 residues/);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("rejects empty or missing @<query chain> indices instead of silently defaulting to 0", () => {
    const tmp = mkdtempSync(join(tmpdir(), "af2-tpl-spec-"));
    try {
      const weights = join(tmp, "weights");
      const out = join(tmp, "out");
      const pdb = join(tmp, "tpl.pdb");
      mkdirSync(weights);
      makeMinimalWeights(weights);
      makeTinyPdb(pdb, "A");
      assert.throws(() => execFileSync(process.execPath, [
        EXPORTER, out,
        "--sequence=AAA:AAA",
        `--weights=${weights}`,
        "--recycles=0",
        `--template=${pdb}:A@`,
      ], { encoding: "utf8", stdio: "pipe" }), /not a chain number/);
      assert.throws(() => execFileSync(process.execPath, [
        EXPORTER, out,
        "--sequence=AAA:AAA",
        `--weights=${weights}`,
        "--recycles=0",
        `--template=${pdb}:A@0+${pdb}:A`,
      ], { encoding: "utf8", stdio: "pipe" }), /not a chain number/);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("handles colons in directory paths when parsing path:chain specs", () => {
    const tmp = mkdtempSync(join(tmpdir(), "af2-tpl-spec-"));
    try {
      const weights = join(tmp, "weights");
      const out = join(tmp, "out");
      const sub = join(tmp, "dir:1@2");
      const pdb = join(sub, "tpl.pdb");
      mkdirSync(weights);
      mkdirSync(sub);
      makeMinimalWeights(weights);
      makeTinyPdb(pdb, "A");
      const stdout = execFileSync(process.execPath, [
        EXPORTER, out,
        "--sequence=AAA",
        `--weights=${weights}`,
        "--recycles=0",
        `--template=${pdb}:A`,
      ], { encoding: "utf8" });
      assert.match(stdout, /3 residues/);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});
