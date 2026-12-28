import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "../js/test/harness.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const NODE_FLAGS = typeof Float16Array === "undefined" ? ["--js-float16array"] : [];

describe("ligand-only job export in native-ref JS exporters (LF-5, LF-6)", () => {
  it("exports an ESMFold2 ligand-only CCD job without an empty polymer chain", () => {
    const work = mkdtempSync(join(tmpdir(), "lf-ef2-ligand-"));
    try {
      const jobPath = join(work, "job.json");
      const outDir = join(work, "out");
      writeFileSync(jobPath, JSON.stringify({
        name: "ligand-only-ef2",
        sequences: [{ ligand: { id: "A", ccdCodes: ["ATP"] } }],
      }));
      execFileSync(
        process.execPath,
        [...NODE_FLAGS, join(ROOT, "tools", "native-ref", "ef2", "export_input.mjs"), outDir, `--job=${jobPath}`],
        { cwd: ROOT, stdio: "pipe" },
      );
      expect(statSync(join(outDir, "model.bin")).size > 0).toBe(true);
      const idx = readFileSync(join(outDir, "model.idx"), "utf8").trim().split("\n");
      expect(idx.length > 5).toBe(true);
    } finally {
      rmSync(work, { recursive: true, force: true });
    }
  });

  for (const [label, ligand] of [
    ["CCD ligand-only job", { id: "A", ccdCodes: ["ATP"] }],
    ["SMILES ligand-only job", { id: "A", smiles: "CCO" }],
  ]) {
    it(`exports an AlphaFold 3 ${label} to non-empty model.bin and model.idx`, () => {
      const work = mkdtempSync(join(tmpdir(), "lf-af3-ligand-"));
      try {
        const jobPath = join(work, "job.json");
        const outDir = join(work, "out");
        writeFileSync(jobPath, JSON.stringify({
          name: "ligand-only-af3",
          sequences: [{ ligand }],
        }));
        execFileSync(
          process.execPath,
          [
            ...NODE_FLAGS,
            join(ROOT, "tools", "native-ref", "af3", "export-model.mjs"),
            outDir,
            "--no-weights",
            "--family=af3",
            `--job=${jobPath}`,
          ],
          { cwd: ROOT, stdio: "pipe" },
        );
        expect(statSync(join(outDir, "model.bin")).size > 0).toBe(true);
        const idx = readFileSync(join(outDir, "model.idx"), "utf8").trim().split("\n");
        expect(idx.length > 20).toBe(true);
      } finally {
        rmSync(work, { recursive: true, force: true });
      }
    });
  }
});
