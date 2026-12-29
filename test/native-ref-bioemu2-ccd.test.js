/**
 * BioEmu2's native input exporter resolves vendored CCD fixtures offline from
 * `<repo>/js/tools/fixtures/ccd/<code>.cif` without touching the network or cache.
 */
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, it } from "../js/test/harness.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const EXPORTER = join(ROOT, "tools", "native-ref", "bioemu2", "export_input.mjs");
const BLOCK_FETCH = "data:text/javascript," + encodeURIComponent(
  'globalThis.fetch = async (url) => { throw new Error(`offline fetch blocked: ${url}`); };',
);

describe("tools/native-ref/bioemu2/export_input.mjs CCD fixture resolution", () => {
  it("resolves vendored CCD fixtures like ATP offline without hitting cache or network", () => {
    const dir = mkdtempSync(join(tmpdir(), "localfold-bioemu2-ccd-"));
    try {
      const home = join(dir, "home");
      const out = join(dir, "out");
      const jobPath = join(dir, "job.json");
      mkdirSync(home, { recursive: true });
      writeFileSync(jobPath, JSON.stringify({
        sequences: [
          { protein: { id: "A", sequence: "ACDE" } },
          { ligand: { id: "B", ccdCodes: ["ATP"] } },
        ],
      }));

      execFileSync(process.execPath, [
        `--import=${BLOCK_FETCH}`,
        EXPORTER,
        out,
        `--job=${jobPath}`,
      ], {
        cwd: ROOT,
        env: { ...process.env, HOME: home },
        stdio: "pipe",
      });

      assert.equal(existsSync(join(out, "model.idx")), true);
      assert.equal(existsSync(join(out, "model.bin")), true);
      const pdbTemplate = readFileSync(join(out, "pdb.template"), "utf8");
      assert.match(pdbTemplate, /HETATM.*ATP/);
      assert.equal(existsSync(join(home, ".cache", "localfold", "ccd", "ATP.cif")), false);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
