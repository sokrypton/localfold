import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "../js/test/harness.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const SCRIPT = join(ROOT, "tools", "native-ref", "resolve_templates.mjs");
const SAMPLE_PDB = [
  "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C",
  "END",
].join("\n") + "\n";

function runResolve(source, kind = "upload") {
  const work = mkdtempSync(join(tmpdir(), "lf-tpl-"));
  try {
    const reqPath = join(work, "request.json");
    const outDir = join(work, "templates");
    const template = kind === "upload"
      ? { kind, source, text: SAMPLE_PDB, filename: "t.pdb" }
      : { kind, source };
    writeFileSync(reqPath, JSON.stringify({
      entities: [{
        type: "protein",
        copies: 1,
        value: "ACDEF",
        template,
      }],
    }));
    return execFileSync(process.execPath, [SCRIPT, reqPath, outDir], {
      cwd: ROOT,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

describe("resolve_templates.mjs chainId validation (W3-LF-1)", () => {
  it("accepts safe upload chainIds and empty chainId", () => {
    for (const chainId of ["", "A", "A_1", "B-2"]) {
      const out = JSON.parse(runResolve(chainId).trim().split("\n").pop());
      expect(out.length).toBe(1);
      expect(out[0].chainId).toBe(chainId === "" ? null : chainId);
    }
  });

  it("rejects delimiter-injected, newline, and traversal chainIds", () => {
    for (const bad of ["A@0+/etc/passwd:A", "A,B", "A&B", "A:B", "..", ".", "A/B", "A\nB"]) {
      let failed = false;
      try {
        runResolve(bad);
      } catch (err) {
        failed = true;
        expect(String(err.stderr || "")).toContain("invalid template chain ID");
      }
      expect(failed).toBe(true);
    }
  });

  it("rejects bad pdb/afdb chainIds before network fetch", () => {
    for (const [kind, source, expected] of [
      ["pdb", "1abc_A,B", "is not a PDB entry"],
      ["afdb", "P00533_A@0+/etc/passwd", "is not a UniProt accession"],
    ]) {
      let failed = false;
      try {
        runResolve(source, kind);
      } catch (err) {
        failed = true;
        expect(String(err.stderr || "")).toContain(expected);
      }
      expect(failed).toBe(true);
    }
  });
});
