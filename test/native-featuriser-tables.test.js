import { spawnSync } from "node:child_process";
import { describe, expect, it } from "../web/test/harness.js";

/**
 * cuda/cpp/featurise/bundles.inc and crosslinkers.inc are GENERATED from the page's registry and crosslinker table
 * (tables.inc and dialects.inc were too, until the split: colabfold-cpp maintains them now). Before the split, tables.inc
 * was generated from the JavaScript featuriser's own data - the reference conformers, the
 * element symbols, the MSA alphabet and every family's featuriser conventions (tools/gen-native-featuriser-tables.mjs)
 * - so the native featurisers build what the page builds. A change to any of those without regenerating leaves the
 * native side on the old data while every fold still runs; this fails instead. (The featurisers themselves are held
 * to the JavaScript byte for byte by tools/check-native-featuriser.py.)
 */
describe("the native featurisers' generated tables", () => {
  it("are current with the JavaScript they are generated from", () => {
    const repo = new URL("..", import.meta.url).pathname;
    const run = spawnSync(process.execPath, [...process.execArgv, `${repo}tools/gen-native-featuriser-tables.mjs`, "--check"],
                          { encoding: "utf8" });
    expect(`${run.status} ${run.stdout}${run.stderr}`.trim()).toBe("0 cuda/cpp/featurise/bundles.inc and crosslinkers.inc are current");
  });
});
