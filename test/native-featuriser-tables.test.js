import { spawnSync } from "node:child_process";
import { describe, expect, it } from "../js/test/harness.js";

// Compare both pinned releases byte for byte. A missing or extra bundle is a failure.
describe("the native featurisers' generated tables", () => {
  for (const port of ["cuda", "metal"]) {
    it(`match the JavaScript registry for ${port}`, () => {
      const args = [...process.execArgv, "tools/gen-native-featuriser-tables.mjs", "--check"];
      if (port === "metal") args.push("--metal");
      const run = spawnSync(process.execPath, args, { cwd: new URL("..", import.meta.url), encoding: "utf8" });
      expect(`${run.status} ${run.stdout}${run.stderr}`.trim()).toBe(`0 ${port}/cpp/featurise/bundles.inc and crosslinkers.inc are current`);
    });
  }
});
