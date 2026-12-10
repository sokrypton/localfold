import { readFileSync } from "node:fs";
import { describe, expect, it } from "../web/test/harness.js";

/**
 * An installed wheel carries ONE featuriser binary (bin/cf-fetch) and localfold/serve.py links it under each tool's
 * name (FEATURISERS). The worker runs those tools by name - featuriser("<name>") - so a name the worker calls and the
 * wheel does not link is a fold that dies with "<name> is not built" on every installed wheel and on no checkout,
 * where cuda/build.sh links them all. bioemu2-featurise and msa-search were missing exactly that way.
 */
describe("the wheel's featuriser names", () => {
  it("cover every featuriser the worker runs", () => {
    const repo = new URL("..", import.meta.url).pathname;
    const worker = readFileSync(`${repo}python/localfold/worker.py`, "utf8");
    const serve = readFileSync(`${repo}python/localfold/serve.py`, "utf8");
    const called = [...new Set([...worker.matchAll(/featuriser\("([a-z0-9-]+)"\)/g)].map((m) => m[1]))].sort();
    const tuple = serve.match(/^FEATURISERS = \(([^)]*)\)/m);
    expect(tuple !== null).toBe(true);
    const linked = [...tuple[1].matchAll(/"([a-z0-9-]+)"/g)].map((m) => m[1]);
    expect(called.length > 0).toBe(true);
    expect(called.filter((name) => !linked.includes(name))).toEqual([]);
  });
});
