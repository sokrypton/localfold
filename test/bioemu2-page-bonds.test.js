/**
 * The page's BioEmu2 physicality report and LINK records state every declared bond - a coordination (metalc) bond's
 * too, as the native exporters do - through bioemu2DeclaredBonds: the job's `bondedAtomPairs` no longer carries a
 * metalc bond, which the features leave out, so reading it alone dropped the bond from both.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, it } from "../js/test/harness.js";

describe("the page's BioEmu2 declared bonds", () => {
  it("are read through bioemu2DeclaredBonds, by the physicality report and the LINK records", () => {
    const app = readFileSync(new URL("../app/app.js", import.meta.url), "utf8");
    assert.equal(/featurised\.job\??\.bondedAtomPairs/.test(app), false);
    assert.equal((app.match(/bioemu2DeclaredBonds\(featurised\.job\)/g) ?? []).length, 2);
  });
});
