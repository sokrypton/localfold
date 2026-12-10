/**
 * 🔴 A ONE-TOKEN MODIFIED RESIDUE WIDER THAN A TOKEN (Boltz-2's `modifiedAsOneToken`) LOST ITS ATOMS PAST SLOT 24 -
 * a 5' GTP most of its base - with a console warning. cf-af3 widens the token (--wide-tokens, colabfold-cpp b7ceb58);
 * the page's kernels are built for 24 slots, so the page refuses it by name (`refuseDroppedAtoms`), and the reference
 * exporter keeps the native featuriser's warning.
 */
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { featuriseProtein } from "../shared/af3/featurise/featurise.js";
import { parseCcdComponent } from "../shared/af3/featurise/ccd-component.js";

const ATP = parseCcdComponent(readFileSync(new URL("../tools/fixtures/ccd/ATP.cif", import.meta.url), "utf8"));

describe("a one-token modified residue past 24 atoms", () => {
  const options = { modifications: [{ chain: 0, position: 2, ...ATP }], modifiedAsOneToken: true };
  it("is refused by name where the page asks", () => {
    assert.throws(() => featuriseProtein("GAG", { ...options, refuseDroppedAtoms: true }),
                  /ATP has more atoms than one token's 24 slots/);
  });
  it("is cut, as the native featuriser cuts it, where nobody asks", () => {
    const warn = console.warn;
    console.warn = () => {};
    try { assert.equal(featuriseProtein("GAG", options).tokens, 3); } finally { console.warn = warn; }
  });
});
