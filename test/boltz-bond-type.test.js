// Boltz-2's bond-type rows are genuine Boltz-2's own (boltz 2.2.1, boltz/data/tokenize/boltz2.py: type + 1 over
// OTHER, SINGLE, DOUBLE, TRIPLE, AROMATIC, COVALENT): measured on CASP17 9yv2's A1CZA, genuine Boltz-2 fed
// {single: 2, double: 3, aromatic: 5} where this port fed the bond codes {1, 2, 4} as they were.
import { test } from "node:test";
import assert from "node:assert/strict";
import { boltzBondType, boltzBondTypes } from "../shared/af3/boltz-bond-type.js";

test("a bond code is Boltz-2's type row plus nothing else: single 2, double 3, triple 4, aromatic 5, covalent 6", () => {
  assert.deepEqual([0, 1, 2, 3, 4, 5].map(boltzBondType), [0, 2, 3, 4, 5, 6]);
});
test("no bond, and a code out of range, stay row 0 (the learned no-bond constant)", () => {
  assert.equal(boltzBondType(0), 0); assert.equal(boltzBondType(-1), 0); assert.equal(boltzBondType(9), 0);
  assert.deepEqual(Array.from(boltzBondTypes(new Float32Array([0, 1, 4, 5]))), [0, 2, 5, 6]);
});
