// colabfold-cpp#3: a template atom at occupancy 0 is still a template atom (AlphaFold 3's rule: its template atom mask
// is 1 for every atom present); the native reader (templates.h) and this one agree
import { test } from "node:test";
import assert from "node:assert/strict";
import { residuesFromCif } from "../web/template-source.js";

const CIF = `data_zero_occupancy
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
ATOM N ALA A 1 10 12 13 0.00
ATOM CA ALA A 1 11 12 13 0.00
ATOM N GLY A 2 13 12 13 0.00
ATOM CA GLY A 2 14 12 13 0.00
`;

test("a template deposited at occupancy 0 keeps its atoms", () => {
  const s = residuesFromCif(CIF, "A");
  assert.equal(s.sequence, "AG");
  assert.deepEqual(s.residues.map((r) => r.atoms.size), [2, 2]);
});
