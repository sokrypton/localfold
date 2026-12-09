// AlphaFold 3's multi-chain template rules (af3-any-model's AF3 batch on 1BRS A + D, 2026-12-09; colabfold-cuda#5):
// a template chain is read whole (_entity_poly_seq), so an aligned residue without coordinates keeps its restype with
// no atoms; and a chain a template does not cover is zeros, not the gap. The other families keep this port's rules
// (templateResolvedOnly, templateUncoveredChainGap) until each is held to its own featuriser.
import { test } from "node:test";
import assert from "node:assert/strict";
import { residuesFromCif } from "../web/template-source.js";
import { parseCIFPolySeq } from "../shared/input/mmcif-atoms.js";
import { slotCodes, GAP_RESTYPE } from "../webgl/af3/trunk/template.js";
import { ALPHAFOLD3, BOLTZ2, templatePolicyFor } from "../shared/af3/dialect.js";

// a three-residue entity, residue 1 (ALA) unresolved; GLY 2 and SER 3 have atoms
const CIF = `data_t
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
_entity_poly_seq.hetero
1 1 ALA n
1 2 GLY n
1 3 SER n
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N GLY A 1 2 0.0 0.0 0.0 1.0 2 A 1
ATOM 2 C CA GLY A 1 2 1.5 0.0 0.0 1.0 2 A 1
ATOM 3 N N SER A 1 3 3.0 0.0 0.0 1.0 3 A 1
ATOM 4 C CA SER A 1 3 4.5 0.0 0.0 1.0 3 A 1
#
`;

test("the entity's whole sequence is read", () => {
  assert.deepEqual(parseCIFPolySeq(CIF).get("1"), [[1, "ALA"], [2, "GLY"], [3, "SER"]]);
});

test("AF3 keeps an unresolved residue (restype, no atoms); a family reading resolved residues only does not", () => {
  const whole = residuesFromCif(CIF, "A", templatePolicyFor(ALPHAFOLD3));
  assert.equal(whole.sequence, "AGS");
  assert.deepEqual(whole.residues.map((r) => [r.labelSeq, r.atoms.size]), [[1, 0], [2, 2], [3, 2]]);
  const resolved = residuesFromCif(CIF, "A", templatePolicyFor(BOLTZ2));
  assert.equal(resolved.sequence, "GS");
});

test("a chain a template does not cover: zeros for AF3, the gap where the family keeps it", () => {
  // tokens 0-1 chain 1 (covered: restypes 0 and 7), tokens 2-3 chain 2 (no template: GAP in the slot)
  const template = { aatype: [0, 7, GAP_RESTYPE, GAP_RESTYPE], atomMask: [1, 1, 0, 0], atomPositions: new Array(12).fill(0) };
  const input = { template, tokens: 4, slot: 0, firstEmpty: 1, asymId: [1, 1, 2, 2] };
  assert.deepEqual(Array.from(slotCodes(input)), [0, 7, 0, 0]);
  assert.deepEqual(Array.from(slotCodes({ ...input, templateUncoveredChainGap: true })), [0, 7, GAP_RESTYPE, GAP_RESTYPE]);
  // a covered chain's unaligned residue stays the gap under both
  const partial = { ...template, aatype: [0, GAP_RESTYPE, GAP_RESTYPE, GAP_RESTYPE] };
  assert.deepEqual(Array.from(slotCodes({ ...input, template: partial })), [0, GAP_RESTYPE, 0, 0]);
});
