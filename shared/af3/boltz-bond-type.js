/**
 * Boltz-2's bond-type embedding row from this port's bond code (`bondOrderMatrix`: 1 single, 2 double, 3 triple,
 * 4 aromatic, 5 covalent; 0 no bond). Genuine Boltz-2 feeds `bond_type_ids + 1` (boltz/data/tokenize/boltz2.py,
 * "bond['type'] + 1" over const.py's OTHER, SINGLE, DOUBLE, TRIPLE, AROMATIC, COVALENT) and af3-any-model's model adds
 * the same one ((orders + 1) in network/evoformer.py's token_bond_type_matrix), so a single bond is row 2 and an
 * aromatic one row 5. 🔴 The code went in as it is until 2026-12-03 - a single bond read as OTHER and an aromatic ring
 * as TRIPLE, in every Boltz-2 fold with a ligand: CASP17 9yv2's A1CZA was placed in 4 of 25 samples against genuine
 * Boltz-2's 23 (21 with the row right). Only Boltz-2 reads the embedding (`tokenBondsTypeEmbed`).
 */
export const boltzBondType = (code) => (code > 0 && code < 6 ? code + 1 : 0);
export const boltzBondTypes = (orders) => Float32Array.from(orders, (code) => boltzBondType(code | 0));
