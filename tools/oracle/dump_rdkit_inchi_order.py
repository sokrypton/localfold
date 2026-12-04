"""RDKit's InChI round trip - the molecule BioEmu2 builds a SMILES ligand from.

    /home/ubuntu/.venv-rdkit/bin/python tools/oracle/dump_rdkit_inchi_order.py [--ccd <components.cif> [--sample N]]

🔴 AN ORACLE, NOT A DEPENDENCY. BioEmu2's featuriser (af3-any-model's
bioemu2_features.py, `smiles_template`, after microsoft/bioemu2) reads a SMILES
ligand as

    mol = Chem.MolFromInchi(Chem.MolToInchi(Chem.MolFromSmiles(smiles)))
    mol_h = Chem.AddHs(mol)
    for idx in Chem.CanonicalRankAtoms(mol_h):          # a rank VALUE used as an INDEX
        el = mol_h.GetAtomWithIdx(idx).GetSymbol().upper(); counter[el] += 1
        mol_h.GetAtomWithIdx(idx).SetProp('name', f'{el}{counter[el]}')
    mol = Chem.RemoveAllHs(mol_h)

so the atom ORDER, elements, charges, hydrogens, bonds and names of the ligand
are the InChI round trip's: InChI's canonical numbering, its mobile-hydrogen
tautomer (an amide comes back as an imidic acid) and its charge
normalisation. `shared/chem/inchi-order.js` (and its C++ twin in
colabfold-cuda's cpp/featurise/inchi_order.h) rebuild that molecule without
RDKit or the InChI library; `tools/check-inchi-order.mjs` holds them to what
this writes.

Each record carries the InChI and its AuxInfo (whose /N layer says which input
atom took each canonical number - the `order` the port reports), the round
trip's molecule (RDKit's atoms, their total hydrogens, its bonds in RDKit's
order with their types), and the BioEmu2 template computed exactly as above.
Every molecule is re-written by RDKit itself, as the canonical-rank dump does:
the round trip must not depend on how a SMILES was written.
"""

import json
import os
import sys

from rdkit import Chem, RDLogger, rdBase

RDLogger.DisableLog("rdApp.*")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "oracle"))
from dump_rdkit_smiles import CORPUS  # noqa: E402
from dump_rdkit_canon_rank import EXTRA as RANK_EXTRA, ccd_sample  # noqa: E402

# 🔴 WHAT THE ROUND TRIP REWRITES, each for the part of InChI it reaches.
EXTRA = [
    # mobile hydrogen: the tautomer InChI restores is not the one written
    ("formamide", "NC=O"),
    ("urea", "NC(N)=O"),
    ("n_methylacetamide", "CNC(C)=O"),
    ("lactam", "O=C1CCCN1"),
    ("guanidine", "NC(N)=N"),
    ("guanidinium", "NC(N)=[NH2+]"),
    ("amidine", "CC(=N)N"),
    ("acetamidinium", "CC(N)=[NH2+]"),
    ("histidine_like", "Cc1c[nH]cn1"),
    ("benzimidazole", "c1ccc2[nH]cnc2c1"),
    ("pyrazole", "c1cc[nH]n1"),
    ("triazole_124", "c1nc[nH]n1"),
    ("triazole_123", "c1c[nH]nn1"),
    ("hydroxypyridine", "Oc1ccccn1"),
    ("4_pyridone", "O=c1cc[nH]cc1"),
    ("cytosine", "Nc1cc[nH]c(=O)n1"),
    ("guanine", "Nc1nc2[nH]cnc2c(=O)[nH]1"),
    ("thymine", "Cc1c[nH]c(=O)[nH]c1=O"),
    ("adenine", "Nc1ncnc2[nH]cnc12"),
    ("acetone", "CC(C)=O"),                           # keto: not a mobile H in standard InChI
    ("enol", "CC(O)=C"),
    ("acetylacetone", "CC(=O)CC(C)=O"),
    ("thioamide", "CC(N)=S"),
    ("thiourea", "NC(N)=S"),
    ("hydroxamic", "CC(=O)NO"),
    ("oxime_mobile", "CC(C)=NO"),
    ("hydrazone", "CC=NN"),
    ("sulfonamide_aryl", "NS(=O)(=O)c1ccccc1"),
    ("carbamic", "NC(=O)O"),
    ("barbiturate", "O=C1CC(=O)NC(=O)N1"),
    ("imide", "O=C1CCC(=O)N1"),
    ("tetrazole_5_methyl", "Cc1nn[nH]n1"),
    # charges: protons added or removed, charges moved
    ("methylammonium", "C[NH3+]"),
    ("trimethylammonium", "C[NH+](C)C"),
    ("anilinium", "[NH3+]c1ccccc1"),
    ("pyridinium", "c1cc[nH+]cc1"),
    ("n_methylpyridinium", "C[n+]1ccccc1"),
    ("tetramethylammonium", "C[N+](C)(C)C"),
    ("formate", "[O-]C=O"),
    ("benzoate", "[O-]C(=O)c1ccccc1"),
    ("phenoxide", "[O-]c1ccccc1"),
    ("methoxide", "C[O-]"),
    ("zwitterion_glycine", "[NH3+]CC(=O)[O-]"),
    ("glycine", "NCC(=O)O"),
    ("zwitterion_alanine", "C[C@H]([NH3+])C(=O)[O-]"),
    ("phosphate_dianion", "COP(=O)([O-])[O-]"),
    ("hydrogen_phosphate", "OP(=O)([O-])O"),
    ("sulfonate", "c1ccccc1S(=O)(=O)[O-]"),
    ("nitromethane", "C[N+](=O)[O-]"),
    ("n_oxide", "[O-][n+]1ccccc1"),
    ("amine_oxide", "C[N+](C)(C)[O-]"),
    ("thiolate", "C[S-]"),
    ("imidazolide", "c1c[n-]cn1"),
    ("carbanion_ylide", "C[N+](C)(C)[CH2-]"),
    ("diazonium", "N#[N+]c1ccccc1"),
    ("cyanide", "[C-]#N"),
    ("hydroxide", "[OH-]"),
    ("hydronium", "[OH3+]"),
    ("bicarbonate", "OC(=O)[O-]"),
    ("carbonate", "[O-]C(=O)[O-]"),
    ("phosphonium", "C[P+](C)(C)C"),
    ("sulfonium", "C[S+](C)C"),
    ("tropylium", "c1cc[cH+]ccc1"),
    # ions and salts
    ("sodium", "[Na+]"),
    ("potassium", "[K+]"),
    ("iron2", "[Fe+2]"),
    ("iron3", "[Fe+3]"),
    ("copper", "[Cu+2]"),
    ("manganese", "[Mn+2]"),
    ("cobalt", "[Co+2]"),
    ("nickel", "[Ni+2]"),
    ("cadmium", "[Cd+2]"),
    ("iodide", "[I-]"),
    ("bromide", "[Br-]"),
    ("sulfate_dianion", "O=S(=O)([O-])[O-]"),
    ("phosphate_trianion", "[O-]P(=O)([O-])[O-]"),
    ("ammonium_chloride", "[NH4+].[Cl-]"),
    ("magnesium_chloride", "[Mg+2].[Cl-].[Cl-]"),
    ("calcium_acetate", "CC(=O)[O-].CC(=O)[O-].[Ca+2]"),
    ("tris_hcl", "NC(CO)(CO)CO.Cl"),
    ("glycerol_water", "OCC(O)CO.O"),
    # stereo
    ("lactic_r", "C[C@@H](O)C(=O)O"),
    ("lactic_s", "C[C@H](O)C(=O)O"),
    ("threonine", "C[C@@H](O)[C@H](N)C(=O)O"),
    ("e_butene", "C/C=C/C"),
    ("z_butene", "C/C=C\\C"),
    ("e_stilbene_oh", "Oc1ccc(/C=C/c2ccccc2)cc1"),
    ("e_oxime_aryl", "O/N=C/c1ccccc1"),
    ("z_cinnamic", "OC(=O)/C=C\\c1ccccc1"),
    ("cis_dimethylcyclopropane", "C[C@H]1C[C@@H]1C"),
    ("trans_dimethylcyclopropane", "C[C@H]1C[C@H]1C"),
    ("menthol", "CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O"),
    ("dichloroethene_e", "Cl/C=C/Cl"),
    ("retinal_frag", "CC(/C=C/C1=C(C)CCCC1(C)C)=C\\C=O"),
    ("sulfoxide_s", "C[S@@](=O)c1ccccc1"),
    ("allene_axial", "C/C=C=C/C"),
    # drugs and cofactors, for size
    ("imatinib", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"),
    ("sildenafil", "CCCc1nn(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(C)CC4)ccc3OCC)nc12"),
    ("warfarin", "CC(=O)C[C@@H](c1ccccc1)c1c(O)c2ccccc2oc1=O"),
    ("methotrexate", "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(C(=O)N[C@@H](CCC(=O)O)C(=O)O)cc1"),
    ("folate_frag", "Nc1nc2ncc(CNc3ccccc3)nc2c(=O)[nH]1"),
    ("fad_flavin", "Cc1cc2nc3c(=O)[nH]c(=O)nc-3n(C)c2cc1C"),
    ("sam_like", "C[S+](CC[C@H](N)C(=O)O)C[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O"),
    ("heme_like", "C=CC1=C(C)c2cc3nc(cc4[nH]c(cc5nc(cc1[nH]2)C(C)=C5C=C)c(C)c4CCC(=O)O)c(CCC(=O)O)c3C"),
    ("nicotinamide", "NC(=O)c1cccnc1"),
    ("acetylcholine", "CC(=O)OCC[N+](C)(C)C"),
    ("dopamine", "NCCc1ccc(O)c(O)c1"),
    ("serotonin", "NCCc1c[nH]c2ccc(O)cc12"),
    ("glutamate", "N[C@@H](CCC(=O)[O-])C(=O)[O-]"),
    ("arginine", "N[C@@H](CCCNC(=N)N)C(=O)O"),
    ("histidine", "N[C@@H](Cc1c[nH]cn1)C(=O)O"),
    ("tryptophan", "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O"),
    ("caprolactam", "O=C1CCCCCN1"),
    ("hydantoin", "O=C1CNC(=O)N1"),
    ("saccharin", "O=C1NS(=O)(=O)c2ccccc21"),
    ("theophylline", "Cn1c(=O)c2[nH]cnc2n(C)c1=O"),
    ("uric_acid", "O=c1[nH]c(=O)c2[nH]c(=O)[nH]c2[nH]1"),
    ("ascorbic", "OC[C@H](O)[C@H]1OC(=O)C(O)=C1O"),
]

REWRITES = 12


def molecule(mol):
    """RDKit's molecule as the port reports it."""
    atoms = [{
        "z": a.GetAtomicNum(),
        "charge": a.GetFormalCharge(),
        "hs": a.GetTotalNumHs(),
        "isotope": a.GetIsotope(),
        "radicals": a.GetNumRadicalElectrons(),
        "aromatic": a.GetIsAromatic(),
        "tag": str(a.GetChiralTag()).replace("CHI_", ""),
    } for a in mol.GetAtoms()]
    bonds = [{
        "from": b.GetBeginAtomIdx(), "to": b.GetEndAtomIdx(),
        "type": str(b.GetBondType()),
        "stereo": str(b.GetStereo()),
    } for b in mol.GetBonds()]
    return atoms, bonds


def aux_order(aux):
    """AuxInfo's /N layer: for each canonical atom, the input atom (0-based)."""
    for layer in aux.split("/"):
        if layer.startswith("N:"):
            out = []
            for part in layer[2:].split(";"):
                out.extend(int(x) - 1 for x in part.split(",") if x)
            return out
    return []


def bioemu2(mol):
    """bioemu2_features.smiles_template without the conformer."""
    from collections import Counter
    mol_h = Chem.AddHs(mol)
    counter = Counter()
    for idx in Chem.CanonicalRankAtoms(mol_h):
        atom = mol_h.GetAtomWithIdx(idx)
        el = atom.GetSymbol().upper()
        counter[el] += 1
        atom.SetProp("name", f"{el}{counter[el]}")
    heavy = Chem.RemoveAllHs(mol_h)
    return {
        "names": [a.GetProp("name") for a in heavy.GetAtoms()],
        "element": [a.GetAtomicNum() for a in heavy.GetAtoms()],
        "charge": [a.GetFormalCharge() for a in heavy.GetAtoms()],
        "bonds": [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in heavy.GetBonds()],
    }


def record(name, smiles):
    base = Chem.MolFromSmiles(smiles)
    if base is None:
        return {"name": name, "smiles": smiles, "error": "RDKit refused it"}
    inchi, aux = Chem.MolToInchiAndAuxInfo(base)
    if not inchi:
        return {"name": name, "smiles": smiles, "error": "no InChI"}
    mol = Chem.MolFromInchi(inchi)
    if mol is None:
        return {"name": name, "smiles": smiles, "inchi": inchi, "error": "MolFromInchi refused it"}
    atoms, bonds = molecule(mol)
    out = {"name": name, "smiles": smiles, "inchi": inchi, "aux": aux,
           "inputAtoms": base.GetNumAtoms(), "order": aux_order(aux),
           "atoms": atoms, "bonds": bonds}
    try:
        out["bioemu2"] = bioemu2(mol)
    except Exception as error:  # noqa: BLE001
        out["bioemu2"] = {"error": str(error)}
    return out


def main():
    args = sys.argv[1:]
    seen_names = set()
    molecules = []
    for entry in list(CORPUS) + list(RANK_EXTRA) + EXTRA:
        if entry[0] in seen_names:
            continue
        seen_names.add(entry[0])
        molecules.append(entry)
    rewrites = REWRITES
    out = os.path.join(ROOT, "oracle-dumps", "rdkit-inchi-order.json")
    if "--ccd" in args:
        count = int(args[args.index("--sample") + 1]) if "--sample" in args else 2000
        molecules = ccd_sample(args[args.index("--ccd") + 1], count)
        rewrites = 1
        out = os.path.join(ROOT, "oracle-dumps", "rdkit-inchi-order-ccd.json")
    if "--out" in args:
        out = args[args.index("--out") + 1]
    records = []
    for name, smiles in molecules:
        head = record(name, smiles)
        head["variant"] = 0
        records.append(head)
        base = Chem.MolFromSmiles(smiles)
        if base is None:
            continue
        seen = {smiles}
        for text in Chem.MolToRandomSmilesVect(base, rewrites, randomSeed=0xC0FFEE):
            if text in seen:
                continue
            seen.add(text)
            one = record(name, text)
            one["variant"] = len(seen) - 1
            records.append(one)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        json.dump({"rdkit": rdBase.rdkitVersion, "inchi": getattr(Chem.inchi, "GetInchiVersion", lambda: "?")(),
                   "records": records}, handle)
    print(f"{len(records)} SMILES ({len(molecules)} molecules), "
          f"RDKit {rdBase.rdkitVersion} -> {out}")


if __name__ == "__main__":
    main()
