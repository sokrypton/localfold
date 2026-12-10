"""RDKit's CanonicalRankAtoms for a corpus of SMILES and their re-writings.

    /home/ubuntu/.venv-rdkit/bin/python tools/oracle/dump_rdkit_canon_rank.py

🔴 AN ORACLE, NOT A DEPENDENCY. Boltz-2, IntelliFold-2, ESMFold2 and BioEmu2
name a SMILES ligand's atoms exactly as

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    rank = AllChem.CanonicalRankAtoms(mol)          # Python's defaults
    name = symbol.upper() + str(rank[i] + 1)         # each heavy atom

and the names are a model input. `shared/chem/canon-rank.js` (and its C++ twin
in colabfold-cuda's cpp/featurise/canon_rank.h) re-implement that without
RDKit; `tools/check-canon-rank.mjs` holds them to what this writes.

🔴 A RANKING THAT IS RIGHT ON ONE ATOM ORDER AND WRONG ON ANOTHER IS WRONG, so
every corpus molecule is re-written by RDKit itself (different start atom,
branch nesting, ring digits - and so a different atom ORDER, which is what tie
breaking reads) and each re-writing is ranked as a SMILES in its own right.

Beside the ranks, RDKit's own view of each molecule is recorded - aromatic bond
types, surviving chiral tags, ring-stereo atoms, double-bond stereo labels -
because a wrong rank is usually a wrong INPUT to the ranking, and this is what
says which one. The checker also asserts the bond types, since every family
that reads a SMILES ligand's bond orders reads RDKit's.
"""

import json
import os
import sys

from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "oracle"))
from dump_rdkit_smiles import CORPUS  # noqa: E402

# 🔴 WHAT THE 74 DO NOT REACH, each for the branch of the ranking it decides.
EXTRA = [
    ("casp_carbamate", "CCOC(=O)Nc1ccccc1"),
    ("casp_biscarbamate", "CCOC(=O)Nc1ccc(C)c(NC(=O)OCC)c1"),
    ("casp_9yv2", "NC(=O)C[C@H](NC(=O)c1c[nH]c(c2cnn(c2)C3CCNCC3)c1c4ccc(Cl)cc4F)c5ccc(F)c(Cl)c5"),
    ("zinc", "[Zn+2]"),
    ("calcium_water", "[Ca+2].O.O"),
    ("sodium_acetate", "CC(=O)[O-].[Na+]"),
    ("neopentane", "CC(C)(C)C"),
    ("biphenyl_implicit", "c1ccc(cc1)c1ccccc1"),           # aromatic atoms, a non-ring bond
    ("terphenyl", "c1ccc(cc1)c1ccc(cc1)c1ccccc1"),
    ("bipyridyl", "n1ccccc1c1ccccn1"),
    ("kekule_benzene", "C1=CC=CC=C1"),                       # aromaticity is PERCEIVED
    ("kekule_toluene", "CC1=CC=CC=C1"),
    ("pyridone", "O=c1cccc[nH]1"),                            # exocyclic C=O in an aromatic ring
    ("pyridone_kekule", "O=C1C=CC=CN1"),
    ("cyclohexadienone", "O=C1C=CC(=O)C=C1"),                 # quinone: NOT aromatic
    ("cyclopentadiene", "C1=CCC=C1"),
    ("tropone", "O=c1cccccc1"),
    ("azulene", "c1ccc2cccc2cc1"),
    ("cyclooctatetraene", "C1=CC=CC=CC=C1"),
    ("hexene_e_z", "C/C=C/C=C\\C"),                          # one E and one Z
    ("diene_ee", "C/C=C/C=C/C"),
    ("trisubstituted_both_dirs", "C/C(/F)=C/Cl"),
    ("trisubstituted", "CC(/F)=C/Cl"),
    ("stilbene", "c1ccccc1/C=C/c1ccccc1"),
    ("oxime", "C/C=N/O"),
    ("pseudo_asymmetric", "C[C@H](O)[C@H](O)[C@@H](C)O"),
    ("meso_tartaric", "O[C@@H](C(=O)O)[C@H](O)C(=O)O"),
    ("spurious_tag", "C[C@H](C)CC"),                          # RDKit removes a non-centre's tag
    ("spurious_ring_tag", "C1C[C@H]1C"),
    ("ring_stereo_cis", "C[C@H]1CC[C@@H](C)CC1"),             # _ringStereoAtoms
    ("ring_stereo_trans", "C[C@H]1CC[C@H](C)CC1"),
    ("ring_stereo_ol", "O[C@H]1CC[C@@H](N)CC1"),
    ("sulfoxide_chiral", "C[S@](=O)CC"),
    ("phosphine_chiral", "C[P@](CC)c1ccccc1"),
    ("quaternary_chiral", "C[C@](F)(Cl)Br"),
    # 🔴 RDKit's chiralAtomNeedsTagInversion: a three-coordinate centre with one
    # ring-closure digit reads the other hand from what the geometry says
    # (CCD RJG, a bridgehead amine; NK1, a sulfonium; DDD).
    ("bridgehead_amine", "c1ccc2c(c1)C[N@]3[C@H]4[C@@H]2CC(=O)[C@@]35CNC[C@H]5C4"),
    ("sulfonium_ring", "C1C[C@@H]([C@H]2[C@@H]([C@@H](C[S@+]2C1)O)O)O"),
    ("bicyclic_amine_acid", "C1CC(=O)N2C[N@]([C@@H]1C(=O)O)CSC[C@H]2C(=O)NCC(=O)O"),
    ("first_atom_centre", "[C@@H](N)(C)C(=O)O"),
    ("explicit_h_atoms", "[H]C([H])([H])O"),
    ("explicit_h_centre", "[H][C@](N)(C)C(=O)O"),
    ("explicit_h_third", "N[C@](C)([H])C(=O)O"),             # a merged [H] keeps its written place
    ("tritium", "[3H]C"),
    # RDKit's cleanUp rewrites these before anything reads them
    ("nitro_hypervalent", "O=N(=O)c1ccccc1"),
    ("pyridine_n_oxide_kekule", "O=N1=CC=CC=C1"),
    ("azide_hypervalent", "CN=N#N"),
    ("perchloric_acid", "OCl(=O)(=O)=O"),
    ("phosphorane_ylide", "C=P(=O)(C)C"),
    ("isotope_carbon", "[13CH3]C(=O)O"),
    ("mapped", "[CH3:3][CH2:1][OH:2]"),
    ("charged_ring", "C[n+]1ccccc1"),
    ("imidazolium", "C[n+]1cc[nH]c1"),
    ("thiazole", "Cc1ncsc1"),
    ("purine", "c1ncc2[nH]cnc2n1"),
    ("uracil", "O=c1cc[nH]c(=O)[nH]1"),
    ("selenophene", "c1cc[se]c1"),
    ("borole_like", "B1C=CC=C1"),
    ("tetrahedrane_like", "C12C3C1C23"),
    ("cubane_methyl", "CC12C3C4C1C5C2C3C45"),
    ("prismane", "C12C3C1C4C2C34"),
    ("twistane", "C1CC2CC3CC1CC2C3"),
    ("steroid_flat", "C1CCC2C(C1)CCC1C2CCC2CCCC12"),
    ("crown", "C1COCCOCCOCCOCCOCCO1"),
    ("glucose_open", "OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)C=O"),
    ("nitrate", "[O-][N+](=O)[O-]"),
    ("ammonium_sulfate", "[NH4+].[NH4+].[O-]S(=O)(=O)[O-]"),
    ("water_only", "O"),
    ("hydrogen_molecule", "[H][H]"),
    ("proton", "[H+]"),
    ("fluoride_dot", "[F-].[F-]"),
    ("acetylene_symm", "CC#CC"),
    ("allene_chain", "CC=C=CC"),
    ("spiro_ketal", "C1CCOC2(C1)CCCCO2"),
    ("adenosine", "Nc1ncnc2c1ncn2[C@@H]1O[C@H](CO)[C@@H](O)[C@H]1O"),
    ("spurious_symmetric_tag", "CC(C)C[C@H](C)C"),            # ...on one of two equivalent atoms
    ("spurious_tags_both", "C[C@@H](C)C[C@H](C)C"),
    # 🔴 DEGREE-REGULAR CAGES AND FRAGMENT SETS, where neighbour refinement
    # cannot split atoms that are not symmetric and RDKit's special symmetry
    # pass (compareRingAtomsConcerningNumNeighbors) has to.
    ("cuneane", "C12C3C4C1C5C4C3C25"),
    ("basketane", "C1C2C3C4C1C5C2C3C45"),
    ("dodecahedrane", "C12C3C4C5C1C6C7C2C8C3C9C4C%10C5C6C%11C7C8C9C%10%11"),
    ("triasterane", "C1C2C3CC4C1C5CC4C3C5C2"),
    ("rings_3_and_6", "C1CC1.C1CC1.C1CCCCC1"),
    ("bicyclobutane_pair", "C12CC1C2.C1CCC1"),
    ("fused_33_and_6", "C12CC1C2.C1CCCCC1"),
    ("spiro_pentane", "C1CC12CC2"),
    # ...and two where it does split: pairs that colour refinement cannot tell
    # apart (decalin against bicyclopentyl), measured to refine 6 -> 12 and 4 -> 8.
    ("decalin_bicyclopentyl", "C1CCC2CCCCC2C1.C1CCC(C1)C1CCCC1"),
    ("bicyclohexane_bicyclopropyl", "C12CCC1CC2.C1CC1C1CC1"),
    ("decalin", "C1CCC2CCCCC2C1"),
    ("heme_frag", "C=Cc1c(C)c2cc3nc(cc4[nH]c(cc5nc(cc1[nH]2)C(C)=C5C=C)c(C)c4CCC(=O)O)c(CCC(=O)O)c3C"),
    # 🔴 cis/trans marks that CONTRADICT each other on one double bond, beside a second one with none: stereo
    # perception looped for ever on both (colabfold-cpp 249e5c9)
    ("contradictory_ez", "F\\C(/Cl)=C/CC=C(C)Cl"),
    ("contradictory_ez_br", "F/C(\\Cl)=C/CC=C(C)Br"),
]

# Re-writings per molecule. RDKit seeds its random walk, so the dump is the
# same twice.
REWRITES = 24


def view(mol):
    """RDKit's own reading of the molecule the ranking runs on."""
    ri = mol.GetRingInfo()
    atoms = []
    for a in mol.GetAtoms():
        atoms.append({
            "symbol": a.GetSymbol(),
            "charge": a.GetFormalCharge(),
            "isotope": a.GetIsotope(),
            "aromatic": a.GetIsAromatic(),
            "tag": str(a.GetChiralTag()).replace("CHI_", ""),
            "neighbours": [n.GetIdx() for n in a.GetNeighbors()],
            "ringStereo": a.HasProp("_ringStereoAtoms"),
            "rings": ri.NumAtomRings(a.GetIdx()),
            "hs": a.GetTotalNumHs(),
        })
    bonds = [{
        "from": b.GetBeginAtomIdx(), "to": b.GetEndAtomIdx(),
        "type": str(b.GetBondType()),
        "aromatic": b.GetIsAromatic(),
        "stereo": str(b.GetStereo()),
        "stereoAtoms": list(b.GetStereoAtoms()),
    } for b in mol.GetBonds()]
    return atoms, bonds


def record(name, smiles):
    base = Chem.MolFromSmiles(smiles)
    if base is None:
        return {"name": name, "smiles": smiles, "error": "RDKit refused it"}
    mol = Chem.AddHs(base)
    atoms, bonds = view(mol)
    ranks = list(AllChem.CanonicalRankAtoms(mol))
    names = [a.GetSymbol().upper() + str(ranks[a.GetIdx()] + 1)
             for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    return {"name": name, "smiles": smiles, "atoms": atoms, "bonds": bonds,
            "ranks": ranks, "heavyAtomNames": names}


def ccd_sample(path, count, seed=0x5EED):
    """OpenEye's canonical SMILES of `count` CCD components, a stress set of
    real chemistry nobody chose: `--ccd <components.cif> [--sample N]`."""
    import random
    import re
    import shlex
    pattern = re.compile(r'^(\S+)\s+SMILES_CANONICAL\s+"OpenEye OEToolkits"\s+\S+\s+(.+?)\s*$')
    found = []
    with open(path) as handle:
        for line in handle:
            match = pattern.match(line)
            if match is None:
                continue
            try:
                smiles = shlex.split(match.group(2))[0]
            except ValueError:
                continue
            if Chem.MolFromSmiles(smiles) is not None:
                found.append((match.group(1), smiles))
    random.Random(seed).shuffle(found)
    return found[:count]


def main():
    args = sys.argv[1:]
    molecules = list(CORPUS) + EXTRA
    rewrites = REWRITES
    out = os.path.join(ROOT, "oracle-dumps", "rdkit-canon-rank.json")
    if "--ccd" in args:
        count = int(args[args.index("--sample") + 1]) if "--sample" in args else 5000
        molecules = ccd_sample(args[args.index("--ccd") + 1], count)
        rewrites = 2
        out = os.path.join(ROOT, "oracle-dumps", "rdkit-canon-rank-ccd.json")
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
        json.dump({"rdkit": rdBase.rdkitVersion, "records": records}, handle)
    print(f"{len(records)} SMILES ({len(molecules)} molecules), "
          f"RDKit {rdBase.rdkitVersion} -> {out}")


if __name__ == "__main__":
    main()
