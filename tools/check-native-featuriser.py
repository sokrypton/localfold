"""The native featurisers against the JavaScript exporters they replace: byte for byte.

    python3 tools/check-native-featuriser.py                 # the whole corpus, every family it names
    python3 tools/check-native-featuriser.py --only=6mrr-sep # cases whose name contains it
    python3 tools/check-native-featuriser.py --keep          # leave both outputs in /tmp/claude-1000/nf
    python3 tools/check-native-featuriser.py --ccd=ccd/components.cif   # the native side reads a local CCD

Each case runs the JavaScript exporter (tools/native-ref/af3/export-model.mjs --no-weights, tools/native-ref/af2/export_input.mjs,
tools/native-ref/ef2/export_input.mjs) and the native one (cuda/cpp/featurise/*-featurise) on the same arguments and holds
them to the SAME BYTES: model.idx's text, model.bin entry by entry, and the PDB records. The first entry that
differs is named with its first differing element, because "the files differ" says nothing about where.

🔴 A REFUSAL MUST BE THE SAME REFUSAL: a case either exporter refuses passes only when both refuse, in the same
words - the page's sentence is the answer a reader sees, so the native port may not say something else.

--ccd=<components.cif> hands the NATIVE featurisers wwPDB's whole dictionary (`cuda/cpp/featurise/fetch-weights ccd`) where
the JavaScript still fetches each component from the RCSB: the two must still agree byte for byte, which is what
says a local dictionary folds what the page folds.
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
# `--js-float16array` only where this node lacks the type and knows the flag, as `npm test` asks: node 26 ships
# Float16Array and refuses the flag ("bad option"), which failed every JavaScript arm here
def _float16_flag():
    try:
        if subprocess.run(["node", "-e", "process.exit(typeof Float16Array === 'undefined' ? 0 : 1)"]).returncode != 0:
            return []
        known = "--js-float16array" in subprocess.run(["node", "--v8-options"], capture_output=True, text=True).stdout
        return ["--js-float16array"] if known else []
    except OSError:
        return []
NODE = ["node", *_float16_flag(), "--max-old-space-size=24000"]
WORK = "/tmp/claude-1000/nf"
FIX = os.path.join(REPO, "js", "tools", "fixtures")
AF3_EXAMPLES = os.path.join(FIX, "af3-jobs")

SEQ_6MRR = "GWSTELEKHREELKEFLKKEGITLGFTNAEKQEQAQKLGLGKKVSPELLIKAFAILKK"
TEST_QUERY = open(os.path.join(FIX, "test.a3m")).read().split(">")[1].splitlines()[1].strip()
# a metalc bond's three bad endpoints: an atom its residue lacks, a residue past the chain's end, an atom the ligand lacks
METALC_BAD_ENDPOINTS = [("no-atom", [["A", 8, "XX"], ["B", 1, "ZN"]]), ("past-end", [["A", 30, "SG"], ["B", 1, "ZN"]]),
                        ("no-ligand-atom", [["A", 8, "SG"], ["B", 1, "ZQ"]])]
# 🔴 cases both twins must REFUSE, for the families named (None: every family the case runs): agreeing is not enough
# where both twins could accept a job together that colabfold-jax refuses
MUST_REFUSE = {**{f"{prefix}metalc-{bad}": None for prefix in ("bond-", "ef2-", "bioemu2-") for bad, _ in METALC_BAD_ENDPOINTS},
               "bond-no-residue": None, "bioemu2-bond-no-residue": None,
               "bond-adjacent-polymer-metalc": {"opendde", "opendde_v2", "protenix2", "rosettafold3", "mol1"},
               "constraint-accepted": set(),  # empty set: every listed family must accept
               **{f"cpp127-{n}-refused": None for n in ("rna-template", "template-index-0", "template-index-1", "template-index-2")}}
# (opendde_v2: OpenDDE 2.0.0, a variant over opendde - variants.h; its two template rules in export-model.mjs)
AF3_FAMILIES = ["af3", "openbind0", "opendde", "opendde_v2", "boltz2", "protenix2", "intellifold2", "rosettafold3", "chai1", "mol1"]


# BioEmu2's numbering and merged-alignment cases (colabfold-cpp #57): inputs made here, into WORK
HOMOMER = "MKTAYIAKQRQISFVKSHFSRQ"
# two copies wide: a row for the first copy, one for the second, one for both (a homomer of three: the third is empty)
HOMOMER_MERGED = (f">101\n{HOMOMER}{HOMOMER}\n>h1\nMKTAYIAKQRQISFVKSHFSRA{'-' * 22}\n"
                  f">h2\n{'-' * 22}MKSAYIAKQRQISFVKSHFSRQ\n>h3\nMKTAWIAKQRQISFVKSHFSRQMKTAYIAKQRQIGFVKSHFSRQ\n")


def generated(name, text):
    path = os.path.join(WORK, "generated", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def shifted_cif(by):
    # 6mrr-sample.cif with auth_seq_id (the 16th atom_site column) moved by `by`, label_seq_id kept
    out = []
    for line in open(os.path.join(FIX, "bioemu2", "6mrr-sample.cif")).read().split("\n"):
        if line.startswith(("ATOM ", "HETATM ")):
            v = line.split()
            v[15] = str(int(v[15]) + by)
            line = " ".join(v)
        out.append(line)
    return "\n".join(out)


def shifted_pdb(by):
    out = []
    for line in open(os.path.join(FIX, "bioemu2", "6mrr-sample.pdb")).read().split("\n"):
        if line.startswith(("ATOM  ", "HETATM")):
            line = line[:22] + f"{int(line[22:26]) + by:>4}" + line[26:]
        out.append(line)
    return "\n".join(out)


def numbered_6mrr():
    j = json.load(open(os.path.join(FIX, "bioemu2", "6mrr.json")))
    n = len(j["sequences"][0]["protein"]["sequence"])
    j["residueNumbering"] = {"A": list(range(101, 101 + n))}
    j["modelResidueNumbering"] = {"A": [*range(1, 31), *range(41, 41 + n - 30)]}
    return j


def job(name, sequences, **extra):
    return {"name": name, "modelSeeds": [1], "dialect": "alphafold3", "version": 1, "sequences": sequences, **extra}


def protein(chain, sequence, **extra):
    return {"protein": {"id": chain, "sequence": sequence, **extra}}


# BioEmu2's starting frame read bijectively (colabfold-cpp #89, featurise/bioemu2_propagate_frame_test.cpp's frames):
# a glycine's four backbone atoms as an mmCIF block or PDB records
FRAME_CIF = ("data_frame\nloop_\n_atom_site.group_PDB\n_atom_site.label_asym_id\n_atom_site.auth_asym_id\n"
             "_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.label_atom_id\n"
             "_atom_site.Cartn_x\n_atom_site.Cartn_y\n")
FRAME_CIF_Z = FRAME_CIF + "_atom_site.Cartn_z\n"
FRAME_NAMES = ["N", "CA", "C", "O"]


def frame_block(ids, x, z="0.000", seq="1 1"):
    return "".join(f"ATOM {ids} {seq} {FRAME_NAMES[i]} {x + i} 0" + ("" if z == "" else " " + (z if i == 0 else "1")) + "\n"
                   for i in range(4))


def frame_pdb(r, x, code="GLY", het=False, first=0, end=4, chain="A"):
    return "".join(f"{'HETATM' if het else 'ATOM  '}{x + i:5d} {FRAME_NAMES[i]:<4} {code:>3} {chain}{r:4d}    "
                   f"{float(x + i):8.3f}{0.0:8.3f}{1.0:8.3f}\n" for i in range(first, end))


def frame_cases():
    """(name, job, frame text): the frames colabfold-cpp's own test reads, and the jobs it reads them for."""
    g, gg = job("t", [protein("A", "G")]), job("t", [protein("A", "G"), protein("B", "G")])
    numbered = job("t", [protein("A", "GG")], residueNumbering={"A": [2, 3]})
    a, b = frame_block("A B", 10), frame_block("B C", 30)
    dense, renumbered = frame_pdb(1, 10) + frame_pdb(2, 14), frame_pdb(2, 10) + frame_pdb(3, 14)
    missing_o = frame_pdb(1, 10, first=0, end=3)
    alt_a = "".join(line[:16] + "A" + line[17:] + "\n" for line in frame_pdb(1, 10).splitlines())
    alt_b = "".join(line[:16] + "B" + line[17:] + "\n" for line in frame_pdb(1, 50, end=1).splitlines())
    out = [
        # (an mmCIF where one chain's label id is the other's auth id: either block order, either namespace)
        ("alias-ab", gg, FRAME_CIF_Z + a + b), ("alias-ba", gg, FRAME_CIF_Z + b + a),
        ("alias-auth", job("t", [protein(["B", "C"], "G")]), FRAME_CIF_Z + a + b),
        ("swapped-refused", gg, FRAME_CIF_Z + a + frame_block("B A", 30)),
        ("shared-auth-refused", g, FRAME_CIF_Z + frame_block("X A", 10) + frame_block("Y A", 30)),
        ("same-source-refused", gg, FRAME_CIF_Z + a),
        ("mixed-ids-refused", job("t", [protein(["A", "C"], "G")]), FRAME_CIF_Z + a + b),
        ("same-residue-refused", job("t", [protein("A", "GG")]), FRAME_CIF_Z + a + frame_block("A B", 30, "0", "1 2")),
        # (a PDB chain read under one numbering, a water never spliced in)
        ("renumbered-pdb", numbered, renumbered), ("dense-pdb", numbered, dense),
        ("water-pdb", numbered, dense + frame_pdb(3, 90, "HOH", True, 3)),
        ("water-collision-pdb", numbered, renumbered + frame_pdb(2, 90, "HOH", True, 3)),
        ("missing-refused", g, missing_o), ("water-only-refused", g, missing_o + frame_pdb(1, 90, "HOH", True, 3)),
        ("wrong-component-refused", g, missing_o + frame_pdb(1, 90, "SEP", True, 3)),
        ("partial-refused", numbered, frame_pdb(1, 10) + frame_pdb(3, 14)),
        ("conflict-refused", numbered, dense + frame_pdb(3, 18)),
        # (every coordinate read a finite float - and zero is a coordinate)
        ("no-z-refused", g, FRAME_CIF + frame_block("A A", 10, "")),
        *[(f"invalid-z-{k}-refused", g, FRAME_CIF_Z + frame_block("A A", 10, z))
          for k, z in enumerate(["?", ".", "''", "oops", "2x", "nan", "-inf", "1e39", "1e500"])],
        ("extremes-refused", g, FRAME_CIF_Z + "ATOM A A 1 1 N 0 0 -3e38\nATOM A A 1 1 CA 0 0 3e38\n"
                                              "ATOM A A 1 1 C 0 0 3e38\nATOM A A 1 1 O 0 0 3e38\n"),
        ("zero", g, FRAME_CIF_Z + frame_block("A A", 10) + frame_block("X X", 30, "?")),
        *[(f"invalid-pdb-{k}-refused", g, frame_pdb(1, 10)[:38] + bad + frame_pdb(1, 10)[46:])
          for k, bad in enumerate(["        ", "   3.0ab", "     NaN", "    1e39"])],
        ("short-pdb-refused", g, frame_pdb(1, 10)[:53] + frame_pdb(1, 10)[54:]),
        # (an altLoc A over B, whichever comes first; a same-conformer duplicate refused)
        ("altloc-pdb", g, alt_a + alt_b), ("altloc-ba-pdb", g, alt_b + alt_a),
        ("duplicate-refused", g, frame_pdb(1, 10) + frame_pdb(1, 50, end=1)),
        ("altloc-cif", g, FRAME_CIF_Z + "_atom_site.label_alt_id\nATOM A A 1 1 N 50 0 1 B\nATOM A A 1 1 N 10 0 1 A\n"
                                         "ATOM A A 1 1 CA 11 0 1 .\nATOM A A 1 1 C 12 0 1 .\nATOM A A 1 1 O 13 0 1 .\n"),
    ]
    return out



MUST_REFUSE.update({f"constraint-{tag}-refused": None for tag in ("max-1e39", "max-1e308", "residue-0")})
MUST_REFUSE.update({n: None for n in ("cyclic-ligand-refused", "cyclic-copy-refused", "cyclic-bool-refused", "bioemu2-cyclic-ligand-refused")})
MUST_REFUSE.update({f"bioemu2-frame-{name}": None for name, _, _ in frame_cases() if name.endswith("-refused")})

# BioEmu2's numbered job (colabfold-cpp #57): residueNumbering labels the output, modelResidueNumbering crops chain A
NUMBERED = job("t", [protein("A", HOMOMER), protein("B", "GSKELAAKLGKEAYEK"), {"ligand": {"id": "C", "ccdCodes": ["GOL"]}}],
               bondedAtomPairs=[[["A", 13, "OG"], ["C", 1, "C1"]]],
               residueNumbering={"A": list(range(9990, 10012)), "B": list(range(-8, 8))},
               modelResidueNumbering={"A": [*range(5, 15), *range(20, 32)], "B": list(range(3, 19))})
# ...and a crop alone (colabfold-cpp #53): a protein chain with two gaps, one a single residue wide, and a DNA chain
CROPPED = job("t", [protein("A", "GSKELAAKLGKEAYEK"), {"dna": {"id": "B", "sequence": "ACGTAC"}}],
              modelResidueNumbering={"A": [2, 3, 4, 5, 6, 7, 8, 9, 13, 14, 15, 16, 17, 19, 20, 21], "B": [1, 2, 3, 7, 8, 9]})


# (R)-2-butanol as a userCCD component, three ways rf3's stereo rule has to read alike to stock atomworks 3.0.4: with
# its hydrogens and a pdbx_stereo_config column of N, heavy atoms only with that column, and its hydrogens with no
# column on flat (z = 0) coordinates - C2 a centre in all three
def butanol(code, hydrogens=True, stereo_column=True, flat=False):
    atoms = [("C1", "C", 1.822, -0.426, -0.077), ("C2", "C", 0.528, 0.349, -0.070), ("O1", "O", 0.429, 1.045, 1.115),
             ("C3", "C", -0.642, -0.620, -0.136), ("C4", "C", -1.961, 0.147, -0.129)]
    hs = [("H1", "C1", 2.638, 0.184, 0.334), ("H2", "C1", 2.076, -0.687, -1.123), ("H3", "C1", 1.694, -1.367, 0.510),
          ("H4", "C2", 0.454, 1.052, -0.925), ("H5", "O1", 1.034, 1.833, 1.088), ("H6", "C3", -0.585, -1.273, -1.032),
          ("H7", "C3", -0.643, -1.234, 0.795), ("H8", "C4", -2.048, 0.751, 0.800), ("H9", "C4", -2.013, 0.837, -0.982),
          ("H10", "C4", -2.782, -0.594, -0.167)]
    rows = atoms + ([(n, "H", x, y, z) for n, _, x, y, z in hs] if hydrogens else [])
    bonds = [("C1", "C2"), ("C2", "O1"), ("C2", "C3"), ("C3", "C4")] + ([(h, a) for h, a, *_ in hs] if hydrogens else [])
    columns = ["comp_id", "atom_id", "type_symbol", "charge", "pdbx_leaving_atom_flag"] + (["pdbx_stereo_config"] if stereo_column else []) \
        + [f"pdbx_model_Cartn_{a}_ideal" for a in "xyz"]
    text = f"data_{code}\n_chem_comp.id {code}\n_chem_comp.name 'test'\n_chem_comp.type 'NON-POLYMER'\n" \
        "_chem_comp.mon_nstd_parent_comp_id ?\n_chem_comp.one_letter_code ?\nloop_\n" + "".join(f"_chem_comp_atom.{c}\n" for c in columns)
    for name, element, x, y, z in rows:
        text += f"{code} {name} {element} 0 N " + ("N " if stereo_column else "") + f"{x:.3f} {y:.3f} {0.0 if flat else z:.3f}\n"
    text += "loop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n" \
        "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n"
    return text + "".join(f"{code} {a} {b} SING N\n" for a, b in bonds)


def butanol_no_comp_id(code):
    """butanol(code) with comp_id dropped from its atom and bond loops: a single-component block leaves it implicit"""
    lines = butanol(code, hydrogens=False).split("\n")
    out, drop, column, in_loop = [], None, 0, None
    for line in lines:
        if line == "loop_":
            in_loop, column, drop = [], 0, None
        elif line.startswith("_chem_comp_atom.") or line.startswith("_chem_comp_bond."):
            if line.endswith(".comp_id"):
                drop = column
                column += 1
                continue
            column += 1
        elif drop is not None and line and not line.startswith(("_", "data_")):
            v = line.split()
            del v[drop]
            line = " ".join(v)
        out.append(line)
    return "\n".join(out)


def chain_sequence(name, chain):
    """A crystal's chain, one letter a residue, from its CA records"""
    three = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
             "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
             "TYR": "Y", "VAL": "V"}
    out, seen = [], set()
    for line in open(os.path.join(FIX, f"{name}-crystal.pdb")):
        if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == chain and line[22:27] not in seen:
            seen.add(line[22:27])
            out.append(three.get(line[17:20], "X"))
    return "".join(out)


def template_cif_variants(cif):
    """(PR digit, name, mmCIF): the 6MRR sample template, each changed where colabfold-cpp #136-#138 changed the reader"""
    atoms = cif.index("loop_\n_atom_site.")
    polyseq = cif.index("loop_\n_entity_poly_seq.")
    scheme = cif.index("loop_\n_pdbx_poly_seq_scheme.")
    end_of = lambda at: cif.index("\n#", at) + 3
    first_row = cif.index("1 n GLY 1", polyseq)
    rows = cif[atoms:].split("\n")
    first = next(i for i, line in enumerate(rows) if line.startswith("ATOM"))
    quoted = rows[:]
    quoted[first + 20] = quoted[first + 20].replace(" C ", " 'C'' ", 1)
    no_tables = cif[:polyseq] + cif[end_of(polyseq):scheme] + cif[end_of(scheme):]
    other = ("data_other\n#\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.mon_id\n_entity_poly_seq.num\n"
             + "".join(f"1 ALA {n}\n" for n in range(1, 81)) + "#\n")
    fake = ("_struct.pdbx_descriptor\n;\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
            "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "ATOM CA ALA A 1 1.0 2.0 3.0\nATOM CA ALA B 2 1.0 2.0 3.0\n;\n#\n")
    return [
        (6, "polyseq-num", cif[:first_row] + "1 n ALA 0\n1 n ALA -2\n1 n ALA 3000000000\n" + cif[first_row:]),
        (6, "label-seq-range", cif[:atoms] + "\n".join(
            line.replace(" GLY A 1 1  ", " GLY A 1 3000000000 ") if line.startswith("ATOM") else line for line in rows)),
        (7, "loop-uppercase", cif[:atoms] + "LOOP_" + cif[atoms + 5:]),
        (7, "quoted-prime", cif[:atoms] + "\n".join(quoted)),
        (8, "text-field", cif[:atoms] + fake + cif[atoms:]),
        (8, "second-block", no_tables + other),
    ]


def crlf(path):
    """path's text with Windows line ends, written beside it in WORK"""
    text = open(path).read().replace("\r\n", "\n").replace("\n", "\r\n")
    return generated("crlf-" + os.path.basename(path), text)


def synthetic_a3m(name, query, rows, seed):
    """A deterministic alignment for query: substitutions, gaps, insertions and a duplicated row, written to WORK"""
    import random
    rng = random.Random(seed)
    letters = "ACDEFGHIKLMNPQRSTVWY"
    out = [f">query\n{query}"]
    previous = None
    for r in range(rows):
        if previous is not None and r % 7 == 3:
            out.append(f">dup{r}\n{previous}")      # (deduplication must drop it)
            continue
        row = []
        for c in query:
            x = rng.random()
            row.append("-" if x < 0.08 else rng.choice(letters) if x < 0.4 else c)
            if rng.random() < 0.03:
                row.append(rng.choice(letters).lower() * rng.randint(1, 3))
        previous = "".join(row)
        out.append(f">hit{r} desc {r}\n{previous}")
    os.makedirs(WORK, exist_ok=True)
    path = os.path.join(WORK, f"{name}.a3m")
    open(path, "w").write("\n".join(out) + "\n")
    return path


def colabfold_complex_a3m(name, chains, copies, paired_rows, unpaired_rows, seed, pair=True):
    """ColabFold's complex A3M (colabfold 1.6.3 input.py): `#<lengths>\t<copies>`, the paired block from `>101\t102`
    (each row the distinct chains side by side), then from `>101` each chain's own rows padded with gaps - written to
    WORK from synthetic rows"""
    def rows_of(path):
        text = open(path).read().split("\n>")
        return [r.split("\n", 1)[1].replace("\n", "") for r in text[1:]]
    ids = "\t".join(str(101 + k) for k in range(len(chains)))
    out = ["#" + ",".join(str(len(c)) for c in chains) + "\t" + ",".join(str(n) for n in copies)]
    if pair:
        per = [rows_of(synthetic_a3m(f"{name}-p{k}", c, paired_rows, seed + k)) for k, c in enumerate(chains)]
        out.append(f">{ids}\n" + "".join(chains))
        for r in range(paired_rows):
            # (a row a chain found no partner for is gaps there, as ColabFold pads it)
            parts = [p[r] if (r + k) % 5 else "-" * len(chains[k]) for k, p in enumerate(per)]
            out.append(f">pair{r}\n" + "".join(parts))
    for k, c in enumerate(chains):
        own = rows_of(synthetic_a3m(f"{name}-u{k}", c, unpaired_rows, seed + 10 + k))
        before = "".join("-" * len(x) for x in chains[:k]); after = "".join("-" * len(x) for x in chains[k + 1:])
        out.append(f">{101 + k}\n{before}{c}{after}")
        out += [f">u{k}-{r}\n{before}{row}{after}" for r, row in enumerate(own)]
    path = os.path.join(WORK, f"{name}.a3m")
    open(path, "w").write("\n".join(out) + "\n")
    return path


def cases():
    """(name, port, job dict or None, extra args, families)"""
    out = [
        ("6mrr", "af3", job("t", [protein("A", SEQ_6MRR)]), [], AF3_FAMILIES),
        ("6mrr-sep-gol", "af3", job("t", [protein("A", SEQ_6MRR, modifications=[{"ptmType": "SEP", "ptmPosition": 3}]),
                                          {"ligand": {"id": "B", "ccdCodes": ["GOL"]}}]), [], AF3_FAMILIES),
        ("sep-end", "af3", job("t", [protein("A", "MKTAYIAKQRS", modifications=[{"ptmType": "SEP", "ptmPosition": 11}])]),
         [], AF3_FAMILIES),
        # an unknown amino acid mid-chain and at the C-terminus (openbind0: the CCD's UNK, N CA C O CB CG)
        ("unknown-residues", "af3", job("t", [protein("A", "MKTXAYIAKQRX")]), [], AF3_FAMILIES),
        # every family's rule for declared bonds (featurise.js declaredPolymerBonds): a disulfide within a chain, an
        # adjacent pair (left to the chain by protenix), a cross-chain one, and a modified residue's bond to a ligand
        # constraints (boltz2 and chai1 read them): an accepted contact + pocket pair, plus a bound past float32's
        # largest (which became inf and restrained nothing) and a residue 0, both refused (colabfold-jax #77).
        ("constraint-accepted", "af3", job("t", [protein("A", "MKTAYIAKQR"), protein("B", "GSKELAAKLG")],
                                           constraints=[{"contact": {"token1": ["A", 3], "token2": ["B", 2], "maxDistance": 8}},
                                                        {"pocket": {"binder": "A", "contacts": [["B", 4], ["B", 6]], "maxDistance": 10}}]),
         [], ["boltz2", "chai1"]),
        *[(f"constraint-{tag}", "af3", job("t", [protein("A", "MKTAYIAKQR"), protein("B", "GSKELAAKLG")],
                                           constraints=[{"contact": {"token1": ["A", t1], "token2": ["B", 2], "maxDistance": d}},
                                                        {"pocket": {"binder": "A", "contacts": [["B", 4], ["B", 6]], "maxDistance": 10}}]),
           [], ["boltz2", "chai1"]) for tag, t1, d in (("max-1e39-refused", 3, 1e39), ("max-1e308-refused", 3, 1e308),
                                                       ("residue-0-refused", 0, 8))],
        ("bond-rules", "af3", job("t", [protein("A", "CKTCYSAKC", modifications=[{"ptmType": "SEP", "ptmPosition": 6}]),
                                        protein("B", "CRSC"), {"ligand": {"id": "C", "ccdCodes": ["GOL"]}}],
                                  bondedAtomPairs=[[["A", 1, "SG"], ["A", 4, "SG"]], [["A", 1, "C"], ["A", 2, "N"]],
                                                   [["A", 9, "SG"], ["B", 1, "SG"]], [["A", 6, "OG"], ["C", 1, "C1"]]]),
         [], AF3_FAMILIES),
        # (the Protenix family's restype off each component's own CCD type and letter - ccdRestype: PCA reads Q on an E,
        # an ACE and an NME cap keep their links to the chain as token bonds, a GDP ligand reads G and a DAL ligand A;
        # every family's own rule for the rest)
        ("ccd-restype", "af3", job("t", [protein("A", "AKTEYIAKQRA", modifications=[
                                             {"ptmType": "ACE", "ptmPosition": 1}, {"ptmType": "PCA", "ptmPosition": 4},
                                             {"ptmType": "NME", "ptmPosition": 11}]),
                                         {"ligand": {"id": "B", "ccdCodes": ["GDP"]}},
                                         {"ligand": {"id": "C", "ccdCodes": ["DAL"]}}]), [], AF3_FAMILIES),
        # (a bond naming an atom its residue does not have is refused by name - here chai1's and openbind0's dropped
        # terminal OXT, and a mistyped name for everyone - not bonded to the residue regardless)
        # (protenix and OpenDDE drop the leaving group at a declared bond: a head-to-tail cyclic peptide's C-terminal
        # OXT, a glycan's O1 at each glycosidic C1; the rest keep both)
        ("bond-leaving-cyclic", "af3", job("t", [protein("A", "GRCKSTAG")], bondedAtomPairs=[[["A", 8, "C"], ["A", 1, "N"]]]),
         [], AF3_FAMILIES),
        ("bond-leaving-glycan", "af3", job("t", [protein("A", "MKNKTAQ"), {"ligand": {"id": "B", "ccdCodes": ["NAG", "NAG"]}}],
                                           bondedAtomPairs=[[["A", 3, "ND2"], ["B", 1, "C1"]], [["B", 1, "O4"], ["B", 2, "C1"]]]),
         [], AF3_FAMILIES),
        ("bond-missing-atom", "af3", job("t", [protein("A", "CKTCYSAKC"), {"ligand": {"id": "B", "ccdCodes": ["GOL"]}}],
                                         bondedAtomPairs=[[["A", 9, "OXT"], ["B", 1, "C1"]]]), [], AF3_FAMILIES),
        ("bond-mistyped-atom", "af3", job("t", [protein("A", "CKTCYSAKC"), {"ligand": {"id": "B", "ccdCodes": ["GOL"]}}],
                                          bondedAtomPairs=[[["A", 1, "SGX"], ["B", 1, "C1"]]]), [], AF3_FAMILIES),
        # (the unknown nucleotide, N: AF3's restype 30 and its backbone, its pseudo-beta the first held atom)
        ("unknown-nucleotide", "af3", job("t", [{"dna": {"id": "A", "sequence": "NACGNTACGTN"}},
                                                {"rna": {"id": "B", "sequence": "NACGNUACGUN"}}]), [], AF3_FAMILIES),
        # (Protenix-2, Mol-1 and OpenDDE keep a DNA unknown apart from RNA's: a DNA N is MSA slot 31 where an RNA N stays
        # 30 - protenixDnClass, protenix_pool.h - and its restype and profile entries reach target_feat's columns 447
        # and 448 in the ports, from the aatype, profile and isDna held here)
        ("dna-unknown-protenix", "af3", job("t", [protein("A", "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE"),
                                                  {"dna": {"id": "B", "sequence": "ACGNTAGC"}},
                                                  {"rna": {"id": "C", "sequence": "ACGNUAGC"}}]), [],
         ["protenix2", "mol1", "opendde", "opendde_v2"]),
        # (round two: a free standard residue - an amino acid, a nucleotide, their unknowns - beside a protein. The
        # Protenix family makes it one token of its residue's restype, as Protenix 2.0.0 and OpenDDE 1.1.0 do; rf3
        # atomises it and types every atom by its residue name, as atomworks does; the rest keep it a ligand)
        ("free-residues", "af3", job("t", [protein("A", "MKTAYIAKQR"),
                                           *({"ligand": {"id": c, "ccdCodes": [code]}} for c, code in
                                             zip("BCDEFGHI", ["DA", "A", "ALA", "DT", "N", "DN", "UNK", "GLY"]))]),
         [], [*AF3_FAMILIES, "mol1"]),
        # (rf3: ligand chains a declared bond joins are one unit, its asym_ids dense after the merge, and an atomised
        # residue bonded to two ligands ends in the unit of its LAST declared bond - atomworks reassigns at each bond, in
        # the job's order - and is one copy of its entity; each moved residue's copy ranks by its unit)
        ("rf3-units", "af3", job("t", [protein(["A", "B"], "MKCVLAAGE"), {"ligand": {"id": "C", "ccdCodes": ["NAG"]}},
                                       {"ligand": {"id": "D", "ccdCodes": ["NAG"]}}, {"ligand": {"id": "E", "ccdCodes": ["NAG"]}},
                                       {"ligand": {"id": "F", "ccdCodes": ["BNZ"]}}, {"ligand": {"id": "G", "ccdCodes": ["NAG"]}}],
                                 bondedAtomPairs=[[["B", 3, "SG"], ["C", 1, "C1"]], [["D", 1, "O4"], ["E", 1, "C1"]],
                                                  [["A", 3, "CB"], ["F", 1, "C1"]], [["A", 3, "SG"], ["G", 1, "C1"]]]),
         [], ["rosettafold3"]),
        # (selenomethionine as each family's own featuriser reads it: MET for boltz2, intellifold2, protenix2, mol1, opendde;
        # atomised for openbind0, rf3, chai1; AlphaFold 3's one token refused until written - and a bond to its SE)
        ("mse", "af3", job("t", [protein("A", "GSKTAMIAKQRQISFVK", modifications=[{"ptmType": "MSE", "ptmPosition": 6}]),
                                 {"ligand": {"id": "B", "ccdCodes": ["GOL"]}}],
                           bondedAtomPairs=[[["A", 6, "SE"], ["B", 1, "C1"]]]),
         [], [*AF3_FAMILIES, "mol1"]),
        # (...the residue MET whatever the sequence's letter - colabfold-jax _mse_to_met - and a free MSE LIGAND a free MET
        # in the Protenix family: one token, MSE's atom order, its selenium SD, as stock Protenix 2.0.0 and OpenDDE 1.1.0)
        ("mse-off-letter", "af3", job("t", [protein("A", "GSKTAAIAKQRQISFVK", modifications=[{"ptmType": "MSE", "ptmPosition": 6}])]),
         [], [*AF3_FAMILIES, "mol1"]),
        ("free-mse", "af3", job("t", [protein("A", "MKTAYIAKQR"), {"ligand": {"id": "B", "ccdCodes": ["MSE"]}},
                                      {"ligand": {"id": "C", "ccdCodes": ["DA"]}}, {"ligand": {"id": "D", "ccdCodes": ["ALA"]}}]),
         [], [*AF3_FAMILIES, "mol1"]),
        # (...a bond to a converted selenium is to SD in the coordination bonds too, and in the LINK records written -
        # a polymer MSE's metalc to a zinc and a covalent bond to a free MSE ligand's selenium: colabfold-cpp #75)
        ("mse-metalc", "af3", job("t", [protein("A", "GSKTAMIAKQRQISFVK", modifications=[{"ptmType": "MSE", "ptmPosition": 6}]),
                                        {"ligand": {"id": "B", "ccdCodes": ["ZN"]}}, {"ligand": {"id": "C", "ccdCodes": ["MSE"]}},
                                        {"ligand": {"id": "D", "ccdCodes": ["GOL"]}}],
                                  bondedAtomPairs=[[["A", 6, "SE"], ["B", 1, "ZN"]], [["D", 1, "C1"], ["C", 1, "SE"]]],
                                  bondedAtomTypes=["metalc", "covale"]),
         [], [*AF3_FAMILIES, "mol1"]),
        # (a ligand appended to a job with --ligands/--smiles takes the first chain label no job chain holds: here A and
        # C, where the job holds B and D - colabfold-cpp appendChainIds)
        ("job-append-ligands", "af3", job("t", [protein("B", "MKTAYIAKQRQISFVK"), {"ligand": {"id": "D", "ccdCodes": ["GOL"]}}]),
         ["--ligands=EDO", "--smiles=OCC(O)CO"], [*AF3_FAMILIES, "mol1"]),
        # (rf3's charges at a declared bond, atomworks 3.0.4's link chemistry: a Lys NZ on ATP's PG gives NZ +1 and O1G -1,
        # the pair given twice one bond; a declared DOUBLE is read as one, and NZ=PG has no valid valence - refused by
        # both twins in atomworks' words; the other families read neither order nor charge)
        ("rf3-link-charge", "af3", job("t", [protein("A", "MKTAYKAKQR"), {"ligand": {"id": "B", "ccdCodes": ["ATP"]}}],
                                       bondedAtomPairs=[[["A", 6, "NZ"], ["B", 1, "PG"]], [["B", 1, "PG"], ["A", 6, "NZ"]]]),
         [], AF3_FAMILIES),
        ("rf3-link-double", "af3", job("t", [protein("A", "MKTAYKAKQR"), {"ligand": {"id": "B", "ccdCodes": ["ATP"]}}],
                                       bondedAtomPairs=[[["A", 6, "NZ"], ["B", 1, "PG"]]], bondedAtomOrders=["doub"]),
         [], AF3_FAMILIES),
        # (a cacodylate's O1 leaves with its double bond and O2 takes it back: O2 -1 -> 0)
        ("rf3-link-cac", "af3", job("t", [protein("A", "MKTAYIACQRQISFVK"), {"ligand": {"id": "B", "ccdCodes": ["CAC"]}}],
                                    bondedAtomPairs=[[["A", 8, "SG"], ["B", 1, "AS"]]]), [], AF3_FAMILIES),
        # (an order left to atomworks, "?", is inferred from the CCD - infer_link_order - and "arom" is refused for rf3, as
        # atomworks' bonds.py refuses it; the other families read no order)
        ("rf3-link-infer", "af3", job("t", [protein("A", "MKTAYKACQR"), {"ligand": {"id": "B", "ccdCodes": ["ATP"]}},
                                            {"ligand": {"id": "C", "ccdCodes": ["CAC"]}}],
                                      bondedAtomPairs=[[["A", 6, "NZ"], ["B", 1, "PG"]], [["A", 8, "SG"], ["C", 1, "AS"]]],
                                      bondedAtomOrders=["?", "?"]), [], AF3_FAMILIES),
        ("rf3-link-arom", "af3", job("t", [protein("A", "MKTAYKAKQR"), {"ligand": {"id": "B", "ccdCodes": ["ATP"]}}],
                                     bondedAtomPairs=[[["A", 6, "NZ"], ["B", 1, "PG"]]], bondedAtomOrders=["arom"]),
         [], AF3_FAMILIES),
        # (rf3's MSA entity: chain type, sequence AND modifications, the modifications in any listed order one entity)
        ("rf3-msa-ptm-order", "af3", job("t", [
            protein("A", "MKTSYTAKQR", unpairedMsa=">q\nMKTSYTAKQR\n>h\nMKTAYTAKQR\n", pairedMsa="",
                    modifications=[{"ptmType": "SEP", "ptmPosition": 4}, {"ptmType": "TPO", "ptmPosition": 6}]),
            protein("B", "MKTSYTAKQR", unpairedMsa=">q\nMKTSYTAKQR\n>h\nMKTSYAAKQR\n", pairedMsa="",
                    modifications=[{"ptmType": "TPO", "ptmPosition": 6}, {"ptmType": "SEP", "ptmPosition": 4}]),
            protein("C", "MKTSYTAKQR", unpairedMsa=">q\nMKTSYTAKQR\n>h\nAKTSYTAKQR\n", pairedMsa="")]),
         [], AF3_FAMILIES),
        # (rf3's stereocentres of a userCCD component written with no pdbx_stereo_config: RDKit's possible centres - a
        # custom amino acid's CA in a chain, and a heavy-atom-only ligand's C2 with RDKit's implicit hydrogens; stock RF3
        # gives each three rows)
        ("rf3-userccd-stereo", "af3", job("t", [protein("A", "AAAAA", modifications=[{"ptmType": "ZAA", "ptmPosition": 2}]),
                                                protein("B", "AANAA"), {"ligand": {"id": "C", "ccdCodes": ["XG1"]}}],
                                          bondedAtomPairs=[[["B", 3, "ND2"], ["C", 1, "C1"]]],
                                          userCCD="data_ZAA\n_chem_comp.id ZAA\n_chem_comp.name 'Custom chiral modified AA'\n_chem_comp.type 'L-peptide linking'\n_chem_comp.mon_nstd_parent_comp_id ALA\n_chem_comp.one_letter_code A\n_chem_comp.formula 'C3 H6 F N O2'\n_chem_comp.formula_weight 107.08\n_chem_comp.pdbx_synonyms ?\nloop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nZAA N   N 0 N  1.200  0.200  0.000\nZAA CA  C 0 N  0.000  0.000  0.000\nZAA C   C 0 N -0.600  1.300  0.200\nZAA O   O 0 N -0.100  2.300 -0.200\nZAA OXT O 0 Y -1.800  1.400  0.700\nZAA CB  C 0 N -0.500 -0.900  1.100\nZAA CG  F 0 N -1.700 -1.300  0.800\nZAA HA  H 0 N -0.200 -0.400 -0.980\nloop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\nZAA N  CA  SING N\nZAA CA C   SING N\nZAA C  O   DOUB N\nZAA C  OXT SING N\nZAA CA CB  SING N\nZAA CB CG  SING N\nZAA CA HA  SING N\ndata_XG1\n_chem_comp.id XG1\n_chem_comp.name 'Heavy-atom-only custom ligand'\n_chem_comp.type 'NON-POLYMER'\n_chem_comp.mon_nstd_parent_comp_id ?\n_chem_comp.one_letter_code ?\n_chem_comp.formula 'C3 O2'\n_chem_comp.formula_weight 68.03\n_chem_comp.pdbx_synonyms ?\nloop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nXG1 C1 C 0 N 0.000 0.000 0.000\nXG1 C2 C 0 N 1.500 0.000 0.000\nXG1 C3 C 0 N 2.250 1.300 0.000\nXG1 O1 O 0 Y -0.700 1.200 0.000\nXG1 O2 O 0 N 1.500 -1.400 0.000\nloop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\nXG1 C1 C2 SING N\nXG1 C2 C3 SING N\nXG1 C1 O1 SING N\nXG1 C2 O2 SING N\n"),
         [], AF3_FAMILIES),
        # (rf3's stereocentres of a CCD component as stock atomworks finds them - RDKit's perception on its conformer,
        # every possible centre where it has no hydrogens or no usable conformer: C2 of (R)-2-butanol in all three)
        ("rf3-stereo-quadrants", "af3", job("t", [protein("A", "GAG"), {"ligand": {"id": "B", "ccdCodes": ["XB2"]}},
                                                  {"ligand": {"id": "C", "ccdCodes": ["XB3"]}}, {"ligand": {"id": "D", "ccdCodes": ["XB4"]}}],
                                            userCCD=butanol("XB2") + butanol("XB3", hydrogens=False)
                                            + butanol("XB4", stereo_column=False, flat=True)),
         [], AF3_FAMILIES),
        # (and on built-in metal and ring cis/trans components, as js/test/rf3-stereocentres.test.js holds the JavaScript to
        # stock atomworks: a heme's iron no centre, cobalamin's carbons centres though RDKit refuses its valences as
        # written, EH3's ring cis/trans atoms centres)
        ("rf3-stereo-metals", "af3", job("t", [protein("A", "GAG"), {"ligand": {"id": "B", "ccdCodes": ["HEM"]}},
                                               {"ligand": {"id": "C", "ccdCodes": ["B12"]}}, {"ligand": {"id": "D", "ccdCodes": ["EH3"]}}]),
         [], ["rosettafold3"]),
        # (a bond naming a residue its ligand chain does not have - AlphaFold 3's "Invalid residue ID(s) in bond" -
        # refused, where it was read as the one component's)
        ("bond-no-residue", "af3", job("t", [protein("A", "MKTAYKAKQR"), {"ligand": {"id": "B", "ccdCodes": ["ACT"]}}],
                                       bondedAtomPairs=[[["A", 6, "NZ"], ["B", 2, "C"]]]),
         [], AF3_FAMILIES),
        # (a coordination bond, metalc: left out of every family's features but rf3's, which refuses it; an order in
        # upper case, as AlphaFold 3 lowercases it, and "." for an inferred one)
        ("bond-metalc", "af3", job("t", [protein("A", "MKTAYKACQR"), {"ligand": {"id": "B", "ccdCodes": ["ZN"]}},
                                         {"ligand": {"id": "C", "ccdCodes": ["ATP"]}}],
                                   bondedAtomPairs=[[["A", 8, "SG"], ["B", 1, "ZN"]], [["A", 6, "NZ"], ["C", 1, "PG"]]],
                                   bondedAtomTypes=["metalc", "covale"], bondedAtomOrders=["SING", "Sing"]),
         [], AF3_FAMILIES),
        # (and its endpoints resolved as a covalent bond's are, refused in the same words: an atom its residue does not
        # have, a residue past its chain's end, an atom its ligand does not have - colabfold-jax refuses all three)
        *[(f"bond-metalc-{bad}", "af3", job("t", [protein("A", "MKTAYKACQR"), {"ligand": {"id": "B", "ccdCodes": ["ZN"]}}],
                                            bondedAtomPairs=[pair], bondedAtomTypes=["metalc"]), [], AF3_FAMILIES)
          for bad, pair in METALC_BAD_ENDPOINTS],
        # (a coordination bond between two adjacent residues of one chain is refused by the "discontinuous" families -
        # colabfold-jax's _filter_continuous_polymer_bonds; a covalent one is dropped from their features, as before)
        *[(f"bond-adjacent-polymer-{kind}", "af3", job("t", [protein("A", "MKTAYKACCR")],
                                                      bondedAtomPairs=[[["A", 8, "SG"], ["A", 9, "SG"]]], bondedAtomTypes=[kind]),
           [], AF3_FAMILIES) for kind in ("metalc", "covale")],
        ("bond-order-dot", "af3", job("t", [protein("A", "MKTAYKAKQR"), {"ligand": {"id": "B", "ccdCodes": ["ATP"]}}],
                                      bondedAtomPairs=[[["A", 6, "NZ"], ["B", 1, "PG"]]], bondedAtomOrders=["."]),
         [], AF3_FAMILIES),
        ("bond-order-bad", "af3", job("t", [protein("A", "MKTAYKAKQR"), {"ligand": {"id": "B", "ccdCodes": ["ATP"]}}],
                                      bondedAtomPairs=[[["A", 6, "NZ"], ["B", 1, "PG"]]], bondedAtomOrders=["single"]),
         [], AF3_FAMILIES),
        ("dimer-dna", "af3", job("t", [protein(["A", "B"], "MKTAYIAKQRQISFVKSHFSRQ"),
                                       {"dna": {"id": "C", "sequence": "ACGTTGCA"}}, {"rna": {"id": "D", "sequence": "ACGUU"}}]),
         [], AF3_FAMILIES),
        ("msa-test", "af3", job("t", [protein("A", TEST_QUERY)]), ["--a3m=@test.a3m"], AF3_FAMILIES),
        # af3x's crosslinks (js/shared/chem/crosslinkers.js): each pair a built-in bridge ligand bonded to its residues -
        # NHS ends on K and the N-terminus, a diazirine end on a glycine, CDI's one carbon bonded twice, and a pair on
        # an already crosslinked residue dropped with a note
        ("crosslinks", "af3", job("t", [protein("A", "MKTAYIAKQRQISFVKSHFSRQ"), protein("B", "GSKELAAKLGKEAYEK"),
                                        {"ligand": {"id": "C", "ccdCodes": ["GOL"]}}],
                                  crosslinks=[{"name": "DSSO", "residue_pairs": [[["A", 2], ["B", 3]], [["A", 2], ["B", 8]]]},
                                              {"name": "sulfo-SDA", "residue_pairs": [[["A", 1], ["B", 10]]]},
                                              {"name": "CDI", "residue_pairs": [[["A", 8], ["B", 11]]]}]), [], AF3_FAMILIES),
        ("crosslink-not-acylated", "af3", job("t", [protein("A", "MKTAYIAKQR"), protein("B", "GSKELAAK")],
                                              crosslinks=[{"name": "DSS", "residue_pairs": [[["A", 4], ["B", 3]]]}]),
         [], ["af3"]),
        ("crosslink-unknown", "af3", job("t", [protein("A", "MKTAYIAKQR")],
                                         crosslinks=[{"name": "EDC", "residue_pairs": [[["A", 2], ["A", 8]]]}]), [], ["af3"]),
        # (modified nucleotides at a chain's 5' end and side by side - openbind0 drops their leaving atoms at the ends
        # too and links only two atomised residues - and a standalone glycan, whose O1 AF3's rule drops)
        ("modified-ends", "af3", job("t", [protein("A", "MKTAYIAKQR"),
                                           {"dna": {"id": "B", "sequence": "GACTGA", "modifications": [
                                               {"modificationType": "6OG", "basePosition": 1},
                                               {"modificationType": "6MA", "basePosition": 2}]}},
                                           {"rna": {"id": "C", "sequence": "GACUGA", "modifications": [
                                               {"modificationType": "2MG", "basePosition": 1}]}}]), [], AF3_FAMILIES),
        # (a protein and an RNA chain, each with its own alignment inline - boltz2 and rf3 read the protein's alone)
        ("prot-rna-inline-msa", "af3", job("t", [
            protein("A", "GWSTELEKHREELKEFLKKEG", unpairedMsa=">q\nGWSTELEKHREELKEFLKKEG\n>p1\nGWSTELEKHREELKEFLKKEA\n"
                                                         ">p2\nGWSTEL-KHREELKEFLKKEG\n>p3\nGWSTEL-KHREELKEFLKKEG\n",
                    pairedMsa=""),
            {"rna": {"id": "B", "sequence": "GGCUAGCC", "unpairedMsa": ">q\nGGCUAGCC\n>r1\nGGCUAGCA\n>r2\nGG-UAGCC\n"}},
            {"ligand": {"id": "C", "ccdCodes": ["GOL"]}}]), [], AF3_FAMILIES),
        # (two chains with paired rows inline: protenix and OpenDDE fold the paired rows into each unpaired MSA)
        ("paired-inline-msa", "af3", job("t", [
            protein("A", "PREACHINGS", pairedMsa=">query\nPREACHINGS\n>s1\n--EACHINGS\n>s2\nPREACHINGS\n",
                    unpairedMsa=">query\nPREACHINGS\n>u1\nPREA--INGS\n>u2\nPREAcCHINGS\n"),
            protein("B", "LITERALLY", pairedMsa=">query\nLITERALLY\n>s1\nLITER-LLY\n>s2\n---------\n",
                    unpairedMsa=">query\nLITERALLY\n")]), [], AF3_FAMILIES),
        # (AF3's own pipeline: each chain's pairedMsa from its own search, UniProt headers, different depths - paired
        # by species (chains.js pairA3msBySpecies), a species two chains share ahead of one all three do not, an
        # isoform that names none, a chain missing a species gapped; and UniRef's ambiguity letters B Z U J O)
        ("paired-by-species", "af3", job("t", [
            protein("A", "PREACHINGS", pairedMsa=">query\nPREACHINGS\n>tr|Q1|Q1_MOUSE/2-9\nPREBCHINGS\n"
                    ">sp|P2|X_HUMAN\n--EACHINGS\n>sp|P3-2|Y_HUMAN\nPREACHINGZ\n>tr|Q4|Q4_YEAST\nPRUACHINGS\n"
                    ">tr|Q5|Q5_HUMAN\nPREACHIJGS\n", unpairedMsa=">query\nPREACHINGS\n>u1\nPREAcCHINOS\n"),
            protein("B", "LITERALLY", pairedMsa=">query\nLITERALLY\n>tr|R1|R1_HUMAN\nLITERALLB\n>tr|R2|R2_YEAST\n"
                    "LITER-LLY\n>tr|R3|R3_HUMAN\nLITEaRALLY\n", unpairedMsa=""),
            protein("C", "MKTAYIAK", pairedMsa=">query\nMKTAYIAK\n>tr|S1|S1_MOUSE\nMKTAYZAK\n>tr|S2|S2_HUMAN\nMKTAY-AK\n",
                    unpairedMsa="")]), [], AF3_FAMILIES),
        # (a template holding a phosphoserine and altlocs, 5K9P chain A: every family's template policy - the parent,
        # an UNK with its N, an UNK with N/CA/C/CB, the hit dropped, the first altloc - and AF3's arginine fix)
        ("template-modified", "af3", json.load(open(os.path.join(REPO, "js", "tools", "fixtures", "template-5k9p-sep.json"))),
         [], AF3_FAMILIES),
        ("glycan-standalone", "af3", job("t", [protein("A", "MKTAYIAKQR"), {"ligand": {"id": "B", "ccdCodes": ["NAG"]}},
                                               {"ligand": {"id": "C", "ccdCodes": ["NAG", "BMA"]}}],
                                         bondedAtomPairs=[[["C", 1, "O4"], ["C", 2, "C1"]]]), [], AF3_FAMILIES),
    ]
    caj, brs_a, brs_d = chain_sequence("5caj", "A"), chain_sequence("1brs", "A"), chain_sequence("1brs", "D")
    out += [
        ("tmpl-5caj", "af3", job("t", [protein("A", caj)]), ["--template=@F/5caj-crystal.pdb:A@0"], AF3_FAMILIES),
        # (a sequence the template does not match: the page's local alignment maps it; and a second, unrelated slot)
        ("tmpl-aligned", "af3", job("t", [protein("A", caj[:40] + caj[52:150].replace("L", "I") + caj[160:])]),
         ["--template=@F/5caj-crystal.pdb:A@0,@F/1qys-crystal.pdb:A@0"], AF3_FAMILIES),
        ("tmpl-1brs-merged", "af3", job("t", [protein("A", brs_a), protein("D", brs_d)]),
         ["--template=@F/1brs-crystal.pdb:A@0+@F/1brs-crystal.pdb:D@1"], AF3_FAMILIES),
        ("tmpl-1brs-nospan", "af3", job("t", [protein("A", brs_a), protein("D", brs_d)]),
         ["--template=@F/1brs-crystal.pdb:A@0+@F/1brs-crystal.pdb:D@1", "--no-span-chains"], AF3_FAMILIES),
        # (a modified residue and a ligand shift every token after them)
        ("tmpl-6mrr-sep-gol", "af3", job("t", [protein("A", SEQ_6MRR, modifications=[{"ptmType": "SEP", "ptmPosition": 3}]),
                                               {"ligand": {"id": "B", "ccdCodes": ["GOL"]}}]),
         ["--template=@F/6mrr-crystal.pdb:A@0"], AF3_FAMILIES),
        ("tmpl-four", "af3", job("t", [protein("A", caj)]),
         ["--template=" + ",".join(["@F/5caj-crystal.pdb:A@0"] * 4)], AF3_FAMILIES),
        # (each chain's own template PACKED into one slot as AF3 does - "&", what the worker sends for the page's rows,
        # the cross-chain block masked: the same bytes as tmpl-1brs-nospan; and six copies of a homomer, one slot
        # where a slot a copy was six and refused)
        ("tmpl-1brs-packed", "af3", job("t", [protein("A", brs_a), protein("D", brs_d)]),
         ["--template=@F/1brs-crystal.pdb:A@0&@F/1brs-crystal.pdb:D@1"], AF3_FAMILIES),
        ("tmpl-homomer-packed", "af3", job("t", [protein(c, SEQ_6MRR) for c in "ABCDEF"]),
         ["--template=" + "&".join(f"@F/6mrr-crystal.pdb:A@{i}" for i in range(6))], ["af3", "rosettafold3"]),
    ]
    # chai-1's own MSA inputs (js/shared/af3/featurise/chai-msa.js): a chain's uint8 profile over its deduplicated rows (600
    # rows: a column's count passes 256 and wraps), the single-sequence context of a modified protein and a DNA chain
    # with none, the duplicate rows masked - and an alignment of nothing but the query, which is none (ColabFold ebbd90d)
    wrap = open(synthetic_a3m("chai-wrap", SEQ_6MRR, 600, 3)).read()
    out += [
        ("chai-msa-complex", "af3", job("t", [protein("A", SEQ_6MRR, unpairedMsa=wrap, pairedMsa=""),
                                              protein("B", "MKTSYIAKQRQISFVK", modifications=[{"ptmType": "SEP", "ptmPosition": 4}],
                                                      unpairedMsa="", pairedMsa=""),
                                              {"dna": {"id": "C", "sequence": "ACGTTGCA"}}]), [], ["chai1"]),
        ("chai-query-only", "af3", job("t", [protein("A", SEQ_6MRR, unpairedMsa=f">q\n{SEQ_6MRR}\n", pairedMsa="")]), [],
         ["chai1"]),
    ]
    # 🔴 THE NETWORK ARM (--network): both exporters search api.colabfold.com for the same queries - the server
    # answers one query the same way twice, so the alignments, the pairing, the merge and the template hits must agree
    out += [
        ("net-search-6mrr", "af3", job("t", [protein("A", SEQ_6MRR)]), ["--search"], ["af3", "boltz2"], "network"),
        ("net-search-1brs", "af3", job("t", [protein("A", brs_a), protein("D", brs_d)]), ["--search"], ["af3", "rosettafold3"], "network"),
        ("net-search-templates", "af3", job("t", [protein("A", SEQ_6MRR)]), ["--search-templates"], ["af3", "protenix2"], "network"),
        ("net-search-chain-template", "af3", job("t", [protein("A", brs_a), protein("D", brs_d)]),
         ["--search", "--template-search-chains=1"], ["af3", "boltz2"], "network"),
    ]
    # AlphaFold 2 (tools/native-ref/af2/export_input.mjs): "families" are the bundles, monomer and multimer
    sa, sd = synthetic_a3m("brs-a", brs_a, 300, 1), synthetic_a3m("brs-d", brs_d, 200, 2)
    pa, pd = synthetic_a3m("brs-pa", brs_a, 60, 3), synthetic_a3m("brs-pd", brs_d, 60, 4)
    m6 = synthetic_a3m("6mrr", SEQ_6MRR, 900, 5)
    deep = synthetic_a3m("deep-5caj", caj, 8000, 9)      # (past 1 MiB: the JavaScript exporter's worker-thread path)
    # past AF-Multimer's crop (js/shared/input/chains.js MULTIMER_MSA_CROP): 1,500 paired rows a chain cut to 1,024, the
    # unpaired to what is left of 2,048, and a homodimer's 2,600 to 2,048 - the fixtures above never reach either
    ca, cd = synthetic_a3m("crop-a", brs_a, 2600, 11), synthetic_a3m("crop-d", brs_d, 2600, 12)
    cpa, cpd = synthetic_a3m("crop-pa", brs_a, 1500, 13), synthetic_a3m("crop-pd", brs_d, 1500, 14)
    c6 = synthetic_a3m("crop-6mrr", SEQ_6MRR, 2600, 15)
    # the self-MSA rule and the non-protein MSA (featurise.js dedupeSelfMsa, nativeNonproteinMsa): an alignment of the
    # query alone - one row for the families that dedupe, two for AlphaFold 3 and OpenBind-0 - and a protein's
    # alignment beside an RNA chain and a ligand (opendde and protenix2: the ligand UNK in every row and its profile,
    # the RNA's all-gap rows its query)
    query_only = os.path.join(WORK, "6mrr-query-only.a3m")
    with open(query_only, "w") as f:
        f.write(f">query\n{SEQ_6MRR}\n")
    # ColabFold's complex A3M as one --a3m (af3_export.h splitColabFoldA3m, colabfold-cpp 9b0064e, 5eb2e39): its paired
    # block kept paired, each chain its own rows - and a job with copies, the file holding each distinct chain once
    cf_ad = colabfold_complex_a3m("cf-complex-ad", [brs_a, brs_d], [1, 1], 40, 60, 31)
    cf_aab = colabfold_complex_a3m("cf-complex-aab", [brs_a, brs_d], [2, 1], 40, 60, 41)
    cf_aa = colabfold_complex_a3m("cf-complex-aa", [SEQ_6MRR], [2], 0, 60, 51, pair=False)
    # (chai-1 reads chai-lab's own pool, chai_pool.h, which has no JavaScript twin - its MSA cases are native-only)
    no_chai = [f for f in AF3_FAMILIES if f != "chai1"]
    out += [
        ("colabfold-complex", "af3", job("t", [protein("A", brs_a), protein("D", brs_d)]), [f"--a3m={cf_ad}"], no_chai),
        ("colabfold-complex-copies", "af3", job("t", [protein(["A", "B"], brs_a), protein("D", brs_d)]), [f"--a3m={cf_aab}"],
         no_chai),
        ("colabfold-homodimer", "af3", job("t", [protein(["A", "B"], SEQ_6MRR)]), [f"--a3m={cf_aa}"], no_chai),
    ]
    # the conformers' seed is the job's own modelSeeds[0] when no --seed is given, and --seed wins (colabfold-cpp #152):
    # a SMILES ligand's conformer is drawn at it in every family (AF3's N(0,1) move, the Protenix lineage's U(-1,1),
    # Boltz-2's choice among its stored ten) - at seed 7, at --seed=7 over a job's 1, and at --seed=3 over a job's 7
    biotin = {"ligand": {"id": "B", "smiles": "OC(=O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12"}}
    seeded = lambda seed: {**job("t", [protein("A", SEQ_6MRR), biotin]), "modelSeeds": [seed]}
    out += [
        ("job-seed-conformers", "af3", seeded(7), [], AF3_FAMILIES),
        ("cli-seed-conformers", "af3", seeded(1), ["--seed=7"], AF3_FAMILIES),
        ("cli-seed-over-job-seed", "af3", seeded(7), ["--seed=3"], AF3_FAMILIES),
    ]
    out += [
        ("self-msa", "af3", job("t", [protein("A", SEQ_6MRR)]), [f"--a3m={query_only}"], AF3_FAMILIES),
        ("nonprotein-msa", "af3", job("t", [protein("A", SEQ_6MRR), {"rna": {"id": "B", "sequence": "GGACUUCGGUCC"}},
                                            {"ligand": {"id": "C", "ccdCodes": ["GOL"]}}]), [f"--a3m={m6}"], AF3_FAMILIES),
    ]
    AF2 = ["monomer", "multimer"]
    sample_template = {"mmcif": open(os.path.join(FIX, "bioemu2", "6mrr-sample.cif")).read(),
                       "queryIndices": list(range(2, 42)), "templateIndices": list(range(0, 40))}
    # AlphaFold 3's input rules: a chain id is [A-Z]+ and names one chain (alphafold3 f43dfb8), and an empty template
    # map written by AlphaFold < 3.0.4 as templateIndices: null reads as [] (2546145)
    out += [
        ("chain-id-lowercase-refused", "af3", job("t", [protein("a", SEQ_6MRR)]), [], ["af3"]),
        ("chain-id-duplicate-refused", "af3", job("t", [protein(["A", "B"], SEQ_6MRR),
                                                         {"ligand": {"id": "A", "ccdCodes": ["GOL"]}}]), [], ["af3"]),
        ("template-null-indices", "af3", job("t", [protein("A", SEQ_6MRR, templates=[
            {"mmcif": sample_template["mmcif"], "queryIndices": [], "templateIndices": None}])]), [], ["af3"]),
    ]
    # colabfold-cpp #115-#138's twins (js: one commit a PR) - each case failed on js 1b7cec4 or names a behaviour already
    # matched
    out += [
        # (#127: a lifted template is a protein chain's only - an RNA chain's stays on the job for the reader to refuse by
        # name, where it was dropped unsaid - and an index that is negative, fractional or text is refused)
        ("cpp127-rna-template-refused", "af3", job("t", [protein("A", SEQ_6MRR), {"rna": {"id": "B", "sequence": "ACGU",
            "templates": [{"mmcif": sample_template["mmcif"], "queryIndices": [0], "templateIndices": [0]}]}}]), [], ["af3"]),
        *[(f"cpp127-template-index-{k}-refused", "af3", job("t", [protein("A", SEQ_6MRR, templates=[
            {"mmcif": sample_template["mmcif"], "queryIndices": q, "templateIndices": t}])]), [], ["af3"])
          for k, (q, t) in enumerate([([-1], [0]), (["x"], [0]), ([0], [1.5])])],
        # (#131: the Protenix family pools an RNA chain's alignment when it is the only one - the protein's empty - where
        # the batch was left with AlphaFold 3's MSA: a duplicated row and an insertion, which the two pool differently)
        ("cpp131-rna-only-msa", "af3", job("t", [
            protein("A", "GWSTELEKHREELKEFLKKEG", unpairedMsa="", pairedMsa=""),
            {"rna": {"id": "B", "sequence": "GGCUAGCC", "unpairedMsa": ">q\nGGCUAGCC\n>r1\nGGCUAGCA\n>r1dup\nGGCUAGCA\n"
                                                                      ">r2\nGGcaCUAGCC\n>r3\nAG-UAGCU\n"}},
            {"ligand": {"id": "C", "ccdCodes": ["GOL"]}}]), [], AF3_FAMILIES),
        # (#129 is prepare-input's validateMsa, which neither twin here runs: a job's own alignment with a # comment and
        # whitespace-only lines, read alike by both job readers - kept as the check that they do)
        ("cpp129-msa-comments", "af3", job("t", [
            protein("A", "GWSTELEKHREELKEFLKKEG", pairedMsa="",
                    unpairedMsa="# a comment\n>q\nGWSTELEKHREELKEFLKKEG\n  \n\t\n>p1\nGWSTELEKHREELKEFLKKEA\n# another\n"
                                ">p2\nGWSTEL-KHREELKEFLKKEG\n")]), [], AF3_FAMILIES),
        # (#128 is prepare-input's expandCrosslinks, which neither twin here runs: a crosslink beside a coordination bond
        # and a covalent one, the bridge's bonds appended after both, through each port's own expansion)
        *[(f"cpp128-{port}-metalc-crosslink", port, job("t", [
            protein("A", "MKTAYIAKQRQISFVKSHFSRQ"), protein("B", "GSKELAAKLGKEAYEKCAH"),
            {"ligand": {"id": "C", "ccdCodes": ["ZN"]}}, {"ligand": {"id": "D", "ccdCodes": ["GOL"]}}],
            bondedAtomPairs=[[["B", 17, "SG"], ["C", 1, "ZN"]], [["A", 13, "OG"], ["D", 1, "C1"]]],
            bondedAtomTypes=["metalc", "covale"],
            crosslinks=[{"name": "DSSO", "residue_pairs": [[["A", 2], ["B", 3]]]}]), [], families)
          for port, families in (("af3", AF3_FAMILIES), ("ef2", ["ef2"]), ("bioemu2", ["bioemu2"]))],
        # (#120 and #119 are finalize-output's publishCif, which neither twin here runs: the featurisers' side of each - a
        # declared DOUBLE bond to a converted selenomethionine's SE, and a single-component userCCD whose atom and bond
        # loops leave comp_id implicit)
        ("cpp120-mse-bond-order", "af3", job("t", [
            protein("A", "GSKTAMIAKQRQISFVK", modifications=[{"ptmType": "MSE", "ptmPosition": 6}]),
            {"ligand": {"id": "B", "ccdCodes": ["GOL"]}}],
            bondedAtomPairs=[[["A", 6, "SE"], ["B", 1, "C1"]]], bondedAtomOrders=["doub"]), [], [*AF3_FAMILIES, "mol1"]),
        ("cpp119-userccd-no-comp-id", "af3", job("t", [protein("A", "GAG"), {"ligand": {"id": "B", "ccdCodes": ["XB5"]}}],
                                                 userCCD=butanol_no_comp_id("XB5")), [], AF3_FAMILIES),
        # (#136-#138, the template mmCIF reader: a poly_seq num that is not a whole number from 1 skipped; a header and a
        # quoted value read as CIF has them - LOOP_ in any case, 'C1'' one value; a semicolon text field and a second data_
        # block's tables not this structure's)
        *[(f"cpp13{k}-template-{name}", "af3", job("t", [protein("A", SEQ_6MRR, templates=[
            {**sample_template, "mmcif": cif}])]), [], AF3_FAMILIES)
          for k, name, cif in template_cif_variants(sample_template["mmcif"])],
        *[(f"cpp13{k}-af2-template-{name}", "af2", job("t", [protein("A", SEQ_6MRR, templates=[
            {**sample_template, "mmcif": cif}])]), [], AF2)
          for k, name, cif in template_cif_variants(sample_template["mmcif"])],
        *[(f"cpp129-{port}-msa-comments", port, job("t", [
            protein("A", "GWSTELEKHREELKEFLKKEG", pairedMsa="",
                    unpairedMsa="# a comment\n>q\nGWSTELEKHREELKEFLKKEG\n  \n\t\n>p1\nGWSTELEKHREELKEFLKKEA\n# another\n"
                                ">p2\nGWSTEL-KHREELKEFLKKEG\n")]), [], [port]) for port in ("ef2", "bioemu2")],
    ]
    out += [
        ("af2-6mrr", "af2", job("t", [protein("A", SEQ_6MRR)]), [], AF2),
        # an unknown residue X reaches AF2 as DeepMind's index 20 (UNK), not ALA or VAL (colabfold-jax #74)
        ("af2-unknown-x", "af2", job("t", [protein("A", "MKTXAYIAKQRX")]), [], AF2),
        ("af2-6mrr-msa", "af2", job("t", [protein("A", SEQ_6MRR)]), [f"--a3m={m6}", "--seed=7", "--recycles=2"], AF2),
        ("af2-6mrr-shallow", "af2", job("t", [protein("A", SEQ_6MRR)]), [f"--a3m={m6}", "--max-msa=16", "--max-extra=40"], AF2),
        ("af2-deep", "af2", job("t", [protein("A", caj)]), [f"--a3m={deep}"], ["monomer"]),
        ("af2-test59", "af2", job("t", [protein("A", TEST_QUERY)]), ["--a3m=@test.a3m", "--max-msa=508"], AF2),
        ("af2-1brs", "af2", job("t", [protein("A", brs_a), protein("D", brs_d)]), [], AF2),
        ("af2-1brs-a3ms", "af2", job("t", [protein("A", brs_a), protein("D", brs_d)]), [f"--a3m={sa},{sd}"], AF2),
        ("af2-1brs-paired", "af2", job("t", [protein("A", brs_a), protein("D", brs_d)]),
         [f"--a3m={sa},{sd}", f"--paired-a3m={pa},{pd}"], AF2),
        ("af2-homodimer", "af2", job("t", [protein(["A", "B"], SEQ_6MRR)]), [f"--a3m={m6},{m6}"], AF2),
        ("af2-1brs-crop", "af2", job("t", [protein("A", brs_a), protein("D", brs_d)]),
         [f"--a3m={ca},{cd}", f"--paired-a3m={cpa},{cpd}", "--recycles=1"], AF2),
        ("af2-homodimer-crop", "af2", job("t", [protein(["A", "B"], SEQ_6MRR)]), [f"--a3m={c6},{c6}", "--recycles=1"], AF2),
        ("af2-5caj-template", "af2", job("t", [protein("A", caj)]), ["--template=@F/5caj-crystal.pdb:A"], AF2),
        ("af2-1brs-template", "af2", job("t", [protein("A", brs_a), protein("D", brs_d)]),
         ["--template=@F/1brs-crystal.pdb:A@0+@F/1brs-crystal.pdb:D@1"], AF2),
        # (a coordination bond, metalc, is LEFT OUT by AlphaFold 2 and the job folds as without it - colabfold-cpp
        # af2_topology_test.py, colabfold-jax's rule; #130 refused it and was reverted - between two of its own cysteines,
        # where no ligand refuses the job first)
        ("af2-metalc-left-out", "af2", job("t", [protein("A", "MKTCYKACQR")], bondedAtomPairs=[[["A", 4, "SG"], ["A", 8, "SG"]]],
                                                 bondedAtomTypes=["metalc"]), [], AF2),
        ("af2-ligand-refused", "af2", job("t", [protein("A", SEQ_6MRR), {"ligand": {"id": "B", "ccdCodes": ["GOL"]}}]), [], AF2),
        # (a job's own alignments are AlphaFold 3's: refused with the page's sentence - they had been dropped in silence and
        # the fold run from one row under "the file's own alignments" - and --a3m names an alignment instead)
        ("af2-inline-msa-refused", "af2", job("t", [protein("A", SEQ_6MRR, unpairedMsa=f">q\n{SEQ_6MRR}\n")]), [], AF2),
        ("af2-inline-msa-a3m", "af2", job("t", [protein("A", SEQ_6MRR, unpairedMsa=f">q\n{SEQ_6MRR}\n")]), [f"--a3m={m6}"], AF2),
        # a job's own inline template, aligned by its mapping; one chain of two templated, the other padded as
        # AlphaFold-Multimer's pipeline pads it (--template-pad=zero, RFD4's AF2 oracle); an alignment unmasked
        # (--msa-mask=0, the oracle's pct_seq_mask)
        ("af2-job-template", "af2", job("t", [protein("A", SEQ_6MRR, templates=[sample_template])]), [], AF2),
        ("af2-job-template-pad", "af2", job("t", [protein("A", SEQ_6MRR, templates=[sample_template]), protein("B", brs_d)]),
         ["--template-pad=zero"], ["multimer"]),
        ("af2-6mrr-unmasked", "af2", job("t", [protein("A", SEQ_6MRR)]), [f"--a3m={m6}", "--msa-mask=0"], AF2),
    ]
    # (colabfold-cpp #115: an alignment saved on Windows reads as its twin with Unix line ends - "\r" hid ColabFold's block
    # markers, ">101" among them, and changed the rows - through every reader of an outside alignment: ColabFold's
    # complex A3M, a chain's own and its paired file, AlphaFold 2's, ESMFold2's and BioEmu2's merged one)
    out += [
        ("cpp115-crlf-colabfold-complex", "af3", job("t", [protein("A", brs_a), protein("D", brs_d)]),
         [f"--a3m={crlf(cf_ad)}"], no_chai),
        ("cpp115-crlf-a3ms", "af3", job("t", [protein("A", brs_a), protein("D", brs_d)]),
         [f"--a3m={crlf(sa)},{crlf(sd)}"], no_chai),
        ("cpp115-crlf-a3ms-paired", "af3", job("t", [protein("A", brs_a), protein("D", brs_d)]),
         [f"--a3m={crlf(sa)},{crlf(sd)}", f"--paired-a3m={crlf(pa)},{crlf(pd)}"], no_chai),
        ("cpp115-crlf-af2-paired", "af2", job("t", [protein("A", brs_a), protein("D", brs_d)]),
         [f"--a3m={crlf(sa)},{crlf(sd)}", f"--paired-a3m={crlf(pa)},{crlf(pd)}"], AF2),
        ("cpp115-crlf-af2", "af2", job("t", [protein("A", SEQ_6MRR)]), [f"--a3m={crlf(m6)}"], AF2),
        ("cpp115-crlf-ef2", "ef2", job("t", [protein("A", brs_a), protein("D", brs_d)]), [f"--a3m={crlf(sa)},{crlf(sd)}"], ["ef2"]),
        ("cpp115-crlf-bioemu2-merged", "bioemu2", os.path.join(FIX, "bioemu2", "heteromer-nomsa.json"),
         [f"--a3m={crlf(os.path.join(FIX, 'bioemu2', 'msa', 'merged.a3m'))}",
          f"--paired-a3m={crlf(os.path.join(FIX, 'bioemu2', 'msa', 'merged-paired.a3m'))}"], ["bioemu2"]),
    ]
    # ESMFold2 (tools/native-ref/ef2/export_input.mjs)
    EF = ["ef2"]
    out += [
        ("ef2-6mrr", "ef2", job("t", [protein("A", SEQ_6MRR)]), [], EF),
        ("ef2-metalc", "ef2", job("t", [protein("A", "MKTAYKACQR"), {"ligand": {"id": "B", "ccdCodes": ["ZN"]}},
                                        {"ligand": {"id": "C", "ccdCodes": ["ATP"]}}],
                                  bondedAtomPairs=[[["A", 8, "SG"], ["B", 1, "ZN"]], [["A", 6, "NZ"], ["C", 1, "PG"]]],
                                  bondedAtomTypes=["metalc", "covale"], bondedAtomOrders=["SING", "Sing"]), [], EF),
        *[(f"ef2-metalc-{bad}", "ef2", job("t", [protein("A", "MKTAYKACQR"), {"ligand": {"id": "B", "ccdCodes": ["ZN"]}}],
                                           bondedAtomPairs=[pair], bondedAtomTypes=["metalc"]), [], EF)
          for bad, pair in METALC_BAD_ENDPOINTS],
        # (esm's tokenize_ligand_ccd: a ligand chain a covalent bond names drops EVERY CCD leaving atom - CAC keeps AS C1 C2;
        # and MSE atomised)
        ("ef2-cac-bonded", "ef2", job("t", [protein("A", "MKTAYIACQRQISFVKSHFSRQ"), {"ligand": {"id": "B", "ccdCodes": ["CAC"]}}],
                                      bondedAtomPairs=[[["A", 8, "SG"], ["B", 1, "AS"]]]), [], EF),
        ("ef2-mse", "ef2", job("t", [protein("A", "GSKTAMIAKQRQISFVK", modifications=[{"ptmType": "MSE", "ptmPosition": 6}])]), [], EF),
        # (esm links protein UNK to its neighbours - a plain one-token X too, whose links may be the only bonds: colabfold-cpp #87)
        ("ef2-plain-x", "ef2", job("t", [protein("A", "AXG"), protein("B", "AXXGKXL")]), [], EF),
        ("ef2-job-append-ligands", "ef2", job("t", [protein("B", "MKTAYIAKQRQISFVK"), {"ligand": {"id": "D", "ccdCodes": ["GOL"]}}]),
         ["--ligands=EDO", "--smiles=OCC(O)CO"], EF),
        # (the unknown nucleotide: res_type 27 / 32 and its backbone at the origin, as esm's tokenize_nucleotide)
        ("ef2-unknown-nucleotide", "ef2", job("t", [protein("A", SEQ_6MRR), {"dna": {"id": "B", "sequence": "NACGNTACGTN"}},
                                                    {"rna": {"id": "C", "sequence": "NACGNUACGUN"}}]), [], EF),
        ("ef2-6mrr-sep-gol", "ef2", job("t", [protein("A", SEQ_6MRR, modifications=[{"ptmType": "SEP", "ptmPosition": 3}]),
                                                   {"ligand": {"id": "B", "ccdCodes": ["GOL"]}}]), [], EF),
        ("ef2-dimer-dna", "ef2", job("t", [protein(["A", "B"], "MKTAYIAKQRQISFVKSHFSRQ"),
                                                {"dna": {"id": "C", "sequence": "ACGTTGCA"}}, {"rna": {"id": "D", "sequence": "ACGUU"}}]),
         [], EF),
        ("ef2-biotin-smiles", "ef2", job("t", [protein("A", SEQ_6MRR),
                                                    {"ligand": {"id": "B", "smiles": "OC(=O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12"}}]), [], EF),
        ("ef2-1brs-a3m", "ef2", job("t", [protein("A", brs_a), protein("D", brs_d)]), [f"--a3m={sa},{sd}"], EF),
        # a job's own alignment is read as esm reads ProteinInput.msa (colabfold-cpp #58): paired rows, then unpaired
        # past a shared query; a nucleic chain's is refused (ESMFold2 has no encoder for it)
        ("ef2-inline-msa", "ef2", job("t", [protein("A", SEQ_6MRR, unpairedMsa=f">q\n{SEQ_6MRR}\n")]), [], EF),
        ("ef2-inline-msa-paired", "ef2", job("t", [protein("A", "MKTAYIAKQRQISFVKSHFSRQ",
                                                          pairedMsa=">q\nMKTAYIAKQRQISFVKSHFSRQ\n>p\nMKTAYIAKQRQ-SFVKSHFSRQ\n",
                                                          unpairedMsa=">q\nMKTAYIAKQRQISFVKSHFSRQ\n>u\nMKTAYaIAKQRQISFVKAHFSRQ\n")]), [], EF),
        ("ef2-rna-inline-msa-refused", "ef2", job("t", [protein("A", SEQ_6MRR),
                                                        {"rna": {"id": "R", "sequence": "ACGU", "unpairedMsa": ">q\nACGU\n>h\nACGA\n"}}]), [], EF),
        # the page's Max MSA as an override of ESMFold2's own 16384 rows, and a value that is not a row count
        ("ef2-1brs-a3m-max-msa", "ef2", job("t", [protein("A", brs_a), protein("D", brs_d)]),
         [f"--a3m={sa},{sd}", "--max-msa=7"], EF),
        ("ef2-max-msa-refused", "ef2", job("t", [protein("A", SEQ_6MRR)]), ["--max-msa=1.5"], EF),
        # af3x's crosslinks through ESMFold2: the bridge bonded to its residues, and both bonds as LINK records in the
        # PDB template (which the port copies into the fold's PDB)
        ("ef2-crosslinks", "ef2", job("t", [protein("A", "MKTAYIAKQRQISFVKSHFSRQ"), protein("B", "GSKELAAKLGKEAYEK")],
                                      crosslinks=[{"name": "DSSO", "residue_pairs": [[["A", 2], ["B", 3]]]},
                                                  {"name": "sulfo-SDA", "residue_pairs": [[["A", 1], ["B", 10]]]}]), [], EF),
    ]
    # BioEmu2 (tools/native-ref/bioemu2/export_input.mjs): its own featuriser (js/shared/bioemu2/featurise.js), the page's SMILES
    # templates and alignment split (js/shared/bioemu2/inputs.js)
    B = ["bioemu2"]
    BF = os.path.join(FIX, "bioemu2")
    NUMBERED_6MRR = numbered_6mrr()
    out += [(f"bioemu2-{n}", "bioemu2", os.path.join(BF, f"{n}.json"), [], B)
            for n in ("6mrr", "6mrr-gol-sep", "rna-dna", "smiles", "6mrr-nag-ret", "heteromer")]
    out += [
        # (colabfold-cpp #134: a chiral secondary phosphine or arsine - two heavy neighbours and a bracket H - through the
        # SMILES template's InChI round trip, whose stereo entry was two neighbours long; the page already drops it)
        *[(f"cpp134-bioemu2-{name}", "bioemu2", job("t", [protein("A", "GWSTELEKHREELKEFLKKEG"),
                                                          {"ligand": {"id": "B", "smiles": smiles}}]), [], B)
          for name, smiles in (("phosphine", "C[P@H]CC"), ("phosphine-cw", "C[P@@H]CC"), ("arsine", "C[As@H]CC"))],
        ("bioemu2-glycan", "bioemu2", os.path.join(FIX, "glycan-standalone.json"), [], B),
        # (a coordination bond, metalc: out of the features - colabfold-jax's bioemu2_features reads covalent_bond_pairs -
        # and in the structure's LINK records and the physicality report's declared bonds, beside the covalent one)
        ("bioemu2-metalc", "bioemu2", job("t", [protein("A", "MKTAYKACQR"), {"ligand": {"id": "B", "ccdCodes": ["ZN"]}},
                                                {"ligand": {"id": "C", "ccdCodes": ["GOL"]}}],
                                          bondedAtomPairs=[[["A", 8, "SG"], ["B", 1, "ZN"]], [["A", 6, "NZ"], ["C", 1, "C1"]]],
                                          bondedAtomTypes=["metalc", "covale"], bondedAtomOrders=["SING", "sing"]), [], B),
        *[(f"bioemu2-metalc-{bad}", "bioemu2", job("t", [protein("A", "MKTAYKACQR"), {"ligand": {"id": "B", "ccdCodes": ["ZN"]}}],
                                                   bondedAtomPairs=[pair], bondedAtomTypes=["metalc"]), [], B)
          for bad, pair in METALC_BAD_ENDPOINTS],
        # (AlphaFold 3's "Invalid residue ID(s) in bond", in the words every other family gives it)
        ("bioemu2-bond-no-residue", "bioemu2", job("t", [protein("A", "MKTAYKAKQR"), {"ligand": {"id": "B", "ccdCodes": ["ACT"]}}],
                                                   bondedAtomPairs=[[["A", 6, "NZ"], ["B", 2, "C"]]]), [], B),
        # af3x's crosslinks: each pair a bridge chain after every other, bonded through bondedAtomPairs (a declared
        # bond beside them too), all of them LINK records in pdb.template; and the refusals, in BioEmu2's words
        ("bioemu2-crosslinks", "bioemu2", job("t", [protein("A", "MKTAYIAKQRQISFVKSHFSRQ"), protein("B", "GSKELAAKLGKEAYEK"),
                                                    {"ligand": {"id": "C", "ccdCodes": ["GOL"]}}],
                                              bondedAtomPairs=[[["A", 13, "OG"], ["C", 1, "C1"]]],
                                              crosslinks=[{"name": "DSSO", "residue_pairs": [[["A", 2], ["B", 3]]]},
                                                          {"name": "sulfo-SDA", "residue_pairs": [[["A", 1], ["B", 10]]]}]),
         [], B),
        ("bioemu2-crosslink-not-acylated", "bioemu2", job("t", [protein("A", "MKTAYIAKQR"), protein("B", "GSKELAAK")],
                                                          crosslinks=[{"name": "DSS", "residue_pairs": [[["A", 4], ["B", 3]]]}]),
         [], B),
        ("bioemu2-crosslink-unknown", "bioemu2", job("t", [protein("A", "MKTAYIAKQR")],
                                                     crosslinks=[{"name": "EDC", "residue_pairs": [[["A", 2], ["A", 8]]]}]), [], B),
        ("bioemu2-equilibrium-contacts", "bioemu2", os.path.join(BF, "6mrr.json"),
         ["--mode=equilibrium", f"--contacts={BF}/contacts.json"], B),
        ("bioemu2-a3m-per-chain", "bioemu2", os.path.join(BF, "heteromer-nomsa.json"),
         [f"--a3m={BF}/msa/u0.a3m,{BF}/msa/u1.a3m,{BF}/msa/u2.a3m", f"--paired-a3m={BF}/msa/p0.a3m,{BF}/msa/p1.a3m,{BF}/msa/p2.a3m"], B),
        ("bioemu2-a3m-merged", "bioemu2", os.path.join(BF, "heteromer-nomsa.json"),
         [f"--a3m={BF}/msa/merged.a3m", f"--paired-a3m={BF}/msa/merged-paired.a3m"], B),
        ("bioemu2-propagate-cif", "bioemu2", os.path.join(BF, "6mrr.json"),
         [f"--propagate-from={BF}/6mrr-sample.cif", "--lag-ns=2.5", "--propagation-steps=3"], B),
        ("bioemu2-propagate-pdb", "bioemu2", os.path.join(BF, "6mrr.json"), [f"--propagate-from={BF}/6mrr-sample.pdb"], B),
        ("bioemu2-wrong-frame-refused", "bioemu2", os.path.join(BF, "6mrr-gol-sep.json"), [f"--propagate-from={BF}/6mrr-sample.pdb"], B),
        # the page's Max MSA as an override of BioEmu2's own 4092 rows: the paired path and the unpaired one, and a
        # value that is not a row count
        ("bioemu2-a3m-per-chain-max-msa", "bioemu2", os.path.join(BF, "heteromer-nomsa.json"),
         [f"--a3m={BF}/msa/u0.a3m,{BF}/msa/u1.a3m,{BF}/msa/u2.a3m", f"--paired-a3m={BF}/msa/p0.a3m,{BF}/msa/p1.a3m,{BF}/msa/p2.a3m",
          "--max-msa=5"], B),
        ("bioemu2-a3m-unpaired-max-msa", "bioemu2", os.path.join(BF, "heteromer-nomsa.json"),
         [f"--a3m={BF}/msa/u0.a3m,{BF}/msa/u1.a3m,{BF}/msa/u2.a3m", "--max-msa=3"], B),
        ("bioemu2-max-msa-refused", "bioemu2", os.path.join(BF, "6mrr.json"), ["--max-msa=0"], B),
        # a homomer's merged alignment two copies wide over three copies (colabfold-cpp #57): each copy reads its own
        # columns, and the third, whose columns are empty, the FIRST copy's - not every copy the last one's
        ("bioemu2-a3m-merged-homomer", "bioemu2", job("t", [protein(["A", "B", "C"], HOMOMER)]),
         [f"--a3m={generated('homomer-merged.a3m', HOMOMER_MERGED)}"], B),
        # the job's residue numbering (colabfold-cpp #57): residueNumbering labels the output - negative, and past 9999
        # where the PDB's residue field runs into the insertion-code column, a LINK record among them - and
        # modelResidueNumbering moves residue_index by its gaps, keeping each chain's own origin
        ("bioemu2-numbering", "bioemu2", NUMBERED, [], B),
        ("bioemu2-numbering-duplicate-refused", "bioemu2",
         job("t", [protein("A", "GSKELAAK")], residueNumbering={"A": [1, 2, 3, 3, 4, 5, 6, 7]}), [], B),
        ("bioemu2-model-numbering-decreasing-refused", "bioemu2",
         job("t", [protein("A", "GSKELAAK")], modelResidueNumbering={"A": [1, 2, 3, 9, 8, 10, 11, 12]}), [], B),
        # ...and a starting frame numbered as the job labels its output: an mmCIF (auth_seq_id the label, label_seq_id
        # the position) and a PDB; and an mmCIF whose auth_seq_id is offset from its positions in a job that numbers
        # nothing, which must be read by position (label_seq_id) - not its neighbours' atoms by auth number
        ("bioemu2-numbering-propagate-cif", "bioemu2", NUMBERED_6MRR,
         [f"--propagate-from={generated('6mrr-sample+100.cif', shifted_cif(100))}"], B),
        ("bioemu2-numbering-propagate-pdb", "bioemu2", NUMBERED_6MRR,
         [f"--propagate-from={generated('6mrr-sample+100.pdb', shifted_pdb(100))}"], B),
        ("bioemu2-propagate-cif-offset-auth", "bioemu2", os.path.join(BF, "6mrr.json"),
         [f"--propagate-from={generated('6mrr-sample-3.cif', shifted_cif(-3))}"], B),
        # ...and every starting frame colabfold-cpp #89's own test reads: chains mapped bijectively in one namespace,
        # residues under one numbering and never a water, coordinates finite floats, altLoc A preferred
        *[(f"bioemu2-frame-{name}", "bioemu2", frame_job,
           [f"--propagate-from={generated(f'frame-{name}.' + ('cif' if text.startswith('data_') else 'pdb'), text)}"], B)
          for name, frame_job, text in frame_cases()],
    ]
    # ...and the steering potentials' tables (--steering: js/shared/bioemu2/steering-tables.js, the CCD's ligand half too),
    # over the stereochemistry the vendor ships (fetched once into ~/.cache/alphafold3/bioemu2)
    out += [(f"bioemu2-steering-{n}", "bioemu2", os.path.join(BF, f"{n}.json"), ["--steering"], B)
            for n in ("6mrr", "6mrr-gol-sep", "rna-dna", "smiles", "6mrr-nag-ret", "heteromer")]
    # ...and over a crop (colabfold-cpp #53): no C-N or O3'-P link across a gap of modelResidueNumbering, so the
    # bond and angle tables lose the links a gap deletes - a protein and a DNA chain cropped, and the numbered jobs
    out += [("bioemu2-steering-numbering", "bioemu2", NUMBERED, ["--steering"], B),
            ("bioemu2-steering-numbering-6mrr", "bioemu2", NUMBERED_6MRR, ["--steering"], B),
            ("bioemu2-steering-crop", "bioemu2", CROPPED, ["--steering"], B),
            ("bioemu2-crop", "bioemu2", CROPPED, [], B)]
    out.append(("bioemu2-steering-glycan", "bioemu2", os.path.join(FIX, "glycan-standalone.json"), ["--steering"], B))
    # head-to-tail cyclic chains (colabfold-cpp featurise/cyclic.h, js/shared/af3/featurise/cyclic.js): an entry's
    # `"cyclic": true` and the job's `cyclicChains`, a cyclic chain beside a linear one and a ligand, a modified residue
    # inside a ring (its atom tokens share one residue index, so the period stays the residue count), and the refusals
    SFTI, KALATA = "GRCTKSIPPICFPD", "CGETCVGGTCNTPGCTCSWPVCTRNGLPV"
    cyc = lambda chain, seq, **extra: protein(chain, seq, cyclic=True, **extra)
    out += [
        ("cyclic-sfti", "af3", job("t", [cyc("A", SFTI)]), ["--seed=1"], AF3_FAMILIES),
        ("cyclic-mixed", "af3", job("t", [cyc("A", KALATA), protein("B", SEQ_6MRR), {"rna": {"id": "C", "sequence": "GGACUUCGG"}},
                                          {"ligand": {"id": "D", "ccdCodes": ["GOL"]}}], cyclicChains=["C"]), ["--seed=1"], AF3_FAMILIES),
        ("cyclic-sep", "af3", job("t", [cyc("A", SFTI, modifications=[{"ptmType": "SEP", "ptmPosition": 6}])]), ["--seed=1"], AF3_FAMILIES),
        ("cyclic-copies", "af3", job("t", [protein(["A", "B"], SFTI)], cyclicChains=["A", "B"]), ["--seed=1"], AF3_FAMILIES),
        ("cyclic-ligand-refused", "af3", job("t", [protein("A", SFTI), {"ligand": {"id": "B", "ccdCodes": ["GOL"]}}],
                                             cyclicChains=["B"]), [], ["af3"]),
        ("cyclic-copy-refused", "af3", job("t", [protein(["A", "B"], SFTI)], cyclicChains=["A"]), [], ["af3"]),
        ("cyclic-bool-refused", "af3", job("t", [protein("A", SFTI, cyclic="yes")]), [], ["af3"]),
        ("af2-cyclic", "af2", job("t", [cyc("A", KALATA)]), [], ["monomer", "multimer"]),
        ("af2-cyclic-complex", "af2", job("t", [cyc("A", SFTI), protein("B", SEQ_6MRR)]), [], ["monomer", "multimer"]),
        ("ef2-cyclic", "ef2", job("t", [cyc("A", KALATA), protein("B", SEQ_6MRR)], cyclicChains=["B"]), [], ["ef2"]),
        ("ef2-cyclic-sep", "ef2", job("t", [cyc("A", SFTI, modifications=[{"ptmType": "SEP", "ptmPosition": 6}])]), [], ["ef2"]),
        ("bioemu2-cyclic", "bioemu2", job("t", [cyc("A", KALATA), protein("B", SEQ_6MRR)], cyclicChains=["B"]), [], ["bioemu2"]),
        ("bioemu2-cyclic-sep", "bioemu2", job("t", [cyc("A", SFTI, modifications=[{"ptmType": "SEP", "ptmPosition": 6}])]), [], ["bioemu2"]),
        ("bioemu2-cyclic-ligand-refused", "bioemu2", job("t", [protein("A", SFTI), {"ligand": {"id": "B", "ccdCodes": ["GOL"]}}],
                                                         cyclicChains=["B"]), [], ["bioemu2"]),
    ]
    if os.path.isdir(AF3_EXAMPLES):
        for name in sorted(os.listdir(AF3_EXAMPLES)):
            if name.endswith(".json"):
                out.append((f"example-{name[:-5]}", "af3", os.path.join(AF3_EXAMPLES, name), [], ["af3", "boltz2", "rosettafold3", "protenix2", "opendde", "opendde_v2", "openbind0", "intellifold2"]))
                out.append((f"ef2-example-{name[:-5]}", "ef2", os.path.join(AF3_EXAMPLES, name), [], ["ef2"]))
                out.append((f"bioemu2-example-{name[:-5]}", "bioemu2", os.path.join(AF3_EXAMPLES, name), [], ["bioemu2"]))
    return out


def resolve_cases():
    """(name, request, network) for resolve-templates against tools/native-ref/resolve_templates.mjs"""
    caj = open(os.path.join(FIX, "5caj-crystal.pdb")).read()
    upload = {"kind": "upload", "text": caj, "source": "A", "filename": "5caj.pdb"}
    return [
        ("resolve-upload", {"entities": [
            {"type": "protein", "value": "MKTAYIAKQR", "copies": 2, "template": upload},
            {"type": "dna", "value": "ACGT", "copies": 1},
            {"type": "protein", "value": "MKTAYIAKQR", "copies": 1, "template": {"kind": "search"}},
            {"type": "ligand", "value": "GOL", "copies": 1},
            {"type": "protein", "value": "GGGG", "copies": 1, "template": {"kind": "pdb", "source": ""}},
            {"type": "protein", "value": "GGGG", "copies": 1, "template": {"kind": "upload", "text": caj}}]}, False),
        ("resolve-pdb", {"entities": [{"type": "protein", "value": "MKTAYIAKQR", "copies": 1,
                                       "template": {"kind": "pdb", "source": "1QYS_A"}}]}, True),
        # 🔴 AlphaFold DB ANSWERS NODE'S fetch WITH 403 (and serves curl and a browser), so the JavaScript resolver
        # cannot be this case's reference from a command line: the native side is checked on its own output
        ("resolve-afdb", {"entities": [{"type": "protein", "value": "MKTAYIAKQR", "copies": 1,
                                        "template": {"kind": "afdb", "source": "P69905"}}]}, "native-only"),
    ]


def check_resolve(name, request, network):
    base = os.path.join(WORK, name)
    shutil.rmtree(base, ignore_errors=True)
    os.makedirs(base)
    path = os.path.join(base, "request.json")
    json.dump(request, open(path, "w"))
    nv = run([os.path.join(REPO, "cuda", "cpp", "featurise", "resolve-templates"), path, base + "/native"])
    if network == "native-only":
        if nv[0] != 0:
            return f"native exit {nv[0]} ({refusal(nv[1])})"
        [entry] = json.loads(nv[1].strip().splitlines()[-1])
        text = open(entry["file"]).read()
        atoms = sum(line.startswith("ATOM") for line in text.splitlines())
        if entry["kind"] != "afdb" or atoms < 100 or entry["source"] != request["entities"][0]["template"]["source"]:
            return f"{entry} with {atoms} ATOM records"
        return None
    js = run(["node", os.path.join(REPO, "tools", "native-ref", "resolve_templates.mjs"), path, base + "/js"])
    if js[0] != 0 or nv[0] != 0:
        if js[0] != 0 and nv[0] != 0 and refusal(js[1]) == refusal(nv[1]):
            return None
        return f"JS exit {js[0]} ({refusal(js[1])}), native exit {nv[0]} ({refusal(nv[1])})"
    a = json.loads(js[1].strip().splitlines()[-1].replace(base + "/js", "@"))
    b = json.loads(nv[1].strip().splitlines()[-1].replace(base + "/native", "@"))
    if a != b:
        return f"{a} against native {b}"
    for entry in a:
        if "file" in entry:
            fa, fb = entry["file"].replace("@", base + "/js"), entry["file"].replace("@", base + "/native")
            if open(fa, "rb").read() != open(fb, "rb").read():
                return f"{entry['file']} differs"
    return None


def read_idx(path):
    entries = []
    for line in open(path).read().splitlines():
        parts = line.split(" ")
        if parts[0] == "m":
            entries.append(("m", parts[1], " ".join(parts[2:])))
        else:
            entries.append((parts[0], parts[1], int(parts[2]), int(parts[3])))
    return entries


def compare(js_dir, native_dir):
    """None when identical, else a sentence naming the first difference."""
    for name in ("template.pdb", "pdb.template", "search.a3m", "confidence.template.json", "chain_ids.txt"):
        a, b = os.path.join(js_dir, name), os.path.join(native_dir, name)
        if os.path.exists(a) != os.path.exists(b):
            return f"{name}: present on one side only"
        if os.path.exists(a) and open(a, "rb").read() != open(b, "rb").read():
            la, lb = open(a).read().splitlines(), open(b).read().splitlines()
            for i, (x, y) in enumerate(zip(la, lb)):
                if x != y:
                    return f"{name} line {i + 1}: {x!r} against native {y!r}"
            return f"{name}: {len(la)} lines against native {len(lb)}"
    ia, ib = read_idx(os.path.join(js_dir, "model.idx")), read_idx(os.path.join(native_dir, "model.idx"))
    ba, bb = open(os.path.join(js_dir, "model.bin"), "rb").read(), open(os.path.join(native_dir, "model.bin"), "rb").read()
    for k, (x, y) in enumerate(zip(ia, ib)):
        if x[0] != y[0] or x[1] != y[1]:
            return f"entry {k}: {x[0]} {x[1]} against native {y[0]} {y[1]}"
        if x[0] == "m":
            if x[2] != y[2]:
                return f"{x[1]}: {x[2]} against native {y[2]}"
            continue
        if x[3] != y[3]:
            return f"{x[1]}: length {x[3]} against native {y[3]}"
        ca, cb = ba[x[2] * 4:(x[2] + x[3]) * 4], bb[y[2] * 4:(y[2] + y[3]) * 4]
        if ca != cb:
            fmt = "f" if x[0] == "t" else "i"
            va, vb = struct.unpack(f"<{x[3]}{fmt}", ca), struct.unpack(f"<{y[3]}{fmt}", cb)
            diff = [i for i in range(x[3]) if struct.pack(f"<{fmt}", va[i]) != struct.pack(f"<{fmt}", vb[i])]
            i = diff[0]
            return f"{x[1]}: {len(diff)} of {x[3]} differ, first [{i}] {va[i]!r} against native {vb[i]!r}"
    if len(ia) != len(ib):
        extra = (ia if len(ia) > len(ib) else ib)[min(len(ia), len(ib))]
        return f"{len(ia)} entries against native {len(ib)} (first unmatched: {extra[1]} on the {'JS' if len(ia) > len(ib) else 'native'} side)"
    return None


def run(cmd, cwd=REPO):
    started = time.time()
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr, time.time() - started


def refusal(said):
    for line in said.splitlines():
        if line.startswith("Error: ") or "Error: " in line[:40]:
            return line.split("Error: ", 1)[1].strip()
    return said.strip().splitlines()[-1] if said.strip() else ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    parser.add_argument("--family", default="")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--network", action="store_true", help="only the cases that search api.colabfold.com")
    parser.add_argument("--ccd", default="", help="a local CCD the native side reads (components.cif)")
    a = parser.parse_args()
    native = os.path.join(REPO, "cuda", "cpp", "featurise", "af3-featurise")
    if not os.access(native, os.X_OK):
        sys.exit(f"{native} is not built (bash cuda/build.sh featurise)")
    os.makedirs(WORK, exist_ok=True)
    # (without --ccd, the native side fetches each component from the RCSB into a cache of its own made for this run, as the
    # JavaScript fetches it: its standing cache, ~/.cache/localfold/ccd, keeps a component as it was the day it was
    # first fetched, and the RCSB revises them - HEM's ideal coordinates on 2026-11-20 - so the two read different
    # conformers of one code and the gate blamed the featurisers. BioEmu2's exporter is the exception: it reads that
    # standing cache itself, as its native twin does, so its native side keeps it)
    ccd_dir = os.path.join(WORK, f"ccd-{os.getpid()}")
    ccd = [f"--ccd={os.path.abspath(a.ccd)}"] if a.ccd else [f"--ccd-dir={ccd_dir}"]
    failed, passed, skipped = [], 0, 0
    for case in cases():
        name, port, spec, extra, families = case[:5]
        if a.only and a.only not in name:
            continue
        if (len(case) > 5 and case[5] == "network") != a.network:
            continue
        for family in families:
            if a.family and family != a.family:
                continue
            tag = f"{name}/{family}"
            base = os.path.join(WORK, name.replace("/", "_") + "-" + family)
            shutil.rmtree(base, ignore_errors=True)
            os.makedirs(base)
            if isinstance(spec, str):
                job_path = spec
            else:
                job_path = os.path.join(base, "job.json")
                json.dump(spec, open(job_path, "w"))
            args = [x.replace("@test.a3m", os.path.join(FIX, "test.a3m")).replace("@F/", FIX + "/") for x in extra]
            if port == "bioemu2":
                common = [f"--job={job_path}", *args]
                js_code, js_said, js_s = run([*NODE, os.path.join(REPO, "tools", "native-ref", "bioemu2", "export_input.mjs"), base + "/js", *common])
                nv_code, nv_said, nv_s = run([native.replace("af3-featurise", "bioemu2-featurise"), base + "/native", *common, *(ccd if a.ccd else [])])
                js_said = js_said.replace(base + "/js", "<out>")
                nv_said = nv_said.replace(base + "/native", "<out>")
            elif port == "ef2":
                common = [f"--job={job_path}", *args]
                js_code, js_said, js_s = run([*NODE, os.path.join(REPO, "tools", "native-ref", "ef2", "export_input.mjs"), base + "/js", *common])
                nv_code, nv_said, nv_s = run([native.replace("af3-featurise", "ef2-featurise"), base + "/native", *common, *ccd])
            elif port == "af2":
                bundle = os.path.join(REPO, "model" if family == "monomer" else "model-multimer")
                common = [f"--bundle={bundle}", f"--job={job_path}", *args]
                js_code, js_said, js_s = run([*NODE, os.path.join(REPO, "tools", "native-ref", "af2", "export_input.mjs"), base + "/js", *common])
                # (the native featuriser reads af3-any-model's checkpoint of the same model since colabfold-cpp ae42108 - LocalFold's
                # bundles are not read natively - so it is handed that file's directory, where the JavaScript keeps its bundle)
                blob = os.path.expanduser(os.path.join("~/.cache/localfold", "af3am-model_1_ptm" if family == "monomer" else "af3am-model_1_multimer_v3"))
                nv_common = [f"--weights={blob}", *common[1:]]
                nv_code, nv_said, nv_s = run([native.replace("af3-featurise", "af2-featurise"), base + "/native", *nv_common])
            else:
                common = ["--no-weights", f"--family={family}", f"--job={job_path}", "--max-msa=512", *args]
                js_code, js_said, js_s = run([*NODE, os.path.join(REPO, "tools", "native-ref", "af3", "export-model.mjs"), base + "/js", *common],
                                             cwd=os.path.join(REPO, "cuda", "af3"))
                nv_code, nv_said, nv_s = run([native, base + "/native", *common, *ccd])
            must = name in MUST_REFUSE and (MUST_REFUSE[name] is None or family in MUST_REFUSE[name])
            if must and js_code == 0 and nv_code == 0:
                failed.append(tag)
                print(f"  FAIL {tag}: both accept a job they must refuse")
                continue
            if not must and name in MUST_REFUSE and (js_code != 0 or nv_code != 0):
                failed.append(tag)
                print(f"  FAIL {tag}: refused, where this family takes it - {refusal(js_said if js_code else nv_said)}")
                continue
            if js_code != 0 or nv_code != 0:
                if js_code != 0 and nv_code != 0 and refusal(js_said) == refusal(nv_said):
                    print(f"  ok   {tag}: both refuse - {refusal(js_said)}")
                    passed += 1
                elif js_code != 0 and nv_code != 0:
                    failed.append(tag)
                    print(f"  FAIL {tag}: both refuse, differently\n         JS:     {refusal(js_said)}\n         native: {refusal(nv_said)}")
                else:
                    failed.append(tag)
                    side, said = ("JS", js_said) if js_code != 0 else ("native", nv_said)
                    print(f"  FAIL {tag}: only {side} refuses - {refusal(said)}")
                continue
            problem = compare(base + "/js", base + "/native")
            if problem:
                failed.append(tag)
                print(f"  FAIL {tag}: {problem}")
            else:
                passed += 1
                print(f"  ok   {tag}: identical (JS {js_s:.2f} s, native {nv_s:.2f} s)")
            if not a.keep and not problem:
                shutil.rmtree(base, ignore_errors=True)
    # the SMILES chemistry on its own: js/tools/fixtures/smiles-corpus.txt - the 74 molecules held to RDKit and 904
    # RDKit re-writings of them, plus malformed strings - one line each, conformer coordinates included
    if not a.network and (not a.only or a.only in "chem-smiles-corpus"):
        corpus = open(os.path.join(FIX, "smiles-corpus.txt")).read()
        js = subprocess.run(["node", os.path.join(REPO, "js", "tools", "chem-probe.mjs")], input=corpus, capture_output=True, text=True)
        nv = subprocess.run([os.path.join(REPO, "cuda", "cpp", "featurise", "chem-probe")], input=corpus, capture_output=True, text=True)
        la, lb, smiles = js.stdout.splitlines(), nv.stdout.splitlines(), corpus.splitlines()
        bad = [k for k in range(max(len(la), len(lb))) if k >= len(la) or k >= len(lb) or la[k] != lb[k]]
        if bad:
            failed.append("chem-smiles-corpus")
            k = bad[0]
            print(f"  FAIL chem-smiles-corpus: {len(bad)} of {len(smiles)} differ, first {smiles[k] if k < len(smiles) else '?'}")
        else:
            passed += 1
            print(f"  ok   chem-smiles-corpus: {len(la)} of {len(smiles)} identical ({sum(l.startswith('ERR') for l in la)} refusals)")
    for name, request, network in resolve_cases():
        if (a.only and a.only not in name) or bool(network) != a.network:
            continue
        problem = check_resolve(name, request, network)
        if problem:
            failed.append(name)
            print(f"  FAIL {name}: {problem}")
        else:
            passed += 1
            print(f"  ok   {name}: " + ("the native resolver fetched it (no JavaScript reference)" if network == "native-only" else "identical"))
    shutil.rmtree(ccd_dir, ignore_errors=True)
    print(f"\n{passed} identical, {len(failed)} differ" + (f": {', '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
