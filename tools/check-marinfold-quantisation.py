"""How small can MarinFold's browser bundle be before its contacts get worse? Held against cf-mfold, the reference.

    # 1. candidate bundles, with the repository's own quantiser
    python3 tools/quantize_af3.py --source model-marinfold-f32 --out model-marinfold-int4 --bits 4 --group 32
    # 2. decode one EXACTLY as the page does and write it as cf-mfold weights (model.idx + model.bin)
    python3 tools/check-marinfold-quantisation.py dequant --bundle model-marinfold-int4 --out <dir>
    python3 tools/check-marinfold-quantisation.py verify  --bundle model-marinfold-int4      # against dtype.js itself
    # 3. contacts for a FASTA through cf-mfold, every variant and seed, then the table
    python3 tools/check-marinfold-quantisation.py contacts --weights=<dir> --fasta=<all.fasta> --seed=0 --out=<run>
    python3 tools/check-marinfold-quantisation.py score --ref=<f32 run> --run int4=<run> --run f32-seed1=<run>
    # 4. the downstream check: Helico folded from each run's top-L contacts, CA-RMSD to the crystal and to f32's fold
    python3 tools/check-marinfold-quantisation.py fold --run f32=<run> --run int4=<run> --targets=8hxs_A,7bqd_A

THE DECODE IS THE PAGE'S, NOT A GUESS AT IT. `shared/weights/dtype.js` readTensorRange widens a packed code as
`code * scale + zero` in float64 (a JavaScript number) with the float16 scale and zero point, and rounds ONCE into a
Float32Array; `dequant` does exactly that in numpy, and `verify` runs dtype.js's own `readTensor` under node on
sampled tensors and requires ZERO differing bits. `dequant` on the float32 bundle reproduces cf-mfold's model.bin
byte for byte, which is the check that the name and offset mapping is right. (A WebGPU decode that computes in f32,
or decodes straight to f16, differs from this in the last place; that is not what is being measured here.)

THE BAR IS A SEED, NOT ZERO. cf-mfold's ensemble draws K random document realisations, so two float32 runs at
different seeds already disagree; `score` prints the float32 seed-to-seed delta beside every variant's, and a variant
is "within noise" when its mean and worst-protein deltas against seed 0 sit inside what seed 1 does to float32.

Metric: MarinFold's own (`~/data/opus-contacts/marinfold/mf_metrics.py`: pyconfind truth, `native` mode, pairs at
|i-j| >= 6, precision at the top L/5, L/2 and L), on the 45 de novo designs of `ownset_summary.json` and the 20
FoldBench test proteins of `test20.txt`.

MEASURED 2026-12-09 on a GH200, cf-mfold fast mode, ensemble 8, seeds 0-3 averaged (int3 rows: seed 0 only). Delta is
against float32's own 4-seed average; float32's seeds {0,1} against {2,3} move the set means by up to 0.007.

    bundle        MiB    de novo (45) dP@L/5  dP@L/2  dP@L     FoldBench (20) dP@L/5  dP@L/2  dP@L
    float32      5613    0.840  0.715  0.569 (absolute)        0.765  0.675  0.519 (absolute)
    int5  g32    1089    -0.000  +0.001  +0.001                +0.003  -0.003  +0.000
    int4  g32     915    -0.008  -0.007  -0.004   <- shipped   -0.009  -0.010  -0.004
    int4  g64     828    -0.015  -0.010  -0.006                -0.012  -0.009  -0.006
    int3/4 mix    819    -0.011  -0.011  -0.005                -0.013  -0.010  -0.009   (mlpUp int3, rest int4, g32)
    int4  g128    785    -0.029  -0.017  -0.010                -0.011  -0.023  -0.014
    int3  g32     741    -0.057  -0.042  -0.026                -0.045  -0.046  -0.025
    int3  g128    610    -0.713  -0.606  -0.480                -0.660  -0.601  -0.464   COLLAPSES

🔴 int3 g128 IS ESM-C'S SCHEME AND IT DESTROYS MARINFOLD: P@L/5 0.84 -> 0.13. A contact score here is a DIFFERENCE of
two log-probabilities out of a 24-block decoder, so the readout amplifies weight error where ESM-C's embedding does
not. Do not carry a scheme between models. int4 g32 loses ~1% relative, the size of one seed's spread, and Helico
folded from its top-L contacts is indistinguishable from float32's (8HXS 2.67 / 2.61 A to the crystal over Helico
seeds 1-3, 7BQD 1.79 / 1.82, pLDDT 83.9 / 84.5 and 90.4 / 90.4; float32's own seed-1 contacts move the fold 1.10 A
and 0.38 A, int4's 0.85 and 0.39). int5 is exact but over a gigabyte.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRATCH = pathlib.Path("/tmp/claude-1000/-home-ubuntu-localfold/1b115307-d20a-4a44-a647-ac2063a3dc82/scratchpad")
CF_MFOLD = os.environ.get("CF_MFOLD", str(SCRATCH / "cfc/cf-mfold"))
CF_AF3 = os.environ.get("CF_AF3", str(SCRATCH / "cfc/cf-af3"))
SOURCE_IDX = pathlib.Path.home() / "data/opus-contacts/mfold-weights/model.idx"
MARINFOLD = pathlib.Path.home() / "data/opus-contacts/marinfold"
HELICO_WEIGHTS = os.environ.get("HELICO_WEIGHTS", str(pathlib.Path.home() / "helico-weights4"))
NODE = os.environ.get("NODE", str(pathlib.Path.home() / "opt/node-v22.11.0-linux-arm64/bin/node"))


# ---------------------------------------------------------------------------------------------------------------- decode

def bundle_name(idx_name):
    """cf-mfold's `f/mfold/blocks/7/qkv` -> the bundle's `mfold/blocks/07/qkv/weights` (export_marinfold_model.py)."""
    name = idx_name[2:]
    match = re.match(r"mfold/blocks/(\d+)/(.*)", name)
    leaf = match.group(2) if match else name.split("/")[-1]
    suffix = "scale" if leaf.endswith("Norm") else "weights"
    if match:
        return "mfold/blocks/%02d/%s/%s" % (int(match.group(1)), leaf, suffix)
    return "%s/%s" % (name, suffix)


def read_idx(path):
    out = []
    for line in open(path):
        parts = line.split()
        if parts[0] == "t":
            out.append((parts[1], int(parts[2]), int(parts[3])))       # offset and count in float32 elements
    return out


def decode(record, blob):
    """One tensor as float32, as dtype.js readTensorRange does it (float64 arithmetic, one rounding)."""
    count = int(np.prod(record["shape"]))
    start = record.get("byteOffset", 0)
    if record["dtype"] == "float32":
        return np.frombuffer(blob, "<f4", count, start).copy()
    bits = int(record["dtype"][3:])
    block = record["block"]
    groups = -(-count // block)
    group_bytes = block * bits // 8
    packed = np.frombuffer(blob, np.uint8, groups * group_bytes, start).reshape(groups, group_bytes)
    stream = np.unpackbits(packed, axis=1, bitorder="little").reshape(groups, block, bits)
    codes = (stream.astype(np.uint16) << np.arange(bits, dtype=np.uint16)).sum(2)
    scales = np.frombuffer(blob, "<f2", groups, record["scaleOffset"]).astype(np.float64)
    zeros = np.frombuffer(blob, "<f2", groups, record["zeroOffset"]).astype(np.float64)
    values = codes.astype(np.float64) * scales[:, None] + zeros[:, None]
    return values.reshape(-1)[:count].astype(np.float32)


def dequant(bundle, out, idx=SOURCE_IDX):
    bundle, out = pathlib.Path(bundle), pathlib.Path(out)
    manifest = json.loads((bundle / "manifest.json").read_text())
    tensors = manifest["tensors"]
    entries = read_idx(idx)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(idx, out / "model.idx")
    total = max(offset + count for _, offset, count in entries)
    data = np.memmap(out / "model.bin", np.float32, "w+", shape=(total,))
    by_file = {}
    for name, offset, count in entries:
        record = tensors[bundle_name(name)]
        assert int(np.prod(record["shape"])) == count, name
        by_file.setdefault(record["file"], []).append((record, offset, count))
    for filename, items in sorted(by_file.items()):
        blob = (bundle / filename).read_bytes()
        for record, offset, count in items:
            data[offset:offset + count] = decode(record, blob)
    data.flush()
    del data
    print("%s -> %s (%d tensors, %.1f MiB of float32)" % (bundle, out, len(entries), total * 4 / 2**20))


NODE_SCRIPT = r"""
import { readFileSync, writeFileSync } from "node:fs";
import { readTensor } from "%s/shared/weights/dtype.js";
const [bundle, name, out] = process.argv.slice(2);
const manifest = JSON.parse(readFileSync(bundle + "/manifest.json", "utf8"));
const record = manifest.tensors[name];
const file = readFileSync(bundle + "/" + record.file);
const buffer = file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
const values = readTensor(record, buffer, record.byteOffset ?? 0, true);
writeFileSync(out, Buffer.from(values.buffer, values.byteOffset, values.byteLength));
"""


def verify(bundle, names, scratch):
    """dtype.js's readTensor under node against `decode`, bit for bit."""
    bundle = pathlib.Path(bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    script = pathlib.Path(scratch) / "mf-decode.mjs"
    script.write_text(NODE_SCRIPT % ROOT)
    bad = 0
    for name in names:
        record = manifest["tensors"][name]
        target = pathlib.Path(scratch) / "mf-decode.bin"
        subprocess.run([NODE, "--js-float16array", str(script), str(bundle), name, str(target)], check=True)
        theirs = np.fromfile(target, np.uint32)
        ours = decode(record, (bundle / record["file"]).read_bytes()).view(np.uint32)
        differ = int((theirs != ours).sum()) if theirs.size == ours.size else -1
        bad += differ != 0
        print("%-40s %-7s %10d elements  %s" % (name, record["dtype"], ours.size,
                                               "identical" if differ == 0 else "%d DIFFER" % differ))
    if bad:
        raise SystemExit("%d tensors decode differently from dtype.js" % bad)


# -------------------------------------------------------------------------------------------------------------- contacts

def contacts(weights, fasta, seed, out, ensemble=8):
    subprocess.run([CF_MFOLD, "--weights=%s" % weights, "--batch=%s" % fasta, "--ensemble=%d" % ensemble,
                    "--seed=%d" % seed, "--out=%s" % out], check=True)


def precision(run, target):
    sys.path.insert(0, str(MARINFOLD))
    import mf_metrics as M
    d = json.load(open(pathlib.Path(run) / target / "contacts.json"))
    rows = M.rows_for_pairs([tuple(p) for p in d["pairs"]], M.gt(target, "native"))
    get = {(r["range"], r["cut"]): r["precision"] for r in rows}
    return [get[("all", c)] for c in ("L/5", "L/2", "L")] + [get[("long", c)] for c in ("L/5", "L/2", "L")]


def score(ref, runs, sets):
    """`ref` and each run are comma-separated directories, one a seed. Every row is the SEED-AVERAGED precision; the
    delta is against float32's seed average, per protein first (worst = the most negative protein), and `sd` is the
    spread of the set mean over the seeds. `f32 2v2` is float32's own seeds {0,1} against {2,3}: what noise looks like
    (it averages two seeds a side where a variant row averages four, so it OVERstates the noise in a 4-seed row)."""
    cols = ("P@L/5", "P@L/2", "P@L")
    table = lambda dirs, targets: np.array([[precision(d, t) for t in targets] for d in dirs])   # [seed, protein, 6]
    for set_name, targets in sets.items():
        base = table(ref.split(","), targets)
        print("\n%s (%d proteins), float32 over %d seeds: %s   (long-range %s)" % (
            set_name, len(targets), len(base), "  ".join("%s %.4f" % (c, v) for c, v in zip(cols, base.mean((0, 1)))),
            " ".join("%.4f" % v for v in base.mean((0, 1))[3:])))
        print("%-14s %s   long-range delta L/5 L/2 L" % ("variant", "  ".join("%-30s" % ("%s mean+-sd delta worst" % c)
                                                                                for c in cols)))
        rows = [(label, table(dirs.split(","), targets)) for label, dirs in runs]
        if len(base) >= 4:
            half = base[2:4].mean(0) - base[0:2].mean(0)
            print("%-14s %s   %s" % ("f32 2v2", "  ".join("%-30s" % ("        %+.4f %+.3f" % (half[:, k].mean(),
                  half[:, k].min())) for k in range(3)), " ".join("%+.4f" % half[:, k].mean() for k in range(3, 6))))
        for label, here in rows:
            delta = here.mean(0) - base.mean(0)
            means = here.mean(1)
            print("%-14s %s   %s" % (label, "  ".join("%-30s" % ("%.4f+-%.4f %+.4f %+.3f" % (
                means[:, k].mean(), means[:, k].std(ddof=1) if len(means) > 1 else 0, delta[:, k].mean(),
                delta[:, k].min())) for k in range(3)), " ".join("%+.4f" % delta[:, k].mean() for k in range(3, 6))))


# ------------------------------------------------------------------------------------------------------------------ fold

def fold(runs, targets, out, seeds=(1,)):
    """Helico from each run's contacts.json (cf-af3 takes its top L pairs), one fold a seed. Prints, per target and
    run, the mean over seeds of CA-RMSD to the crystal, of CA-RMSD to the FIRST run's fold at the same seed, and of
    pLDDT. The first run's own row against itself is 0 by construction; a second float32 seed of contacts, if given
    as a run, is what noise looks like."""
    sys.path.insert(0, str(pathlib.Path.home() / "data/helico-port/gate"))
    import score as G
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for target in targets:
        npz = np.load(MARINFOLD / "targets" / ("%s.npz" % target))
        seq, xtal = str(npz["seq"]), npz["cb"]
        ca = {}
        for label, run in runs:
            rows = []
            for seed in seeds:
                pdb = out / ("%s-%s-%d.pdb" % (target, label, seed))
                if not pdb.exists():
                    subprocess.run([CF_AF3, "--model=helico", "--weights-dir=%s" % HELICO_WEIGHTS,
                                    "--sequence=%s" % seq,
                                    "--contacts=%s" % (pathlib.Path(run) / target / "contacts.json"),
                                    "--seed=%d" % seed, "--out=%s" % pdb], check=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                text = pdb.read_text()
                ca[(label, seed)] = G.ca(text)
                rows.append((G.kab(ca[(label, seed)], xtal), G.kab(ca[(label, seed)], ca[(runs[0][0], seed)]),
                             G.bfac(text)))
            r = np.array(rows)
            print("%-8s %-12s xtal %.3f A (%s)  vs %s %.3f A  pLDDT %.2f" % (
                target, label, r[:, 0].mean(), " ".join("%.2f" % v for v in r[:, 0]), runs[0][0], r[:, 1].mean(),
                r[:, 2].mean()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("dequant"); p.add_argument("--bundle", required=True); p.add_argument("--out", required=True)
    p.add_argument("--idx", default=str(SOURCE_IDX))
    p = sub.add_parser("verify"); p.add_argument("--bundle", required=True)
    p.add_argument("--tensors", default="mfold/blocks/00/qkv/weights,mfold/blocks/23/mlpDown/weights,"
                   "mfold/blocks/11/mlpUp/weights,mfold/blocks/05/qNorm/scale,mfold/lmHead/weights")
    p.add_argument("--scratch", default=str(SCRATCH))
    p = sub.add_parser("contacts"); p.add_argument("--weights", required=True); p.add_argument("--fasta", required=True)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--ensemble", type=int, default=8)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score"); p.add_argument("--ref", required=True)
    p.add_argument("--run", action="append", default=[], metavar="LABEL=DIR")
    p = sub.add_parser("fold"); p.add_argument("--run", action="append", default=[], metavar="LABEL=DIR")
    p.add_argument("--targets", default="8hxs_A,7bqd_A"); p.add_argument("--out", required=True)
    p.add_argument("--seeds", default="1")
    a = parser.parse_args()
    if a.command == "dequant":
        dequant(a.bundle, a.out, a.idx)
    elif a.command == "verify":
        verify(a.bundle, a.tensors.split(","), a.scratch)
    elif a.command == "contacts":
        contacts(a.weights, a.fasta, a.seed, a.out, a.ensemble)
    elif a.command == "score":
        sets = {"de novo designs": [x["target"] for x in json.load(open(MARINFOLD / "ownset_summary.json"))],
                "FoldBench test": open(MARINFOLD / "test20.txt").read().strip().split(",")}
        score(a.ref, [tuple(r.split("=", 1)) for r in a.run], sets)
    elif a.command == "fold":
        fold([tuple(r.split("=", 1)) for r in a.run], a.targets.split(","), a.out,
             [int(x) for x in a.seeds.split(",")])


if __name__ == "__main__":
    main()
