"""MarinFold (Open-Athena/MarinFold, Apache-2.0) -> the bundle format the browser reads.

    python3 tools/export_marinfold_model.py --weights <colabfold-cuda's cf-mfold export> --out model-marinfold-f32

The source is colabfold-cuda's `dev/tools/export_mfold.py` output (`model.idx` + `model.bin`, float32, every matrix
[in, out] row-major), which cf-mfold reads and which is held to MarinFold's own PyTorch logits by that port's gate - so
this bundle and cf-mfold read the same numbers by construction. Writes `manifest.json` plus `weights-NN.f32.bin`
shards, which `tools/quantize_af3.py` consumes and `shared/bundles/http-tensor-store.js` fetches.

Names, so that quantize_af3.py's suffix rule keeps the right things float32:
  mfold/embed/weights                 [vocab, hidden]   (float32: the input to every block)
  mfold/lmHead/weights                [hidden, vocab]   (float32: the readout is a log-softmax over 2845 logits, and
                                                        every contact score is a difference of two of them)
  mfold/finalNorm/scale               [hidden]
  mfold/blocks/NN/attnNorm/scale      [hidden]          RMSNorm
  mfold/blocks/NN/qkv/weights         [hidden, (heads + 2 kvHeads) headDim]   columns q | k | v, as cf-mfold's qwen3.cuh
  mfold/blocks/NN/qNorm/scale         [headDim]         Qwen3's per-head RMSNorm, before RoPE
  mfold/blocks/NN/kNorm/scale         [headDim]
  mfold/blocks/NN/attnOut/weights     [heads headDim, hidden]
  mfold/blocks/NN/ffnNorm/scale       [hidden]
  mfold/blocks/NN/mlpUp/weights       [hidden, 2 inter] the SwiGLU's two projections, in qwen3.cuh's column order
  mfold/blocks/NN/mlpDown/weights     [inter, hidden]
The model's dimensions, RoPE scaling and the token ids the prompt is built from are in manifest["marinfold"] - none of
them is derivable from a shape.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from export_esmc_model import ShardWriter  # noqa: E402  (the same shard layout and limit)

RENAME = {"attnNorm": "attnNorm/scale", "ffnNorm": "ffnNorm/scale", "qNorm": "qNorm/scale", "kNorm": "kNorm/scale",
          "qkv": "qkv/weights", "attnOut": "attnOut/weights", "mlpUp": "mlpUp/weights", "mlpDown": "mlpDown/weights"}


def read_index(path):
    tensors, shapes, meta = {}, {}, {}
    for line in path.read_text().splitlines():
        kind, name, *rest = line.split(" ")
        if kind == "t":
            tensors[name] = (int(rest[0]), int(rest[1]))
        elif kind == "m" and "#" in name:
            base, axis = name.rsplit("#", 1)
            if axis != "r":
                shapes.setdefault(base, {})[int(axis)] = int(rest[0])
        elif kind == "m":
            meta[name] = float(rest[0])
    return tensors, {k: [v[i] for i in sorted(v)] for k, v in shapes.items()}, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--weights", required=True, help="cf-mfold's export directory (model.idx, model.bin)")
    parser.add_argument("--out", default="model-marinfold-f32")
    arguments = parser.parse_args()
    source = pathlib.Path(arguments.weights).expanduser()
    tensors, shapes, meta = read_index(source / "model.idx")
    data = np.memmap(source / "model.bin", dtype="<f4", mode="r")
    out_dir = pathlib.Path(arguments.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = ShardWriter(out_dir)
    layers = int(meta["meta/layers"])

    def take(name):
        offset, count = tensors["f/mfold/" + name]
        values = np.asarray(data[offset:offset + count], dtype="<f4")
        shape = shapes.get("f/mfold/" + name, [count])
        assert int(np.prod(shape)) == count, (name, shape, count)
        return values.reshape(shape)

    writer.add("mfold/embed/weights", take("embed"))
    for index in range(layers):
        for source_name, target in RENAME.items():
            writer.add("mfold/blocks/%02d/%s" % (index, target), take("blocks/%d/%s" % (index, source_name)))
    writer.add("mfold/finalNorm/scale", take("finalNorm"))
    writer.add("mfold/lmHead/weights", take("lmHead"))
    writer.close()

    integer = lambda key: int(meta[key])
    config = {
        "layers": layers, "hidden": integer("meta/hidden"), "heads": integer("meta/heads"),
        "kvHeads": integer("meta/kvHeads"), "headDim": integer("meta/headDim"), "inter": integer("meta/inter"),
        "vocab": integer("meta/vocab"), "ctx": integer("meta/ctx"), "rmsEps": meta["meta/rmsEps"],
        "rope": {"theta": meta["meta/ropeTheta"], "factor": meta["meta/ropeFactor"],
                 "lowFreq": meta["meta/ropeLowFreq"], "highFreq": meta["meta/ropeHighFreq"],
                 "originalMax": meta["meta/ropeOrigMax"]},
        "tokens": {key[len("meta/tok/"):]: integer(key) for key in meta
                   if key.startswith("meta/tok/") and "/aa/" not in key},
        "aminoAcidTokens": {key[-1]: integer(key) for key in meta if key.startswith("meta/tok/aa/")},
        "ring": 2000, "minSeparation": 6,
    }
    manifest = {
        "formatVersion": 1,
        "model": {"name": "marinfold", "recycles": 0},
        "bundle": {"purpose": "browser-inference", "model": "marinfold", "encoding": "float32-le"},
        "source": "Open-Athena/MarinFold (Apache-2.0), via colabfold-cuda's dev/tools/export_mfold.py",
        "marinfold": config,
        "weightLayout": "inner-major",
        "float32Tensors": ["mfold/embed/weights", "mfold/lmHead/weights"],
        "tensors": writer.records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    parameters = sum(int(np.prod(r["shape"])) for r in writer.records.values())
    print("%s: %d tensors, %.1fM parameters across %d shards" % (out_dir.name, len(writer.records), parameters / 1e6,
                                                                 writer.index))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
