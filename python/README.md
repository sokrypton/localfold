# localfold

AlphaFold 3 and its lineage, AlphaFold 2 and ESMFold2, as native GPU programs: an AlphaFold 3 job file (or a
sequence) in, a structure and its confidences out. Prebuilt for every current NVIDIA GPU (CUDA, on Linux) and for
Apple silicon (Metal, on macOS) - one `pip install`, which picks the build for the machine; no compiler, no Python
deep-learning stack, no Node.

```
pip install localfold

cf-af3 --job=kras.json --out=kras.pdb                  # AlphaFold 3 (or --model=boltz2, chai1, ...)
cf-af2 --sequence=MKV...:GSH... --search --out=dimer.pdb
cf-ef2 --sequence=MKV... --out=fold.pdb                # ESMFold2: no alignment needed
cf-bioemu2 --sequence=MKV... --out=fold.pdb            # BioEmu2 (--samples=N for an ensemble)
```

Or the whole website, on this machine, folding with its GPU:

```
localfold serve                      # opens http://127.0.0.1:8710 - the LocalFold page, every fold native
```

`localfold serve` serves the [LocalFold website](https://localfold.org)'s own page on 127.0.0.1 and sends every fold
it asks for to these native ports instead of the browser's WebGPU: about twice as fast on an Apple M2, every model
(chai-1 and OpenDDE included), folds past the browser's buffer limits, and no weights loaded into a browser tab. The
page's Stop ends a fold, and Ctrl-C stops the server. `--port`, `--no-open` and `--weights-dir` are its options.

Each command fetches its model's weights the first time (into `~/.cache/localfold`, or `--weights-dir=<dir>`),
featurises the input exactly as the [LocalFold website](https://localfold.org) does, and folds. `--help` lists every
option.

`cf-fetch <model>` downloads a model's weights ahead of time, and `cf-fetch ccd` wwPDB's whole chemical
component dictionary (519 MB): ligands and modified residues are then read from it instead of being fetched from the
RCSB one at a time - so once the weights and the dictionary are here, a fold needs no network. `--ccd=<components.cif>`
names a dictionary you already have.

| command | models (`--model=`) | takes |
|---|---|---|
| `cf-af3` | `af3` (AlphaFold 3, default), `boltz2`, `chai1`, `protenix2`, `intellifold2`, `rosettafold3`, `opendde`, `openbind0` | proteins, DNA, RNA, ligands (CCD or SMILES), ions, glycans, modified residues, covalent bonds, alignments, templates |
| `cf-af2` | `model_1_ptm` ... `model_5_ptm`, `model_1_multimer_v3` ... `model_5_multimer_v3` | protein chains, alignments, templates |
| `cf-ef2` | `ef2-fast-600m` (default), `ef2-fast-300m` | proteins, DNA, RNA, ligands, modified residues - from the sequence alone |
| `cf-bioemu2` | `bioemu2` (Microsoft's bioemu2-preview, MIT) | proteins, DNA, RNA, ligands (CCD or SMILES), ions, modified residues, covalent bonds - an ensemble of samples, with no confidence head |

`--search` fetches alignments from the ColabFold MMseqs2 server, which **sends your sequences to
api.colabfold.com**; without it a fold runs from the sequence (or the alignments you pass) and nothing leaves the
machine but the first weight download.

## Requirements

On Linux (the CUDA build):

- Linux, x86_64 or aarch64 (NVIDIA's ARM machines: GH200, GB200, DGX Spark), with glibc 2.28 or newer
  (RHEL/Alma/Rocky 8, Ubuntu 20.04, Debian 11 and later); on Windows, inside WSL2
- an NVIDIA GPU from the T4 on (Turing, Ampere, Ada, Hopper, Blackwell) and a driver of the CUDA 13 era (580 or
  newer) - the binaries are built with CUDA 13, as Colab builds them
- `curl` and `gzip` (the weight download and the MMseqs2 search)

cuBLAS comes from NVIDIA's `nvidia-cublas` wheel (CUDA 13), installed as a dependency.

On a Mac (the Metal build):

- Apple silicon (M1 or later) and macOS 13 or newer
- nothing else: the binaries use only the system's frameworks. Their GPU kernels are compiled for your Mac the first
  time each is used (cached in `~/.cache/localfold/metal`), so a first fold takes a few seconds longer than the next.

The Metal build is the CUDA programs translated (the repository's `metal/`) and folds the same structures: run on the
NVIDIA build's regression cases, AlphaFold 2 and ESMFold2 agree with an A100's figures to within a few hundredths of
an angstrom, and the AlphaFold 3 lineage to within a seed's spread. `chai1` has not been run on it.

## Weights and licences

AlphaFold 3's parameters are Google DeepMind's, for academic non-commercial use only: the first download asks you to
accept the [terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md) (or pass
`--accept-model-terms=alphafold3`). Every other model's weights carry their authors' licences; check them
before use beyond research.

## More

The guides for each family - inputs, options, outputs, intermediate results with `--frames=<dir>` - are in the
repository: [cuda/af3](https://github.com/sokrypton/localfold/tree/main/cuda/af3),
[cuda/af2](https://github.com/sokrypton/localfold/tree/main/cuda/af2),
[cuda/ef2](https://github.com/sokrypton/localfold/tree/main/cuda/ef2).

## Resident folding from Python

The native commands accept annotated CIF and JSON inputs. `localfold.folding`
provides a standard-library client for the same `--serve` / `--server` interface:

```python
from localfold.folding import ModelRunner

with ModelRunner('alphafold3', '/weights/af3') as runner:
    runner.fold('input.cif', 'out/model.cif', ccd='/data/components.cif',
                seeds=[1, 2], samples=5)
    results = runner.fold_batch([
        dict(source='a.cif', output='a/model.cif', seed=7),
        dict(source='b.cif', output='b/model.cif', seed=8),
    ], continue_on_error=True)
```

Options use native names with underscores: `max_template_date` passes
`--max-template-date`. Constructor options configure the resident model;
request options configure one fold. Counts retain their native meaning and
defaults. Specify companion weights with `esm_weights` (Chai) or `esmc_weights`
(ESMFold2). `bin_dir` selects locally built binaries.

The native ports prepare inputs and publish structures, confidence, ranking and
BioEmu2 physicality sidecars. For a CIF job the client saves the resolved input as
`<output_stem>_input.cif` (override with `prepared=`); a JSON job folds as `cf-<port> --job`
does and is prepared only when `prepared=` is given. File-backed controls remain
readable after relocation. Supply precomputed alignments and resolved templates;
unsupported chemistry, conditioning and search requests raise errors.

AF3-family models support multiple seeds and samples per request. Other ports
accept one seed; BioEmu2 also supports multiple samples. `fold_batch()` overlaps
at most two native clients, keeps result order, and serializes requests sharing
an output directory. With `continue_on_error=True`, each outcome is `None` or
its exception. Use `start()` to load the model eagerly; failed workers restart
on the next request. The context manager releases processes and temporary files.

Build matching native binaries before using this development API. CPU tests:

```sh
PYTHONPATH=python python -m pytest python/tests
python3 tools/check-python-portability.py
```

Set `LOCALFOLD_TEST_NATIVE` to the built featurizer and `LOCALFOLD_TEST_CCD` to
`components.cif` for real native boundary tests. Conditioning tensor comparisons
also use the JAX adapter and AtomWorks in the test environment; set
`LOCALFOLD_TEST_FEATURISERS` to enable them. These checks complement GPU inference
and chemistry qualification; they do not establish cross-model accuracy parity.

### Optional AtomWorks matrix

[35 reproducible assemblies and setup](https://github.com/sokrypton/colabfold-jax/pull/41)
live in the companion JAX test suite. Follow its `dev/atomworks_matrix/README.md`
through the build step and keep the environment variables exported. Use the
same Python 3.12 environment for pytest, NumPy and Biotite. Set `JAX_TREE` to the
checkout containing the fixture builder. The native CPU test reads the resulting
CIFs directly and never calls JAX or loads checkpoints.

The two retinal checks require the [annotated AF3 ligand fix](https://github.com/sokrypton/colabfold-cpp/pull/50).
With the older pinned parser they expose a spurious O1 token. To verify a build
of the fix, point `LOCALFOLD_TEST_NATIVE` at that build's `featurise` binary.

From the LocalFold repository root on Linux, with submodules initialized, run

```bash
(cd cuda && bash build.sh featurise)
export LOCALFOLD_TEST_NATIVE="$PWD/cuda/cpp/featurise/featurise"
export LOCALFOLD_TEST_CCD="$LIBCIFPP_DATA_DIR/components.cif"
export PYTHONPATH="$PWD/python:$JAX_TREE"
"$JAX_TREE/.venv/bin/python" -m pytest -q python/tests/check_atomworks_matrix.py
```

The current 20 models × 35 inputs give 323 feature exports and 377 required
refusals. A refusal must exit with status 1 and identify the expected unsupported
feature. Both preparation and export can reject an input. Successful cases
check indexing, topology, chain numbering, template coordinates and packed
tensor ranges. Large binary files are discarded after each test. The suite is
explicitly invoked so ordinary pytest discovery stays small.

An additional 20 tests use the companion builder's `crops/context.cif`.
They check a 31-residue two-chain crop, including full-sequence row offsets
for ESM-C and ESM2. These require a build with the
[context reader](https://github.com/sokrypton/colabfold-cpp/pull/49).

Use the replay helper from [colabfold-jax #41](https://github.com/sokrypton/colabfold-jax/pull/41).
The prediction tests read saved `<case>/<case>_model.cif` files and the
adjacent `<case>_model.cif.json` written by the collector. Before scoring,
they check the CUDA engine, model, case, seed and SHA-256 digests of the
input, output and any alignment. This catches swapped crop files, too.
Missing predictions fail. For older files with no metadata, set
`FOLD_MATRIX_ALLOW_UNVERIFIED=1` to run geometry checks with a warning.
Existing metadata must still match. No worker, weights or GPU are needed
for replay.

The offline reader also accepts `.mmcif` and `.bcif`, plus `.gz`, `.gzip`,
`.xz` and `.zst` on any of the three formats. Keep a single file per stem.
Append `.json` to its complete filename, for example
`bare/bare_model.cif.gz.json`. The digests cover the stored bytes.
The native generator still uses the original annotated `.cif` fixtures.

```bash
export FOLD_MATRIX_MODEL=alphafold3
export FOLD_MATRIX_OUTPUT=/path/to/saved/candidates
"$JAX_TREE/.venv/bin/python" -m pytest -q python/tests/check_native_folds.py \
  --junitxml="$FOLD_MATRIX_OUTPUT/quality.xml" -o junit_family=legacy
```

For optional generation outside pytest use a compatible GPU and matching
port binaries. Set `LOCALFOLD_BIN` for a custom binary directory, and
`ESM_WEIGHTS` or `ESMC_WEIGHTS` when needed for the selected port.

```bash
export FOLD_MATRIX_MODEL=alphafold3
export FOLD_MATRIX_WEIGHTS=/path/to/native/weights
export FOLD_MATRIX_OUTPUT="$(mktemp -d)"
"$JAX_TREE/.venv/bin/python" python/tests/generate_native_folds.py
```

Set `FOLD_MATRIX_CROPS=1` to run or replay only the two dimer controls,
`context` and `bare`, with and without the full chain context, respectively.

For a comparison to FastPLMs on `esmfold2_lm300m` or `esmfold2_lm600m`,
add `--fastplms-reference` to the standalone generation command. It sets
`--lm-dropout=0.0`, matching the experimental checkpoint configuration.
The default CUDA command follows Biohub's processor and retains LM dropout
on builds with [CUDA #67](https://github.com/sokrypton/colabfold-cuda/pull/67).
Earlier builds use zero on these models and reject the explicit flag. Run
those builds without the switch. Record the effective dropout, seed, number
of passes, sampling steps and sample count before comparing manifests.
Use separate output directories for controls and default runs.
