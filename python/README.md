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

## Annotated CIF inputs (development API)

`localfold fold` and `localfold.annotated_cif.ModelRunner` reuse the binaries in
this wheel. JSON/CIF preparation and output publication live in the shared
colabfold-cpp featurizer. The Python wrapper uses only the standard library and
works on Python 3.8+; it does not import or install colabfold-jax, JAX, NumPy or
Biotite. Linux retains LocalFold's CUDA 13 build and cuBLAS 13 dependency.

```sh
localfold fold input.cif output --model alphafold3 --model-dir /weights/af3 --ccd /data/components.cif
```

Build the native binaries with the matching colabfold-cpp revision before using
this entrypoint. Existing wheels without `cf-fetch prepare-input` and
`finalize-output` do not implement it. No package release is included here.

The default uses the ports' `--fast` mode and their own recycle/sampling defaults,
matching the page and worker. Explicit count arguments override those defaults.
`reference_mode=True` / `--reference-mode` opts into the FP32 reference
qualification settings; it is not an accuracy or cross-engine parity guarantee.

For repeated inputs, keep the native process and weights resident, optionally
starting the GPU server eagerly and pipelining batches:

```python
from localfold.annotated_cif import ModelRunner

with ModelRunner('alphafold3', '/weights/af3', ccd='/data/components.cif') as runner:
    runner.start()
    runner.fold('input.cif', 'output', seeds=[1, 2], num_diffusion_samples=5)
    runner.fold_batch([
        {'source': 'a.cif', 'output_dir': 'out_a', 'num_diffusion_samples': 5},
        {'source': 'b.cif', 'output_dir': 'out_b', 'num_diffusion_samples': 5},
    ])
```

`fold()` and `fold_batch()` also accept ordinary `.json` requests and sequence-only JSON-mode
CIFs. Omitting `seed`/`seeds` preserves the request's seed(s); `--seed` / `--seeds` override them.
On AF3-family ports, multiple `seeds` and `num_diffusion_samples > 1` execute natively in one
batched diffusion call (`--seeds` / `--samples`), ranking all samples and writing `<name>_ranking_scores.csv`.
`fold_batch()` overlaps CPU prepare/featurise and output finalisation with resident GPU folding.
Structural CIFs can supply paired/unpaired MSAs, direct template CIFs with
query/template mappings, contact/pocket constraints and named crosslinkers
through the shared `folding_input` controls category. Coordinate targets can
coexist with external templates: only coordinate targets receive the native
`coordinateTarget` marker. Native AF2 supports at most one template per chain,
including coordinate targets and external hits together. Requests exceeding
that limit are refused before native export for both JSON and CIF; select one
template or select a model with a larger native template capacity. AF3-family ports support mixed templates.

Supply precomputed alignments and resolved template CIFs. Explicit `null`
MSA/template search requests and `template_hits_by_chain_id` search files are
refused before starting the GPU worker. File paths are relative to the input
file. `max_template_date` is optional. When supplied, external templates must declare
a release date no later than the cutoff; coordinate targets are exempt. No
database search is performed.

Ordinary JSON retains the native model's existing featurization. Structural
CIFs carry authored topology, including modified backbones and crop gaps.
`prepare-input` supplies private topology flags in `featurise-flags.json`;
ordinary JSON cannot opt into this by adding a private field. Named crosslinkers use the native expansion. Typed
coordination is refused by both the common reader and the wrapper; supported
bond orders are retained as output metadata while each model keeps its native
bond encoding. Output publication validates emitted atoms and links; absent
required atoms or edges are refused. An unlinked canonical terminal OXT may
be retained as an unresolved annotation endpoint, without predicted coordinates.

RCSB component tables without reference coordinates use the named dictionary
only after matching their complete declared chemistry. Hydrogen atoms are not
predicted. Residue insertion codes are currently refused before inference.

Requests retain their reference at `output/prepared_input.cif`;
file-backed controls are resolved so that file can be read after relocation.
Every request keeps its resolved native `output/native_input/job.json`.
BioEmu2 also writes `<name>_physicality.json`, checked against the expected
native topology without changing coordinates. `physicality=` / `--physicality` selects
`high_quality` (default), `no_violations`, `high_quality_per_residue`, or
`no_filter`; reports retain `status`, first-failed `reason`, `mode`, and `stats`.

Coordinate templates on ESMFold2 and BioEmu2 are refused. The existing native
refusals for MSE-as-modification and ESMFold2 job MSAs remain, as does the
one-seed-per-request limit on non-AF3 ports. Shared source supports CUDA and Metal builds;
installed inference and accuracy qualification of this new boundary are pending.

`bin_dir` / `--bin-dir` and `featurise_dir` / `--featurise-dir` support a built
source checkout. Settings are explicit arguments, not environment fallbacks. By default, each
runner creates private featurizer symlinks to the wheel's existing `cf-fetch`,
so concurrent runners do not mutate a shared aliases directory. CCD data is
supplied explicitly with `ccd` / `--ccd`.

CPU wrapper tests: `npm run test:python` (install pytest in the test environment).
Native publication tests additionally need the built featurizer and CCD:

```sh
LOCALFOLD_TEST_NATIVE=/path/to/featurise PYTHONPATH=python python -m pytest python/tests
python3 tools/check-python-portability.py
```

The optional reference comparison tests require the JAX adapter and AtomWorks
in the test environment only. To include the ten-family native conditioning
comparison, set
`LOCALFOLD_TEST_FEATURISERS` to a directory containing `cf-fetch` and `af3-featurise`, and
`LOCALFOLD_TEST_CCD` to `components.cif` when running pytest. This compares
MSA, template and supported restraint tensors from equivalent JSON/CIF inputs;
it does not substitute for GPU inference qualification.
