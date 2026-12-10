# The five repositories, and how they fit together

LocalFold is one of five repositories that make up the project. This page says what each one is, how they are
wired to each other, which way a change flows, and which checks hold them to each other. Read it before changing
anything that crosses a repository boundary.

| Repository | What it is | Language | Where it lives in LocalFold |
|---|---|---|---|
| [sokrypton/localfold](https://github.com/sokrypton/localfold) | The web page (WebGPU), the JavaScript featuriser and CPU references, the Python server and Colab worker, the `localfold` wheel | JavaScript, WGSL, Python | this checkout |
| [sokrypton/colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) | The native NVIDIA ports: `cf-af3`, `cf-af2`, `cf-ef2`, `cf-bioemu2`, `cf-rfd4p` and more | CUDA, C++ | `cuda/` (submodule) |
| [sokrypton/colabfold-metal](https://github.com/sokrypton/colabfold-metal) | The native Apple-silicon ports, the same models written for Metal | Metal, C++, Objective-C++ | `metal/` (submodule) |
| [sokrypton/colabfold-cpp](https://github.com/sokrypton/colabfold-cpp) | The host C++ both native ports share: featurisers, chemistry, weight fetcher, MMseqs2 client | C++ | `cuda/cpp/` and `metal/cpp/` (a submodule of each port) |
| [sokrypton/colabfold-jax](https://github.com/sokrypton/colabfold-jax) | The JAX reference: DeepMind's AlphaFold 3 pipeline extended to run 20 models. Older docs here call it **af3-any-model** or `sokrypton/alphafold3` | Python, JAX | **not included**: a reference only |

All five are public.

## The picture

```
                        colabfold-jax  (JAX reference; DeepMind alphafold3's layout)
                              |   oracle dumps, conventions, converted weights
                              |   (read by people and tools, never imported)
                              v
   localfold  ------------ submodule ------------>  cuda/  = colabfold-cuda ---- submodule ---->  cpp/ = colabfold-cpp
   (page, JS featuriser,                            metal/ = colabfold-metal ---- submodule ---->  cpp/ = colabfold-cpp
    server, worker, wheel)                                       (both pin the SAME colabfold-cpp commit)
        ^                                                          |
        |____ JS featuriser is the byte-for-byte reference ________|
              for colabfold-cpp's featurisers (npm run test:featurise)

   Weights:  huggingface.co/sokrypton/localfold      LocalFold's bundles (int5/int8/f32), read by the page AND the native ports
             huggingface.co/sokrypton/af3-any-model  colabfold-jax's converted checkpoints (.bin.zst blobs), read by colabfold-jax AND the native ports
```

## Each connection

### LocalFold -> colabfold-cuda and colabfold-metal (git submodules)

- `.gitmodules` names `cuda` and `metal`. A clone needs `--recursive`, or `git submodule update --init --recursive`,
  because each port nests `cpp/` in turn. CI (`.github/workflows/wheel.yml`) checks out with `submodules: recursive`.
- **What LocalFold uses them for:** every native fold.
  - `python/localfold/worker.py` (the Colab backend, `server.py --cuda`) and `server.py --native` (a Mac or a Linux
    box) run `cuda/cf-<port>` or `metal/cf-<port>` as resident servers and the featurisers in
    `<port>/cpp/featurise/` (`af3-featurise`, `af2-featurise`, `ef2-featurise`, `resolve-templates`, `fetch-weights`).
  - `python/build_wheel.sh` (Linux, via `manylinux_build.sh`) and `python/build_wheel_macos.sh` build the ports and
    copy the binaries into the `localfold` wheel's `bin/`. The wheel on PyPI is therefore a snapshot of the submodule
    pins at the tagged commit.
- **Bumping a pin:** merge the change in the port's own repository first, then in LocalFold
  `git -C cuda fetch && git -C cuda checkout <commit>` (same for `metal`), commit the new pin, and run the native gates
  below. Never point a pin at a commit that is not on the port's `main`: a later clone cannot fetch it.
- **The JavaScript twins stay here.** colabfold-cuda has no JavaScript. The exporters the native featurisers are held
  to (`tools/native-ref/af3/export-model.mjs`, `tools/native-ref/af2/export_input.mjs`, `tools/native-ref/ef2/export_input.mjs`,
  `tools/native-ref/resolve_templates.mjs`) and the JavaScript RFD4-Proteina reference live in LocalFold.

### colabfold-cuda and colabfold-metal -> colabfold-cpp (git submodule, one pin for both)

- Both ports carry colabfold-cpp at `cpp/` and **must pin the same commit**, which must be colabfold-cpp's `main`.
  `dev/check_cpp.sh` in each port fails otherwise. Run it before pushing a port.
- **Changing cpp:** commit inside `cpp/` on a branch (not the detached HEAD), then in that port
  `dev/check_cpp.sh push` (pushes to colabfold-cpp `main` and stages the pin), commit the pin, and in the **other**
  port `dev/check_cpp.sh pull` and commit that pin too. A cpp change that lands in one port only is a bug waiting for
  the other port's next build.
- colabfold-cpp's own README still says "git subtree"; it has been a submodule since 2026-12-04.
- **Shared by hand, not by submodule:** the gate scripts (`af2/gate.py`, `ef2/gate.py`, `rfd4p/gate.py`,
  `af3/score.py`, `af3/bonds.py`, `served.py`, `gate_baseline.py`) exist in both ports as copies. Change one, change
  the other.
- **colabfold-cuda <-> colabfold-metal:** no code dependency besides `cpp/`. They implement the same models with the
  same inputs, weights and outputs; Metal's arithmetic is written for Apple GPUs, not translated. Lessons pass between
  them through handoff notes (`cuda/dev/cuda-to-metal.md`, and the `metal/dev/` notes).

### LocalFold <-> colabfold-cpp (generated tables and the byte-for-byte rule)

This is the tightest coupling of the five, and it runs both ways.

- **LocalFold's JavaScript featuriser is the reference.** `npm run test:featurise` (`tools/check-native-featuriser.py`)
  runs each JavaScript exporter and its C++ twin in `cuda/cpp/featurise/` on the same job and requires the **same
  bytes**: `model.idx`, every `model.bin` entry, the PDB records, and an identical refusal sentence. A featuriser
  change made in one language and not the other fails it.
- **Generated from LocalFold into colabfold-cpp:** `tools/gen-native-featuriser-tables.mjs` writes
  `cpp/featurise/bundles.inc` (the weight bundles and their pinned Hugging Face remotes, from
  `shared/bundles/manifests/index.js`) and `crosslinkers.inc` (from `shared/chem/crosslinkers.js`).
  `test/native-featuriser-tables.test.js` fails when they are stale. Re-generate, commit in `cpp/`, push through
  `dev/check_cpp.sh`, bump both port pins, then LocalFold's.
- **Maintained in colabfold-cpp now:** `tables.inc` and `dialects.inc` (conformers, per-family conventions) were
  generated here until the split and are edited in colabfold-cpp directly.
- **Math must match V8, not glibc:** `cpp/featurise/jsmath.h` ports V8's `sin/cos/asin/acos/atan/hypot/round`, and the
  featuriser builds with `-ffp-contract=off`, so a distance-geometry conformer comes out identical to the page's.
- **Going forward,** new input features belong in colabfold-cpp, checked against colabfold-jax (see below), with the
  JavaScript twin kept in step where the page needs the feature.

### colabfold-jax -> everything else (a reference, never a dependency)

- **Nothing imports it.** LocalFold, the ports and colabfold-cpp must not depend on colabfold-jax at build or run time
  (LocalFold #20 tried and was turned down). The JAX backend LocalFold once had was removed on 2026-10-08.
- **What it provides:**
  - **Oracles.** `tools/oracle/dump_af3_*.py`, `dump_bioemu2*.py` and friends run colabfold-jax and write tensors
    into `oracle-dumps/`; the `check-*` tools here and each port's parity work compare against them. The convention
    tuples a model needs are read by importing its `model_config.py` (see CLAUDE.md, "Getting a model's convention
    set").
  - **The batch reference.** `dump_af3_batch.py` (also a script in colabfold-jax) dumps colabfold-jax's featurised
    batch, which `npm run test:batch` compares field by field.
  - **Converted weights.** Its converters write the `.bin.zst` blobs at
    `huggingface.co/sokrypton/af3-any-model`, which colabfold-jax loads and the native ports read directly through
    `cpp/featurise`'s weight walks (no second conversion).
- **Its own rule: keep DeepMind's layout.** colabfold-jax tracks `google-deepmind/alphafold3` and merges upstream into
  its `main`. Never move or split an upstream file (`run_alphafold.py` stays where it is); add new modules beside.
  Flag any PR that rearranges files.
- It is published on PyPI as `alphafold3-colabfold`; the AlphaFold 3 weights are never distributed, only DeepMind's
  terms link.

## Weights

| Host | Written by | Read by |
|---|---|---|
| `huggingface.co/sokrypton/localfold` | LocalFold's exporters and `tools/quantize_af3.py` (int5/int3/int8/f32 bundles) | the page, through each bundle's pinned `remote:` in `shared/bundles/manifests/index.js`; the native ports, through `bundles.inc` generated from the same file |
| `huggingface.co/sokrypton/af3-any-model` | colabfold-jax's converters | colabfold-jax; the native ports for families without a LocalFold bundle (e.g. Chai-1, OpenDDE-v2, the released ESMFold2 models) |
| DeepMind | - | AlphaFold 3's own weights, by request under DeepMind's terms; nothing here redistributes them |

All native binaries and LocalFold's worker share one cache, `~/.cache/localfold` (or `--weights-dir`).

## Checks that cross a boundary

| Check | Holds | Run from |
|---|---|---|
| `npm run test:featurise` | LocalFold's JS featuriser = colabfold-cpp's C++ featurisers, byte for byte | LocalFold (builds `cuda/cpp/featurise`) |
| `npm test` (`test/native-featuriser-tables.test.js`) | `bundles.inc`/`crosslinkers.inc` in `cuda/cpp` match LocalFold's registry | LocalFold |
| `npm run test:standalone` | each `cf-<port>` given a job = featuriser binary + port, same PDB bytes | LocalFold (builds `cuda/`) |
| `npm run test:native` | the worker folds a reader's jobs through `cuda/` (or `metal/` on a Mac) and the real page | LocalFold |
| `npm run test:t4-build` | the CUDA ports still compile for sm_75 | LocalFold |
| `npm run test:batch` | LocalFold's batch = colabfold-jax's featurised batch | LocalFold, with a colabfold-jax env for the dumps |
| `dev/check_cpp.sh` | a port's `cpp/` is clean and pins colabfold-cpp `main` | each port |
| `<port>/gate.py` (and its `served` arm) | each native model against its baselines, cold and on a resident server | each port |

## Order of operations for a change that crosses repositories

1. **colabfold-cpp** first (commit in `cpp/`, `dev/check_cpp.sh push`), if the featuriser or fetcher changes.
2. **The ports**: bump `cpp/` in colabfold-cuda and colabfold-metal, make the port change, run their gates, merge to
   each port's `main`.
3. **LocalFold** last: bump `cuda/` and `metal/`, change the JavaScript twin if the featuriser changed, regenerate the
   tables if the registry changed, and run `test:featurise`, `test:native` and `npm test`.
4. A **release** of the wheel (`python/pyproject.toml`, `python/localfold/__init__.py`, the notebook's `VERSION`, then a
   `v*` tag) ships whatever the pins are at that commit.

Pushing LocalFold's `main` deploys localfold.org, so step 3 is the one that goes live. Pushing a port's or
colabfold-cpp's `main` deploys nothing by itself, but the next LocalFold pin bump will pick it up.
