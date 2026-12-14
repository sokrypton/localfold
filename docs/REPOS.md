# The seven repositories, and how they fit together

LocalFold is one of seven repositories that make up the project. This page says what each one is, how they are
wired to each other, which way a change flows, and which checks hold them to each other. Read it before changing
anything that crosses a repository boundary.

| Repository | What it is | Language | Where it lives in LocalFold |
|---|---|---|---|
| [sokrypton/localfold](https://github.com/sokrypton/localfold) | The site: the page (`index.html`, `app/`), the Python server and Colab worker, the `localfold` wheel, the native featurisers' JavaScript reference exporters, and the gates that run across repositories | JavaScript, Python | this checkout |
| [sokrypton/colabfold-js](https://github.com/sokrypton/colabfold-js) | The browser half: `shared/` (input, chemistry, featurisers, weight loaders, dialects), `cpu/` (the references), `webgpu/` and `webgl/` (the kernels and models), `fold/` (the page-independent drivers), with their tests, GPU tools and model docs | JavaScript, WGSL, GLSL | `js/` (submodule) |
| [sokrypton/colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) | The native NVIDIA ports: `cf-af3`, `cf-af2`, `cf-ef2`, `cf-bioemu2`, `cf-rfd4p` and more | CUDA, C++ | `cuda/` (submodule) |
| [sokrypton/colabfold-metal](https://github.com/sokrypton/colabfold-metal) | The native Apple-silicon ports, the same models written for Metal | Metal, C++, Objective-C++ | `metal/` (submodule) |
| [sokrypton/colabfold-cpp](https://github.com/sokrypton/colabfold-cpp) | The host C++ both native ports share: featurisers, chemistry, weight fetcher, MMseqs2 client | C++ | `cuda/cpp/` and `metal/cpp/` (a submodule of each port) |
| [sokrypton/rfd4-proteina-webgpu](https://github.com/sokrypton/rfd4-proteina-webgpu) | The design page: RFD4-Proteina in the browser (WebGPU, WebGL2), with AlphaFold 3 / OpenBind-0 refolding | JavaScript, WGSL | **not included**: it vendors LocalFold's browser code, the other way round |
| [sokrypton/colabfold-jax](https://github.com/sokrypton/colabfold-jax) | The JAX reference: DeepMind's AlphaFold 3 pipeline extended to run 20 models. Older docs here call it **af3-any-model** or `sokrypton/alphafold3` | Python, JAX | **not included**: a reference only |

All seven are public.

## The picture

```
                        colabfold-jax  (JAX reference; DeepMind alphafold3's layout)
                              |   oracle dumps, conventions, converted weights
                              |   (read by people and tools, never imported)
                              v
   localfold  ------------ submodule ------------>  js/   = colabfold-js   (shared, cpu, webgpu, webgl, fold)
   (page in app/, server,  -------- submodule --->  cuda/  = colabfold-cuda ---- submodule ---->  cpp/ = colabfold-cpp
    worker, wheel,         -------- submodule --->  metal/ = colabfold-metal ---- submodule ---->  cpp/ = colabfold-cpp
    native-ref exporters)                                          (both pin the SAME colabfold-cpp commit)
        ^                                                          |
        |____ JS featuriser (in js/) is the byte-for-byte ________|
              reference for colabfold-cpp's featurisers (npm run test:featurise, run from LocalFold)

   rfd4-proteina-webgpu ---- vendors a pinned LocalFold commit's import closure ----> vendor/localfold-<commit>/
            (design page)   (planned: take colabfold-js as a submodule instead - docs/COLABFOLD-WEB-PLAN.md)
            its weights/int8/ <---- fetched at a pinned commit ---- cpp/featurise/fetch.h (cf-rfd4p, both ports)

   Weights:  huggingface.co/sokrypton/localfold      LocalFold's bundles (int5/int8/f32), read by the page AND the native ports
             huggingface.co/sokrypton/af3-any-model  colabfold-jax's converted checkpoints (.bin.zst blobs), read by colabfold-jax AND the native ports
```

## Each connection

### LocalFold -> colabfold-js (git submodule at `js/`)

- **Its name (2026-12-11).** It was created as colabfold-web, mounted at `web/`, and renamed the next day to sit
  with its siblings, which are named for what they are written in or for (cpp, jax, cuda, metal): the same code
  runs in a browser and in Node. GitHub redirects the old URL.

- **What moved there (2026-12-10).** Everything the page computes with and nothing that draws it: `js/shared/`,
  `js/cpu/`, `js/webgpu/`, `js/webgl/`, and `js/fold/` - the drivers the page calls to fold (AlphaFold 3's and
  AlphaFold 2's model entry points, the job reader, the archive writer, the BioEmu2 ensemble, the MSA client's
  callers). colabfold-js carries their tests, the GPU harness (`js/tools/gpu-chrome.mjs`), the GPU tools, the
  oracle dumpers and the model docs (`js/docs/`), with the history they had here.
- **What stayed here:** the page (`index.html`, `dev.html`, `app/` - the DOM code, the CSS, py2Dmol in `app/vendor/`),
  `python/` (server, worker, wheel), `notebooks/`, the native submodules, the JavaScript twins of the native
  featurisers (`tools/native-ref/`), the site build and deploy, and every gate that runs across repositories
  (`test:featurise`, `test:native`, `test:standalone`, `test:bridge`, `fold-in-page.py`, the page probes).
- **The rule for which side a file goes on.** colabfold-js is the code that powers a folding page - LocalFold's
  today, rfd4-proteina's next - plus everything for developing and testing that code on WebGPU and WebGL: its
  tests, the GPU tools, the oracle dumpers, the fixtures, the model docs. A file that exists only for localfold.org
  belongs here: the page, its panels (the timing report is `app/dev-log.js`; colabfold-js hands it the device
  through `currentDevice()`), the site build, and gates that drive the page or cross into the native ports. A test or
  tool that reads only colabfold-js's code goes there, even when the site was why it was written (the example-job
  reader, the bundle URLs, the manifest writer moved over on 2026-12-11).
- **Two entry points, and nothing deeper.** The page imports colabfold-js through `js/fold/index.js` (the page
  API: load a model, fold a job, read the result) and `js/webgpu/index.js` (the kernels, for `dev.html`'s
  benchmark) - the same files colabfold-js's `package.json` exports as `.` and `./kernels`.
  `test/js-entry-points.test.js` fails on any page import past them, so colabfold-js can move its internals
  without a change here. A name the page needs and those files lack is exported there, in colabfold-js, and the
  pin bumped. Behind them `js/fold/` is grouped by family (`af3/`, `af2/`, `esmfold2/`, `bioemu2/`), with `input/`
  (entity rows, sequences, job JSON, templates) and `output/` (results, the archive, superposition).
- **The page serves it as-is.** `app/` imports those two files relatively;
  `tools/build_site.py` copies `js/shared`, `js/cpu`, `js/webgpu`, `js/webgl` and `js/fold` into `dist/js/`
  (never its tests, tools or docs). `.github/workflows/pages.yml` checks out the `web` submodule; the wheel's workflow
  checks out everything with `submodules: recursive`. A checkout without it fails the site build by name
  ("missing js/shared/").
- **Bumping the pin:** make the change in colabfold-js (its own `npm test` and GPU tools), push its `main`, then here
  `git -C web fetch && git -C web checkout <commit>`, commit the pin, and run `npm test`, `npm run test:site`, a page
  fold (`tools/fold-in-page.py`) and, if a featuriser changed, `npm run test:featurise`. Never point the pin at a
  commit that is not on colabfold-js's `main`.
- **GPU tools run from inside it.** `js/tools/gpu-chrome.mjs` serves the repository that holds the tool it runs,
  and colabfold-js's tools import its modules and fetch weights by absolute path (`/webgpu/...`,
  `/model-af3-int5/...`), so run them from `js/` with the bundles linked there
  (`cd js && ln -s ../model-* . && node tools/gpu-chrome.mjs tools/gpu/fold.js`). `/model-*` is in its `.gitignore`.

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
  `tools/native-ref/resolve_templates.mjs`) live in LocalFold and import the featuriser from `js/`.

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
- **Their comments name page files by their old paths** (the job reader and the entity rows as they were under
  LocalFold's old `web/`). They are comments only; they will be updated in those repositories.

### LocalFold, colabfold-js <-> colabfold-cpp (generated tables and the byte-for-byte rule)

This is the tightest coupling of all, and it runs both ways.

- **The JavaScript featuriser in colabfold-js is the reference.** `npm run test:featurise`
  (`tools/check-native-featuriser.py`, run from LocalFold) runs each JavaScript exporter in `tools/native-ref/` and its
  C++ twin in `cuda/cpp/featurise/` on the same job and requires the **same bytes**: `model.idx`, every `model.bin`
  entry, the PDB records, and an identical refusal sentence. A featuriser change made in one language and not the
  other fails it - so a change to `js/shared/` that touches featurisation is checked here before its pin is bumped.
- **Generated from colabfold-js into colabfold-cpp:** `tools/gen-native-featuriser-tables.mjs` (in LocalFold) writes
  `cpp/featurise/bundles.inc` (the weight bundles and their pinned Hugging Face remotes, from
  `js/shared/bundles/manifests/index.js`) and `crosslinkers.inc` (from `js/shared/chem/crosslinkers.js`).
  The CUDA pin includes one more entry from [the Helico release](https://github.com/sokrypton/localfold/commit/8b23ad84b6d3775d1be6c2de1404d02588dbaf35).
  Remove the temporary entry when the browser pin includes it. Run `--check` for CUDA and `--metal --check` for Metal.
  `test/native-featuriser-tables.test.js` checks both ports. Re-generate, commit in `cpp/`, push through
  `dev/check_cpp.sh`, bump both port pins, then LocalFold's.
- **Maintained in colabfold-cpp now:** `tables.inc` and `dialects.inc` (conformers, per-family conventions) were
  generated here until the split and are edited in colabfold-cpp directly.
- **Math must match V8, not glibc:** `cpp/featurise/jsmath.h` ports V8's `sin/cos/asin/acos/atan/hypot/round`, and the
  featuriser builds with `-ffp-contract=off`, so a distance-geometry conformer comes out identical to the page's.
- **Going forward,** new input features belong in colabfold-cpp, checked against colabfold-jax (see below), with the
  JavaScript twin kept in step where the page needs the feature.

### colabfold-jax -> everything else (a reference, never a dependency)

- **Nothing imports it.** LocalFold, colabfold-js, the ports and colabfold-cpp must not depend on colabfold-jax at
  build or run time (LocalFold #20 tried and was turned down). The JAX backend LocalFold once had was removed on
  2026-10-08.
- **What it provides:**
  - **Oracles.** colabfold-js's `tools/oracle/dump_af3_*.py`, `dump_bioemu2*.py` and friends run colabfold-jax and
    write tensors into `oracle-dumps/`; the `check-*` tools there and each port's parity work compare against them.
    The convention tuples a model needs are read by importing its `model_config.py`.
  - **The batch reference.** `dump_af3_batch.py` (also a script in colabfold-jax) dumps colabfold-jax's featurised
    batch, which colabfold-js's `npm run test:batch` compares field by field.
  - **Converted weights.** Its converters write the `.bin.zst` blobs at
    `huggingface.co/sokrypton/af3-any-model`, which colabfold-jax loads and the native ports read directly through
    `cpp/featurise`'s weight walks (no second conversion).
- **Its own rule: keep DeepMind's layout.** colabfold-jax tracks `google-deepmind/alphafold3` and merges upstream into
  its `main`. Never move or split an upstream file (`run_alphafold.py` stays where it is); add new modules beside.
  Flag any PR that rearranges files.
- It is published on PyPI as `alphafold3-colabfold`; the AlphaFold 3 weights are never distributed, only DeepMind's
  terms link.

### rfd4-proteina-webgpu <-> LocalFold, colabfold-js and the native ports

The design page is a separate site (its own repository, its own Pages deploy). Today it connects to the rest in three
ways, and none of them is a submodule; the plan (docs/COLABFOLD-WEB-PLAN.md) is for it to take colabfold-js as a
submodule at `js/`, as LocalFold does.

- **It vendors LocalFold, pinned.** Its `localfold.json` names a LocalFold commit (1edc50a7, from before the split) and
  a list of entry files: the design refold driver and AlphaFold 3's model driver for refolding a design with
  AlphaFold 3 or OpenBind-0, and the WebGPU runtime's device request and Firefox WGSL rewrites for its own engine.
  `npm run sync:localfold [<commit>]` (`tools/sync-localfold.mjs`) reads those files with `git show <commit>:<path>`
  from a LocalFold checkout (`../localfold`, or `LOCALFOLD_DIR`), follows every relative import, and copies the whole
  closure into `vendor/localfold-<commit>/`, keeping LocalFold's layout. At commit 1edc50a7 that is about 190 files.
  - **A sync against a LocalFold commit after the split finds none of those paths**: they are in colabfold-js now
    (and the design refold driver only ever existed on LocalFold's local `local-design` branch, so it has to be ported
    into colabfold-js's `fold/` first). Until rfd4-proteina-webgpu switches to the submodule, keep its pin where it is.
  - **Never edit `vendor/` there.** A bug in vendored code is fixed at the source and re-synced.
  - The commit in the vendor path is the cache-busting: a re-sync is a new directory, so a browser never mixes two
    versions.
- **RFD4-Proteina's JavaScript lives there, not here.** Its `rfd4p` folders under webgpu, webgl, shared and cpu are
  in rfd4-proteina-webgpu (and on LocalFold's local `local-design` branch); the plan moves them into colabfold-js. Its
  cpu `rfd4p` folder is the CPU reference that colabfold-cuda's `rfd4p/README.md` ("Against LocalFold's CPU
  (JavaScript) reference") was measured against. `js/docs/RFD4P-FROM-LOCALDESIGN.md` records what that repository
  measured on its kernels.
- **The native `cf-rfd4p` reads its weights.** `cpp/featurise/fetch.h` fetches the int8 RFD4-Proteina bundle from
  `raw.githubusercontent.com/sokrypton/rfd4-proteina-webgpu/<commit>/weights/`, pinned to a commit, because the
  manifest records byte offsets into those shards. Re-exporting the weights there means bumping that pin in
  colabfold-cpp (and through it both ports). The weights are NVIDIA's release of the Institute for Protein Design's
  checkpoint, BSD 3-Clause.

## Related repositories outside the seven

Seven more repositories matter to this one. None is wired in by submodule, vendoring or generated table, but each is
either where LocalFold came from or something the native ports are measured against.

| Repository | What it is | How LocalFold relates to it |
|---|---|---|
| [sokrypton/ColabFold](https://github.com/sokrypton/ColabFold) | ColabFold itself: the Colab notebooks and the `colabfold` Python package (AlphaFold 2 through JAX, `colabfold_batch`, `colabfold_search`) | **The alignment server.** Every MSA search here - the page's (`js/shared/input/mmseqs2-api.js`, default `https://api.colabfold.com`), the native ports' `--search` (colabfold-cpp's MMseqs2 client) and the worker's - goes to ColabFold's MMseqs2 server, and every model is meant to read ColabFold's paired-plus-unpaired MSA. colabfold-jax is the JAX side of the same project. **The AlphaFold 2 speed reference.** The native AF2 port is timed against ColabFold's `--use-fast-kernels` (js/docs/PALLAS-HANDOFF.md) |
| [steineggerlab/alphafold](https://github.com/steineggerlab/alphafold) | A fork of DeepMind's AlphaFold 2, published on PyPI as `alphafold-colabfold`: the model code ColabFold's AlphaFold 2 runs | **The model ColabFold runs, not one LocalFold runs.** ColabFold's `alphafold` extra pins it, with `colabfold-kernels` (below). Work to make ColabFold's fast path catch the native port lands there as PRs, authored as sokrypton; ColabFold's AlphaFold is steineggerlab's fork, not a sokrypton one |
| [mirditalab/colabfold-kernels](https://github.com/mirditalab/colabfold-kernels) | Milot Mirdita's fused kernels for ColabFold in Pallas (attention, layer norm, gated dual projection, the AF2 pair-stack fusions, opt-in FP8 on sm_89+), with a CUDA fallback for Volta and Turing | **ColabFold's fast path, and the native AF2 port's yardstick.** It selects a kernel per device and returns `None` where unsupported; it loads the two CUDA packages below through XLA FFI. Timing work against the native port lands there as PRs authored as sokrypton (js/docs/PALLAS-HANDOFF.md) |
| [mirditalab/colabfold-cuda-kernels](https://github.com/mirditalab/colabfold-cuda-kernels) | Prebuilt CUDA kernels for Ampere and newer: the AF3-family diffusion sampler as one megakernel (every step and sample in a single launch), and the triangle multiplication's FP8 contraction via cuBLASLt (sm_89+) | **Some of it adapted from the native port.** CUDA kernels from colabfold-cuda's AF2 were contributed there as a PR; the AF3 diffusion megakernel there and the one prototyped for colabfold-cuda's AF3 are separate efforts |
| [mirditalab/colabfold-legacy-kernels](https://github.com/mirditalab/colabfold-legacy-kernels) | Prebuilt CUDA kernels for Volta and Turing that stand in for the Ampere+ Pallas/Triton ones: attention (with a backward pass returning dQ, dK, dV and dBias), layer norm, the gated dual projection and the AF2 pair-stack fusions | **The T4 counterpart.** Colab's free tier is a T4 (sm_75), so this is what ColabFold's fast path runs there - the same card colabfold-cuda keeps working on (`npm run test:t4-build`). Its attention backward is the piece relevant to design and training through the AF2 trunk |
| [sokrypton/py2Dmol](https://github.com/sokrypton/py2Dmol) | The structure viewer (ours, Beerware): the page's 3D view, frames, contact-map and PAE panels, and session files | **Vendored, mirrored by a tool.** `app/vendor/` holds three files - `py2Dmol.full.min.js` (built by py2Dmol's own `tools/bundle.py build`), `py2Dmol.app.css` and `py2Dmol.align.js` (TM-align) - and `app/vendor/SOURCE.md` records the py2Dmol commit they came from (6fe3daf now). `python3 tools/sync-py2dmol.py [--from <checkout>]` rebuilds and copies them from a sibling `../py2Dmol` checkout; `--check` says whether the mirror has drifted. **Never edit `app/vendor/`**: a viewer change goes into py2Dmol and is re-synced. Several of its hidden page elements are load-bearing for the fold path (CLAUDE.md, "Is a hidden py2Dmol element dead"). It stays with the page, not in colabfold-js |
| [martin-steinegger/alphafold2-webgpu](https://github.com/martin-steinegger/alphafold2-webgpu) | AlphaFold2 WebGPU, Martin Steinegger's: AlphaFold 2 in the browser on WebGPU | **Where LocalFold began.** LocalFold is a fork of it: its first eight commits are his. The two diverged on 2026-08-30 and are developed independently. Ideas still cross by porting, not merging - the MMseqs2 search client and the row-chunked transition came from there, and js/docs/AF2.md and js/docs/A100.md compare against its measurements (the packed-f16 pair that moved its binding ceiling, credited to Milot Mirdita). Older docs call it `upstream`; add it as a remote (`git remote add upstream https://github.com/martin-steinegger/alphafold2-webgpu`) to diff against it. Remember that `gh` then needs `-R sokrypton/localfold` (CLAUDE.md, "gh talks to the other port") |

What follows from them:

- **A change to the MSA search must keep agreeing with ColabFold's server's** - its request format, its pairing, its
  paired and unpaired A3M blocks. The page's client and colabfold-cpp's client are held to each other by
  `python3 tools/check-native-featuriser.py --network`; neither is held to ColabFold's own `colabfold_search`, so a server-side change
  is noticed when a search fails, not before.
- **Nothing here imports ColabFold, steineggerlab's AlphaFold, the mirditalab kernel packages, py2Dmol or AlphaFold2 WebGPU**, as nothing imports colabfold-jax.
  Code that comes from AlphaFold2 WebGPU comes as a port with its credit in the commit and the README.

## Weights

| Host | Written by | Read by |
|---|---|---|
| `huggingface.co/sokrypton/localfold` | colabfold-js's exporters and its `tools/quantize_af3.py` (int5/int3/int8/f32 bundles) | the page, through each bundle's pinned `remote:` in `js/shared/bundles/manifests/index.js`; the native ports, through `bundles.inc` generated from the same file |
| `huggingface.co/sokrypton/af3-any-model` | colabfold-jax's converters | colabfold-jax; the native ports for families without a LocalFold bundle (e.g. Chai-1, OpenDDE-v2, the released ESMFold2 models) |
| `github.com/sokrypton/rfd4-proteina-webgpu`, `weights/int8/` | that repository's exporter, from `nvidia/RFD4-Proteina` | the design page; `cf-rfd4p` in both ports, via `fetch.h` at a pinned commit |
| DeepMind | - | AlphaFold 3's own weights, by request under DeepMind's terms; nothing here redistributes them |

All native binaries and LocalFold's worker share one cache, `~/.cache/localfold` (or `--weights-dir`).

## Checks that cross a boundary

| Check | Holds | Run from |
|---|---|---|
| `npm test` (`test/imports-resolve.test.js`) | every import of the page, the tools and `js/` resolves in the composed tree | LocalFold |
| `npm run test:site` | `dist/` assembles from `app/` and `js/`, and its own unresolved-import check passes | LocalFold |
| `npm run test:featurise` | colabfold-js's JS featuriser = colabfold-cpp's C++ featurisers, byte for byte | LocalFold (builds `cuda/cpp/featurise`) |
| `npm test` (`test/native-featuriser-tables.test.js`) | `bundles.inc`/`crosslinkers.inc` in `cuda/cpp` match colabfold-js's registry | LocalFold |
| `npm run test:standalone` | each `cf-<port>` given a job = featuriser binary + port, same PDB bytes | LocalFold (builds `cuda/`) |
| `npm run test:native` | the worker folds a reader's jobs through `cuda/` (or `metal/` on a Mac) and the real page | LocalFold |
| `npm run test:t4-build` | the CUDA ports still compile for sm_75 | LocalFold |
| `npm run test:batch` | the JS featuriser's batch = colabfold-jax's featurised batch | colabfold-js, with a colabfold-jax env for the dumps |
| `npm test`, GPU tools | colabfold-js's own CPU suite and kernels | colabfold-js |
| `npm run sync:localfold` (in rfd4-proteina-webgpu) | the design page's entry files and their imports resolve at the pinned LocalFold commit | rfd4-proteina-webgpu |
| `dev/check_cpp.sh` | a port's `cpp/` is clean and pins colabfold-cpp `main` | each port |
| `<port>/gate.py` (and its `served` arm) | each native model against its baselines, cold and on a resident server | each port |

## Order of operations for a change that crosses repositories

1. **colabfold-cpp** first (commit in `cpp/`, `dev/check_cpp.sh push`), if the featuriser or fetcher changes.
2. **The ports**: bump `cpp/` in colabfold-cuda and colabfold-metal, make the port change, run their gates, merge to
   each port's `main`.
3. **colabfold-js**, if browser code changes: its own `npm test` and GPU tools, then its `main`.
4. **LocalFold** last: bump `js/`, `cuda/` and `metal/`, regenerate the tables if the registry changed, and run
   `npm test`, `test:site`, `test:featurise`, `test:native` and a page fold.
5. **rfd4-proteina-webgpu**, if the refold or runtime code changed: today `npm run sync:localfold <commit>` against a
   pre-split LocalFold commit; once it takes the submodule, a pin bump like LocalFold's.
6. A **release** of the wheel (`python/pyproject.toml`, `python/localfold/__init__.py`, the notebook's `VERSION`, then a
   `v*` tag) ships whatever the pins are at that commit.

Pushing LocalFold's `main` deploys localfold.org, so step 4 is the one that goes live. Pushing colabfold-js's, a
port's or colabfold-cpp's `main` deploys nothing by itself, but the next LocalFold pin bump will pick it up.
