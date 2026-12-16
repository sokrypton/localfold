# Working on LocalFold

`AGENTS.md` has the engineering invariants. This file is the operational half:
how to actually run things here, and the traps that have cost time more than
once. The findings themselves - some five hundred of them, every one
measured - live in
`docs/`, indexed at the bottom of this file. **Read the doc for a stage before
changing that stage**; this file's own recurring lesson is that a whole-fold
gate cannot see an error inside one of them.

🔴 **THE BROWSER CODE IS A SUBMODULE NOW: `js/` IS sokrypton/colabfold-js (2026-12-10).** It holds
`js/shared/` (input, chem, bundles, featurisers, weight loaders, dialects - what every backend reads),
`js/cpu/` (the references), `js/webgpu/` and `js/webgl/` (kernels, runtime, models) and `js/fold/` (the
drivers the page calls, through `js/fold/index.js` only), with their tests, the GPU
harness, the GPU tools and the model docs (`js/docs/`) - carried over with their history, and with its own
CLAUDE.md for working inside it. A change to any of that is made THERE and this repository bumps the pin
(docs/REPOS.md). What stays here: the page (`index.html`, `dev.html`, `app/` - the DOM code, the CSS, py2Dmol in
`app/vendor/`), `python/` (server, worker, wheel), `cuda/` and `metal/` (the native ports, binaries
`cf-<port>`, their featurisers in `cuda/cpp/featurise`), the native featurisers' JavaScript twins
(`tools/native-ref/`), the site build and deploy, and the gates that cross repositories. A directory names the
backend, so files carry no `-webgpu`/`-reference` suffix: `js/cpu/af3/trunk/embedder.js` beside
`js/webgpu/af3/trunk/embedder.js`. Layering is shared <- cpu <- webgpu and webgl <- fold <- app; the native
exporters import `js/shared/` and `js/cpu/` only. Its tools, traps and docs are
indexed in `js/CLAUDE.md`: run a GPU one from inside `js/` with the bundles linked there
(`cd js && ln -s ../model-* . && node tools/gpu-chrome.mjs tools/gpu/<tool>.js`).
On Colab every fold is a CUDA fold: `python/localfold/server.py --cuda` serves the page and keeps one
`python/localfold/worker.py`, with no browser and no backend to choose (docs/WEB.md, 2026-10-08); `npm run test:native` is its gate.

🔴 **`cuda/` AND `metal/` ARE SUBMODULES - their own repositories, `sokrypton/colabfold-cuda` and
`sokrypton/colabfold-metal` (private, 2026-11-10), extracted with their history.** Clone with
`--recurse-submodules`. Each stands alone: no JavaScript, Python only for its gates and tools, its fixtures
in `fixtures/`, and the C++ both share in `cpp/` (the featurisers, `cpp/featurise`) at the same paths and
the same bytes in both, so a change merges across. A native change is committed THERE and this repository
bumps the pin. What compares a native port to this repository's JavaScript stays HERE: the exporters and
ColabFold parity tools in `tools/native-ref/`, `test:featurise`, and the drift check on the featuriser's
tables (`tools/check-native-tables.mjs`: colabfold-js's copies against `cuda/cpp/featurise/featurise dump-tables`,
since colabfold-cpp owns them and data flows only downstream - JAX, then CUDA, then Metal, then the web), and RFD4P's byte-for-byte gate (on `opus-55-opt`, with RFD4P's JavaScript);
RFD4P's native gate is the submodule's `cuda/rfd4p/gate.py`. Weights live in
`~/.cache/localfold` (or `--weights-dir`) for every binary, the worker and both backends.

## Working in `js/`

**`js/CLAUDE.md` is the operational half for everything under `js/`**: running a GPU tool (`js/tools/gpu-chrome.mjs`,
the A100's Dawn and Chrome flags, `LOCALFOLD_STOCK_FLAGS`), the curated tool table (`js/docs/TOOLS-GUIDE.md`), the
kernel and WGSL traps, measuring without fooling yourself, the oracle dumps, and the index of the model and kernel
docs (`js/docs/`). Read it before changing a featuriser, a kernel or a model - this file no longer repeats it.
Run colabfold-js's tools from inside `js/`, with the bundles linked there.

## The tools, by what they answer

The gates that need this repository - the page, the server and worker, the native ports, the site - are these;
`docs/TOOLS.md` is the census of this repository's tools (`npm run test:tools`).

| Question | Tool |
|---|---|
| Does colabfold-js's own suite pass at the pinned commit? | `npm run test:js` |
| Does the page import colabfold-js only through `js/fold/index.js` and `js/webgpu/index.js`? | `npm test` (`test/js-entry-points.test.js`) |
| Does a real page fold, end to end? | `python3 tools/fold-in-page.py --model af3` (and `--job=`, `--template`, `--drop-job`, `--smiles-ui`, `--contact-ui`, `--job-round-trip`) |
| Do the native featurisers write the JavaScript's bytes? | `npm run test:featurise`, `npm run test:standalone` |
| Does the native backend fold a reader's job, through the page? | `npm run test:native` (build every port first: `bash cuda/build.sh` and `bash cuda/build.sh bioemu2`) |
| Does a native port fold, cold and served? | colabfold-cuda's `python3 <port>/gate.py` (af3, af2, ef2, bioemu2, rfd4p; colabfold-metal's twins on a Mac), each with its `served` arm |
| Does the Colab bridge carry a fold both ways? | `npm run test:bridge` (no GPU) |
| Does a stale result get veiled, and do several models fit one page? | `npm run test:pending`, `npm run test:switch` |
| Does the site still build? | `npm run test:site` |
| Does every python tool parse on python 3.9, and every shipped file on Safari? | `npm run check:python`, `npm run check:safari` |

## The traps that repeat

One line each, for this repository; colabfold-js's (kernels, WGSL, Firefox, the GPU harness, checksums) are in `js/CLAUDE.md`, and `js/docs/TRAPS.md` has the measurements behind both.

- **A resident server is not a fresh process**: never key a cross-job cache on an address; every `cuda/*/gate.py` has
  a `served` arm - add a case to it with any new resident state. A kernel attribute is the process's, not the launcher's.
- **Inline PTX is an architecture claim** (this box compiles sm_80 only: build colabfold-cuda with `bash build.sh --archs="75 80"` before a T4 round); **a hand kernel's
  win is one card's** (A/B against the library per card); **Colab builds with CUDA 13, this box 12.2** - brace every
  `if constexpr`/`else` body a pragma opens, and a number past the hardware's peak is a broken measurement.
- **`gh` talks to the other remote by default**: `gh repo set-default sokrypton/localfold` once per checkout.
- **Pushing to `main` is the deploy**; `python3 tools/deploy.py --verify` is how "live" becomes a fact.
- **Use `python3 tools/serve.py`, not `http.server`**: a plain reload serves cached ES modules and looks like a broken
  feature - ask the page what it loaded.
- **`pkill -f` matches its own shell**, and a pattern naming a binary is a macOS pattern: kill by PID or by the
  `--user-data-dir=` flag.

## Deploying

```
python3 tools/deploy.py          # push main, dispatch the workflow, verify
python3 tools/deploy.py --verify # what is live right now
```

It ends by polling `https://localfold.org/build.json` until the commit it pushed
is the one being served, so "live" is a fact rather than an impression. Pages
builds from the pushed commit, so an uncommitted file cannot reach the site -
and will not be deployed either.

## Where the findings are

The model and kernel docs are colabfold-js's, indexed at the bottom of `js/CLAUDE.md`. This repository's:

| doc | what is in it |
| `docs/WEB.md` | the page: mobile layout, the template source menu, the download dial, the archive round trip, and the viewer |
| `docs/TOOLS.md` | **every tool in the repository, with the first line of its own header** - generated by `js/tools/index-tools.py`, gated by `npm run test:tools`. The table above is the curated view; this is the census |
| `docs/RUNNING.md` | the USER-facing half: running the site from a checkout, the Linux/NVIDIA flags, and using the kernels as a library. README.md points at it; it was the one document this index did not list |
| `metal/dev/METAL.md` | 🔴 **THE APPLE-NATIVE PORT: `cuda/`'s three ports WRITTEN FOR METAL, no translation** - `metal/core` (device, memory by GPU address, the simdgroup-matrix GEMM and flash attention, bundles and af3-any-model blobs decoded on the device through cuda/cpp/featurise's weight walks) and each port flat in `metal/<port>/`; their gates (`metal/<port>/gate.py`: AF3's seven models and every special case, AF2, ESMFold2 - all at the translated port's baselines, which it replaced on 2026-10-09), the macOS wheel (`python/build_wheel_macos.sh`: `pip install localfold` on Apple silicon), the speed arms that won and lost, and the traps - simdgroup arrays that spill unless unrolled, no integer divider, a blob's unaligned floats, 32 KB of threadgroup memory |
| colabfold-cuda's `dev/pallas-handoff.md` (moved 2026-11-16) | the brief for making ColabFold's Pallas/JAX AF2 kernels (Milot Mirdita's `--use-fast-kernels`) catch up with LocalFold's native CUDA AF2 - where the remaining time goes, worked inside that stack, and the PRs that came of it |
| colabfold-cuda's `dev/cuda-to-metal.md` (moved 2026-11-16) | what the CUDA ports learned that `metal/` may want - shared scratch and the scribble that proves it, the template stage parked and ended in f16, why a blocked triangle cannot rebuild `b` from the pair it writes, the near-limit block reserve, the fit check measured past the line - and the `metal` branch's trunk ideas measured on the A100 and found already in CUDA or under 1% |
| (branch `design`) | BindCraft2 on Metal - an AF2 backward on Metal (the Evoformer and the structure module in reverse mode, 535 differential cases) and its write-up, both on branch `design` and not in this tree, until that project is picked up again |
| `docs/REPOS.md` | 🔴 **THE SEVEN REPOSITORIES AND HOW THEY CONNECT** - LocalFold, colabfold-js (`js/`, the browser code), colabfold-cuda (`cuda/`), colabfold-metal (`metal/`), colabfold-cpp (`cpp/` inside each port, one pin for both), colabfold-jax (a reference, never imported) and rfd4-proteina-webgpu (the design page, which vendors a pinned pre-split LocalFold commit and hosts the RFD4-Proteina weights the native ports fetch); also ColabFold, its AlphaFold fork, the three mirditalab kernel packages, py2Dmol (the vendored viewer) and AlphaFold2 WebGPU, which LocalFold forked from: what each is, the submodule and generated-table wiring, the checks that cross a boundary, and the order of operations for a change that crosses repositories |
| `docs/COLABFOLD-WEB-PLAN.md` | 🔴 **THE SPLIT, IN PROGRESS (2026-12-10)**: the browser code moved into colabfold-js, mounted here at `js/` like cuda/ and metal/, the page folder renamed `app/`; still to come, RFD4-Proteina's browser code moved in from rfd4-proteina-webgpu, which then takes the same submodule. What moved, what LocalFold keeps, how history was kept, the pin discipline, the costs, the decisions and the order of work |
