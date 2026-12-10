# Plan: split the browser code out of LocalFold into colabfold-web

**Status: a plan, not done.** Written 2026-12-10. Nothing below is built. Measurements are from
the tree at 8698c1d8.

## Why

The browser implementation is shared, CPU reference, WebGPU and WebGL2. The design page
(sokrypton/rfd4-proteina-webgpu) already consumes about 190 of its files by copying a pinned LocalFold commit's import
closure, and keeps its own RFD4-Proteina code in four folders whose names mirror LocalFold's. A repository of its
own gives both pages one source, the way colabfold-cuda and colabfold-metal give LocalFold and the command line one
source, and lets RFD4-Proteina's browser code live beside the other models instead of in a second tree.

## What the tree looks like today

| | files | imports from |
|---|---:|---|
| `shared/` | 126 | nothing else here |
| `cpu/` | 26 | `shared/` |
| `webgpu/` | 110 | `shared/`, `cpu/` |
| `webgl/` | 72 | `shared/`, `cpu/`, and one file of `webgpu/` (`webgl/af3/model/fold-batch.js`) |
| `web/` | 33 | all four (about 105 imports) |
| `test/` | 274 | ~129 of the 166 JS/Python tests touch only the four library folders |
| `tools/` | 578 | `tools/gpu/` 289 (~276 library-only), `tools/oracle/` 47 (all library), `tools/fixtures/` 87 |

The layering is already clean: `shared` <- `cpu` <- `webgpu`/`webgl` <- `web`. Nothing in the four library folders
imports `web/`, `python/` or a submodule. `package.json` already exports `shared/*`, `cpu/*` and `webgpu/*` with
`webgpu/index.js` as the entry, so the library has had a public face since before this plan.

`web/` itself is two kinds of file. Seven own the page (`app.js`, `entity-ui.js`, `native-bridge.js`, `dev-panel.js`,
`dev.js`, `scores-card.js`, `fold-session.js`: every `document`/`window` reference is in these). The other
twenty-odd touch no DOM: the model drivers (`af3-model.js`, `model.js`, `esmfold2-model.js`, `bioemu2-model.js`,
`af2-webgl2.js`, `bioemu2-webgl2.js`, `bioemu2-ensemble.js`), the job format (`job-json.js`, `entities.js`), the
outputs (`fold-archive.js`, `prediction-results.js`, `zip.js`), and helpers (`align.js`, `morph.js`, `pdb-superpose.js`,
`sequence.js`, `template-source.js`, `validate-design.js`, `impossible-fold.js`, `link-builder.js`).
`af3-model.js` has one DOM line, and `link-builder.js` has one.

## The proposed split

### colabfold-web (new: sokrypton/colabfold-web)

```
colabfold-web/
  shared/      input, chemistry, featurisers, bundles and the model REGISTRY, weight loaders, dialects
  cpu/         the references
  webgpu/      kernels, runtime, models
  webgl/       the WebGL2 path
  fold/        the DOM-free drivers moved out of web/: "fold this job with this family", the job JSON reader/writer,
               the archive and results writers, superposition, morph (name to be settled; see decisions)
  tools/       gpu-chrome.mjs and tools/gpu/, tools/oracle/, tools/esmc/, tools/native-ref/ (the JS exporters
               colabfold-cpp is held to), the fixtures, serve.py, gate-baseline.json, index-tools.py
  test/        the tests that touch only the above
  docs/        the model and kernel docs: AF3, AF2, OPENDDE, EF2FAST, ESMFOLD2_PTM, BOLTZ2_PTM, BIOEMU2, SMILES,
               PERF, A100, FIREFOX, DAWN, PARITY, HOSTING, TOOLS, TRAPS, the M2/M5 handoffs
  CLAUDE.md    the GPU-harness half of today's CLAUDE.md, and the tool table's library rows
  package.json npm name colabfold-web, the existing exports plus fold/*
```

Plus **RFD4-Proteina's browser code**, moved in from rfd4-proteina-webgpu: its `rfd4p` folder under each of shared,
cpu, webgpu and webgl, and its checkers. That is the step that ends the divergence; the split alone only
moves the copy's source.

### LocalFold keeps

The page and everything that is about serving it or connecting it to native backends:
`index.html`, `dev.html`, `web/` (the seven DOM files, the CSS, `vendor/` with py2Dmol), `python/` (server, worker,
wheel), `notebooks/`, `cuda/` and `metal/` submodules, `colabfold-web` as a third submodule, the site build
(`build_site.py`, `deploy.py`), and the **integration gates** - every check that needs two repositories or the page:
`test:featurise`, `test:standalone`, `test:native`, `test:bridge`, `test:t4-build`, `test:site`, `test:pending`,
`test:switch`, `fold-in-page.py` and its arms, `check-job-archive.py`, the native-featuriser-tables test,
`check:python`, and the docs `WEB.md`, `RUNNING.md`, `REPOS.md`, `DESIGN*.md`.

### rfd4-proteina-webgpu

Two options, in order of preference:

1. **Submodule colabfold-web** as LocalFold will, and delete `vendor/` and the sync tool. One mechanism for every
   consumer. Cost: Pages publishes the whole library (~10 MB of JS); a browser fetches only what it imports, so the
   cost is the deploy's size, not a visitor's download. The cache-busting the commit-named vendor path gives is lost
   and must come from the server's headers or a query string.
2. **Keep the import-closure sync, pointed at colabfold-web** instead of LocalFold. Smallest change, keeps the
   cache-busting; still a copy, but a recorded one that nobody edits.

Either way its RFD4-Proteina code lives in colabfold-web, so it consumes its own model the same way it consumes
AlphaFold 3's refold.

## How the code moves

1. **Extract with history.** `git filter-repo --path shared --path cpu --path webgpu --path webgl --path <the tools,
   tests and docs above> ...` on a fresh clone of LocalFold. Every file keeps its history and authors, which matters:
   the first eight commits are Martin Steinegger's (AlphaFold2 WebGPU) and the README's credit rests on them. The
   rfd4p folders come in the same way from rfd4-proteina-webgpu, merged as a second root with
   `--allow-unrelated-histories`.
2. **Move the DOM-free web/ files into `fold/`** inside colabfold-web, in their own commit so `git log --follow` sees
   a rename.
3. **Fix the one upward import** (`webgl/af3/model/fold-batch.js` -> `webgpu/`): either `webgl` may import `webgpu`
   (state it as a layer rule) or the shared piece moves down to `shared/`.
4. **Rewrite LocalFold's imports** mechanically: `../webgpu/` -> `../colabfold-web/webgpu/` and the same for the
   other four, in `web/`, `tools/`, `test/`, `python/` (served paths) and `build_site.py`'s `DIRECTORIES`. A codemod,
   checked by `test/imports-resolve.test.js` and `test:site`, which already catch a path that does not resolve,
   constructed paths included.
5. **Delete the moved files from LocalFold** in the same commit that adds the submodule, so there is never a moment
   with two copies.
6. **Generated tables:** `gen-native-featuriser-tables.mjs` reads the registry and the crosslinkers from
   colabfold-web and writes colabfold-cpp's `bundles.inc`/`crosslinkers.inc`; it moves to colabfold-web with a
   `--cpp=<checkout>` argument, and LocalFold's staleness test keeps checking the three pins agree.

## The pin discipline (as for cuda/ and metal/)

- LocalFold pins a colabfold-web commit that is on its `main`. A page change that needs a library change lands in
  colabfold-web first, then the pin bump in LocalFold.
- `colabfold-web` gets a `dev/check_pin.sh`-style check in LocalFold: the pin is clean and on `main`.
- Every LocalFold gate runs against the pinned library, so a library change is integration-tested when its pin moves,
  not when it merges. colabfold-web's own gates (unit, GPU checkers, stock/portable/spec-floor, batch, ligand,
  template, smiles, cache) run in colabfold-web.
- The wheel and Pages workflows already check out `submodules: recursive`.

## What this costs, honestly

- **Two commits for any change that spans the page and a model**, which today is one. Most LocalFold work is in the
  library folders (kernels, models, featurisers), so most commits would simply move repositories; the ones that
  touch both (a new model on the page, a new job field) become two.
- **CLAUDE.md splits.** Its tool table mixes both halves row by row; each row goes to the repository whose code it
  checks. This is the largest piece of editing in the plan.
- **URLs on localfold.org change** (`/webgpu/...` becomes `/colabfold-web/webgpu/...`), so a returning visitor's
  cached modules miss once. Weights are fetched from Hugging Face and do not move.
- **Gates that need both now cross a submodule**, as `test:featurise` already crosses into `cuda/cpp/`.

## Decisions for the user

1. **The mount path in LocalFold.** `colabfold-web/` (named after the repository, like `cpp/` names colabfold-cpp
   by what it is) is the plain choice; the alternative of mounting the four folders at today's paths needs symlinks,
   which Windows checkouts and the Pages copy handle badly.
2. **Whether the DOM-free drivers move** (`fold/` above). Recommended: yes - they are what another page needs to fold
   anything, and the design page already vendors `af3-model.js` and `validate-design.js`.
3. **rfd4-proteina-webgpu: submodule or sync** (above). Recommended: submodule, once the library's URL layout is
   settled.
4. **The npm package name** (`colabfold-web`), and whether to publish it.

## Order of work

1. Settle the decisions. Freeze large refactors of the four folders while the split is in flight.
2. Build colabfold-web from the filtered history; get its own `npm test`, `test:tools` and one GPU gate green.
3. Move the rfd4p folders in from rfd4-proteina-webgpu; its checkers green there.
4. LocalFold: the submodule, the codemod, the deletions, in one commit on a branch; `npm test`, `test:site`,
   `test:native --offline`, `fold-in-page.py` on three models, then merge and deploy.
5. rfd4-proteina-webgpu: switch to the submodule (or the re-pointed sync).
6. Update `docs/REPOS.md` (seven repositories) and both CLAUDE.md files; delete this plan.
