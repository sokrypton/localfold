# Plan: split the browser code out of LocalFold into colabfold-web

> **Renamed 2026-12-11:** colabfold-web is now **colabfold-js**, mounted at `js/`. This plan keeps the old names as
> it was written; see docs/REPOS.md for the current layout.

**Status: in progress.** Written 2026-12-10; decisions taken the same day (section "Decisions"). Measurements are from
the tree at 8698c1d8. Done so far (2026-12-10): colabfold-web is built and public (sokrypton/colabfold-web, 573 commits
of this repository's history), LocalFold's page folder is `app/`, and on branch `colabfold-web-split` LocalFold takes
colabfold-web as a submodule at `web/` - the moved files deleted here, every reference rewritten. Still to do: merge
that branch, move the rfd4p folders in, and switch rfd4-proteina-webgpu (steps 4, 6 and 7 below). The paths below are
as they were before the split.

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
| `webgl/` | 72 | `shared/`, `cpu/`, and one file of `webgpu/` (webgl's AF3 `fold-batch.js`) |
| `web/` | 33 | all four (about 105 imports) |
| `test/` | 274 | ~129 of the 166 JS/Python tests touch only the four library folders |
| `tools/` | 578 | `tools/gpu/` 289 (~276 library-only), `tools/oracle/` 47 (all library), `tools/fixtures/` 87 |

The layering is already clean: `shared` <- `cpu` <- `webgpu`/`webgl` <- `web`. Nothing in the four library folders
imports `web/`, `python/` or a submodule. `package.json` already exports `shared/*`, `cpu/*` and `webgpu/*` with
webgpu's `index.js` as the entry, so the library has had a public face since before this plan.

`web/` itself is two kinds of file. Seven own the page (`app.js`, `entity-ui.js`, `native-bridge.js`, `dev-panel.js`,
`dev.js`, `scores-card.js`, `fold-session.js`: every `document`/`window` reference is in these). The other
twenty-odd touch no DOM: the model drivers (`af3-model.js`, `model.js`, `esmfold2-model.js`, `bioemu2-model.js`,
`af2-webgl2.js`, `bioemu2-webgl2.js`, `bioemu2-ensemble.js`), the job format (`job-json.js`, `entities.js`), the
outputs (`fold-archive.js`, `prediction-results.js`, `zip.js`), and helpers (`align.js`, `morph.js`, `pdb-superpose.js`,
`sequence.js`, `template-source.js`, `validate-design.js`, `impossible-fold.js`, `link-builder.js`).
`af3-model.js` has one DOM line, and `link-builder.js` has one.

## The proposed split

### colabfold-web (new: sokrypton/colabfold-web), mounted in LocalFold as `web/`

```
web/            (= colabfold-web; today's page folder web/ is renamed app/ first, see below)
  shared/      input, chemistry, featurisers, bundles and the model REGISTRY, weight loaders, dialects
  cpu/         the references
  webgpu/      kernels, runtime, models
  webgl/       the WebGL2 path (WebGL2 only; the name is the API family, as tfjs-backend-webgl's is)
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
`index.html`, `dev.html`, **`app/`** (today's `web/` renamed: the seven DOM files, the CSS, `vendor/` with py2Dmol), `python/` (server, worker,
wheel), `notebooks/`, `cuda/` and `metal/` submodules, colabfold-web as a third submodule at `web/`, the site build
(`build_site.py`, `deploy.py`), and the **integration gates** - every check that needs two repositories or the page:
`test:featurise`, `test:standalone`, `test:native`, `test:bridge`, `test:t4-build`, `test:site`, `test:pending`,
`test:switch`, `fold-in-page.py` and its arms, `check-job-archive.py`, the native-featuriser-tables test,
`check:python`, and the docs `WEB.md`, `RUNNING.md`, `REPOS.md`, `DESIGN*.md`.

### rfd4-proteina-webgpu

Two options, in order of preference:

1. **Submodule colabfold-web** as LocalFold will (chosen), and delete `vendor/` and the sync tool. Its own page
   folder is also called `web/` today, so it takes the same rename to `app/` and mounts the library at `web/`. One mechanism for every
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
3. **Fix the one upward import** (webgl's AF3 `fold-batch.js` -> `webgpu/`): either `webgl` may import `webgpu`
   (state it as a layer rule) or the shared piece moves down to `shared/`.
4. **Rename LocalFold's page folder first**, `web/` -> `app/`, in its own commit (`git mv`, then `index.html`'s
   `./web/app.js` and the py2Dmol paths, `build_site.py`, the server's served paths, the tools that drive the page).
   Deployable on its own, and it frees the name.
5. **Rewrite LocalFold's imports** mechanically: from the page, `../webgpu/` -> `../web/webgpu/` and the same for
   `shared`, `cpu`, `webgl` and the moved drivers (`../web/fold/`); from `tools/`, `test/` and `python/` likewise;
   `build_site.py`'s `DIRECTORIES` becomes `app` and `web`. The library's own imports do not change: its folders stay
   siblings of each other inside `web/`. A codemod,
   checked by `test/imports-resolve.test.js` and `test:site`, which already catch a path that does not resolve,
   constructed paths included.
6. **Delete the moved files from LocalFold** in the same commit that adds the submodule, so there is never a moment
   with two copies.
7. **Generated tables:** `gen-native-featuriser-tables.mjs` reads the registry and the crosslinkers from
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
- **URLs on localfold.org change** (`/webgpu/...` becomes `/web/webgpu/...`, the page's own modules move from
  `/web/` to `/app/`), so a returning visitor's
  cached modules miss once. Weights are fetched from Hugging Face and do not move.
- **Gates that need both now cross a submodule**, as `test:featurise` already crosses into `cuda/cpp/`.

## Decisions (taken 2026-12-10)

1. **Mount path: `web/`.** colabfold-web is the submodule `web/`, holding `shared/`, `cpu/`, `webgpu/`, `webgl/` and
   `fold/`. LocalFold's current page folder `web/` is renamed `app/` (proposed; it holds `app.js`, and `site` is
   taken by the wheel's `python/localfold/site`). `webgl/` keeps its name (decided 2026-12-10): it targets WebGL2
   only (`getContext("webgl2")`, no WebGL1 path), and the folder names the API family the way TensorFlow.js
   (`tfjs-backend-webgl`), ONNX Runtime Web (`webgl`) and three.js (`WebGLRenderer`) do beside their WebGPU twins.
   colabfold-web's README and its `webgl/` header say "WebGL2".
2. **The DOM-free drivers move**, into `web/fold/`.
3. **rfd4-proteina-webgpu takes colabfold-web as a submodule**, also at `web/`, its page folder renamed likewise.
4. **No npm package yet**: a git submodule only.

## Order of work

1. Freeze large refactors of the four folders while the split is in flight.
2. Rename LocalFold's `web/` to `app/` and deploy it, alone.
3. Build colabfold-web from the filtered history; get its own `npm test`, `test:tools` and one GPU gate green.
4. Move the rfd4p folders in from rfd4-proteina-webgpu; its checkers green there.
5. LocalFold: the submodule at `web/`, the codemod, the deletions, in one commit on a branch; `npm test`, `test:site`,
   `test:native --offline`, `fold-in-page.py` on three models, then merge and deploy.
6. rfd4-proteina-webgpu: rename its page folder, take the submodule at `web/`, delete `vendor/` and the sync tool.
7. Update `docs/REPOS.md` (seven repositories) and both CLAUDE.md files; delete this plan.
