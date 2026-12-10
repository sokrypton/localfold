# Working on LocalFold

`AGENTS.md` has the engineering invariants. This file is the operational half:
how to actually run things here, and the traps that have cost time more than
once. The findings themselves - some five hundred of them, every one
measured - live in
`docs/`, indexed at the bottom of this file. **Read the doc for a stage before
changing that stage**; this file's own recurring lesson is that a whole-fold
gate cannot see an error inside one of them.

🔴 **THE BROWSER CODE IS A SUBMODULE NOW: `web/` IS sokrypton/colabfold-web (2026-12-10).** It holds
`web/shared/` (input, chem, bundles, featurisers, weight loaders, dialects - what every backend reads),
`web/cpu/` (the references), `web/webgpu/` and `web/webgl/` (kernels, runtime, models) and `web/fold/` (the
drivers the page calls: `af3-model.js`, `job-json.js`, `fold-archive.js`, ...), with their tests, the GPU
harness, the GPU tools and the model docs (`web/docs/`) - carried over with their history, and with its own
CLAUDE.md for working inside it. A change to any of that is made THERE and this repository bumps the pin
(docs/REPOS.md). What stays here: the page (`index.html`, `dev.html`, `app/` - the DOM code, the CSS, py2Dmol in
`app/vendor/`), `python/` (server, worker, wheel), `cuda/` and `metal/` (the native ports, binaries
`cf-<port>`, their featurisers in `cuda/cpp/featurise`), the native featurisers' JavaScript twins
(`tools/native-ref/`), the site build and deploy, and the gates that cross repositories. A directory names the
backend, so files carry no `-webgpu`/`-reference` suffix: `web/cpu/af3/trunk/embedder.js` beside
`web/webgpu/af3/trunk/embedder.js`. Layering is shared <- cpu <- webgpu and webgl <- fold <- app; the native
exporters import `web/shared/` and `web/cpu/` only. Most of the tool table below names colabfold-web's tools
(`web/tools/...`): run a GPU one from inside `web/` with the bundles linked there
(`cd web && ln -s ../model-* . && node tools/gpu-chrome.mjs tools/gpu/<tool>.js`).
On Colab every fold is a CUDA fold: `python/localfold/server.py --cuda` serves the page and keeps one
`python/localfold/worker.py`, with no browser and no backend to choose (docs/WEB.md, 2026-10-08); `npm run test:native` is its gate.

🔴 **`cuda/` AND `metal/` ARE SUBMODULES - their own repositories, `sokrypton/colabfold-cuda` and
`sokrypton/colabfold-metal` (private, 2026-11-10), extracted with their history.** Clone with
`--recurse-submodules`. Each stands alone: no JavaScript, Python only for its gates and tools, its fixtures
in `fixtures/`, and the C++ both share in `cpp/` (the featurisers, `cpp/featurise`) at the same paths and
the same bytes in both, so a change merges across. A native change is committed THERE and this repository
bumps the pin. What compares a native port to this repository's JavaScript stays HERE: the exporters and
ColabFold parity tools in `tools/native-ref/`, `test:featurise`, the generated tables
(`tools/gen-native-featuriser-tables.mjs` writes into the submodule; `test/native-featuriser-tables.test.js`
is its staleness gate), and RFD4P's byte-for-byte gate (on `opus-55-opt`, with RFD4P's JavaScript);
RFD4P's native gate is the submodule's `cuda/rfd4p/gate.py`. Weights live in
`~/.cache/localfold` (or `--weights-dir`) for every binary, the worker and both backends.

## Running anything that needs a GPU

🔴 **AND `LOCALFOLD_STOCK_FLAGS=1` IS A GATE, NOT A CURIOSITY: TWO OF THE FOUR
MODELS DID NOT FOLD WITHOUT THE FLAGS.** OpenDDE and ESMFold2 both died on
`extension 'f16' is not allowed in the current environment` - a precision chosen
from the CHECKPOINT and from the BUNDLE rather than from the device - so they
were broken for every visitor on an NVIDIA GPU, and no gate could see it because
every harness here passes the flag that hides it. Fixed; all four fold both
ways. `ComputePipelineCache` now throws with the shader KEY when a source
enables f16 on a device without it, because Dawn's own error names nothing. See
web/docs/A100.md.

🔴 **AND A KNOB'S WORTH IS A PROPERTY OF THE CONFIGURATION.** Swept under
`LOCALFOLD_STOCK_FLAGS=1`, `linearTallTile` is **1.31x** (379.58 ms against
497.03 on a block) where web/docs/A100.md's `--no-prior` split prices it at ZERO,
and `attentionGroup` moves 5.4% where it moved 0.13% - both because the matrix
kernels replace the vector ones the knobs belong to. Every prior number in these
docs was taken with the flags on. See web/docs/AF2.md.

🔴 **AND EVERY NUMBER THIS HARNESS PRODUCES IS BEHIND TWO DEVELOPER FLAGS WORTH
1.95x.** `gpu-chrome.mjs` and `tools/cdp.py` both pass
`--enable-dawn-features=vulkan_enable_f16_on_nvidia` and `--enable-unsafe-webgpu`;
on this A100 with Chrome 152 the first is the only reason `shader-f16` exists
and the second the only reason `chromium-experimental-subgroup-matrix` does. A
stock Chrome has **neither**, and the same 825-residue fold is **10767 ms with
them and 21000 without**. `LOCALFOLD_STOCK_FLAGS=1` drops both and is how to ask
what an NVIDIA visitor actually gets. See web/docs/A100.md.


```
node web/tools/gpu-chrome.mjs tools/gpu/<module>.js [--flags]
```

It serves the repo over HTTP, drives headless Chrome, and calls the module's
`export async function main(device, args)`. Whatever `main` returns is printed
as JSON. Anything under `tools/gpu/` is written to that shape.

🔴 **`npm run test:gpu` NEEDS A DAWN BUILT FOR THIS GLIBC, AND THE SHIPPED ONE
IS NOT.** `webgpu@0.6.0`'s `linux-x64` binary wants `GLIBC_2.38`; this box has
2.35, so `import("webgpu")` throws and every `test/*.gpu.test.js` was
unrunnable. That is the whole reason `web/tools/gpu-chrome.mjs` exists - and it is
NOT the reason the note here used to give, which was a macOS message from the
other machine.

**`webgpu@0.4.0`'s Linux binary wants only `GLIBC_2.34` and loads here**, on the
real adapter: `nvidia / ampere / nvidia-a100-sxm4-40gb`, with
`chromium-experimental-subgroup-matrix` and four matrix configurations.

```
npm i webgpu@0.4.0 --no-save     # not the pin: macOS wants 0.6.0
XDG_RUNTIME_DIR=/tmp/xdg npm run test:gpu
```

🔴 **AND ITS ADAPTER HAS NO `shader-f16` UNTIL YOU ASK - WHICH IS A MISSING
TOGGLE AND NOT A PROPERTY OF DAWN.** Every one of the 25 `create(...)` calls in
`test/*.gpu.test.js` passes `[]`, and measured here on webgpu@0.4.0:

```
create([])                                                  f16 no   matrix no   18 features
create(["enable-dawn-features=vulkan_enable_f16_on_nvidia"]) f16 YES  matrix no   19
create(["enable-dawn-features=vulkan_enable_f16_on_nvidia,allow_unsafe_apis"])
                                                            f16 YES  matrix YES  21
```

Note no leading `--`, and that a second toggle goes after a COMMA rather than in
a second array element, which throws "Flags expected argument format is
`<key>=<value>`". So the Dawn lane can run the f16 AND the subgroup-matrix arms
that the paragraph below says it cannot; those 25 call sites want one shared
helper. **AND THIS IS WHY A NODE LIBRARY IS THE ONE PLACE THIS PORT CAN
GUARANTEE ITS OWN FAST PATH**: in a browser the two capabilities need flags the
visitor must pass, and in Node the process sets them itself.

🔴 **AND ITS ADAPTER HAS NO `shader-f16`, WHERE CHROME'S DOES.** That is where
this file's old claim that neither machine has the feature came from - it was
measured through Dawn. Chrome on this same card reports `shader-f16` on both the
adapter and the device, and the fold uses it: the f16 paths run here and always
have. Two suites skip their f16 arms under Dawn and must be run through
`web/tools/gpu-chrome.mjs` instead.

`npm test` (the CPU suite) does run, and must pass.

🔴 **AND IT NEEDS `--js-float16array` ON A NODE THAT LACKS `Float16Array`.**
Twelve tests did not FAIL on node 22, they never RAN - `ReferenceError:
Float16Array is not defined` out of `float16.test.js`, `int5-tensor.test.js` and
their neighbours, reported as twelve known failures for long enough to become
folklore. V8 has the type behind a flag, and with it the suite is **971 pass, 0
fail**. `npm test` asks for the flag only when this node lacks the type and its
V8 lists the flag, so a node that already ships it and a node too old to know it
both run unchanged. Do not polyfill it: `float16.test.js` exists to check this
repository's conversion against the platform's own.

🔴 **AND MOST OF THAT SUITE NAMES FIXTURES THAT ARE NOT IN THE REPOSITORY.**
Run for the first time on this box: 42 tests, 3 pass, 25 fail. **24 of the 25
are `ENOENT`** - `test/fixtures/evoformer/model1-query-59-block0` and
`model1-a3m-59-stack` are absent whole. The nine `*.gpu.test.js` files that
needed them were deleted on 2026-11-16, so checking an attention change against
official values means the whole-stack checker (`check-evoformer-stack.js`). Two
more failures were the missing `shader-f16` above.

🔴 **AND "TEN `*_haiku_*.f32.bin` WEIGHTS ARE MISSING FROM THE
`model1-query-59-stack` THAT IS PRESENT" WAS THIS FILE'S OWN CLAIM AND IT IS OFF
BY A FACTOR OF FIFTY.** Counted against its own manifest: it declares **530
tensors and 26 are on disk** - the twenty input features and the six geometry
tables, nothing else. **504 are missing, 328 of them `*haiku*`**, so the
directory holds no weight of any kind and is an input set rather than a partial
fixture. That is why all five of the tools that name it fail rather than
degrade: `npm run bench:a3m-model`, `bench:a3m-stack`, `bench:attention` and
`export:web-model` all die on `ENOENT`, the last one on
`stack_haiku_0024.f32.bin` out of its own default argument. Only
`npm run bench` (`benchmark-triangle.js`) builds its own input and needs none of
this.

🔴 **THE TWENTY-FIFTH WAS A REAL KERNEL BUG, NINE MONTHS OLD AND NEVER RUN.**
See the triangle rows below: `TriangleMultiplicationOutgoing` missed its
OpenFold reference by 8.26e-2 against a 1e-5 bound while three AlphaFold
fixtures passed, because the fixture is **cZ 7 and every shipped width is even**.

## The tools, by what they answer

**`web/docs/TOOLS-GUIDE.md` is the curated table** - some 350 questions, each with the tool that answers it and the arms
that are traps (moved out of this file on 2026-12-04, unchanged). `docs/TOOLS.md` is the exhaustive census, generated
by `web/tools/index-tools.py` and gated by `npm run test:tools`. Read the guide's row before running a checker you have
not run before: most rows record a way that tool has lied. The ones reached for most:

| Question | Tool |
|---|---|
| Does every model fold on a visitor's (stock) browser? | `npm run test:stock` (`LOCALFOLD_STOCK_FLAGS=1`); signatures in `web/tools/gate-baseline.json` |
| Would a weaker device, or WebGPU's guaranteed minimum, refuse a kernel? | `npm run test:portable`, `npm run test:spec-floor` |
| Does a native port fold, cold and served? | colabfold-cuda's `python3 <port>/gate.py` (af3, af2, ef2, bioemu2, rfd4p; colabfold-metal's twins on a Mac), each with its `served` arm |
| Does our batch match the reference's, field by field? | `npm run test:batch` (`web/tools/check-batch-fields.js`), `node web/tools/check-atom-windows.js` |
| Does a stage match af3-any-model? | `web/tools/gpu/fold.js --trunk-oracle=`, `check-af3-confidence-oracle.js`, `check-af3-denoise.js` (on the f32 bundle) |
| Ligands, modified residues, SMILES, templates? | `npm run test:ligand`, `test:modified`, `test:smiles*`, `test:template` |
| Is a fold still the same fold? | `python3 web/tools/diff-fold-coords.py` (never pLDDT alone), `web/tools/gpu/bench-af2-warm.js` |
| Where does the time go? | `web/tools/gpu/profile.js` (AF3 side), `profile-af2-block.js`, `probe-submits.js`, `probe-compiles.js` |
| Does the site still build? | `npm run test:site` |

## On an M2, an M5 or a phone

The cross-machine rounds (the race, the binding ceiling, which flags a visitor has, what Metal clamps where Vulkan
discards) are recorded in `web/docs/M2-ROUNDS.md`; the current hand-offs are `web/docs/M2-HANDOFF.md`, `web/docs/M5-HANDOFF.md`,
`web/docs/M5-TO-M2.md` and `web/docs/M2-TO-M5.md`. Two rules that travel: a checksum does not travel between machines (compare
an arm against the same box's other arm), and a backend that discards an out-of-range write (Vulkan) proves nothing
about one that clamps it (Metal) - `web/tools/gpu/probe-grid-overdispatch.js` is the only instrument that can tell.

## The traps that repeat

One line each; `web/docs/TRAPS.md` has the measurements behind every one. Read the full entry before arguing with a rule.

- **Firefox is another compiler** (wgpu/naga): never let one lane store what the workgroup reads after a barrier;
  run `LOCALFOLD_GPU_FIREFOX=1 node web/tools/gpu-chrome.mjs ...`. A Linux browser's WebGL2 is the desktop OpenGL compiler.
- **A resident server is not a fresh process**: never key a cross-job cache on an address; every `cuda/*/gate.py` has
  a `served` arm - add a case to it with any new resident state. A kernel attribute is the process's, not the launcher's.
- **Inline PTX is an architecture claim** (this box compiles sm_80 only: build colabfold-cuda with `bash build.sh --archs="75 80"` before a T4 round); **a hand kernel's
  win is one card's** (A/B against the library per card); **Colab builds with CUDA 13, this box 12.2** - brace every
  `if constexpr`/`else` body a pragma opens, and a number past the hardware's peak is a broken measurement.
- **`gh` talks to the other remote by default**: `gh repo set-default sokrypton/localfold` once per checkout.
- **Pushing to `main` is the deploy**; `python3 tools/deploy.py --verify` is how "live" becomes a fact.
- **Use `python3 tools/serve.py`, not `http.server`**: a plain reload serves cached ES modules and looks like a broken
  feature - ask the page what it loaded.
- **`gpu-chrome.mjs`**: raise `LOCALFOLD_GPU_TIMEOUT_MS` for long gates on an M2; it sometimes does not exit; sweep
  `/tmp/gpu-chrome-*` between batches, never during one (`-mmin +5` kills a long gate's live profile).
- **`pkill -f` matches its own shell**, and a pattern naming a binary is a macOS pattern: kill by PID or by the
  `--user-data-dir=` flag.
- **The page and the CLI must build the batch through one function** (`af3BatchFromA3m`); **a constant right for one
  model is wrong for the next** (boltz2 ran 48 of 64 trunk blocks); **a bundle the CLI likes can be one the page cannot
  load** - check it against `web/shared/bundles/manifests/<family>.js`.
- **A checksum does not travel between machines**, and AF2's bundles are int5 since 2026-09-18: older checksums are
  not bars.
- **`meanPlddt` is not a bit-exactness gate** however many digits it prints: compare coordinates.
- **A shader indexing from `.x` alone under a folding grid stops dead and says nothing.**
- **An allow-list of options goes stale**: forward the object.
- **A number a tool prints is not a gate until something fails on it; make every gate fail once; a differential
  gate is differential only in what you actually varied.**
- **WGSL**: a runtime loop bound in a hot loop costs 4.3x, a dynamic vector index 4x; the matrix units pay for a plain
  GEMM only where K divides by four (per operand, not per kernel), and that rule does not carry to a flash attention;
  a latency-bound kernel's tile is chosen by workgroup bytes a lane unless the device is already full - count the
  workgroups first, and re-sweep the tile after every change to the body.

## Measuring, without fooling yourself

🔴 **PROFILE, DO NOT BISECT BY DELETION.** Disabling a pass and re-measuring
attributes scheduling and overlap to whatever was removed and has the bench's
noise for resolution. It has produced wrong answers here twice - once reporting
a *removed* pass as costing negative time, once naming the wrong kernel by 4x.
Two profilers exist and both work:

- `web/tools/gpu/profile.js` wraps `createCommandEncoder` and times every labelled
  compute pass. AF3 labels all of its passes, so this covers the AF3 side.
- AF2 has its own, older and better: `execution.beginTimestampProfile()` with
  `stack.js`'s `profileBlock` input, driven by `web/tools/gpu/profile-af2-block.js`.
  It is per *dispatch*, not per pass. `profile.js` cannot see into AF2, which
  batches a block's dispatches into one pass called `localfold.compute`.

Timestamps are quantised by Chrome to about 100 microseconds, so a single short
pass is unmeasurable; totals over many passes are fine.

🔴 **THIS MACHINE DRIFTS BY UP TO 3.2x BETWEEN RUNS.** Interleave A and B in one
process, or take a median of many calls - `bench-head.js` medians nine. A single
run of each is not a comparison.

🔴 **AND ONE PROCESS IS NOT ENOUGH IF THE PROCESS IS LONG.** "Run both arms in
one process" defeats the drift for two things measured back to back, and not for
a sweep that takes two minutes: the shapes run in sequence and the drift
accumulates across them. Two runs of `bench-runtime.js` on the identical shapes
disagreed by **-38% on AF3's trunk at 256 tokens and +25% on AF2's stack at 128
rows**, in opposite directions, which is not a property of either model - and a
fit over one of those columns moves the cubic term by 3x. Interleave the shapes,
not just the arms, and take medians.

## Deploying

```
python3 tools/deploy.py          # push main, dispatch the workflow, verify
python3 tools/deploy.py --verify # what is live right now
```

It ends by polling `https://localfold.org/build.json` until the commit it pushed
is the one being served, so "live" is a fact rather than an impression. Pages
builds from the pushed commit, so an uncommitted file cannot reach the site -
and will not be deployed either.

## Oracle dumps

```
python3 web/tools/oracle/dump_af3_trunk.py --blocks 48 --recycles 0 --diffusion 20 \
  --float32 --sequence <SEQ> \
  --capture 'diffusion_head/__call__$|evoformer/__call__$' \
  --capture-args 'diffusion_head/__call__$' --out <path>.json
```

`--capture-args` is what records the head's *inputs*, without which its answer
cannot be reproduced.

🔴 **EVERY DUMP LIVES IN `oracle-dumps/`, AND THE CHECKERS FETCH IT FROM
THERE.** They used to be written into the repository root, one `.gitignore`
line per file, and 300 MB of generated tensors sat beside `index.html` where a
reader cannot tell the project from somebody's afternoon. The directory is
ignored whole; the dump scripts default their `--out` into it and the checkers
fetch `/oracle-dumps/<name>.json`.

🔴 **AND THE FIXTURES ARE IN `web/tools/fixtures/`** - `1qys-crystal.pdb`,
`6mrr-crystal.pdb`, `test.a3m` and the reference AF3 server archive. They are
inputs to the tooling, not repository content, and they were nine PDB files and
two zips deep in the root before.

## Two habits worth keeping

- **Verify against the oracle, not against our own reference.** The side-chain
  bug survived for months because the only checker reaching the diffusion head
  builds its weight dict by hand instead of through the loader, so it passed
  while the shipped pipeline was wrong.
- **When a kernel's shape comes from a device limit, resolve it once and pass it
  down.** Resolving it in two places gave shaders tiling by four under a
  dispatch dividing by eight - half the tokens silently unprocessed, reported by
  the bench as a 30% speedup.

## Where the findings are

Each is a log of measurements, newest material appended: what was tried, what
it cost, and which of them are dead ends nobody should retry. They are long
because the numbers are the point - a claim here without one is a guess.

| doc | what is in it |
|---|---|
| `web/docs/TOOLS-GUIDE.md` | 🔴 **WHICH TOOL ANSWERS WHICH QUESTION** - the curated table that was this file's "The tools, by what they answer" (moved 2026-12-04, unchanged): ~350 questions, the tool for each, and the arms that are traps |
| `web/docs/TRAPS.md` | the traps that repeat, in full - this file keeps one line each (moved 2026-12-04, unchanged) |
| `web/docs/M2-ROUNDS.md` | the A100/M2 rounds one to five and the 160-residue race, as they happened (this file's old M2 section, moved 2026-12-04, unchanged) |
| `web/docs/AF3.md` | the AF3 port's state, costs and dead ends, and the **openbind0 dialect** - the three branches a second set of weights needs, and the caches that mistake one model for the other |
| `web/docs/EF2FAST.md` | the ESMFold2 600M port end to end: the trunk, the diffusion module, ligands and nucleic chains, the certainty estimate that replaces an absent confidence head, the pAE that was measured and withheld, and the compression study that preceded all of it |
| `web/docs/AF2.md` | the multimer and monomer template terms and the three dialects they are, the end-to-end fold gate, the four differential gates, and the alignment prep |
| `web/docs/PERF.md` | this device's ceilings, where the memory goes in each model, what f16 is worth **where**, the pair-scratch and aliasing work, and upstream's optimisations tried here |
| `web/docs/A100.md` | the same kernels on an **A100**: how to get a real WebGPU adapter on Linux/NVIDIA at all, what this repository's M2-measured conclusions do here, and the four that invert |
| `web/docs/FIREFOX.md` | 🔴 **FIREFOX (wgpu, naga): how to run any GPU tool in it, and the two defects that made every model wrong or refused there** - one lane's store to workgroup memory not seen by the rest after a barrier (silent: folds that are not chains), and naga refusing the f16 width bitcasts (loud) - with the probes, the form the kernels were fixed in, every family Firefox against Chrome, and what is open - and **Linux**: the reader had no WebGPU and folded in WebGL2, where NVIDIA's OpenGL compiler reassociated the attention mask (the last section) |
| `web/docs/DAWN.md` | folding in a PROCESS over Dawn instead of a headless Chrome: tried on the `dawn` branch, measured, and **not taken** - what it ports is one protein chain, and a DNA chain came back as a peptide. Also the three findings worth keeping from it: `webgpu@0.6.0`'s f16 aborting the sampler, the 65536 ns `timestamp_quantization` grid that flattened every small kernel's measurement, and a 300 ms poll starving a weight download on two CPUs |
| `docs/WEB.md` | the page: mobile layout, the template source menu, the download dial, the archive round trip, and the viewer |
| `web/docs/OPENDDE.md` | the OpenDDE port, and the place to START on it: two token spaces, its own confidence head, the gates it must hold, and what is open |
| `web/docs/HOSTING.md` | the weights are on Hugging Face, not Pages: how a bundle names its remote, and why a bundle wants more shards than connections |
| `docs/TOOLS.md` | **every tool in the repository, with the first line of its own header** - generated by `web/tools/index-tools.py`, gated by `npm run test:tools`. The table above is the curated view; this is the census |
| `web/docs/DEVELOPING.md` | the older orientation notes |
| `docs/RUNNING.md` | the USER-facing half: running the site from a checkout, the Linux/NVIDIA flags, and using the kernels as a library. README.md points at it; it was the one document this index did not list |
| `metal/dev/METAL.md` | 🔴 **THE APPLE-NATIVE PORT: `cuda/`'s three ports WRITTEN FOR METAL, no translation** - `metal/core` (device, memory by GPU address, the simdgroup-matrix GEMM and flash attention, bundles and af3-any-model blobs decoded on the device through cuda/cpp/featurise's weight walks) and each port flat in `metal/<port>/`; their gates (`metal/<port>/gate.py`: AF3's seven models and every special case, AF2, ESMFold2 - all at the translated port's baselines, which it replaced on 2026-10-09), the macOS wheel (`python/build_wheel_macos.sh`: `pip install localfold` on Apple silicon), the speed arms that won and lost, and the traps - simdgroup arrays that spill unless unrolled, no integer divider, a blob's unaligned floats, 32 KB of threadgroup memory |
| `web/docs/PARITY.md` | 🔴 **NINETEEN OF TWENTY-ONE AF3 CHECKERS DO NOT RUN ON THIS BOX** - they 404 on a bundle or a dump rather than compare anything, so a suite run reads as twenty-one things that did not object. Also the reference's level matrix (L0-L6), the two ideas worth copying from it, and the eighteen models it runs against this port's four |
| `web/docs/ESMFOLD2_PTM.md` | 🔴 **TWO BUGS, NOT ONE, AND THE VENDOR HAS NEITHER.** Same job on one checkpoint: the `esm` package places a phosphoserine at **1.002** and a glycerol at **0.986**; af3-any-model's `esmfold2_lm600m` reads **1.446 and 1.346**; this port **2.349 and 0.958**. All against the same 171-bond control at ~1.00. 🔴 **BOTH FIXED NOW, AND NOT BY THE SAME FIX** - sokrypton's side took three (`7df8d97`: a ref-pos table that rewrote the six atoms a SER has and left the phosphate on its CCD frame; an unsymmetrised bond matrix that half-bonded the glycerol; the restype) and reads **0.991 / 0.991**; this port had only the restype - conformer already exact, already symmetrised, glycerol always correct - and reads **0.994**. 🔴 **THE CAUSE HERE: AN ATOMISED RESIDUE IS UNKNOWN, NOT ITS PARENT.** AF3 gives its atom tokens the PARENT restype, so a phosphoserine's ten all said SER; the vendor's atomised branch is `res_type=PROTEIN_UNK_RES_TYPE, input_id=DNA_RNA_LIGAND_INPUT_ID` - **22 and 24**. 🔴 AND 24 IS NOT WHAT THE RESTYPE TABLE GIVES: `AATYPE_TO_ESM_ID` maps unknown to `<unk>` (3) deliberately, because an `X` in a SEQUENCE is a residue nobody identified, where an atomised residue is a row of ATOMS and the tower sees a ligand's token. Two unknowns, two ids, so it is not one lookup. Gated in `web/test/esmfold2-lm-mask.test.js`, watched failing. 🔴 **AND NOT THE STEP COUNT, SWEPT RATHER THAN ARGUED**: the checkpoint's default is `inference_num_steps: 15`, and below that the vendor breaks EVERYTHING (at 11 its CONTROL is 2.155) while from 15 up it is flat - 1.003 / 1.002 / 1.000 at 15 / 64 / 138. Matched at **138** both sides are converged and the controls agree to 0.002 (1.001 against 0.999) while the SEP differs **2.35x**; on this port more steps make it WORSE (1.399 → 1.883 → 2.279) where the vendor's is flat. 🔴 AND OUR 11 STEPS IS NOT THE VENDOR'S 11 - at 11 its control is 2.155 and ours 0.994, so `actualSteps` is not a like-for-like count. Not the quantisation (int8 1.548 / fp32 1.542), not one sample (five at 1.47-1.83). Carries what is excluded here - conformer exact, one `refSpaceUid`, bonds present and consumed, `molType` PROTEIN and CORRECT against the vendor's own 67-token layout - and the two traps it cost: a near-miss 1.101 from atom names that kept a leaving atom, and a sorted-distance match that is not a shape match |
| `web/docs/BOLTZ2_PTM.md` | 🔴 **A BRIEF FOR THE af3-any-model SIDE, NOT A FINDING OF OURS** - its `boltz2` inflates a modified residue 2.7x where GENUINE Boltz-2 2.2.1 is 0.986-1.011 and its own AlphaFold 3 is 0.988. The reproduction for all three references, what is already excluded, where to look (`tokenBondsTypeEmbed`, the second bond-order plane only boltz2 reads), the discriminator that halves the search (does a plain LIGAND break too, or only an atomised residue inside a chain?), and the atom-pairing trap that nearly produced the opposite answer. A copy lives at `~/BOLTZ2_PTM.md` on the A10 |
| `web/docs/SMILES.md` | 🔴 **FOLDING A LIGAND NOBODY HAS A CODE FOR** - the SMILES parser, the distance-geometry conformer and the device kernel, held to real RDKit; the nine defects that each produced a plausible molecule; why `@rdkit/rdkit` was measured and declined (2D only, and 70x the size); and the batch crossover at which the GPU starts paying |
| `web/docs/M5-HANDOFF.md` | 🔴 **FOR THE AGENT ON AN APPLE M5**: the Metal port was tuned on one M2; what to re-check (the gates, the GEMM/attention/LayerNorm arms, the WebGPU Apple prior), the M2's numbers to compare against, and the main work - the GEMMs and attention on the M5's matrix units through Metal 4's tensor operations, chosen at run time so the macOS 13 floor stays. Its rules: never push, never accept AlphaFold 3's terms |
| `web/docs/M2-HANDOFF.md` | 🔴 **ROUND SIX FOR THE M2**: what branch `opus-55-opt` changed, which of it is a default on every device, the knob that is each change's control arm, and the questions only an Apple part can answer (the f16 arms, unified-memory thresholds, occupancy choices on ~10 cores, the cold run on Apple's compiler) |
| `web/docs/M5-TO-M2.md` | 🔴 **THE M5'S PASS, FOR THE M2 TO CHECK** (`976a298d..bed4fb7d`, 2026-10-21..23): where an M2 can disagree with the M5 (static registers, no tensor units, one `metal-3` WebGPU prior for both), the gates to run, the A/B suspects with their commands, and what the later fixes changed - the gated residual in float, AF2's merged OPM projection only to 128 rows, no row-grouped epilogue at 128 rows. Section 6 (round two, 2026-10-24): the M5's answer to web/docs/M2-TO-M5.md and the M2's next asks - record `metal/bench/gate.py` (the GEMM speed gate a chip) and AF2's `6mrr-x12-monomer` |
| `web/docs/M2-TO-M5.md` | 🔴 **THE M2'S PASS, FOR THE M5 TO CHECK** (2026-10-24): two `lf_gemm` regressions the M5 could not see - `5646656b`'s store loop 15x on every M2 GEMM, and the extended epilogues losing on every port (off on Apple8 via `gemmExtendedEpilogues()`) - the msa.project tile over WebGPU's 16 KiB floor, the `metal-3` values both chips now agree on, and what only the M5 can answer (its `TENSOR=0` control arm, the M3/M4 boundary, a per-chip speed gate) |
| colabfold-cuda's `dev/pallas-handoff.md` (moved 2026-11-16) | the brief for making ColabFold's Pallas/JAX AF2 kernels (Milot Mirdita's `--use-fast-kernels`) catch up with LocalFold's native CUDA AF2 - where the remaining time goes, worked inside that stack, and the PRs that came of it |
| colabfold-cuda's `dev/cuda-to-metal.md` (moved 2026-11-16) | what the CUDA ports learned that `metal/` may want - shared scratch and the scribble that proves it, the template stage parked and ended in f16, why a blocked triangle cannot rebuild `b` from the pair it writes, the near-limit block reserve, the fit check measured past the line - and the `metal` branch's trunk ideas measured on the A100 and found already in CUDA or under 1% |
| (branch `design`) | BindCraft2 on Metal - an AF2 backward on Metal (the Evoformer and the structure module in reverse mode, 535 differential cases) and its write-up, both on branch `design` and not in this tree, until that project is picked up again |
| `web/docs/BIOEMU2.md` | 🔴 **BIOEMU2 (Microsoft, MIT): ITS OWN TRUNK AND DENOISER, NOT AN AF3 BRANCH** - a PairMixer trunk and a 415M-parameter dual-stream denoiser, held stage by stage to af3-any-model's colab port on CUDA (`cuda/bioemu2`, 1.6e-6..3.6e-6) and WebGPU (`web/webgpu/bioemu2`, the page), and on Metal (`metal/bioemu2`, `--job` and the worker, edm / edm_gd / edm_fk; edm_fkc refused) to WebGPU on the SAME int5 bundle (trunk ~1e-7, denoiser ~4e-5: the quantisation cancels, and WebGPU's own two arms are 1e-3 apart, so that is the band a bug is not); its featuriser, graph, physicality report, steering tables, potentials and steered samplers in `web/shared/bioemu2/` (and the first three natively, byte for byte); what is still open (steering on a backend, the worker path, edm_fkc's denoiser backward); and the traps - TF32 einsums in the JAX oracle, steered samplers that are chaotic in the reference itself, a contact that must name a token's centre atom |
| `web/docs/HANDOFF.md` | the pLDDT-from-distogram attempt whose code was deleted, kept so the next attempt does not repeat it |
| `docs/REPOS.md` | 🔴 **THE SEVEN REPOSITORIES AND HOW THEY CONNECT** - LocalFold, colabfold-web (`web/`, the browser code), colabfold-cuda (`cuda/`), colabfold-metal (`metal/`), colabfold-cpp (`cpp/` inside each port, one pin for both), colabfold-jax (a reference, never imported) and rfd4-proteina-webgpu (the design page, which vendors a pinned pre-split LocalFold commit and hosts the RFD4-Proteina weights the native ports fetch); also ColabFold, its AlphaFold fork, the three mirditalab kernel packages, py2Dmol (the vendored viewer) and AlphaFold2 WebGPU, which LocalFold forked from: what each is, the submodule and generated-table wiring, the checks that cross a boundary, and the order of operations for a change that crosses repositories |
| `docs/COLABFOLD-WEB-PLAN.md` | 🔴 **THE SPLIT, IN PROGRESS (2026-12-10)**: the browser code moved into colabfold-web, mounted here at `web/` like cuda/ and metal/, the page folder renamed `app/`; still to come, RFD4-Proteina's browser code moved in from rfd4-proteina-webgpu, which then takes the same submodule. What moved, what LocalFold keeps, how history was kept, the pin discipline, the costs, the decisions and the order of work |
| `web/docs/ARCHITECTURE.md` | 🔴 **WHAT A NEW MODEL COSTS, AND WHY `src/` WANTS REORGANISING** - the user's standing ask, with the evidence from one port of two models: a convention is up to ELEVEN edit sites, weight ORDER is written three times, the pack/offset loop five, and three of this port's six defects were the same shape of bug in two of those places. Read it before proposing a shape, and read its last section - the five things a tidy-up would naturally break, each of which was paid for |
