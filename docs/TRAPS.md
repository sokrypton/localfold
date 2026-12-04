# The traps that repeat

Each one cost time more than once. CLAUDE.md keeps one line each; this is the full account with the measurements,
moved here unchanged from CLAUDE.md on 2026-12-04.

## The traps that repeat

🔴 **FIREFOX IS ANOTHER COMPILER, AND NOTHING RAN THROUGH IT UNTIL A READER'S FOLDS CAME OUT DISTORTED (issue #10).**
`LOCALFOLD_GPU_FIREFOX=1 node tools/gpu-chrome.mjs tools/gpu/<module>.js` runs any GPU tool in Firefox (wgpu and
naga, no subgroups). Two rules it cost: **never let ONE lane store what the rest of the workgroup reads after a
barrier** - `if (lane == 0u) { reduce[0] = ...; } workgroupBarrier(); let x = reduce[0];` gives the other lanes
the value from before the store in Firefox on Apple silicon, silently (every AF3-lineage fold, ESMFold2 and
AlphaFold 2 were NaN or not a chain) - have every lane fold the last partials itself; and **a bitcast that
changes the element count across f16 is refused by naga**, rewritten for it in `webgpu/runtime/wgsl-compat.js`.
`tools/gpu/probe-barrier-visibility.js` and `probe-wgsl-support.js` are the reproductions. See docs/FIREFOX.md.

🔴 **AND ON LINUX THE SAME REPORT WAS NOT WebGPU AT ALL: A LINUX BROWSER'S WebGL2 IS THE DESKTOP OpenGL COMPILER,
WHICH NO GATE RAN.** Firefox for Linux has no `navigator.gpu` and this harness puts Chrome's WebGL on Vulkan, so
`webgl/` had only ever met ANGLE's Vulkan and Metal. NVIDIA's GLSL compiler reassociates
`score + 1e9 * (mask - 1.0)` into `(score + 1e9 * mask) - 1e9` - every live logit rounded to a multiple of 64, a
fold that is not a chain at pLDDT 72, no error. A mask constant is SELECTED now, never summed
(`test/webgl-mask-select.test.js`). `LOCALFOLD_GPU_ANGLE=gl-egl` with
`__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json` runs any WebGL2 tool on that driver,
and `--no-webgpu` runs one in a browser with no WebGPU. docs/FIREFOX.md, "Linux".
🔴 **AND IT WAS 4x SLOWER FOR THREE REASONS THAT ARE NOT ARITHMETIC** (AF3 warm fold 5.2 s -> 1.6, Chrome 1.33): its
`adapter.info` is blank, so no prior matched (`identityOfUnnamedAdapter`); it reports finished GPU work on a 100 ms
tick unless something is submitted (`webgpu/runtime/completion-pump.js`; `probe-readback-latency.js`); and every loop
iteration costs 2.5-3.5x (`withUnrolledLoops`, short constant-count loops only; `probe-loop-cost.js`). 🔴 **AND A
WORKGROUP ARRAY OVER 8 KiB COSTS EVERY WORKGROUP ~3 ns A BYTE THERE** (`probe-workgroup-init.js`: 2048 floats 0.98 ms,
2052 floats 36) - ESMFold2's trunk 1.6x and OpenDDE 2.5x until `withSmallWorkgroupArrays` cut such arrays up. Its pass
timestamps cannot separate two kernels, so the Apple startup race is skipped there - with it a fold changed from
load to load. **A kernel compiled anywhere but the pipeline cache goes through `compilerText`.**

🔴 **A RESIDENT SERVER IS NOT A FRESH PROCESS, AND EVERY cuda/*/gate.py FOLDS IN A FRESH PROCESS.** Three bugs of one
class in a week, all invisible to per-process gates: AF2 holding an emitted LayerNorm in a SHARED scratch slot across
the pair stack (argon-ptx), BioEmu2 recognising its cached step conditioning by the buffer's ADDRESS (bed641ad: the
next job is recomputed into the same address), and "All 5"'s first job (191197b3). Never key a cross-job cache on an
address; forget it at the start of a job. `npm run test:native` folds a job AGAIN on a warm server after other jobs
(AF3, AF2, ESMFold2, BioEmu2) and requires the same structure - add such a case with any new resident state.

🔴 **INLINE PTX IS AN ARCHITECTURE CLAIM, AND THIS MACHINE ONLY EVER COMPILES sm_80.** argon-ptx's conversion helpers
(`cvt.rn.f16x2.f32`, `max.f16x2`: sm_80 instructions) broke the T4 build of every port while every gate here passed.
Guard each instruction by `__CUDA_ARCH__` with a fallback, and run `npm run test:t4-build`.

🔴 **A HAND KERNEL'S WIN IS ONE CARD'S.** argon-ptx's tensor-core GEMM beat cuBLASLt on the A10 it was tuned on and lost
to it on this A100 (51-55% of the tensor pipe against 75-78%). A/B a hand kernel against the library on each card it
will run on, and keep the library where it wins (cuda/af2/README.md, "What hand-written PTX taught").


🔴 **AND COLAB COMPILES THE NATIVE PORTS WITH CUDA 13; THIS BOX HAS 12.2.** A construct one accepts the other can
misread without a word: an `else` followed directly by `#pragma unroll` compiled cleanly here and, built on a Colab
T4, made an ablation arm read 6.8x faster than the kernel - past the T4's peak - until it was braced (cuda/af3's
README, the T4 research). Brace every `if constexpr`/`else` body that a pragma opens, compile for sm_75 here before
a T4 round, and treat a number past the hardware's peak as a broken measurement, never a discovery. 🔴 **AND IT
BREAKS THE OTHER WAY TOO**: a braceless `if constexpr (WQ == 1)` over a `for` in `gridOutK` was compiled by THIS box's
12.2 as though the NEXT loop were inside it as well, so the T4 path rehearsed here (`LOCALFOLD_EMULATE_CC=75`) never
loaded its input tile and the confidence head's pTM came out NaN - while CUDA 13 on the T4 was exact. A printf in the
loop made it go away, which is the tell of a miscompile rather than a race.

🔴 **AND `gh` TALKS TO THE OTHER PORT BY DEFAULT, WHICH LOOKS LIKE A QUIET
DEPLOY HISTORY.** This checkout has two remotes - `origin` is
sokrypton/localfold and `upstream` is martin-steinegger/alphafold2-webgpu, which
21 commits here compare against - and with more than one remote `gh` picks for
itself. It picked UPSTREAM: `gh run list` returned that port's runs, with that
port's commit titles, and the newest was a day old, which read as "nothing
deployed today" while four deploys had in fact succeeded. Nothing errors; the
answer is just about a different repository.

```
gh repo set-default sokrypton/localfold     # once per checkout
```

It writes `remote.origin.gh-resolved` into `.git/config`, which is NOT committed,
so every machine does it once - and until it is done, pass `-R
sokrypton/localfold` explicitly. Check with `gh repo view --json nameWithOwner`
before believing anything `gh` says about this repository.

🔴 **AND PUSHING TO `main` IS THE DEPLOY; `tools/deploy.py` IS THE VERIFY.**
The "Deploy WebGPU demo" workflow runs on PUSH, so every commit that reaches
`main` publishes itself within a couple of minutes. `deploy.py` dispatches the
workflow AGAIN and then polls `build.json` until the commit it pushed is the one
being served - which is why a run it starts shows up twice, once for the push
and once for the dispatch. Its value is the POLL: it is how "live" becomes a
fact rather than an impression. But a push that nobody followed with the script
is deployed all the same, and asking `deploy.py --verify` is the way to find out.

🔴 **SO USE `python3 tools/serve.py` AND NOT `python3 -m http.server`.** It
sends `Cache-Control: no-store` on everything a developer edits and a year's
`max-age` on the weight shards, which are the one thing that must still cache -
a bundle is 346 MiB and re-downloading it per reload is the opposite problem.
The rest of this entry is what happens without it, and it cost three separate
sessions before the server existed.

🔴 **A PLAIN RELOAD SERVES CACHED ES MODULES, AND THAT LOOKS EXACTLY LIKE A
BROKEN FEATURE.** `python3 -m http.server` sends no cache headers, so Chrome
caches `web/app.js`, `webgpu/af3/fold.js` and every other module heuristically -
and `location.reload()` does not refetch them. A change lands, the page is
reloaded, nothing happens, and the code looks wrong. Ask the page what it
actually loaded rather than what is on disk:

```js
(await import('/webgpu/af3/fold.js')).foldBatch.toString().includes('recycle-done')
```

against `fetch('/webgpu/af3/fold.js?v=' + Date.now())`. If they disagree, it is the
cache. ⌘⇧R clears it. `tools/fold-in-page.py` never sees this because it
launches a fresh Chrome profile, which is why it can pass while the browser in
front of you does not.

🔴 **AND THE STANDING RACE GATE NO LONGER FITS THE DEFAULT TIMEOUT ON AN M2.**
`gpu-chrome.mjs` gives a module 600 s and reports "timed out after 600000 ms",
which reads exactly like a hang. `bench-af2-warm.js` at its default
825/512/1024 now takes **770 s** there - 291 cold and 238/241 warm - because
`cd366b6` made its alignment generator produce DISTINCT rows: the shape used to
collapse to twelve sequences under deduplication and is now a genuine 1536-row
one, about 1.45x the work. Raise the budget rather than doubting the fold:

```
LOCALFOLD_GPU_TIMEOUT_MS=2400000 node tools/gpu-chrome.mjs tools/gpu/bench-af2-warm.js
```

It passes there - deterministic, checksum **-123086553** on an M2 against the
A100's -121844157, which is the usual cross-machine difference and not a
disagreement. The A100 is fast enough that the default still fits.

🔴 **AND `node tools/gpu-chrome.mjs` SOMETIMES DOES NOT EXIT.** The results file
is complete and correct and the node process sits there with a headless Chrome
still running, which in a `for` loop stalls every arm behind it. `pkill -9 -f
"gpu-chrome-"` matches the temporary profile directory and nothing else - not
the browser you are using. A batch of checkers should carry one between arms.

🔴 **AND A `pkill -f` PATTERN MATCHES EVERY PROCESS THAT MERELY MENTIONS
IT, INCLUDING THE SHELL ABOUT TO READ THE RESULT.** Exit 144 with no output,
four times now. The newest direction is the one that is not obvious: a gate
whose own code runs `pkill -f <pattern>` will kill the shell that started it if
that shell's COMMAND LINE contains the pattern - which it does whenever the
patch that writes the pattern and the run that exercises it are sent as one
command. **Run a gate that greps for a string from a shell that does not name
it.** The same rule is why `pgrep -f localfold-pending-runtime` returned this
session's own bash.

🔴 **AND A KILL PATTERN NAMING A BINARY IS A macOS PATTERN.** Two standing
gates killed their runtime with `pkill -f "Google Chrome.*<profile>"`, which on
Linux - where the binary is `google-chrome` or `chromium` - matches NOTHING, so
the browser lived and both gates failed saying the PAGE had not noticed it die.
The page had nothing to notice. `test:pending` and `test:bridge` were red on this
box for that reason alone, on `main`, with the badge logic correct throughout.
What separates a browser from the broker on both platforms is the FLAG, not the
name: cdp.launch gives the browser `--user-data-dir=<profile>` where the broker
takes `--profile <path>`, so the `=` is the discriminator. A kill that cannot
kill is a gate asserting against its own missing instrument.

🔴 **AND THE PAGE AND THE CLI BUILT THE BATCH BY HAND, EACH DROPPING SOMETHING
THE OTHER PASSED.** `web/af3-model.js` and `tools/gpu/fold.js` both called
`af3MsaFromA3m` and then `featuriseProtein`, and the CLI passed no
`profileMsa` (profiling the 127 CROPPED rows where the page profiles all 8076 -
a different feature, and it feeds `target_feat` too) and no seeded row choice
(taking the alignment's prefix where the page takes a seeded subset). So every
`--a3m` gate here was measuring a fold the site does not run, and the one bug
only the page had could not be reproduced by the tool written to reproduce the
page. **Both call `af3BatchFromA3m` in shared/af3/featurise/batch.js now.** `--prefix-rows`
is the control arm for a baseline recorded before this.

🔴 **AND THE PAGE RAN 48 OF BOLTZ2'S 64 TRUNK BLOCKS FOR A DAY, WHICH READS AS
"THE MSA IS NOT REACHING THE MODEL".** `trunkWeights(store, 48, 4)` with both
depths typed in is right for four of the five AF3-lineage families; boltz2's
trunk pairformer is **64**. A stack is one stacked tensor, so asking for 48 of
64 loads the first 48 slices, runs them, and returns a trunk that never
finished - no error, no wrong shape, a plausible structure. Page pLDDT **72.1
with no MSA, 72.4 with 128 rows, 96.1 after the fix**, which is the CLI's number
on the identical batch. `trunkWeights` RAISES on a disagreeing count now
(`{ allowPrefix: true }` for a bench that means it) and
`test/trunk-depth-from-bundle.test.js` gates that no fold path passes a literal.
See docs/AF3.md. **A constant that is right for the model you developed against
is a silent wrong answer for the next one** - the dialect system takes a second
checkpoint's CONVENTIONS off its weights, and its DEPTHS were still coming off
AlphaFold 3's.

🔴 **AND A BUNDLE THE CLI LIKES CAN BE ONE THE PAGE CANNOT LOAD.** The command
tools read the `manifest.json` sitting next to the shards; the PAGE reads the
manifest baked into `shared/bundles/manifests/<family>.js`, which is pinned to a
commit. A bundle downloaded from a different export satisfies the first and not
the second: `model-opendde-int5/` here was a 32-shard export against a registry
that pins 12, so every `fold-opendde.js` gate passed and
`fold-in-page.py --model opendde` died at "weights-08.int5.bin has an invalid
byte length" at 122/472 MiB, having never reached a fold. Check a bundle against
the MODULE, not against the JSON beside it.

🔴 **AND EVERY ONE OF THOSE KILLS LEAVES ITS PROFILE DIRECTORY BEHIND.** The
harness cleans up `/tmp/gpu-chrome-<pid>-<stamp>` when it exits normally and
cannot when it is killed, so a session that runs hundreds of arms leaves
hundreds of directories at 15-500 MB each. Measured on this box: **2217 of them,
34 GB**, on a machine whose disk is the binding constraint and had 2.2 GB free
by the time anything noticed. Sweep them when a batch is over:

```
find /tmp -maxdepth 1 -name 'gpu-chrome-*' -type d -mmin +5 -print0 | xargs -0 -r rm -rf
```

`-mmin +5` is what keeps it from deleting a profile a running browser is still
using.

🔴 **AND `-mmin +5` IS NOT ENOUGH WHILE A BATCH IS RUNNING.** A gate that takes
longer than five minutes - `test:portable` and `test:spec-floor` both fold six
models and take twenty - has a profile OLDER than five minutes and still open,
so this sweep kills it. It looks like the gate hanging: no error, no output past
whichever model was mid-fold, and nothing left running. Sweep BETWEEN batches,
never during one.

🔴 **AND A CHECKSUM DOES NOT TRAVEL BETWEEN MACHINES, SO NEVER HAND ONE ACROSS
AS A BAR.** The A100 folded `fold-af2.js` at **-1287025** and the M2 at
**-1282976**, over the same code and the same input, because the two resolve
different attention kernels - `attention:flash-matrix-32-...-4x32` here and
`attention:flash-registers-32-chunk16` there, the M2 offering `8x8x8` units and
nothing else against a kernel that declares `<f16, 16, 16>`. Both folds are
correct.

🔴 **AND BOTH OF THOSE ARE THE int8 BASE'S. AlphaFold 2's TWO BUNDLES ARE int5
FROM 2026-09-18** - asymmetric group 32 through tools/quantize_af3.py, 73 and 74
MiB against 98 each - so this A100 now folds the monomer at **-1309830** (pLDDT
62.924) and the 30,29 multimer at **-393805**. Every AF2 checksum written down
before that date is the old base's and is not a bar for anything today. The
switch is free where it was measured: the single-sequence 59-mer 62.924 against
62.646, 5CAJ with 7907 rows 1.859 A / 95.790 against 1.864 / 95.848, and
barnase-barstar with a paired alignment ipTM **0.9208 against 0.9254**. See
docs/AF2.md.

This file already said so, buried in the race section - "these are M2 checksums
and are NOT comparable with the A100's" - and a checklist written for the M2
still told them "the checksum they must not move is -1287025", which on their
first run would have read as a failure. **An arm is compared against the same
box's other arm.** What travels is the COUNT of distinct structures, the
relative residual, and whether two arms on one machine agree - never the value.

🔴 **AND `meanPlddt` IS NOT A BIT-EXACTNESS GATE, however many digits it
prints.** A night of kernel work reported it identical to SIXTEEN DIGITS -
84.20887255253277 - on every arm, including one that moves thirty-three atoms.
It is a PREDICTED confidence averaged over every atom in the structure, and it
is flat well past the digits a small coordinate change reaches. Measured at 68
tokens, 200 steps, with `tools/diff-fold-coords.py`:

| arm | max \|dx\| | atoms identical |
|---|---:|---:|
| a token tile, which reorders nothing | 0.000000 A | 574/574 |
| hoisting the conditioning projections | 0.000000 A | 574/574 |
| `attnSplits` 1 -> 4, which regroups a sum | 0.001000 A | **541/574** |

So "pLDDT unchanged" means "not obviously broken", never "bit-exact". For that,
compare coordinates, or take relRMS on the raw tensor with
`tools/gpu/bench-difftx-splits.js`.

🔴 **AND A SHADER THAT INDEXES FROM `.x` ALONE, UNDER A GRID THAT FOLDS, STOPS
DEAD AND SAYS NOTHING.** `execution.linearGrid` and `rowGrid` fold into y past
32768 workgroups; a kernel whose `fn main` reads `id.x` and never `id.y` then
recomputes the FIRST `32768 * 64` elements once per y row and never writes its
own. AF2's global column attention did this, so past 2,097,152 elements the
extra alignment's keys and values were never written and the kernel attended
over recycled scratch. It cost every fold above ~500 residues its entire
structure - an 825-residue chain collapsed into a ball two angstroms across,
consecutive CA 0.06 A apart - **while pLDDT ROSE to 69.31 and pTM to 0.9672**.
`execution.dispatch` throws above 65535 workgroups, so the only silent
combination is a folding caller with a shader that ignores y. The audit is one
grep and it is in docs/AF2.md.

🔴 **AND AN ALLOW-LIST OF OPTIONS IS A LIST THAT GOES STALE.** Twice now, at the
same seam in two files. `predictA3m` hand-copied five named options through to
`predict`; when `pairHost` was added for the distogram overlay the list dropped
it, so `web/app.js` asked for the host pair representation, got `undefined`, and
**the contact overlay silently vanished from the shipped page** - while the one
probe that scores that head had been broken by the same commit in the same way.
`webgpu/af2/multimer/model.js` had already been through this (it dropped the whole
multimer regime and ran multimer weights on the monomer graph) and forwards the
whole object. Forward the object.

🔴 **AND THE FOLD GATE HAD THE EVIDENCE AND NEVER LOOKED AT IT.** `fold-af2.js`
had printed `caca` since it was written and nothing asserted on it, so the
collapse passed as "the same fold" for a whole campaign of kernel work. It
asserts now, and so do the other three: `fold.js`, `fold-opendde.js` and
`fold-esmfold2.js` all computed the same distance under comments saying it was
the check that mattered, and all three reported it and moved on. One rule, in
`tools/gpu/chain-geometry.js`, gated by `test/chain-geometry.test.js` because
three of the four tools need weights that are not on every box. **A number a
tool prints is not a gate until something fails on it.**

🔴 **AND A GATE THAT CANNOT FAIL IS NOT A GATE, SO MAKE IT FAIL ONCE.** The
wiring here has a silent failure mode of its own: the verdict skips a fold with
no alpha carbons, so a field name typo hands it `undefined`, `Number.isFinite`
says no, and every fold "passes" as a ligand. The way to know is to narrow the
band, watch the gate throw on a healthy fold, and put the band back.

🔴 **AND A DIFFERENTIAL GATE IS ONLY DIFFERENTIAL IN WHAT YOU ACTUALLY VARIED.**
Comparing the conditioning hoist on against off ALSO flips `normKSplits`,
because the shader factory forces it to 1 when the projection is batched. The
naive comparison reads 538/574 and looks like the hoist is inexact; pinning
`--norm-splits=1` on both sides gives 574/574. Two knobs moved, one conclusion
drawn, and it was the wrong one until the second knob was held.

🔴 **A RUNTIME LOOP BOUND IN A HOT WGSL LOOP COSTS 4.3x, AND IT LOOKS LIKE
NOTHING.** `opm.project-output`'s inner loop is one workgroup read, one global
read and one multiply-add. Written with a constant trip count it is 26.2 ms at
825 residues; written as `for (var t = 0u; t < available; t += 1u)` where
`available = min(CHUNK, CELLS - cell0)` - the same arithmetic, in the same
order, over the same cells - it is **113 ms**. The compiler cannot unroll a
count it cannot see, and in a three-instruction body the loop overhead is half
the kernel. Chunk loops here are GENERATED, one block per chunk with its exact
count typed in, for exactly this reason.

The failure mode is that the two are indistinguishable in review, and the
tempting conclusion is "chunking is slow" - which was measured and is the
opposite of true: at a constant bound, chunking HELPS.

🔴 **AND A DYNAMIC VECTOR INDEX IN A HOT WGSL LOOP COSTS 4x, FOR THE SAME
REASON.** `unpack2x16float(word)[at & 1u]` subscripts a vec2 by a value the
compiler cannot fold, so WGSL puts the pair in addressable memory instead of a
register: `opm.project-output` went 26.2 ms to **103.2**, four times worse than
the f32 it was meant to beat. Hoisting the choice out of the loop -
`let odd = (z & 1u) == 1u;` once, then `select(word.x, word.y, odd)` - takes it
back to 27.8. Index a vector by a constant or select on a hoisted condition;
never subscript one by a loop variable.

🔴 **AND THE MATRIX UNITS PAY ONLY WHERE K DIVIDES BY FOUR - FOR A PLAIN GEMM.**
docs/A100.md's rule was "the operand is materialised, the problem is past a
billion multiply-accumulates, and K is deep". A fourth condition for a GEMM: the
win is almost all in `vectorStaging`, and a vec4 operand read needs the INNER
extent divisible by four. The outer product mean's K is the alignment depth
(512) and it went 2.25x; the triangle multiplication's K is the protein's
LENGTH, and at 825 it went 0.95x. Check `inner % 4` before writing the kernel.

🔴 **AND `inner % 4` IS A CONSTRAINT ON ONE OPERAND, NOT A VERDICT ON A
KERNEL.** AF3's triangle contraction transposes exactly one of its two operands
- the right one going out, the left one coming in - and the transposed one
cannot be vec4-read because its four consecutive elements are `columns` apart.
Turning vector staging off for BOTH, which is what "the inner extent is the
protein's length" seems to imply, makes the kernel a wash: 64.24 ms against the
vector kernel's 63.94. Vectorising the operand that CAN be takes it to 47.82.
`vectorStaging` is per operand for exactly this.

🔴 **BUT DO NOT CARRY THAT RULE TO A KERNEL THAT IS NOT A PLAIN GEMM.** It was
used to rule out a subgroup-matrix flash attention on the grounds that
`head_dim` is 32 - and that inference was wrong. A GEMM at K = 32 amortises its
panel over two k steps; a flash attention stages the query tile ONCE and reuses
it across the whole key sequence. The reuse is in the loop, not in K.
alphafold2-webgpu measures its matrix flash kernel at 1.66x-1.84x the register
one; `webgpu/kernels/attention-matrix.js` now measures 1.69x here. **Measure a
kernel in the stack it runs in, never as a standalone dispatch** - which is this
file's own rule, two sections down, and it was not followed.

🔴 **AND A LATENCY-BOUND KERNEL'S TILE IS CHOSEN BY WORKGROUP BYTES A LANE, NOT
BY WHAT IT AMORTISES.** The matrix flash attention's first geometry was 1.26x
slower than the kernel it replaced, and the obvious repair - a bigger key tile,
to spread the barriers and the per-tile output rescale over more keys - made it
worse in exact proportion to the shared memory it took:

| tile | bytes a lane | block ms |
|---|---:|---:|
| 4x32 | 242 | 324.6 |
| 2x32 | 276 | 341.0 |
| 2x64 | 438 | 441.1 |
| 2x128 | 762 | 568.8 |

Occupancy is capped by shared memory, so **every fixed cost such a kernel is
built to amortise is worth less than the bytes it takes to amortise it**. What
paid was moving three arrays into registers - the running output, the row
statistics (two lanes share a row and the pair is adjacent, so
`subgroupShuffleXor(v, 1u)` replaces an array AND two barriers), and the logits
the two softmax passes were handing each other through memory.

🔴 **BUT THAT RULE IS A PROPERTY OF AN OCCUPANCY-STARVED KERNEL, NOT OF THE
UNITS.** The same flash attention on AF3's `grid.attend` does not rank by bytes
a lane at all - at 512 tokens the winner is the tile that takes the MOST of them
(4x32, 169 bytes a lane, 148.6 ms) and the two cheapest are the two slowest
(6x16 at 130 bytes, 166.1; 4x16 at 136, 162.4). A pairformer pass launches
`n * heads` workgroups a block, 16,384 of them at 512 tokens over eight, so the
device is full at any of these tiles and what is left to win is the fixed cost a
bigger tile amortises - the opposite trade. **Count the workgroups before
deciding which of the two rules applies.** docs/A100.md has both.

🔴 **AND THE TILE'S OPTIMUM MOVES WHEN THE REST OF THE KERNEL DOES.** Three
hoists out of the per-key work - a bias index costing two integer multiplies a
key for a base constant across the whole loop, a bounds check true on every tile
but the last, and a per-key mask being read once per query ROW - were worth
10-14%, and they moved the best geometry from 6x16 to 4x32, with each 5-6% worse
at the other's optimum. **Re-sweep the tile after every change to the body**,
and never adopt one from another port.

