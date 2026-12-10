# Helico and MarinFold in the browser: the handoff (2026-12-10)

Written on a GH200 (aarch64): no Chrome, no Vulkan GPU, no WebGL. This branch (`helico`) was built here as far as a
machine without a browser allows; this file says exactly how far, and what the first box with Chrome and a GPU runs.
**Do not merge into `main` before the "Run first" list below passes there.**

## What it is

- **Helico** (Open-Athena/helico, Apache-2.0): Protenix v1 trained with no alignment, conditioned instead on a
  three-state residue contact map (unknown / no contact / contact). A family of the AF3 lineage here (`helico` dialect:
  protenix2 plus `msaFree`, `ccdIdealConformers`), at stage-by-stage parity with Helico's PyTorch modules through
  colabfold-cuda (1e-7 to 9.6e-7, colabfold-cuda#7).
- **MarinFold** (Open-Athena/MarinFold, Apache-2.0): a 1.47 B Qwen3 decoder that writes a residue contact map from the
  sequence alone. Its pairwise readout (one prefill, one batched step of L rows, averaged over 8 prompts) gives the
  contacts Helico folds from. A natural protein from its sequence alone folds to nothing (8HXS 13 A, pLDDT ~35); from
  MarinFold's top-L it folds (2.5-2.7 A, pLDDT 84).

The page: Helico in the model select; a Contacts dropdown, **MarinFold (predicted)** by default or **Custom file**
(cf-mfold's contacts.json or `i j [present|absent]` text) with a Top-N box. With MarinFold the contact map is drawn
LIVE as its rows are computed (`#marinfoldPanel`), then its top-L pairs go to Helico exactly as a file would, and the
archive keeps `marinfold_contacts.json`.

## Status by part

| part | where | verified here |
|---|---|---|
| dialect, featuriser, contact map, refusals | `shared/af3/`, commits 2e80bf79 | byte for byte with colabfold-cpp's featuriser by entry (check-native-featuriser.py helico cases) |
| Helico bundle, loaders | `tools/export_af3_model.py`, `shared/af3/weights/`, afb0076f | the weights these loaders read fold in cf-af3 to the native walk's pLDDT/pTM to the digit; int5 bundle (265 MB) within seed noise of f32 |
| Helico WebGPU kernels | `webgpu/af3/`, 14bd0137 | **RUN on wgpu-native over lavapipe** (not Dawn), against cf-af3 on the same f32 bundle: trunk single 1.1e-4, pair 2.1e-3 to 2.7e-3 relRMS (6MRR, 5CAJ with and without contacts); 5CAJ-A **91.1 / pTM 0.936 with contacts, 25.5 without** (native 91.11 / 25.22) - the contact table reaches z_init and the wide triangle computes; 6MRR int5 84.3 / 0.760. protenix2's fold through it BYTE-IDENTICAL to the merge base's |
| Helico WebGL2 kernels | `webgl/af3/`, 14bd0137 | **not run.** node --check, the WebGL tests |
| MarinFold prompt + RNG | `shared/marinfold/prompt.js` | mt19937_64 identical to C++ through the refill; prompts are cf-mfold's at the same seed |
| MarinFold CPU reference | `cpu/marinfold/model.js` | **cf-mfold --exact: lp1 8.9e-6, lp2 1.4e-5, score 6e-7 abs** (L 12, ensembles 1 and 2) |
| MarinFold WebGPU | `webgpu/marinfold/model.js` | **RUN on wgpu-native over lavapipe** (a CPU Vulkan; not Dawn): real 1.47 B model vs cf-mfold f32 3.8e-5, f16 6.8e-4 relRMS; int4 bundle decoded on the device = host decode exactly |
| MarinFold WebGL2 | `webgl/marinfold/` | **not compiled.** A JS emulation of every draw (from the GLSL's index arithmetic) matches the CPU reference within 2e-4 on a tiny random Qwen3 at int3/int4/int5/int8/f16, every chunking; three planted bugs each fail it |
| MarinFold bundle | `tools/export_marinfold_model.py`, `tools/check-marinfold-quantisation.py` | int4 g32 asym, 915 MiB: P@L/5 -0.008 (45 de novo) / -0.009 (20 FoldBench) vs f32, Helico folds within f32's seed noise. **int3 g128 (ESM-C's scheme) collapses it: P@L/5 0.84 -> 0.13** |
| page | `index.html`, `web/app.js`, `web/marinfold-model.js`, `web/fold-archive.js`, `web/localfold.css` | node --check, test/marinfold-page.test.js, build_site.py |
| native worker | `python/localfold/worker.py` | py_compile only |

## Run first, in this order (a box with Chrome and a GPU)

```
node tools/gpu-chrome.mjs tools/gpu/check-marinfold-gpu.js --precision=f32   # MarinFold WebGPU vs the dump in oracle-dumps/
node tools/gpu-chrome.mjs tools/gpu/check-marinfold-gpu.js --precision=f16
node tools/gpu-chrome.mjs tools/gpu/fold.js --model=/model-helico-int5/manifest.json --sequence=<6MRR> --steps=200
node tools/gpu-chrome.mjs tools/gpu/fold.js --model=/model-helico-int5/manifest.json --target=5caj --chain=A --contacts=<file>
npm run test:stock && npm run test:portable && npm run test:cache   # every other model must be unmoved
python3 tools/fold-in-page.py --model helico                       # the page, MarinFold default, watch the map fill
```
Bars from the GH200 (cf-af3, the reference; a browser number near these is a pass): 6MRR from the sequence **pLDDT
84.0, pTM 0.75**; 5CAJ chain A with its crystal's CB<8 A contacts **pLDDT 91.3, pTM 0.94** and **~27 without** - a
fold reading ~27 with contacts means the contact table is not reaching z_init. 8HXS with MarinFold's contacts **pLDDT
~84, ~2.6 A**. (fold.js may need a `--contacts=` option forwarded to af3BatchFromA3m - check; the page path has it.)

## Most likely failures

1. **Helico's wide template triangle on WebGL2** (H 128 on a 64-channel pair): never run there. On WebGPU it ran under
   naga/lavapipe and matches native; Dawn/Tint is still unrun.
2. **MarinFold memory on WebGPU**: the int4 bundle is DECODED to f16 resident weights, ~2.9 GB in 98 buffers, not in the
   repo's budget accounting and never freed under pressure. Fine on a desktop GPU, risky on a laptop/phone. The real
   fix is decoding int4 inside the GEMM (as WebGL2 does) - not done.
3. **MarinFold WebGL2 speed**: every pass re-streams ~1 GB of codes; expect minutes per realisation on integrated
   GPUs, and the page asks for 8. Measure; a WebGL2 default of fewer realisations or a larger `rowChunk` may be needed.
   Also: GLSL never compiled (watch `mfDecode4`'s uint shifts, `vec4(bvec4)`, 8 draw buffers, one texture on two
   samplers).
4. **Dawn vs naga** for MarinFold's WebGPU kernels: run only under wgpu/naga. Watch uniformity analysis at the barriers
   in attention/prepare/gather, and `select()` picking an array index.
5. **Host memory**: HttpTensorStore keeps every downloaded MarinFold shard (~1 GB) in the JS heap for the store's life;
   the page releases the GPU side before Helico loads, not this.

## Found on the way, not Helico's

- At WebGPU's spec-floor 128 MiB binding limit with NO `shader-f16`, the AF3-lineage diffusion head's f32
  `difftx.block.resident` weights (170 MB) cannot bind - so `--f16=off` on lavapipe fails there for any 768-wide token
  transformer. A real device without f16 and with the floor limit would refuse those models.
- protenix2 through the same lavapipe route sits further from its native fold than helico does (pair 3.4e-2 against
  2e-3; the fold agrees, pLDDT 84.8 / 84.67): worth a look on a real GPU.

## Not done

- **Published 2026-12-10** at huggingface.co/sokrypton/localfold commit f5281a45 (`helico-int5/`, `marinfold-int4/`),
  and pinned in the registry - so the site build now OFFERS Helico. **Keep this branch off `main` until the run-first
  list passes**: pushing to main is the deploy. Still to do: the `helico` line in colabfold-cpp's generated
  `bundles.inc` (the one failing `npm test`).
- **The native box needs cf-mfold and its weights placed by hand** (`$LOCALFOLD_MFOLD_WEIGHTS`): fetch.h has no mfold
  entry. The map comes back to the page through `--mfold-out` (colabfold-cpp#11), which worker.py passes and clears
  before each job.
- A saved job (job JSON) does not carry a custom contact file; the archive carries MarinFold's.
- colabfold-cpp#10 (CCD ideal conformers from the embedded texts) and #11 (`--contacts=mfold`) open; the `cuda`
  submodule pin in this branch's working tree is a local checkout - do not commit it.

## Reproducing the lavapipe WebGPU run (no GPU needed)

Scratch on the GH200, not in the repo: lavapipe unpacked without root (`apt-get download` + `dpkg -x`), wgpu-py 0.31,
and a node shim forwarding GPUDevice calls (`scratchpad/wgpu-bridge/`, `scratchpad/lvp/env.sh`). It runs the real
pipeline cache and weight upload paths. It is a correctness instrument only (CPU Vulkan, not Dawn/Tint, no timings),
and could equally be pointed at `tools/gpu/fold.js` for Helico's WebGPU kernels.
