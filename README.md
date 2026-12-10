# LocalFold

Protein structure prediction that runs **in your browser**, on your own
machine. No account, no queue, no upload of your sequence to a fold server.

**[localfold.org](https://localfold.org)**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sokrypton/localfold/blob/main/notebooks/localfold.ipynb)

## What it does

| Page | What it is for |
|---|---|
| **[localfold.org](https://localfold.org)** | Fold a protein, a complex, a ligand or a nucleic acid with AlphaFold 2 or AlphaFold 3 |

Paste a sequence and press Fold. The structure appears as it is being built,
and you can play the trajectory back.

- **Complexes.** Add an entity per chain, with copies for a homo-oligomer.
- **Ligands, DNA and RNA**, and modified residues such as phosphoserine.
- **Templates.** Give a chain a known structure to work from - a PDB entry, an
  AlphaFold DB accession, a file from your machine, or whatever the alignment
  search turns up.
- **Alignments.** Fold from the sequence alone, paste an A3M, upload one, or
  let it search.

## What leaves your machine

The model runs entirely in the browser and your sequence is not sent anywhere
to be folded. Two optional things do use the network, and only when you ask
for them:

- **MSA search** sends your sequence to the public ColabFold server
  (`api.colabfold.com`) to find related sequences. Set the alignment to
  *Single sequence* and nothing is sent.
- **Templates** fetch a structure from the RCSB or AlphaFold DB by the
  identifier you type.

The model weights themselves are downloaded once and cached by the browser.

## What you get out

**Download All** writes a `.zip` in the same layout the AlphaFold 3 server
uses: the structure, the confidence scores, the predicted aligned error and
contact probabilities, the request that produced the fold, and one alignment
per chain.

Dropping that same zip back on the alignment upload box re-folds with exactly
the alignments it recorded.

## Requirements

A browser with WebGPU - Chrome or Edge 113+, or Safari 18+. A discrete or
Apple-silicon GPU makes a large difference; a 60-residue protein folds in a few
seconds on an M2, and a few hundred residues takes minutes.

Nothing is installed, and there is nothing to set up: open the page and fold.

Running it from a checkout, the two Chrome flags worth ~2x on Linux/NVIDIA, and
using the kernels as a library are all in **[docs/RUNNING.md](docs/RUNNING.md)**.

## On your own GPU, or on Colab

The same page can fold through native programs instead of the browser: CUDA on an
NVIDIA card, Metal on a Mac. That is faster, folds larger inputs than a browser's
buffer limits allow, and runs every model. The native ports are their own
repositories:

- **[colabfold-cuda](https://github.com/sokrypton/colabfold-cuda)**, for NVIDIA.
  It is checked out here as `cuda/`.
- **[colabfold-metal](https://github.com/sokrypton/colabfold-metal)**, for Apple
  silicon. It is checked out here as `metal/`.

Each one also works by itself, from the command line: a job file or a sequence
in, a structure out.

**On your own machine**, prebuilt - nothing to compile:

```
pip install localfold
localfold serve                       # opens http://127.0.0.1:8710
```

This opens the page with every fold running on this machine's GPU. pip picks
the build for the machine: CUDA on Linux - x86-64, or ARM (GH200, GB200, DGX
Spark) - with an NVIDIA GPU from the T4 on and driver 580 or newer (on Windows,
inside WSL2), or Metal on a Mac (Apple silicon, macOS 13 or newer). Each
model's weights download the first time it is used, into `~/.cache/localfold`.
The same install gives the command-line programs - `cf-af3`, `cf-af2`, `cf-ef2`,
`cf-bioemu2`: a job file or a sequence in, a structure out
([python/README.md](python/README.md)).

**On Colab**, the badge above opens a notebook that installs the same package on
Colab's GPU and serves this page from there. Every fold runs on that GPU.

**From a checkout**, to build the native ports yourself:

```
git clone --recurse-submodules https://github.com/sokrypton/localfold
cd localfold
bash cuda/build.sh                    # NVIDIA (on a Mac: bash metal/build.sh featurise af3 af2 ef2)
python3 python/localfold/server.py --native --local --open
```

## Acknowledgments and citation

LocalFold began as a fork of **[AlphaFold2 WebGPU](https://github.com/martin-steinegger/alphafold2-webgpu)**
by Martin Steinegger, which is where running AlphaFold 2 in a browser on WebGPU
started. The entire codebase this one grew from is his: the first eight commits
in this repository's history are his commits. The two projects diverged on
2026-08-30 and are developed independently — AlphaFold2 WebGPU is still going,
and parts of LocalFold (the MMseqs2 search client, the row-chunked transition)
are ports of work done there since.

The viewer, the sequence strip, the contact-map panel and the session format
are **[py2Dmol](https://github.com/sokrypton/py2Dmol)**, vendored into
`app/vendor/`: everything on this page that draws a structure is its code
running its own way.

The models beyond AlphaFold 2 reach the browser through
**[sokrypton/alphafold3](https://github.com/sokrypton/alphafold3)**, a fork of
DeepMind's AlphaFold 3 that runs sixteen prediction models on one JAX/Haiku
substrate. It is what this port is derived from and checked against: the model
conventions come from introspecting its `model_config.py`, and the reference
oracles under `web/tools/oracle/` are dumped from a checkout of it, so every parity
number in `docs/` is a comparison against that code. Its own README credits the
people below under "Running other models through this code", and so do we —
LocalFold has their work in it at one remove:

- **Marielle Russo** ([@maraxen](https://github.com/maraxen)) — plegadx, an
  Equinox/JAX re-implementation of RoseTTAFold3, Boltz, chai-1, IntelliFold and
  AlphaFold 3; the chai-1 diffusion modules and sampler validation.
- **ChoongHwanLee**
  ([@chlee19990109-cloud](https://github.com/chlee19990109-cloud)) — the
  independent Protenix-to-AlphaFold 3 port for ColabFold, the padded-key
  attention mask, and the discipline of verifying that every tensor a
  checkpoint carries is actually consumed.
- **juliabuhmann** ([@juliabuhmann](https://github.com/juliabuhmann)) — the
  OpenBind port, and identifying the checkpoint differences between OpenFold3
  release versions.
- **Milot Mirdita** ([@milot-mirdita](https://github.com/milot-mirdita)) —
  ColabFold and the MMseqs2 API this page searches against, the MSA server
  adaptation and the device-portability guidance.

Neither project originates the protein-structure prediction method or the model
parameters. We thank the AlphaFold team at Google DeepMind for developing
AlphaFold and releasing its source code and parameters. The scientific method
should be credited to the original publication:

> Jumper J, Evans R, Pritzel A, et al. Highly accurate protein structure prediction with AlphaFold. *Nature* 596, 583–589 (2021). [doi:10.1038/s41586-021-03819-2](https://doi.org/10.1038/s41586-021-03819-2)

Please also consult and cite the [official AlphaFold repository](https://github.com/google-deepmind/alphafold) as appropriate. The bundled AlphaFold parameters remain subject to DeepMind's [CC BY 4.0 parameters license](https://github.com/google-deepmind/alphafold/blob/main/WEIGHTS_LICENSE); this repository does not alter their ownership or license.

The alignment search runs against the public ColabFold MMseqs2 server. If you
use it, please also cite:

> Mirdita M, Schütze K, Moriwaki Y, Heo L, Ovchinnikov S, Steinegger M. ColabFold: making protein folding accessible to all. *Nature Methods* 19, 679–682 (2022). [doi:10.1038/s41592-022-01488-1](https://doi.org/10.1038/s41592-022-01488-1)

The AlphaFold 3 parameters carry DeepMind's Prohibited Use Policy and are not
redistributed here.

## For developers

The browser code - the featurisers, the CPU references and the WebGPU and
WebGL2 models - is **[colabfold-web](https://github.com/sokrypton/colabfold-web)**,
a submodule at `web/` (clone with `--recurse-submodules`); this repository is
the page (`app/`), the server and worker, and the native ports beside it.
[docs/REPOS.md](docs/REPOS.md) says how the repositories fit together.

[docs/RUNNING.md](docs/RUNNING.md) is how to run it from a checkout, the
Chrome flags, and the library API. `web/docs/DEVELOPING.md` has the reference
numbers, benchmarks and deployment notes. `AGENTS.md` is the engineering invariants, `CLAUDE.md` is how
to run things in this checkout, and `web/docs/AF3.md` is the state of the
AlphaFold 3 port.

## License

[Beerware](LICENSE) (Revision 42) for the code. The model parameters are not
covered by it: the AlphaFold weights remain under DeepMind's
[CC BY 4.0 parameters license](https://github.com/google-deepmind/alphafold/blob/main/WEIGHTS_LICENSE),
and the ESM-C, ESMFold2, OpenBind-0, OpenDDE, Boltz-2 and Protenix-v2
checkpoints under their own. Each is published by its own authors and this
repository redistributes none of them: a bundle names the Hugging Face revision
it fetches from, and the weights travel from there rather than with the site.
