// Does cpu/marinfold/model.js compute MarinFold - the score cf-mfold computes, at the same seed?
//
//     node tools/check-marinfold-reference.js --cf-mfold=<cf-mfold binary> --weights=<cf-mfold's mfold weights dir> \
//         [--bundle=model-marinfold-f32/manifest.json] [--sequence=MKTAYIAKQRQI] [--seed=7] [--ensemble=2]
//         [--row-chunk=5] [--work=<dir>]
//
// Against the CUDA port run with --exact (float32 GEMMs, cuBLAS pedantic), never against a second reading of the
// same idea. Three comparisons, cheapest to read first:
//
//   1. lp1 and lp2 on realisation 0's prompt, against `cf-mfold --probe` handed THAT prompt's ids and position
//      tokens - the network and the readout, with the generator out of the question;
//   2. score.npy at --ensemble=1, against the CPU's realisation 0 - the prompt construction and the accumulation;
//   3. score.npy at --ensemble=K, against the CPU's first K realisations - that ONE generator serves all K in order,
//      which is what a second realisation drawn from a fresh generator would get wrong and nothing else would see.
//
// The CPU step runs --row-chunk rows at a time (default 5, so a 12-residue protein takes three chunks with a ragged
// last one): the chunking is inside the comparison, not beside it.
//
// 🔴 A 12-RESIDUE FORWARD IS MINUTES HERE - the whole 1.47 B parameters per token in plain JavaScript. Keep the
// sequence short. Without --cf-mfold the oracle is read from --work (lp1.npy, lp2.npy, e1/score.npy, eK/score.npy and
// prompt.txt written by an earlier run), so the binary is only needed once.
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import process from "node:process";

import { FileTensorStore } from "../shared/bundles/tensor-store.js";
import {
  MarinfoldScore, Mt19937_64, buildMarinfoldPrompt, checkMarinfoldLength, marinfoldResidues,
} from "../shared/marinfold/prompt.js";
import { marinfoldReadout, marinfoldWeights } from "../cpu/marinfold/model.js";

const ROOT = new URL("..", import.meta.url).pathname;
const option = (name, fallback) => {
  const hit = process.argv.find((a) => a.startsWith(`--${name}=`));
  return hit === undefined ? fallback : hit.slice(name.length + 3);
};
const bundle = resolve(option("bundle", join(ROOT, "model-marinfold-f32", "manifest.json")));
const sequence = option("sequence", "MKTAYIAKQRQI");
const seed = Number(option("seed", "7"));
const ensemble = Number(option("ensemble", "2"));
const rowChunk = Number(option("row-chunk", "5"));
const binary = option("cf-mfold", "");
const cfWeights = option("weights", "");
const work = resolve(option("work", join(ROOT, "oracle-dumps", `marinfold-${sequence}-s${seed}`)));
mkdirSync(work, { recursive: true });

/** a little-endian float32 .npy, as cf-mfold's writeNpy writes it */
function readNpy(path) {
  const bytes = readFileSync(path);
  const headerLength = bytes.readUInt16LE(8);
  const header = bytes.subarray(10, 10 + headerLength).toString("latin1");
  if (!header.includes("'<f4'")) throw new Error(`${path}: not little-endian float32 (${header})`);
  const start = 10 + headerLength, n = (bytes.length - start) / 4, out = new Float32Array(n);
  for (let i = 0; i < n; i += 1) out[i] = bytes.readFloatLE(start + i * 4);
  return out;
}

function compare(label, got, want, { mask } = {}) {
  if (got.length !== want.length) throw new Error(`${label}: ${got.length} values against ${want.length}`);
  let maxAbs = 0, maxRel = 0, se = 0, sw = 0, worst = -1;
  for (let i = 0; i < want.length; i += 1) {
    if (mask && !mask(i)) continue;
    const d = Math.abs(got[i] - want[i]);
    if (!Number.isFinite(d)) throw new Error(`${label}: non-finite at ${i} (${got[i]} against ${want[i]})`);
    if (d > maxAbs) { maxAbs = d; worst = i; }
    maxRel = Math.max(maxRel, d / Math.max(Math.abs(want[i]), 1e-30));
    se += d * d; sw += want[i] * want[i];
  }
  const relRms = Math.sqrt(se / Math.max(sw, 1e-300));
  console.log(`${label.padEnd(28)} maxAbs ${maxAbs.toExponential(3)}  maxRel ${maxRel.toExponential(3)}  `
    + `relRMS ${relRms.toExponential(3)}  (worst at ${worst}: ${got[worst]} vs ${want[worst]})`);
  return { maxAbs, maxRel, relRms };
}

const store = await FileTensorStore.open(bundle);
const config = store.manifest.marinfold;
const residues = marinfoldResidues(sequence);
checkMarinfoldLength(residues, config);
const L = residues.length;

// the prompts, from ONE generator, as cf-mfold draws them
const rng = new Mt19937_64(seed);
const prompts = Array.from({ length: ensemble }, () => buildMarinfoldPrompt(config, residues, rng));
writeFileSync(join(work, "prompt.txt"),
  `ids ${Array.from(prompts[0].ids).join(" ")}\npos ${Array.from(prompts[0].positionTokens).join(" ")}\n`);

if (binary !== "") {
  const run = (args) => execFileSync(binary, [`--weights=${cfWeights}`, "--exact", ...args], { stdio: "inherit" });
  run([`--probe=${join(work, "prompt.txt")}`, `--out=${join(work, "probe")}`]);
  run([`--seq=${sequence}`, "--ensemble=1", `--seed=${seed}`, `--out=${join(work, "e1")}`]);
  run([`--seq=${sequence}`, `--ensemble=${ensemble}`, `--seed=${seed}`, `--out=${join(work, `e${ensemble}`)}`]);
}
for (const f of ["probe-lp1.npy", "probe-lp2.npy", "e1/score.npy", `e${ensemble}/score.npy`]) {
  if (!existsSync(join(work, f))) throw new Error(`${join(work, f)} is missing: pass --cf-mfold= and --weights=`);
}

const weights = marinfoldWeights(store);
const score = new MarinfoldScore(L);
const started = performance.now();
const results = {};
for (let e = 0; e < ensemble; e += 1) {
  const { ids, positionTokens } = prompts[e];
  const { lp1, lp2 } = await marinfoldReadout(weights, config, ids, positionTokens, {
    rowChunk,
    onChunk: (a, part, row0, n) => {
      if (part !== null) score.addRows(a, part, row0, n);
      console.log(`  realisation ${e}: ${part === null ? "prefill" : `rows ${row0}..${row0 + n - 1}`} `
        + `${((performance.now() - started) / 1000).toFixed(1)} s`);
    },
  });
  score.endRealisation();
  if (e === 0) {
    results.lp1 = compare("lp1 (probe)", lp1, readNpy(join(work, "probe-lp1.npy")));
    results.lp2 = compare("lp2 (probe)", lp2, readNpy(join(work, "probe-lp2.npy")));
    results.e1 = compare("score, ensemble 1", score.average(), readNpy(join(work, "e1/score.npy")));
    // the pairs that are ranked: |i - j| >= 6, where the score is what Helico reads
    results.e1ranked = compare("score, ensemble 1, |i-j|>=6", score.average(), readNpy(join(work, "e1/score.npy")),
      { mask: (k) => Math.abs(Math.floor(k / L) - (k % L)) >= 6 });
  }
}
results.eK = compare(`score, ensemble ${ensemble}`, score.average(), readNpy(join(work, `e${ensemble}/score.npy`)));
console.log(JSON.stringify({ sequence, L, seed, ensemble, rowChunk,
  seconds: (performance.now() - started) / 1000, results }));
const bad = Object.entries(results).filter(([, r]) => !(r.relRms < 1e-3));
if (bad.length) { console.error(`FAILED: ${bad.map(([k]) => k).join(", ")}`); process.exit(1); }
