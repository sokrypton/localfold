// Does webgpu/marinfold/model.js compute MarinFold's pairwise readout - cf-mfold's, at the same seed?
//
//     node tools/check-marinfold-reference.js --cf-mfold=<binary> --weights=<dir>     # writes the oracle once
//     node tools/gpu-chrome.mjs tools/gpu/check-marinfold-gpu.js \
//         [--bundle=/model-marinfold-f32/manifest.json] [--sequence=MKTAYIAKQRQI] [--seed=7] [--ensemble=2]
//         [--row-chunk=5] [--precision=f32|f16] [--oracle=/oracle-dumps/marinfold-MKTAYIAKQRQI-s7]
//
// The oracle is `cf-mfold --exact`'s (float32 GEMMs), dumped into oracle-dumps/ by the CPU checker, which holds the
// CPU reference to it at relRMS ~1e-6 (lp) and ~5e-6 (score). Three comparisons, as there:
//   1. lp1 / lp2 on realisation 0's prompt (prompt.txt) against `cf-mfold --probe` - the network alone;
//   2. score at ensemble 1 - the prompt and the accumulation; 3. score at ensemble K - the shared generator.
// plus the contract's progress: every chunk reports, rowsDone climbs, and the final map is the returned score.
//
// 🔴 THE BOUND FOLLOWS THE WEIGHTS. At f32 the WebGPU path is float32 arithmetic in a different order from cuBLAS
// (relRMS ~1e-5 expected); at f16 every matrix is rounded to half (~1e-3 on lp, more on the score, whose entries are
// exp of a sum of two lps). A quantised bundle is its own question and wants its own bound - read the bundle first.
import { HttpTensorStore } from "../../shared/bundles/http-tensor-store.js";
import { Mt19937_64, buildMarinfoldPrompt, marinfoldResidues } from "../../shared/marinfold/prompt.js";
import {
  createMarinfoldGpu, marinfoldReadoutGpu, predictMarinfoldContacts,
} from "../../webgpu/marinfold/model.js";

function option(args, name, fallback) {
  const prefix = `--${name}=`;
  return args.find((argument) => argument.startsWith(prefix))?.slice(prefix.length) ?? fallback;
}

async function fetchNpy(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status} - run tools/check-marinfold-reference.js first`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  const view = new DataView(bytes.buffer);
  const headerLength = view.getUint16(8, true);
  const header = new TextDecoder().decode(bytes.subarray(10, 10 + headerLength));
  if (!header.includes("'<f4'")) throw new Error(`${url}: not float32 (${header})`);
  const start = 10 + headerLength, n = (bytes.length - start) / 4, out = new Float32Array(n);
  for (let i = 0; i < n; i += 1) out[i] = view.getFloat32(start + 4 * i, true);
  return out;
}

function compare(got, want) {
  if (got.length !== want.length) throw new Error(`${got.length} values against ${want.length}`);
  let maxAbs = 0, se = 0, sw = 0;
  for (let i = 0; i < want.length; i += 1) {
    const d = got[i] - want[i];
    if (!Number.isFinite(d)) return { maxAbs: NaN, relRms: NaN, firstNonFinite: i };
    maxAbs = Math.max(maxAbs, Math.abs(d));
    se += d * d; sw += want[i] * want[i];
  }
  return { maxAbs, relRms: Math.sqrt(se / Math.max(sw, 1e-300)) };
}

export async function main(device, args = []) {
  const bundle = option(args, "bundle", "/model-marinfold-f32/manifest.json");
  const sequence = option(args, "sequence", "MKTAYIAKQRQI");
  const seed = Number(option(args, "seed", "7"));
  const ensemble = Number(option(args, "ensemble", "2"));
  const rowChunk = Number(option(args, "row-chunk", "5"));
  const precision = option(args, "precision", "") || undefined;
  const oracle = option(args, "oracle", `/oracle-dumps/marinfold-${sequence}-s${seed}`);

  const store = await HttpTensorStore.open(bundle);
  const config = store.manifest.marinfold;
  const residues = marinfoldResidues(sequence), L = residues.length;
  const started = performance.now();
  const model = await createMarinfoldGpu(device, store, config, { weightPrecision: precision });
  const weightSeconds = (performance.now() - started) / 1000;
  const prompt = buildMarinfoldPrompt(config, residues, new Mt19937_64(seed));

  // 1. the network on realisation 0's prompt, against cf-mfold --probe
  const t0 = performance.now();
  const { lp1, lp2 } = await marinfoldReadoutGpu(model, prompt.ids, prompt.positionTokens, { rowChunk });
  const readoutSeconds = (performance.now() - t0) / 1000;
  model.destroy();
  const results = {
    lp1: compare(lp1, await fetchNpy(`${oracle}/probe-lp1.npy`)),
    lp2: compare(lp2, await fetchNpy(`${oracle}/probe-lp2.npy`)),
  };

  // 2 and 3. the backend API itself, with its progress
  const progress = [];
  const one = await predictMarinfoldContacts({ store, config, sequence, ensemble: 1, seed, rowChunk, device,
    weightPrecision: precision });
  results.e1 = compare(one.score, await fetchNpy(`${oracle}/e1/score.npy`));
  const many = await predictMarinfoldContacts({ store, config, sequence, ensemble, seed, rowChunk, device,
    weightPrecision: precision, onProgress: (p) => progress.push(p) });
  results.eK = compare(many.score, await fetchNpy(`${oracle}/e${ensemble}/score.npy`));

  const rows = progress.filter((p) => p.phase === "rows");
  const last = progress[progress.length - 1];
  const contract = {
    chunksPerRealisation: rows.length / ensemble,
    expected: Math.ceil(L / rowChunk),
    rowsDoneEndsAtL: rows.filter((p) => p.rowsDone === L).length === ensemble,
    doneMapIsScore: last.phase === "done" && last.map.every((v, i) => v === many.score[i]),
  };
  const bound = (precision ?? (device.features.has("shader-f16") ? "f16" : "f32")) === "f16" ? 2e-2 : 1e-3;
  const failed = Object.entries(results).filter(([, r]) => !(r.relRms < bound)).map(([k]) => k);
  if (contract.chunksPerRealisation !== contract.expected || !contract.rowsDoneEndsAtL || !contract.doneMapIsScore) {
    failed.push("contract");
  }
  const report = { sequence, L, seed, ensemble, rowChunk, precision: model.weights.precision, bound,
    weightSeconds, readoutSeconds, results, contract, failed };
  if (failed.length) throw new Error(`MarinFold WebGPU readout FAILED (${failed.join(", ")}): ${JSON.stringify(report)}`);
  return report;
}
