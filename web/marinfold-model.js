/**
 * MarinFold on the page: Helico's PREDICTED contact map, run in the browser before the fold, and the live picture of
 * it filling in.
 *
 * Helico (shared/af3/dialect.js HELICO) reads a residue contact map where the other models read an alignment, and its
 * benchmark conditions on MarinFold's top-L pairs (colabfold-cuda's cf-mfold). With "MarinFold (predicted)" chosen in
 * the Contacts row, a fold first runs MarinFold's pairwise readout on the same backend the fold will use (WebGPU, else
 * WebGL2 - web/model.js foldBackend), at ensemble 8 and the fold's seed, and its contacts.json
 * (shared/marinfold/prompt.js marinfoldContactsJson) goes to the featuriser exactly as a custom file would, under the
 * path "MarinFold".
 *
 * 🔴 THE BACKEND IS IMPORTED WHEN IT IS NEEDED, NOT AT LOAD. webgpu/marinfold/model.js and webgl/marinfold/model.js
 * export the same `predictMarinfoldContacts` (the contract in their headers); a page that never picks MarinFold never
 * fetches either, and only the one this browser folds with is fetched.
 *
 * 🔴 AND ITS WEIGHTS DO NOT STAY ON THE DEVICE. MarinFold is 1.47 B parameters - several times Helico's 265 MiB - and
 * runs once per sequence and seed; its result is kept (`marinfoldCache`), its residency is not, so Helico's upload does
 * not land beside it. The shards stay in the browser's shard cache, so a second sequence does not download them again.
 */
import { MARINFOLD_BUNDLE } from "../shared/bundles/manifests/index.js";
import { HttpTensorStore } from "../shared/bundles/http-tensor-store.js";
import { MARINFOLD_DEFAULT_ENSEMBLE, MARINFOLD_MIN_SEPARATION } from "../shared/marinfold/prompt.js";

/** MarinFold's realisations a page fold averages (past 8 the curve is flat: colabfold-cuda's mfold/README.md). */
export const MARINFOLD_ENSEMBLE = MARINFOLD_DEFAULT_ENSEMBLE;

/** Where MarinFold's shards are: its remote, else the export beside the page (unpublished: `remote: null`). */
export function marinfoldBaseUrl() {
  const base = MARINFOLD_BUNDLE.remote ?? MARINFOLD_BUNDLE.directory;
  return base.endsWith("/") ? base : `${base}/`;
}

let manifestPromise;

/** The bundle's manifest.json (no generated module yet - the bundle is unpublished), fetched once a page. */
function marinfoldManifest() {
  manifestPromise ??= (async () => {
    const url = new URL("manifest.json", new URL(marinfoldBaseUrl(), location.href));
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`MarinFold's weights are not here (${url.pathname} answered ${response.status})`
        + (MARINFOLD_BUNDLE.remote === null ? ": they are not published yet" : "")
        + " - choose a custom contacts file instead");
    }
    const manifest = await response.json();
    if (manifest.marinfold === undefined) throw new Error(`${url.pathname} is not a MarinFold bundle`);
    return { url, manifest };
  })();
  manifestPromise.catch(() => { manifestPromise = undefined; });
  return manifestPromise;
}

/**
 * The last MarinFold run, kept: a re-fold of the same sequence at the same seed (more recycles, a re-sample, a trunk
 * continuation) does not run it again. One entry - a second sequence replaces it.
 */
let marinfoldCache;

/**
 * Run MarinFold on one protein sequence.
 *
 * @param {object} options
 * @param {string} options.sequence one protein chain's letters
 * @param {number} options.seed the fold's seed (one generator serves all realisations, in order, as cf-mfold)
 * @param {"webgpu"|"webgl2"} options.backend what web/model.js foldBackend resolved
 * @param {GPUDevice} [options.device] the page's device, for WebGPU
 * @param {(progress: object) => void} [options.onProgress] the backend's onProgress (phase, realisation, rowsDone, map)
 * @param {(progress: {loadedBytes: number, totalBytes: number}) => void} [options.onDownload]
 * @param {AbortSignal} [options.signal]
 * @returns {Promise<{L: number, score: Float32Array, json: string, ensemble: number, seed: number, cached: boolean}>}
 */
export async function runMarinfold({ sequence, seed, backend, device, onProgress, onDownload, signal,
                                     ensemble = MARINFOLD_ENSEMBLE }) {
  const key = JSON.stringify([sequence, seed, ensemble]);
  if (marinfoldCache?.key === key) return { ...marinfoldCache.result, cached: true };
  const { url, manifest } = await marinfoldManifest();
  const store = await HttpTensorStore.fromManifest(url, manifest, onDownload);
  store.prefetch?.();
  let gl;
  let module;
  try {
    // (literal paths, so the site build's import check sees both; only the one imported is fetched)
    module = backend === "webgpu"
      ? await import("../webgpu/marinfold/model.js")
      : await import("../webgl/marinfold/model.js");
    if (backend !== "webgpu") {
      const { createWebGL2Context } = await import("../webgl/runtime/context.js");
      gl = createWebGL2Context();
    }
    const result = await module.predictMarinfoldContacts({
      store, config: manifest.marinfold, sequence, ensemble, seed, onProgress, signal,
      ...(backend === "webgpu" ? { device } : { gl }),
    });
    const kept = { L: result.L, score: result.score, json: result.json, ensemble, seed };
    marinfoldCache = { key, result: kept };
    return { ...kept, cached: false };
  } finally {
    // (whichever release the backend exports; neither is in the contract, so both are optional)
    try {
      if (backend === "webgpu") {
        await (module?.releaseMarinfoldWeights ?? module?.releaseMarinfold)?.(device);
      } else {
        await (module?.releaseMarinfoldWeights ?? module?.releaseMarinfold)?.(gl);
        gl?.getExtension("WEBGL_lose_context")?.loseContext();
      }
    } catch (cause) {
      console.warn("MarinFold's weights could not be released", cause);
    }
  }
}

/** The ranked pairs a map's top N are (|i - j| >= 6, highest first, ties in index order) - marinfoldContactsJson's. */
export function topPairs(score, L, count) {
  const pairs = [];
  for (let i = 0; i < L; i += 1) for (let j = i + MARINFOLD_MIN_SEPARATION; j < L; j += 1) pairs.push([i, j]);
  pairs.sort((p, q) => score[q[0] * L + q[1]] - score[p[0] * L + p[1]]);
  return pairs.slice(0, Math.max(0, count));
}

/**
 * A contacts.json (cf-mfold's, or marinfoldContactsJson's) back into an L x L map: what a native fold returns, which
 * carries every ranked pair and its score when nothing cut it. Unlisted pairs read 0. Null when the text is not one.
 */
export function scoreFromContactsJson(text) {
  let doc;
  try { doc = JSON.parse(text); } catch { return null; }
  const L = Number(doc?.n_residues);
  if (!Number.isInteger(L) || L <= 0 || !Array.isArray(doc.pairs)) return null;
  const score = new Float32Array(L * L);
  const values = Array.isArray(doc.score) ? doc.score : [];
  doc.pairs.forEach(([a, b], k) => {
    const i = a - 1, j = b - 1;
    if (!(i >= 0 && j >= 0 && i < L && j < L)) return;
    const v = Number(values[k] ?? 1);
    score[i * L + j] = v;
    score[j * L + i] = v;
  });
  return { L, score, ensemble: Number(doc.n_ensemble) || undefined };
}

// --- the live map ---------------------------------------------------------------------------------------------------

/**
 * A light-to-dark sequential ramp (ColorBrewer's Blues): lightness falls monotonically, so it reads in order without a
 * legend and survives greyscale - and it is the page's own blue at the dark end. Interpolated in sRGB between stops.
 */
const RAMP = [[247, 251, 255], [198, 219, 239], [107, 174, 214], [33, 113, 181], [8, 48, 107]];

function rampColour(t) {
  const x = Math.min(1, Math.max(0, t)) * (RAMP.length - 1);
  const k = Math.min(RAMP.length - 2, Math.floor(x));
  const f = x - k;
  return RAMP[k].map((c, n) => Math.round(c + (RAMP[k + 1][n] - c) * f));
}

/** A CSS colour token off the page (py2Dmol.app.css's :root), with a fallback. */
function token(name, fallback) {
  try {
    const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return value === "" ? fallback : value;
  } catch {
    return fallback;
  }
}

/**
 * The MarinFold panel: an L x L heatmap of the running map, redrawn at most once an animation frame however often the
 * backend reports, a caption saying where the readout is, and - when it is done - the top pairs Helico takes marked as
 * outlined dots in the lower triangle. The diagonal band |i - j| < 6 is greyed: those pairs are never ranked and never
 * reach Helico.
 */
export class MarinfoldMapPanel {
  /** @param {{panel: HTMLElement, canvas: HTMLCanvasElement, caption: HTMLElement}} elements */
  constructor({ panel, canvas, caption }) {
    this.panel = panel;
    this.canvas = canvas;
    this.caption = caption;
    this.pending = undefined;
    this.frame = undefined;
    this.state = undefined;
  }

  /** Clear and show the panel for a new run of length L (or hide it with L null). */
  reset(L, text = "") {
    if (this.frame !== undefined) cancelAnimationFrame(this.frame);
    this.frame = undefined;
    this.pending = undefined;
    this.state = undefined;
    if (L === null) {
      this.panel.hidden = true;
      return;
    }
    this.panel.hidden = false;
    this.caption.textContent = text;
    const context = this.canvas.getContext("2d");
    context?.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  /** A line of text only (the weights' download, the prefill). */
  say(text) {
    this.panel.hidden = false;
    this.caption.textContent = text;
  }

  /** The running map: drawn on the next animation frame, the latest one winning. */
  update(map, L, text, top = undefined) {
    this.panel.hidden = false;
    this.pending = { map, L, text, top };
    if (this.frame === undefined) {
      this.frame = requestAnimationFrame(() => {
        this.frame = undefined;
        const next = this.pending;
        this.pending = undefined;
        if (next !== undefined) this.draw(next);
      });
    }
  }

  /** The finished map, drawn now, with its top pairs marked. */
  finish(map, L, text, top) {
    if (this.frame !== undefined) cancelAnimationFrame(this.frame);
    this.frame = undefined;
    this.pending = undefined;
    this.panel.hidden = false;
    this.draw({ map, L, text, top });
  }

  draw({ map, L, text, top }) {
    this.state = { map, L, text, top };
    this.caption.textContent = text;
    const canvas = this.canvas;
    // ...at the device's pixels for the box it is drawn in (CSS sets the box; phone width included), never below L
    const width = Math.round((canvas.getBoundingClientRect().width || 300) * (globalThis.devicePixelRatio || 1));
    const size = Math.max(64, Math.min(2048, width));
    if (canvas.width !== size || canvas.height !== size) { canvas.width = size; canvas.height = size; }
    const context = canvas.getContext("2d");
    if (context === null || !(L > 0) || map === undefined) return;
    // the scale: the largest pair outside the band, so the picture fills its range as it fills in
    let max = 0;
    for (let i = 0; i < L; i += 1) {
      for (let j = i + MARINFOLD_MIN_SEPARATION; j < L; j += 1) max = Math.max(max, map[i * L + j]);
    }
    const band = token("--color-gray-200", "#e5e7eb").match(/[0-9a-f]{2}/gi)?.map((h) => parseInt(h, 16)) ?? [229, 231, 235];
    const image = new ImageData(L, L);
    for (let i = 0; i < L; i += 1) {
      for (let j = 0; j < L; j += 1) {
        const at = 4 * (i * L + j);
        const c = Math.abs(i - j) < MARINFOLD_MIN_SEPARATION ? band : rampColour(max > 0 ? map[i * L + j] / max : 0);
        image.data[at] = c[0]; image.data[at + 1] = c[1]; image.data[at + 2] = c[2]; image.data[at + 3] = 255;
      }
    }
    const cells = typeof OffscreenCanvas === "function" ? new OffscreenCanvas(L, L) : document.createElement("canvas");
    cells.width = L; cells.height = L;
    cells.getContext("2d").putImageData(image, 0, 0);
    context.imageSmoothingEnabled = false;
    context.clearRect(0, 0, size, size);
    context.drawImage(cells, 0, 0, size, size);
    if (top !== undefined && top > 0) {
      // (row j, column i with i < j: the lower triangle, so the heatmap's own upper half stays readable beside them)
      const cell = size / L;
      const radius = Math.max(1.5, Math.min(cell * 0.45, 6 * (globalThis.devicePixelRatio || 1)));
      context.lineWidth = Math.max(1, radius / 3);
      context.strokeStyle = token("--color-danger", "#ef4444");
      for (const [i, j] of topPairs(map, L, top)) {
        context.beginPath();
        context.arc((i + 0.5) * cell, (j + 0.5) * cell, radius, 0, 2 * Math.PI);
        context.stroke();
      }
    }
  }
}
