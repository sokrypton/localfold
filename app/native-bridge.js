/**
 * THE READER'S PAGE, FOLDING ON A NATIVE PORT - THIS MACHINE'S GPU, OR A RUNTIME'S.
 *
 * python/localfold/server.py serves this page and keeps one worker process -
 * python/localfold/worker.py, LocalFold's native ports (metal/ on a Mac, cuda/ on
 * an NVIDIA card) on the page's own weights and inputs. It runs on the reader's
 * own machine (`localfold serve`, from the wheel) or on a Colab runtime
 * (`notebooks/localfold.ipynb`). Its link opens `index.html?backend=native&t=…`;
 * this page then sends each fold there and draws what the worker says as it says
 * it: every status line, bar fraction, sampler frame and contact map, then the
 * finished fold.
 *
 * 🔴 THERE WAS A SECOND HALF, AND IT IS GONE. The runtime used to run this same
 * page headlessly (`?role=runtime`) and fold with its WebGPU code on commands
 * relayed through the broker; once every fold went to CUDA nothing reached it,
 * and it was removed (docs/WEB.md, 2026-10-08).
 *
 * Absent `?backend=native` (or the older `?backend=colab`) - the page folding on the native backend, wherever its
 * server runs - every function here is inert and index.html is what
 * it was: the website folds in the reader's own browser.
 */

import { devSourceIs } from "./dev-log.js";

const POLL_INTERVAL_MS = 3_000;
const HEALTH_TIMEOUT_MS = 10_000;
const HEAD_TIMEOUT_MS = 10_000;
const STOP_TIMEOUT_MS = 5_000;
const SHUTDOWN_TIMEOUT_MS = 10_000;

/**
 * The broker is the server this page was served BY, so every route is relative.
 *
 * 🔴 THE TOKEN IS TAKEN ONCE, AT LOAD, NOT READ PER REQUEST. Disconnect drops
 * the query string with `replaceState` - the page is no longer a reader - and
 * a `door()` that re-read `location.search` then asked with `t=` empty:
 * reported from a real runtime as a console full of
 * `GET /down?t=&head=1 403 (Forbidden)`. The URL is where the token ARRIVES;
 * it is not where it lives.
 */
const TOKEN = new URLSearchParams(location.search).get("t") ?? "";
// (no token on the reader's own machine: `localfold serve` asks for none)
const door = (route, extra = "") => {
  const suffix = extra.startsWith("&") || extra.startsWith("?") ? extra.slice(1) : extra;
  const parts = [];
  if (TOKEN !== "") parts.push(`t=${encodeURIComponent(TOKEN)}`);
  if (suffix !== "") parts.push(suffix);
  return parts.length > 0 ? `${route}?${parts.join("&")}` : route;
};

const isPlainObject = (value) =>
  value !== null && typeof value === "object" && !Array.isArray(value);

const isNonNegInt = (value) => Number.isSafeInteger(value) && value >= 0;

const isStringArray = (value) =>
  Array.isArray(value) && value.every((item) => typeof item === "string");

const cancelBody = (answer) => {
  try {
    Promise.resolve(answer?.body?.cancel?.()).catch(() => {});
  } catch (cause) { /* ignore non-standard response body cancel errors */ }
};

/**
 * Run an async request + response body read under an optional timeout and/or caller AbortSignal.
 * Keeps the timer and abort forwarding active until `fn` completes (including `answer.json()`).
 */
async function withRequestSignal({ signal, timeoutMs } = {}, fn) {
  if (signal?.aborted) {
    const err = new Error("request aborted");
    err.name = "AbortError";
    throw err;
  }
  const useTimeout = Number.isFinite(timeoutMs) && timeoutMs > 0 && typeof AbortController === "function";
  if (!useTimeout) return await fn(signal);

  const controller = new AbortController();
  let timer = null;
  let onAbort = null;
  if (signal != null && typeof signal.addEventListener === "function") {
    onAbort = () => controller.abort();
    signal.addEventListener("abort", onAbort, { once: true });
  }
  timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fn(controller.signal);
  } finally {
    clearTimeout(timer);
    if (signal != null && onAbort !== null && typeof signal.removeEventListener === "function") {
      signal.removeEventListener("abort", onAbort);
    }
  }
}

const fetchWithSignal = (url, init, requestSignal) =>
  fetch(url, requestSignal != null ? { ...init, signal: requestSignal } : init);

const ask = (route, body, { signal, timeoutMs } = {}) =>
  withRequestSignal({ signal, timeoutMs }, async (requestSignal) => {
    const answer = await fetchWithSignal(
      door(route),
      {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
      },
      requestSignal,
    );
    // 🔴 A REFUSAL CARRIES ITS REASON. "one GPU, one fold: try again" is the
    // whole of what a reader needs to know, and `the broker answered 429` is
    // the same event with the answer taken out of it.
    if (!answer.ok) {
      const said = await answer.json().catch(() => null);
      const reason = isPlainObject(said) && typeof said.error === "string" && said.error.trim() !== ""
        ? said.error
        : `the broker answered ${answer.status}`;
      throw new Error(reason);
    }
    const said = await answer.json();
    if (!isPlainObject(said)) {
      throw new Error("the broker returned a malformed response");
    }
    return said;
  });

/** Validate and normalize a `/health` JSON object; returns `null` when malformed. */
function parseHealthPayload(health) {
  if (!isPlainObject(health) || health.ok !== true || health.error !== undefined) return null;
  if (!isStringArray(health.backends)) return null;
  if (health.gpu !== undefined && health.gpu !== null && !isPlainObject(health.gpu)) return null;
  const gpu = health.gpu ?? {};
  if (gpu.name !== undefined && gpu.name !== null && typeof gpu.name !== "string") return null;
  if (health.busy !== undefined && typeof health.busy !== "boolean") return null;
  if (health.colabRuntime !== undefined && typeof health.colabRuntime !== "boolean") return null;
  if (health.local !== undefined && typeof health.local !== "boolean") return null;
  if (health.native !== undefined && health.native !== null && typeof health.native !== "string") return null;
  if (health.models !== undefined && !isStringArray(health.models)) return null;

  const card = typeof gpu.name === "string" ? gpu.name.trim() : "";
  const releases = health.colabRuntime === true;
  const place = releases ? "Colab runtime" : health.local === true ? "Local server" : "Remote runtime";
  const nativePort = health.native === "metal" ? "Metal" : "CUDA";
  // (an older server says "cuda" for what this one calls "native")
  const nativeOffered = health.backends.some((b) => b === "native" || b === "cuda");
  const models = nativeOffered ? (health.models ?? []) : [];
  return { card, releases, place, nativePort, nativeOffered, models };
}

/** Validate a `/down?head=1` response object. */
function parseHeadPayload(data) {
  if (!isPlainObject(data) || data.error !== undefined || !isNonNegInt(data.n)) {
    throw new Error("the runtime returned a malformed stream head");
  }
  if (data.events !== undefined && (!Array.isArray(data.events) || !data.events.every(isPlainObject))) {
    throw new Error("the runtime returned a malformed stream head");
  }
  if (data.folding !== undefined && typeof data.folding !== "boolean") {
    throw new Error("the runtime returned a malformed stream head");
  }
  return data;
}

/** Validate a `/down?since=…` response object against the requested cursor `since`. */
function parseEventsPayload(data, since) {
  if (
    !isPlainObject(data)
    || data.error !== undefined
    || !Array.isArray(data.events)
    || !data.events.every(isPlainObject)
    || !isNonNegInt(data.n)
  ) {
    throw new Error("the runtime returned a malformed event stream");
  }
  if (data.from !== undefined) {
    if (
      !isNonNegInt(data.from)
      || data.from < since
      || data.from > Math.max(data.n, since)
      || data.events.length !== Math.max(0, data.n - data.from)
    ) {
      throw new Error("the runtime returned a malformed event stream");
    }
  } else if (data.events.length > data.n) {
    throw new Error("the runtime returned a malformed event stream");
  }
  if (data.waits !== undefined && typeof data.waits !== "boolean") {
    throw new Error("the runtime returned a malformed event stream");
  }
  if (data.folding !== undefined && typeof data.folding !== "boolean") {
    throw new Error("the runtime returned a malformed event stream");
  }
  return data;
}

/** Validate a `/in` `shutdown` acknowledgement object; returns `null` when malformed or not stopping. */
function parseShutdownPayload(data) {
  if (!isPlainObject(data) || data.ok !== true || data.stopping !== true || data.error !== undefined) {
    return null;
  }
  if (data.unassign !== undefined && typeof data.unassign !== "boolean") return null;
  return { unassign: data.unassign };
}

export const nativeRole = () =>
  ["native", "colab"].includes(new URLSearchParams(location.search).get("backend")) ? "reader" : null;

/**
 * Where a reader's fold runs: LocalFold's native ports on the runtime
 * (python/localfold/worker.py), always. There is no choice on the page - a runtime the
 * notebook could not build a native backend on refuses the fold by saying so (see
 * python/localfold/server.py), rather than folding somewhere slower in silence.
 */
export const remoteBackendChoice = () => "native";
/**
 * ...and which native port that is, as /health says: cuda/ on an NVIDIA card, metal/ on a Mac - the same broker and
 * worker serve a reader's own machine (`localfold serve`).
 */
let nativeName = "CUDA";
export const remoteBackendName = () => nativeName;
// ...and whether a native fold streams its intermediate results to this page while it runs (each trunk pass's
// contact map, the sampler's frames, AF2's passes with their scores) - the reader's choice, on the badge,
// because it is this page that draws them. Measured at under 1% of a fold (python/localfold/worker.py).
let liveChoice = true;
export const remoteLiveChoice = () => liveChoice;

/** Send a control command (`fold`, `stop`, `shutdown`) to the runtime broker. */
export const remoteCommand = (op, payload) => {
  if (typeof op !== "string" || op.trim() === "") {
    return Promise.reject(new TypeError("remoteCommand op must be a non-empty string"));
  }
  return ask("/in", { op, payload });
};

/**
 * What the runtime has said since `since` - held by the broker until there is
 * something (or `waitMs` passes), so a fold's events arrive as they happen and
 * not on the next poll. The answer's `waits` says the broker did hold it: an
 * older one answers at once, and its reader must still pause between asks.
 */
export async function remoteEvents(since, signal, waitMs = 8000) {
  if (!isNonNegInt(since)) {
    throw new RangeError("remoteEvents since must be a non-negative safe integer");
  }
  if (!isNonNegInt(waitMs)) {
    throw new RangeError("remoteEvents waitMs must be a non-negative safe integer");
  }
  return await withRequestSignal({ signal }, async (requestSignal) => {
    const answer = await fetchWithSignal(door("/down", `&since=${since}&wait=${waitMs}`), {}, requestSignal);
    if (!answer.ok) {
      cancelBody(answer);
      throw new Error(`the runtime answered ${answer.status} while folding`);
    }
    return parseEventsPayload(await answer.json(), since);
  });
}

function fetchHead(signal, timeoutMs) {
  return withRequestSignal({ signal, timeoutMs }, async (requestSignal) => {
    const answer = await fetchWithSignal(door("/down", "&head=1"), {}, requestSignal);
    if (!answer.ok) {
      cancelBody(answer);
      throw new Error(`the runtime answered ${answer.status}`);
    }
    return parseHeadPayload(await answer.json());
  });
}

/** ...and where the stream stands, without being handed it. */
export async function remoteHead(signal) {
  return fetchHead(signal);
}

/* ------------------------------------------- ...and whose GPU this page is using */

/** Show native-only `<option data-native-model>` items offered by this server, resetting hidden selections. */
function syncNativeModelOptions(models) {
  const offered = new Set(models);
  const nativeOptions = Array.from(document.querySelectorAll("option[data-native-model]"));
  for (const option of nativeOptions) {
    option.hidden = !offered.has(option.dataset.nativeModel);
  }
  const selects = new Set(nativeOptions.map((option) => option.closest("select")).filter(Boolean));
  for (const select of selects) {
    const options = Array.from(select.options ?? []);
    const current = select.selectedOptions?.[0]
      ?? (Number.isInteger(select.selectedIndex) && select.selectedIndex >= 0 ? options[select.selectedIndex] : undefined)
      ?? options.find((candidate) => candidate.value === select.value);
    if (current === undefined || !current.hidden) continue;
    // ...and one chosen (a link, a restored session) that this server does not have goes back to its select's
    // default, with the change it would have fired - not left selected and invisible
    const preferred = select.querySelector("option[selected]");
    const fallback = (preferred && !preferred.hidden && !preferred.disabled ? preferred : null)
      ?? options.find((candidate) => !candidate.hidden && !candidate.disabled);
    if (fallback !== undefined && select.value !== fallback.value) {
      select.value = fallback.value;
      select.dispatchEvent(new Event("change", { bubbles: true }));
    }
  }
}

function buildStatusLine(releases, place) {
  if (place === "Local server") {
    return "The local fold server has been stopped and its GPU freed. This page is"
      + " now showing what it already has; run `localfold serve` again to fold natively.";
  }
  return (releases
    ? "The Colab runtime has been released - the machine is handed back"
      + " and the notebook is disconnected."
    // 🔴 AND WHERE IT CANNOT BE HANDED BACK, SAY WHAT IS LEFT TO DO.
    // Reported as "hitting disconnect did not disconnect the runtime" -
    // which is true of a runtime started before this existed, and of any
    // host that is not Colab. A line that stops at "the service is
    // stopped" leaves a reader thinking the machine went with it.
    : "The fold service has been stopped and its GPU freed. This runtime"
      + " cannot hand its machine back - if it is a Colab one, run the"
      + " notebook's cell again to pick this up, or use Runtime >"
      + " Disconnect and delete runtime.")
    + " This page is now showing what it already has; the notebook's link"
    + " starts a new one.";
}

let activeStop = null;

/**
 * SAY THAT THIS PAGE IS FOLDING SOMEWHERE ELSE, AND OFFER THE WAY BACK.
 *
 * 🔴 NOTHING ON THE PAGE SAID SO. `?backend=native` is in the URL and the fold
 * happens on a machine the reader cannot see - so a tab left open after the
 * notebook was closed looks exactly like a tab that folds here, and the first
 * news of the difference is a fold that goes nowhere. The badge is the one
 * place that answers "where does Fold run" and "is that thing still there".
 *
 * 🔴 BUILT, NOT MARKED UP, so index.html carries nothing for a mode it is
 * usually not in - and so a page served from anywhere gets it. Same rule as
 * py2Dmol's own tab strip.
 *
 * 🔴 AND THE HEARTBEAT IS THE BROKER ANSWERING `/down?head=1`, which costs it
 * nothing: a runtime that has gone (a closed notebook, a recycled VM) takes the
 * server with it, and three unanswered asks in a row say so. `/health` is
 * asked until it answers once, for the card's name and what it offers.
 */
function installNativeStatus() {
  if (document.getElementById("native-status") !== null) return;
  if (activeStop !== null) {
    activeStop();
    activeStop = null;
  }

  devSourceIs("the remote runtime");
  const head = document.querySelector(".page-head-fold") ?? document.body;
  const badge = document.createElement("div");
  badge.id = "native-status";
  badge.className = "native-status";
  const dot = document.createElement("span");
  dot.className = "native-dot";
  const said = document.createElement("span");
  said.className = "native-said";
  said.textContent = "Remote runtime";
  const leave = document.createElement("button");
  leave.type = "button";
  leave.className = "btn btn-grey btn-small";
  leave.textContent = "Disconnect";
  // 🔴 IT STOPS THE SERVICE, WHICH IS WHAT FREES THE CARD. Walking away from
  // the runtime and leaving it folding for nobody is not disconnecting - the
  // worker on that machine holds the GPU for as long as it lives. What this
  // CANNOT do is end the Colab runtime itself: that machine belongs to the
  // notebook, and only its own Runtime menu releases it. The title says so,
  // because a button that half-does what its name says is worse than one that
  // says what it does.
  leave.title = "Stop the fold service on the runtime and free its GPU. This"
    + " page keeps what it has already folded. The notebook itself stays open -"
    + " Runtime > Disconnect and delete runtime releases the machine.";
  // (hidden until /health says where the server is: on the reader's own machine it is not offered - the page's
  // own Stop ends a fold there, and the server is stopped where it was started, with Ctrl-C)
  leave.hidden = true;
  badge.append(dot, said, leave);
  // 🔴 IN THE MIDDLE, IN ITS OWN SLOT, rather than appended to the head. The
  // head is `space-between` with a title and the actions, so a third child
  // pushed Fold and Add entity out of the place a reader had already learnt.
  // A stretching slot between them takes the leftover width and centres the
  // badge in it; the buttons do not move.
  const slot = document.createElement("div");
  slot.className = "native-status-slot";
  slot.append(badge);
  const actions = head.querySelector(".fold-actions");
  if (actions === null) head.append(slot);
  else head.insertBefore(slot, actions);

  // 🔴 ASKED UNTIL IT ANSWERS ONCE, AND THEN NOT AGAIN: the card and offered
  // backends do not change while the service lives, and a single attempt at
  // load lost the race often enough that the badge read "Colab runtime" with
  // no card. Tracking `healthLoaded` separately from `card` also stops
  // CPU-only / GPU-less servers from re-polling `/health` forever.
  let healthLoaded = false;
  let card = "";
  let releases = false;
  let place = "Remote runtime";
  let nativeOffered = null;
  let folding = false;
  let beating = 0;
  let misses = 0;
  let stopped = false;
  let beatInFlight = false;
  let beatEpoch = 0;
  let beatController = null;

  const stopBeating = () => {
    if (beating !== 0) clearInterval(beating);
    beating = 0;
    beatEpoch += 1;
    if (beatController !== null) {
      beatController.abort();
      beatController = null;
    }
  };
  activeStop = stopBeating;

  const applyHealth = (parsed) => {
    card = parsed.card;
    releases = parsed.releases;
    place = parsed.place;
    nativeName = parsed.nativePort;
    nativeOffered = parsed.nativeOffered;
    leave.hidden = place === "Local server";
    syncNativeModelOptions(parsed.models);

    if (nativeOffered && !badge.querySelector(".native-live")) {
      // 🔴 LIVE PREVIEW, ON THE PAGE AND NOT IN THE NOTEBOOK: it decides what this page draws, so it
      // is set here, per fold, by whoever is watching
      const live = document.createElement("label");
      live.className = "native-live";
      live.title = `Live preview: stream a ${nativeName} fold's intermediate results as it runs - each trunk`
        + " pass's contact map, the sampler's frames, AlphaFold 2's passes with their scores. Off, the"
        + " page shows the finished fold only. Measured at under 1% of a fold.";
      const box = document.createElement("input");
      box.type = "checkbox";
      // 🔴 ON AT EVERY LOAD, NOT REMEMBERED: it was kept in localStorage, which is per ORIGIN, so a Colab runtime
      // and `localfold serve` on 127.0.0.1 each kept their own - one page read Live on, the other off, with nothing
      // to say why. Unchecking lasts for this visit.
      box.checked = true;
      liveChoice = true;
      try { localStorage.removeItem("localfold.nativeLive"); localStorage.removeItem("localfold.colabLive"); }
      catch (cause) { /* nothing was kept */ }
      box.addEventListener("change", () => { liveChoice = box.checked; });
      live.append(box, document.createTextNode(" Live"));
      badge.insertBefore(live, leave);
    }
    leave.title = releases
      ? "Stop folding here and release this Colab machine: the service"
        + " stops, its GPU is freed and the runtime is unassigned. This page"
        + " keeps what it has already folded."
      : "Stop the fold service on the runtime and free its GPU. This page"
        + " keeps what it has already folded.";
    // ...and the timing report is headed with it, because the rows in it
    // were recorded on that card and not on this one.
    if (card !== "") devSourceIs(`the ${place.toLowerCase()} · ${card} · ${nativeName}`);
  };

  const nameTheCard = async (signal, myEpoch) => {
    if (healthLoaded || stopped || myEpoch !== beatEpoch) return;
    try {
      const raw = await withRequestSignal({ signal, timeoutMs: HEALTH_TIMEOUT_MS }, async (requestSignal) => {
        const answer = await fetchWithSignal(door("/health"), {}, requestSignal);
        if (stopped || myEpoch !== beatEpoch || !answer.ok) {
          cancelBody(answer);
          return null;
        }
        return await answer.json();
      });
      if (raw === null || stopped || myEpoch !== beatEpoch) return;
      const parsed = parseHealthPayload(raw);
      if (parsed === null) return;
      healthLoaded = true;
      applyHealth(parsed);
    } catch (cause) { /* the pulse below is what matters; this is its name */ }
  };

  // 🔴 AND THE PULSE STOPS WHEN THERE IS NOTHING LEFT TO ASK. The badge polled
  // every three seconds for the life of the tab, so after Disconnect it went
  // on knocking at a service that was shutting down - 403, then 500 after
  // 500, in a console a reader was reading to find out whether Disconnect had
  // worked. Two ways to stop: being told (below), and a handful of failures
  // in a row, which is the runtime having gone without being told.
  const beat = async () => {
    if (stopped || beatInFlight) return;
    beatInFlight = true;
    const myEpoch = beatEpoch;
    const controller = typeof AbortController === "function" ? new AbortController() : null;
    beatController = controller;
    // 🔴 COUNTED WHERE IT HAPPENS. A wrapper on `window.fetch` was the
    // obvious way to watch this from outside and it measured ZERO while the
    // badge was visibly updating - so what a gate (or a reader in the
    // console) can read is the pulse's own count, which cannot be wrong
    // about whether the pulse is running.
    window.__nativeBeats = (window.__nativeBeats ?? 0) + 1;
    try {
      await nameTheCard(controller?.signal, myEpoch);
      if (stopped || myEpoch !== beatEpoch) return;
      const head2 = await fetchHead(controller?.signal, HEAD_TIMEOUT_MS);
      if (stopped || myEpoch !== beatEpoch) return;
      folding = head2.folding === true;
      misses = 0;
      badge.dataset.state = "live";
      said.textContent = `${place}${card ? ` · ${card}` : ""}`
        + (nativeOffered === false ? " · no native backend" : ` · ${nativeName}`);
      leave.textContent = folding ? "Stop & disconnect" : "Disconnect";
    } catch (cause) {
      if (stopped || myEpoch !== beatEpoch) return;
      badge.dataset.state = "gone";
      said.textContent = `${place} · unreachable`;
      misses += 1;
      if (misses >= 3) stopBeating();
    } finally {
      if (beatController === controller) beatController = null;
      beatInFlight = false;
    }
  };

  void beat();
  beating = setInterval(() => void beat(), POLL_INTERVAL_MS);

  leave.addEventListener("click", async () => {
    if (stopped) return;
    stopped = true;
    leave.disabled = true;
    // 🔴 STOP THE PULSE IMMEDIATELY, BEFORE ASKING THE SERVER TO SHUT DOWN,
    // so no heartbeat fires against a dying server or resolves late to corrupt
    // the disconnected badge.
    stopBeating();
    // 🔴 THE FOLD FIRST, THEN THE SERVICE, so nothing is left finishing a fold
    // nobody will read.
    if (folding) await ask("/in", { op: "stop", payload: null }, { timeoutMs: STOP_TIMEOUT_MS }).catch(() => {});
    const shutdown = await ask("/in", { op: "shutdown", payload: null }, { timeoutMs: SHUTDOWN_TIMEOUT_MS })
      .then(parseShutdownPayload, () => null);
    if (shutdown === null) {
      stopped = false;
      leave.disabled = false;
      leave.textContent = "Retry disconnect";
      badge.dataset.state = "gone";
      said.textContent = `${place} · disconnect failed`;
      const line = document.getElementById("status-message");
      if (line !== null) {
        line.textContent = "Could not confirm that the runtime stopped. Click Retry disconnect or stop it from the runtime.";
      }
      return;
    }
    if (typeof shutdown.unassign === "boolean") {
      releases = shutdown.unassign;
      if (releases) place = "Colab runtime";
    }
    // 🔴 AND THIS PAGE DOES NOT RELOAD, because the server it was served BY is
    // the thing that just stopped. Everything it needs is already here: the
    // bundle, the viewer, and weights that come from huggingface rather than
    // from the runtime - so dropping the parameters with `replaceState` is the
    // whole of coming home. A navigate would have asked a dead server for the
    // page and got nothing.
    history.replaceState({}, "", location.pathname);
    // 🔴 THE PAGE DOES NOT START FOLDING HERE INSTEAD. The reader ended the
    // service; a page that quietly took the work over would be answering a
    // question nobody asked, on a laptop that may be nothing like the card
    // they were using. What is left is what they still want: the structure,
    // the plots and the downloads of what was already folded.
    document.dispatchEvent(new CustomEvent("localfold-runtime-stopped", {
      detail: { why: place === "Local server"
        ? "the local server was stopped from this page - run `localfold serve` again to fold natively"
        : place === "Colab runtime"
          ? "the Colab runtime was stopped from this page - open the notebook's link again to fold"
          : `the ${place.toLowerCase()} was stopped from this page - open its link again to fold` },
    }));
    badge.dataset.state = "gone";
    badge.textContent = "";
    const dot2 = document.createElement("span");
    dot2.className = "native-dot";
    const gone = document.createElement("span");
    gone.className = "native-said";
    gone.textContent = releases ? "Colab runtime · released" : `${place} · stopped`;
    badge.append(dot2, gone);
    const line = document.getElementById("status-message");
    if (line !== null) line.textContent = buildStatusLine(releases, place);
  });
}

/** The badge, on a reader's page. Called once, by app/app.js. */
export function installNativeBridge() {
  if (nativeRole() === "reader") installNativeStatus();
}
