import test from "node:test";
import assert from "node:assert/strict";

const MODULE_URL = new URL("../app/native-bridge.js", import.meta.url).href;

/** Minimal in-memory DOM harness covering the subset used by `app/native-bridge.js`. */
function createDom({ search = "?backend=native&t=tok123", selectModels = [] } = {}) {
  const byId = new Map();
  const docListeners = new Map();
  const dispatched = [];

  class FakeElement {
    constructor(tag) {
      this.tagName = tag.toUpperCase();
      this.children = [];
      this.parent = null;
      this.dataset = {};
      this.className = "";
      this.hidden = false;
      this.disabled = false;
      this.type = "";
      this.title = "";
      this.value = "";
      this.checked = false;
      this._text = "";
      this._id = "";
      this._attrs = new Map();
      this._listeners = new Map();
    }
    get id() { return this._id; }
    set id(val) {
      if (this._id) byId.delete(this._id);
      this._id = String(val);
      if (this._id) byId.set(this._id, this);
    }
    get textContent() {
      if (this.children.length === 0) return this._text;
      return this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join("");
    }
    set textContent(val) {
      this._text = String(val);
      this.children = [];
    }
    setAttribute(k, v) { this._attrs.set(k, String(v)); }
    hasAttribute(k) { return this._attrs.has(k); }
    append(...nodes) {
      for (const node of nodes) {
        if (node && typeof node === "object") node.parent = this;
        this.children.push(node);
      }
    }
    insertBefore(node, ref) {
      if (node && typeof node === "object") node.parent = this;
      const idx = this.children.indexOf(ref);
      if (idx === -1) this.children.push(node);
      else this.children.splice(idx, 0, node);
    }
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push(fn);
    }
    dispatchEvent(event) {
      for (const fn of this._listeners.get(event.type) ?? []) fn(event);
      return true;
    }
    click() {
      for (const fn of this._listeners.get("click") ?? []) fn({ type: "click" });
    }
    closest(selector) {
      let cur = this;
      while (cur) {
        if (matches(cur, selector)) return cur;
        cur = cur.parent;
      }
      return null;
    }
    querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
    querySelectorAll(selector) {
      const out = [];
      const walk = (node) => {
        for (const child of node.children) {
          if (typeof child === "string") continue;
          if (matches(child, selector)) out.push(child);
          walk(child);
        }
      };
      walk(this);
      return out;
    }
  }

  function matches(el, selector) {
    if (!el || typeof el === "string") return false;
    if (selector.startsWith(".")) return el.className.split(/\s+/).includes(selector.slice(1));
    if (selector.startsWith("#")) return el.id === selector.slice(1);
    if (selector === "option[data-native-model]") {
      return el.tagName === "OPTION" && el.dataset.nativeModel !== undefined;
    }
    if (selector === "option[selected]") {
      return el.tagName === "OPTION" && el.hasAttribute("selected");
    }
    return el.tagName === selector.toUpperCase();
  }

  const body = new FakeElement("body");
  const head = new FakeElement("div");
  head.className = "page-head-fold";
  const actions = new FakeElement("div");
  actions.className = "fold-actions";
  head.append(actions);
  const statusLine = new FakeElement("div");
  statusLine.id = "status-message";
  body.append(head, statusLine);

  const selects = [];
  for (const spec of selectModels) {
    const select = new FakeElement("select");
    select.options = [];
    for (const optSpec of spec.options) {
      const opt = new FakeElement("option");
      opt.value = optSpec.value;
      if (optSpec.nativeModel !== undefined) opt.dataset.nativeModel = optSpec.nativeModel;
      if (optSpec.selected) opt.setAttribute("selected", "");
      if (optSpec.disabled) opt.disabled = true;
      select.append(opt);
      select.options.push(opt);
    }
    select.value = spec.value ?? select.options[0]?.value ?? "";
    body.append(select);
    selects.push(select);
  }

  const document = {
    body,
    createElement: (tag) => new FakeElement(tag),
    createTextNode: (text) => String(text),
    getElementById: (id) => byId.get(id) ?? null,
    querySelector: (sel) => body.querySelector(sel),
    querySelectorAll: (sel) => body.querySelectorAll(sel),
    addEventListener: (type, fn) => {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    dispatchEvent: (event) => {
      dispatched.push(event);
      for (const fn of docListeners.get(event.type) ?? []) fn(event);
      return true;
    },
  };

  const loc = { pathname: "/index.html", search };
  const replaced = [];
  const history = {
    replaceState: (_state, _title, url) => {
      replaced.push(url);
      const qIdx = String(url).indexOf("?");
      loc.search = qIdx === -1 ? "" : String(url).slice(qIdx);
    },
  };

  return { document, location: loc, history, selects, statusLine, dispatched, replaced };
}

function makeResponse({ ok = true, status = 200, json, jsonReject } = {}) {
  let cancelled = false;
  let jsonCalls = 0;
  return {
    ok,
    status,
    body: {
      cancel: async () => { cancelled = true; },
    },
    json: async () => {
      jsonCalls += 1;
      if (jsonReject) throw jsonReject;
      return json;
    },
    get cancelled() { return cancelled; },
    get jsonCalls() { return jsonCalls; },
  };
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

async function flush(turns = 8) {
  for (let i = 0; i < turns; i += 1) await Promise.resolve();
}

let importNonce = 0;

async function withEnv({ search, selectModels, fetchImpl, fakeTimeouts = false }, fn) {
  const dom = createDom({ search, selectModels });
  const intervals = new Map();
  const timers = new Map();
  let nextIntervalId = 1;
  let nextTimerId = 1;
  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    location: globalThis.location,
    history: globalThis.history,
    fetch: globalThis.fetch,
    localStorage: globalThis.localStorage,
    setInterval: globalThis.setInterval,
    clearInterval: globalThis.clearInterval,
    setTimeout: globalThis.setTimeout,
    clearTimeout: globalThis.clearTimeout,
  };
  const win = {};
  globalThis.window = win;
  globalThis.document = dom.document;
  globalThis.location = dom.location;
  globalThis.history = dom.history;
  globalThis.fetch = fetchImpl;
  globalThis.localStorage = { removeItem() {} };
  globalThis.setInterval = (cb) => {
    const id = nextIntervalId++;
    intervals.set(id, cb);
    return id;
  };
  globalThis.clearInterval = (id) => {
    intervals.delete(id);
  };
  if (fakeTimeouts) {
    globalThis.setTimeout = (cb, ms) => {
      const id = nextTimerId++;
      timers.set(id, { cb, ms });
      return id;
    };
    globalThis.clearTimeout = (id) => {
      timers.delete(id);
    };
  }

  try {
    const mod = await import(`${MODULE_URL}?case=${++importNonce}`);
    const tickAll = async () => {
      for (const cb of [...intervals.values()]) cb();
      await flush(12);
    };
    const fireTimeouts = async () => {
      for (const [id, entry] of [...timers.entries()]) {
        timers.delete(id);
        entry.cb();
      }
      await flush(12);
    };
    return await fn({ mod, dom, win, intervals, timers, tickAll, fireTimeouts });
  } finally {
    intervals.clear();
    timers.clear();
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

test("non-OK and malformed /health responses do not mutate badge or models, then recover on retry", async () => {
  const nonOk = makeResponse({ ok: false, status: 403, json: { error: "token" } });
  const badPayloads = [
    null,
    [],
    "ok",
    {},
    { ok: false, backends: ["native"] },
    { ok: null, backends: ["native"] },
    { ok: 0, backends: ["native"] },
    { ok: "false", backends: ["native"] },
    { ok: true },
    { ok: true, backends: ["native"], error: "down" },
    { ok: true, backends: ["native"], gpu: "A100" },
    { ok: true, backends: ["native"], gpu: { name: 42 } },
    { ok: true, backends: ["native"], busy: "yes" },
    { ok: true, backends: ["native"], colabRuntime: "yes" },
    { ok: true, backends: ["native"], local: 1 },
    { ok: true, backends: ["native"], native: 123 },
    { ok: true, backends: "native" },
    { ok: true, backends: ["native"], models: [123] },
  ];
  const valid = makeResponse({
    ok: true,
    status: 200,
    json: {
      ok: true,
      colabRuntime: true,
      backends: ["cuda"],
      native: "cuda",
      models: ["ef2"],
      gpu: { name: "Tesla T4" },
    },
  });
  const healthQueue = [nonOk, ...badPayloads.map((json) => makeResponse({ json })), valid];
  let healthHits = 0;

  await withEnv({
    selectModels: [{
      value: "ef2",
      options: [
        { value: "af3", selected: true },
        { value: "ef2", nativeModel: "ef2" },
      ],
    }],
    fetchImpl: async (url) => {
      if (url.startsWith("/health")) {
        healthHits += 1;
        return healthQueue.shift();
      }
      if (url.startsWith("/down")) {
        return makeResponse({ json: { events: [], n: 1, folding: false } });
      }
      throw new Error(`unexpected fetch ${url}`);
    },
  }, async ({ mod, dom, tickAll }) => {
    let changes = 0;
    dom.selects[0].addEventListener("change", () => { changes += 1; });

    mod.installNativeBridge();
    await flush(12);

    // 403 /health must cancel body, skip json(), and preserve selection & hidden leave button.
    assert.equal(nonOk.cancelled, true);
    assert.equal(nonOk.jsonCalls, 0);
    assert.equal(dom.selects[0].value, "ef2");
    assert.equal(changes, 0);
    const badge = dom.document.getElementById("native-status");
    const leave = badge.querySelector("button");
    assert.equal(leave.hidden, true);
    assert.equal(badge.querySelector(".native-live"), null);

    // Every malformed 200 /health payload must be ignored without corrupting state.
    for (let i = 0; i < badPayloads.length; i += 1) {
      await tickAll();
      assert.equal(dom.selects[0].value, "ef2");
      assert.equal(changes, 0);
      assert.equal(leave.hidden, true);
      assert.equal(badge.querySelector(".native-live"), null);
    }

    // Next valid /health latches once and applies Colab + legacy "cuda" backend + model visibility.
    await tickAll();
    assert.equal(badge.dataset.state, "live");
    assert.equal(badge.querySelector(".native-said").textContent, "Colab runtime · Tesla T4 · CUDA");
    assert.equal(leave.hidden, false);
    assert.ok(badge.querySelector(".native-live") !== null);
    assert.equal(dom.selects[0].options[1].hidden, false);

    // Further beats must not re-poll /health once latched.
    const hitsAfterLatch = healthHits;
    await tickAll();
    assert.equal(healthHits, hitsAfterLatch);
  });
});

test("CPU-only /health with empty GPU latches once, hides native models, and picks a visible fallback", async () => {
  let healthHits = 0;
  await withEnv({
    selectModels: [
      {
        value: "ef2-fast",
        options: [
          { value: "ef2-fast", nativeModel: "ef2-fast" },
          { value: "ef2", nativeModel: "ef2", selected: true },
          { value: "disabled-opt", disabled: true },
          { value: "af3" },
        ],
      },
      {
        value: "ef2",
        options: [
          { value: "ef2", nativeModel: "ef2" },
          { value: "disabled-only", disabled: true },
        ],
      },
    ],
    fetchImpl: async (url) => {
      if (url.startsWith("/health")) {
        healthHits += 1;
        return makeResponse({ json: { ok: true, gpu: null, backends: [], models: [] } });
      }
      return makeResponse({ json: { n: 0, folding: false } });
    },
  }, async ({ mod, dom, tickAll }) => {
    let changes = 0;
    let changesSecond = 0;
    dom.selects[0].addEventListener("change", () => { changes += 1; });
    dom.selects[1].addEventListener("change", () => { changesSecond += 1; });

    mod.installNativeBridge();
    await flush(12);

    const badge = dom.document.getElementById("native-status");
    assert.equal(healthHits, 1);
    assert.equal(badge.querySelector(".native-said").textContent, "Remote runtime · no native backend");
    assert.equal(badge.querySelector(".native-live"), null);
    // Two-pass fallback skipped both hidden native options (including [selected] ef2) and disabled option.
    assert.equal(dom.selects[0].options[0].hidden, true);
    assert.equal(dom.selects[0].options[1].hidden, true);
    assert.equal(dom.selects[0].value, "af3");
    assert.equal(changes, 1);
    // Select with no visible enabled fallback leaves its value untouched and fires no change event.
    assert.equal(dom.selects[1].options[0].hidden, true);
    assert.equal(dom.selects[1].value, "ef2");
    assert.equal(changesSecond, 0);

    // Subsequent beats must NOT re-poll /health even though gpu.name is empty.
    await tickAll();
    await tickAll();
    assert.equal(healthHits, 1);
  });
});

test("local Metal server hides Disconnect, sets Metal backend name, and ignores duplicate installNativeBridge", async () => {
  await withEnv({
    search: "?backend=native",
    fetchImpl: async (url) => {
      assert.ok(!url.includes("t="), `expected no token in ${url}`);
      if (url === "/health") {
        return makeResponse({
          json: { ok: true, local: true, native: "metal", backends: ["native"], models: [], gpu: { name: "Apple M2" } },
        });
      }
      return makeResponse({ json: { n: 0, folding: false } });
    },
  }, async ({ mod, dom, intervals }) => {
    mod.installNativeBridge();
    mod.installNativeBridge();
    await flush(12);

    assert.equal(intervals.size, 1);
    assert.equal(dom.document.querySelectorAll("#native-status").length, 1);
    assert.equal(mod.remoteBackendName(), "Metal");
    const badge = dom.document.getElementById("native-status");
    assert.equal(badge.querySelector(".native-said").textContent, "Local server · Apple M2 · Metal");
    assert.equal(badge.querySelector("button").hidden, true);
  });
});

test("remoteCommand, remoteHead, and remoteEvents validate arguments, errors, and malformed payloads", async () => {
  const responses = [];
  await withEnv({
    fetchImpl: async (_url, opts) => {
      if (opts?.signal?.aborted) {
        const err = new Error("aborted");
        err.name = "AbortError";
        throw err;
      }
      return responses.shift();
    },
  }, async ({ mod }) => {
    await assert.rejects(() => mod.remoteCommand("", null), TypeError);
    await assert.rejects(() => mod.remoteCommand(123, null), TypeError);

    responses.push(makeResponse({ ok: false, status: 429, json: { error: "one GPU, one fold" } }));
    await assert.rejects(() => mod.remoteCommand("fold", {}), /one GPU, one fold/);

    responses.push(makeResponse({ ok: false, status: 502, json: null }));
    await assert.rejects(() => mod.remoteCommand("fold", {}), /the broker answered 502/);

    responses.push(makeResponse({ ok: true, status: 200, json: null }));
    await assert.rejects(() => mod.remoteCommand("fold", {}), /malformed/);

    responses.push(makeResponse({ ok: true, status: 200, json: { ok: true, backend: "cuda" } }));
    assert.deepEqual(await mod.remoteCommand("fold", {}), { ok: true, backend: "cuda" });

    // remoteHead validation + unread body cancel on non-OK.
    const badHead503 = makeResponse({ ok: false, status: 503, json: {} });
    responses.push(badHead503);
    await assert.rejects(() => mod.remoteHead(), /503/);
    assert.equal(badHead503.cancelled, true);

    for (const bad of [null, [], {}, { error: "bad" }, { folding: false }, { n: -1 }, { n: 1, folding: "yes" }, { n: 0, events: "bad" }, { n: 0, events: [null] }]) {
      responses.push(makeResponse({ json: bad }));
      await assert.rejects(() => mod.remoteHead(), /malformed/);
    }
    responses.push(makeResponse({ json: { n: 5, folding: true } }));
    assert.deepEqual(await mod.remoteHead(), { n: 5, folding: true });

    // remoteEvents argument + payload validation + pre-aborted signal.
    await assert.rejects(() => mod.remoteEvents(-1), RangeError);
    await assert.rejects(() => mod.remoteEvents(0, undefined, 1.5), RangeError);
    await assert.rejects(() => mod.remoteEvents(0, { aborted: true }), { name: "AbortError" });

    const badEv502 = makeResponse({ ok: false, status: 502, json: {} });
    responses.push(badEv502);
    await assert.rejects(() => mod.remoteEvents(0), /502/);
    assert.equal(badEv502.cancelled, true);

    for (const bad of [
      null,
      {},
      { error: "x" },
      { events: "nope", n: 0 },
      { events: [null], n: 1 },
      { events: ["bad"], n: 1 },
      { events: [] },
      { events: [], n: -1 },
      { events: [], n: 0, from: "0" },
      { events: [], n: 0, waits: 1 },
      { events: [], n: 0, folding: "yes" },
      { events: [{ seq: 1 }], n: 5, from: 5 },
      { events: [], n: 100, from: 5 },
      { events: [{ seq: 0 }, { seq: 1 }], n: 1 },
    ]) {
      responses.push(makeResponse({ json: bad }));
      await assert.rejects(() => mod.remoteEvents(0), /malformed/);
    }
    // Cursor consistency against requested `since`: reject backwards `from` and impossible `from > max(n, since)`.
    responses.push(makeResponse({ json: { events: [{ seq: 0 }], n: 1, from: 0 } }));
    await assert.rejects(() => mod.remoteEvents(1), /malformed/);
    responses.push(makeResponse({ json: { events: [], n: 3, from: 6 } }));
    await assert.rejects(() => mod.remoteEvents(5), /malformed/);

    // Legitimate fallen-behind batch (from=4, n=5, 1 event) and legitimate empty `since > n` response.
    responses.push(makeResponse({ json: { events: [{ seq: 4 }], n: 5, from: 4, waits: true, folding: false } }));
    assert.deepEqual(await mod.remoteEvents(0), { events: [{ seq: 4 }], n: 5, from: 4, waits: true, folding: false });
    responses.push(makeResponse({ json: { events: [], n: 3, from: 5, waits: true, folding: false } }));
    assert.deepEqual(await mod.remoteEvents(5), { events: [], n: 3, from: 5, waits: true, folding: false });
  });
});

test("heartbeat prevents overlapping polls, stops after 3 misses, and Disconnect aborts in-flight beat", async () => {
  const firstHealth = deferred();
  const secondHead = deferred();
  let healthCalls = 0;
  let headCalls = 0;
  let abortedSignals = 0;
  const postedOps = [];

  await withEnv({
    fetchImpl: async (url, opts = {}) => {
      if (opts.signal && typeof opts.signal.addEventListener === "function") {
        opts.signal.addEventListener("abort", () => { abortedSignals += 1; }, { once: true });
      }
      if (url.startsWith("/health")) {
        healthCalls += 1;
        return firstHealth.promise;
      }
      if (url.startsWith("/down")) {
        headCalls += 1;
        if (headCalls === 1) return makeResponse({ json: { n: 2, folding: true } });
        return secondHead.promise;
      }
      if (url.startsWith("/in")) {
        const body = JSON.parse(opts.body);
        postedOps.push(body.op);
        if (body.op === "shutdown") {
          return makeResponse({ json: { ok: true, stopping: true, unassign: true } });
        }
        return makeResponse({ json: { ok: true } });
      }
      throw new Error(`unexpected ${url}`);
    },
  }, async ({ mod, dom, win, intervals, tickAll }) => {
    mod.installNativeBridge();
    await flush(4);
    assert.equal(win.__nativeBeats, 1);
    assert.equal(healthCalls, 1);

    // Tick while first beat is still awaiting /health -> must NOT overlap.
    await tickAll();
    assert.equal(win.__nativeBeats, 1);
    assert.equal(healthCalls, 1);

    // Complete first beat (folding: true).
    firstHealth.resolve(makeResponse({
      json: { ok: true, backends: ["native"], gpu: { name: "L4" } },
    }));
    await flush(12);
    const badge = dom.document.getElementById("native-status");
    const leave = badge.querySelector("button");
    assert.equal(badge.dataset.state, "live");
    assert.equal(leave.textContent, "Stop & disconnect");

    // Start second beat and leave /down?head=1 pending while user clicks Disconnect.
    await tickAll();
    assert.equal(headCalls, 2);
    leave.click();
    await flush(12);

    // Disconnect stopped the interval immediately, aborted the in-flight beat, stopped the fold, and shut down.
    assert.equal(intervals.size, 0);
    assert.equal(abortedSignals, 1);
    assert.deepEqual(postedOps, ["stop", "shutdown"]);
    assert.equal(dom.location.search, "");
    assert.equal(dom.dispatched.length, 1);
    assert.equal(dom.dispatched[0].type, "localfold-runtime-stopped");
    assert.equal(badge.dataset.state, "gone");
    assert.equal(badge.querySelector(".native-said").textContent, "Colab runtime · released");
    assert.match(dom.statusLine.textContent, /handed back/);

    // Late resolution of the stale in-flight beat must NOT overwrite the disconnected badge.
    secondHead.resolve(makeResponse({ json: { n: 3, folding: false } }));
    await flush(12);
    assert.equal(badge.dataset.state, "gone");
    assert.equal(badge.querySelector(".native-said").textContent, "Colab runtime · released");
  });

  // 3 consecutive misses stop the heartbeat cleanly.
  await withEnv({
    fetchImpl: async () => makeResponse({ ok: false, status: 500, json: {} }),
  }, async ({ mod, dom, intervals, tickAll }) => {
    mod.installNativeBridge();
    await flush(12);
    assert.equal(intervals.size, 1);
    await tickAll();
    assert.equal(intervals.size, 1);
    await tickAll();
    assert.equal(intervals.size, 0);
    const badge = dom.document.getElementById("native-status");
    assert.equal(badge.dataset.state, "gone");
    assert.equal(badge.querySelector(".native-said").textContent, "Remote runtime · unreachable");
  });
});

test("caller AbortSignal stays live across response.json() and failed Disconnect remains retryable", async () => {
  // 1. remoteEvents forwards caller signal directly and keeps it live during answer.json().
  const caller = new AbortController();
  await withEnv({
    fetchImpl: async (_url, opts = {}) => {
      assert.equal(opts.signal, caller.signal);
      return {
        ok: true,
        status: 200,
        body: { cancel() {} },
        json() {
          return new Promise((_resolve, reject) => {
            opts.signal.addEventListener("abort", () => {
              const err = new Error("body aborted");
              err.name = "AbortError";
              reject(err);
            }, { once: true });
          });
        },
      };
    },
  }, async ({ mod }) => {
    const pending = mod.remoteEvents(0, caller.signal);
    await flush(4);
    caller.abort();
    await assert.rejects(pending, { name: "AbortError" });
  });

  // 2. Stalled /down?head=1 answer.json() is aborted on Disconnect, and a failed shutdown
  //    keeps URL intact, skips localfold-runtime-stopped, and allows Retry disconnect.
  let headBodyAborted = false;
  let shutdownAttempts = 0;
  await withEnv({
    fetchImpl: async (url, opts = {}) => {
      if (url.startsWith("/health")) {
        return makeResponse({
          json: { ok: true, colabRuntime: true, backends: ["native"], gpu: { name: "T4" } },
        });
      }
      if (url.startsWith("/down")) {
        return {
          ok: true,
          status: 200,
          body: { cancel() {} },
          json() {
            return new Promise((_resolve, reject) => {
              opts.signal.addEventListener("abort", () => {
                headBodyAborted = true;
                const err = new Error("body aborted");
                err.name = "AbortError";
                reject(err);
              }, { once: true });
            });
          },
        };
      }
      if (url.startsWith("/in")) {
        shutdownAttempts += 1;
        if (shutdownAttempts === 1) {
          return makeResponse({ ok: false, status: 500, json: { error: "shutdown failed" } });
        }
        if (shutdownAttempts === 2) {
          return makeResponse({ json: { ok: true, stopping: false, unassign: true } });
        }
        if (shutdownAttempts === 3) {
          return makeResponse({ json: { ok: true, stopping: true, unassign: "yes" } });
        }
        return makeResponse({ json: { ok: true, stopping: true, unassign: false } });
      }
      throw new Error(`unexpected ${url}`);
    },
  }, async ({ mod, dom }) => {
    mod.installNativeBridge();
    await flush(8);
    const badge = dom.document.getElementById("native-status");
    const leave = badge.querySelector("button");
    assert.equal(leave.hidden, false);

    // 500, stopping:false, and malformed unassign all keep Disconnect retryable and preserve URL.
    for (let attempt = 1; attempt <= 3; attempt += 1) {
      leave.click();
      await flush(16);
      assert.equal(headBodyAborted, true);
      assert.equal(shutdownAttempts, attempt);
      assert.equal(leave.disabled, false);
      assert.equal(leave.textContent, "Retry disconnect");
      assert.equal(badge.querySelector(".native-said").textContent, "Colab runtime · disconnect failed");
      assert.equal(dom.dispatched.length, 0);
      assert.notEqual(dom.location.search, "");
    }

    // Confirmed shutdown with unassign:false overrides earlier colabRuntime:true release flag.
    leave.click();
    await flush(16);
    assert.equal(shutdownAttempts, 4);
    assert.equal(dom.dispatched.length, 1);
    assert.equal(dom.dispatched[0].type, "localfold-runtime-stopped");
    assert.equal(dom.location.search, "");
    assert.equal(badge.querySelector(".native-said").textContent, "Colab runtime · stopped");
    assert.match(dom.statusLine.textContent, /cannot hand its machine back/);
  });

  // 3. Request timeout fires during stalled response.json() and clears timers on both reject & resolve.
  let healthCalls = 0;
  let healthBodyTimedOut = false;
  await withEnv({
    fakeTimeouts: true,
    fetchImpl: async (url, opts = {}) => {
      if (url.startsWith("/health")) {
        healthCalls += 1;
        if (healthCalls === 1) {
          return {
            ok: true,
            status: 200,
            body: { cancel() {} },
            json() {
              return new Promise((_resolve, reject) => {
                opts.signal.addEventListener("abort", () => {
                  healthBodyTimedOut = true;
                  const err = new Error("timeout aborted");
                  err.name = "AbortError";
                  reject(err);
                }, { once: true });
              });
            },
          };
        }
        return makeResponse({
          json: { ok: true, backends: ["native"], gpu: { name: "A100" } },
        });
      }
      return makeResponse({ json: { events: [], n: 0, folding: false } });
    },
  }, async ({ mod, dom, timers, tickAll, fireTimeouts }) => {
    mod.installNativeBridge();
    await flush(4);
    assert.equal(timers.size, 1);
    await fireTimeouts();
    assert.equal(healthBodyTimedOut, true);
    assert.equal(timers.size, 0);

    await tickAll();
    assert.equal(healthCalls, 2);
    assert.equal(timers.size, 0);
    const badge = dom.document.getElementById("native-status");
    assert.equal(badge.dataset.state, "live");
    assert.equal(badge.querySelector(".native-said").textContent, "Remote runtime · A100 · CUDA");
  });
});
