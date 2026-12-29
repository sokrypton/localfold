/**
 * Entity list DOM lifecycle and type-change cleanup (`app/entity-ui.js`).
 */
import { describe, expect, it } from "../js/test/harness.js";
import { createEntityList } from "../app/entity-ui.js";
import { entitiesProblem } from "../js/fold/input/entities.js";

function createFakeDom() {
  const docListeners = new Map();
  const makeEl = (tag) => {
    const listeners = new Map();
    const attrs = new Map();
    const classes = new Set();
    const el = {
      tagName: tag.toUpperCase(),
      children: [],
      parent: null,
      dataset: {},
      value: "",
      type: "",
      textContent: "",
      innerHTML: "",
      title: "",
      placeholder: "",
      disabled: false,
      hidden: false,
      scrollTop: 0,
      rows: 0,
      spellcheck: false,
      get className() { return [...classes].join(" "); },
      set className(v) {
        classes.clear();
        for (const part of String(v).split(/\s+/).filter(Boolean)) classes.add(part);
      },
      classList: {
        add: (...names) => { for (const name of names) classes.add(name); },
        contains: (name) => classes.has(name),
      },
      setAttribute: (k, v) => attrs.set(k, String(v)),
      getAttribute: (k) => attrs.get(k) ?? null,
      addEventListener: (event, fn) => {
        if (!listeners.has(event)) listeners.set(event, new Set());
        listeners.get(event).add(fn);
      },
      removeEventListener: (event, fn) => { listeners.get(event)?.delete(fn); },
      dispatch: (event, payload = {}) => {
        const evt = { stopPropagation() {}, preventDefault() {}, ...payload };
        for (const fn of [...(listeners.get(event) ?? [])]) fn(evt);
      },
      append: (...nodes) => {
        for (const node of nodes) {
          if (typeof node === "string") { el.children.push(node); continue; }
          if (node.parent) node.remove();
          node.parent = el;
          el.children.push(node);
        }
      },
      replaceChildren: (...nodes) => {
        for (const child of el.children) {
          if (typeof child === "object" && child !== null) child.parent = null;
        }
        el.children = [];
        el.append(...nodes);
      },
      remove: () => {
        if (el.parent === null) return;
        const idx = el.parent.children.indexOf(el);
        if (idx >= 0) el.parent.children.splice(idx, 1);
        el.parent = null;
      },
      focus: () => {},
      get lastElementChild() {
        for (let i = el.children.length - 1; i >= 0; i -= 1) {
          if (typeof el.children[i] === "object" && el.children[i] !== null) return el.children[i];
        }
        return null;
      },
      querySelector: (selector) => el.querySelectorAll(selector)[0] ?? null,
      querySelectorAll: (selector) => {
        const cls = selector.startsWith(".") ? selector.slice(1) : null;
        const found = [];
        const walk = (node) => {
          for (const child of node.children) {
            if (typeof child !== "object" || child === null) continue;
            if (cls !== null ? child.classList.contains(cls) : child.tagName === selector.toUpperCase()) {
              found.push(child);
            }
            walk(child);
          }
        };
        walk(el);
        return found;
      },
    };
    return el;
  };

  const doc = {
    createElement: makeEl,
    createTextNode: (text) => String(text),
    addEventListener: (event, fn) => {
      if (!docListeners.has(event)) docListeners.set(event, new Set());
      docListeners.get(event).add(fn);
    },
    removeEventListener: (event, fn) => { docListeners.get(event)?.delete(fn); },
    dispatch: (event, payload = {}) => {
      for (const fn of [...(docListeners.get(event) ?? [])]) fn(payload);
    },
    listenerCount: (event) => docListeners.get(event)?.size ?? 0,
  };
  return { doc, makeEl };
}

function withFakeDom(fn) {
  const previous = globalThis.document;
  const dom = createFakeDom();
  globalThis.document = dom.doc;
  try {
    return fn(dom);
  } finally {
    if (previous === undefined) delete globalThis.document;
    else globalThis.document = previous;
  }
}

describe("entity list row type changes", () => {
  it("clears protein-only template, msa, and modifications when switching away from protein", () => {
    withFakeDom(({ makeEl }) => {
      const container = makeEl("div");
      const addButton = makeEl("button");
      const list = createEntityList(container, addButton, {
        initial: [{
          type: "protein",
          value: "ACGT",
          copies: 1,
          modifications: [],
          template: { kind: "pdb", source: "1abc_A" },
          msa: "none",
        }],
      });

      const typeSelect = container.querySelector(".entity-type");
      typeSelect.value = "dna";
      typeSelect.dispatch("change");

      const [dna] = list.read();
      expect(dna.type).toBe("dna");
      expect(dna.value).toBe("ACGT");
      expect(dna.template).toBe(undefined);
      expect(dna.msa).toBe(undefined);
      expect(dna.modifications).toEqual([]);
      expect(entitiesProblem(list.read())).toBe(null);
    });
  });
});

describe("entity list Options popup lifecycle", () => {
  it("cleans up an open popup and its document keydown listener when render detaches rows", () => {
    withFakeDom(({ doc, makeEl }) => {
      const container = makeEl("div");
      const addButton = makeEl("button");
      let changes = 0;
      createEntityList(container, addButton, {
        initial: [{ type: "protein", value: "ACDE", copies: 1 }],
        onChange: () => { changes += 1; },
      });

      // Open the Options popup on row 0.
      container.querySelector(".entity-options").dispatch("click");
      expect(container.querySelector(".entity-popup") !== null).toBe(true);
      expect(doc.listenerCount("keydown")).toBe(1);

      // Adding an entity triggers render() while the popup is open.
      changes = 0;
      addButton.dispatch("click");
      expect(changes).toBe(1);
      expect(container.querySelector(".entity-popup")).toBe(null);
      expect(doc.listenerCount("keydown")).toBe(0);

      // Pressing Escape afterwards must not trigger a stale close/render.
      doc.dispatch("keydown", { key: "Escape" });
      expect(changes).toBe(1);

      // Clicking Options on a freshly rendered row opens on the first click.
      container.querySelector(".entity-options").dispatch("click");
      expect(container.querySelector(".entity-popup") !== null).toBe(true);
      expect(doc.listenerCount("keydown")).toBe(1);

      // Normal Escape close still dismisses and triggers a single render/onChange.
      changes = 0;
      doc.dispatch("keydown", { key: "Escape" });
      expect(container.querySelector(".entity-popup")).toBe(null);
      expect(doc.listenerCount("keydown")).toBe(0);
      expect(changes).toBe(1);
    });
  });
});
