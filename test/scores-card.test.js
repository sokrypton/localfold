/**
 * Confidence card formatting and frame-tracking invariants (app/scores-card.js).
 */
import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { followActiveFrame, updateScoresCard } from "../app/scores-card.js";

function withMockDocument(fn) {
  const prevDesc = Object.getOwnPropertyDescriptor(globalThis, "document");
  const restore = () => {
    if (prevDesc) Object.defineProperty(globalThis, "document", prevDesc);
    else delete globalThis.document;
  };
  const nodes = new Map();
  for (const id of [
    "predictionScoresBox",
    "metricMeanPlddt",
    "metricPtm",
    "metricIptmCell",
    "metricIptm",
    "metricMultimerCell",
    "metricMultimer",
  ]) {
    nodes.set(id, { textContent: "", style: { display: "" } });
  }
  let getElementCalls = 0;
  Object.defineProperty(globalThis, "document", {
    value: {
      getElementById: (id) => {
        getElementCalls += 1;
        return nodes.get(id) ?? null;
      },
    },
    configurable: true,
    writable: true,
    enumerable: true,
  });
  const helpers = {
    nodes,
    getCalls: () => getElementCalls,
    resetCalls: () => { getElementCalls = 0; },
  };
  let result;
  try {
    result = fn(helpers);
  } catch (err) {
    restore();
    throw err;
  }
  if (result && typeof result.finally === "function") {
    return result.finally(restore);
  }
  restore();
  return result;
}

describe("updateScoresCard", () => {
  it("hides the card when confidence is absent and rejects empty strings, booleans, null, and non-finite inputs", () => {
    withMockDocument(({ nodes }) => {
      updateScoresCard(undefined);
      assert.equal(nodes.get("predictionScoresBox").style.display, "none");

      updateScoresCard({ meanPlddt: "", ptm: "   ", iptm: false, multimerScore: true });
      assert.equal(nodes.get("predictionScoresBox").style.display, "flex");
      assert.equal(nodes.get("metricMeanPlddt").textContent, "-");
      assert.equal(nodes.get("metricPtm").textContent, "-");
      assert.equal(nodes.get("metricIptmCell").style.display, "none");
      assert.equal(nodes.get("metricMultimerCell").style.display, "none");

      updateScoresCard({
        meanPlddt: Number.POSITIVE_INFINITY,
        ptm: Number.NEGATIVE_INFINITY,
        iptm: null,
        multimerScore: {},
      });
      assert.equal(nodes.get("metricMeanPlddt").textContent, "-");
      assert.equal(nodes.get("metricPtm").textContent, "-");
      assert.equal(nodes.get("metricIptmCell").style.display, "none");
      assert.equal(nodes.get("metricMultimerCell").style.display, "none");

      updateScoresCard({ meanPlddt: [], ptm: null, iptm: [], multimerScore: [] });
      assert.equal(nodes.get("metricMeanPlddt").textContent, "-");
      assert.equal(nodes.get("metricPtm").textContent, "-");
      assert.equal(nodes.get("metricIptmCell").style.display, "none");
      assert.equal(nodes.get("metricMultimerCell").style.display, "none");
    });
  });

  it("falls back to 0.8*ipTM + 0.2*pTM when multimerScore is non-finite or blank, while preserving finite 0", () => {
    withMockDocument(({ nodes }) => {
      updateScoresCard({ meanPlddt: 82.4, ptm: 0.9, iptm: 0.8, multimerScore: Number.NaN });
      assert.equal(nodes.get("metricMeanPlddt").textContent, "82.4");
      assert.equal(nodes.get("metricPtm").textContent, "0.90");
      assert.equal(nodes.get("metricIptmCell").style.display, "flex");
      assert.equal(nodes.get("metricIptm").textContent, "0.80");
      assert.equal(nodes.get("metricMultimerCell").style.display, "flex");
      assert.equal(nodes.get("metricMultimer").textContent, "0.82");

      updateScoresCard({ meanPlddt: 70, ptm: "0.5", iptm: "0.75", multimerScore: "" });
      assert.equal(nodes.get("metricMultimerCell").style.display, "flex");
      assert.equal(nodes.get("metricMultimer").textContent, "0.70");

      updateScoresCard({ meanPlddt: 0, ptm: 0.9, iptm: 0.8, multimerScore: 0 });
      assert.equal(nodes.get("metricMeanPlddt").textContent, "0.0");
      assert.equal(nodes.get("metricMultimerCell").style.display, "flex");
      assert.equal(nodes.get("metricMultimer").textContent, "0.00");
    });
  });
});

describe("followActiveFrame", () => {
  it("updates on rebuilt data or confidence changes at the same frame index, deduplicates unchanged ticks, and stops cleanly", (t) => {
    t.mock.timers.enable({ apis: ["setInterval"] });
    withMockDocument(({ nodes, getCalls, resetCalls }) => {
      let state = {
        renderer: {
          currentFrame: 0,
          objectsData: {
            fold: {
              currentFrame: 0,
              frames: [{ confidence: { meanPlddt: 61.2, ptm: 0.55 } }],
            },
          },
        },
        object: "fold",
      };
      const stop = followActiveFrame(() => state, 50);
      try {
        t.mock.timers.tick(50);
        assert.equal(nodes.get("metricMeanPlddt").textContent, "61.2");
        assert.equal(nodes.get("metricPtm").textContent, "0.55");

        // Unchanged (data, index, confidence) ticks must not re-render the card.
        resetCalls();
        t.mock.timers.tick(150);
        assert.equal(getCalls(), 0);

        // Rebuild viewer data for a new fold that also starts on frame 0.
        state = {
          renderer: {
            currentFrame: 0,
            objectsData: {
              fold: {
                currentFrame: 0,
                frames: [{ confidence: { meanPlddt: 93.7, ptm: 0.91 } }],
              },
            },
          },
          object: "fold",
        };
        t.mock.timers.tick(50);
        assert.equal(nodes.get("metricMeanPlddt").textContent, "93.7");
        assert.equal(nodes.get("metricPtm").textContent, "0.91");

        // Update confidence object on the same data and frame index.
        state.renderer.objectsData.fold.frames[0].confidence = { meanPlddt: 88.0, ptm: 0.84 };
        t.mock.timers.tick(50);
        assert.equal(nodes.get("metricMeanPlddt").textContent, "88.0");
        assert.equal(nodes.get("metricPtm").textContent, "0.84");

        // Transitioning confidence to undefined on the same frame hides the card.
        state.renderer.objectsData.fold.frames[0].confidence = undefined;
        t.mock.timers.tick(50);
        assert.equal(nodes.get("predictionScoresBox").style.display, "none");
      } finally {
        stop();
      }

      // After stop(), further ticks must not poll or update the DOM.
      state.renderer.objectsData.fold.frames[0].confidence = { meanPlddt: 99.9, ptm: 0.99 };
      resetCalls();
      t.mock.timers.tick(200);
      assert.equal(getCalls(), 0);
      assert.equal(nodes.get("predictionScoresBox").style.display, "none");
    });
  });

  it("resets cached identity on undefined, null, or NaN frame indices without spamming DOM updates", (t) => {
    t.mock.timers.enable({ apis: ["setInterval"] });
    withMockDocument(({ nodes, getCalls, resetCalls }) => {
      const conf = { meanPlddt: 75.5, ptm: 0.77 };
      const data = { currentFrame: 0, frames: [{ confidence: conf }] };
      const state = { renderer: { currentFrame: 0, objectsData: { fold: data } }, object: "fold" };

      const stop = followActiveFrame(() => state, 50);
      try {
        t.mock.timers.tick(50);
        assert.equal(nodes.get("metricMeanPlddt").textContent, "75.5");

        for (const absent of [undefined, null, Number.NaN]) {
          data.currentFrame = absent;
          state.renderer.currentFrame = absent;
          resetCalls();
          t.mock.timers.tick(150);
          assert.equal(getCalls(), 0);

          // Simulate the card being hidden externally while absent; returning to the
          // same (data, index, conf) must re-render because cached identity was cleared.
          nodes.get("predictionScoresBox").style.display = "none";
          nodes.get("metricMeanPlddt").textContent = "";
          data.currentFrame = 0;
          state.renderer.currentFrame = 0;
          t.mock.timers.tick(50);
          assert.equal(nodes.get("predictionScoresBox").style.display, "flex");
          assert.equal(nodes.get("metricMeanPlddt").textContent, "75.5");
        }
      } finally {
        stop();
      }
    });
  });
});
