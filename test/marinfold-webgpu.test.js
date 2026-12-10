// webgpu/marinfold/model.js without a device: it imports in node, its rotary table puts a step's rows at ONE position,
// and its shaders build at the real model's widths. The arithmetic is held to cf-mfold by
// tools/gpu/check-marinfold-gpu.js, which needs a device.
import assert from "node:assert/strict";
import test from "node:test";

import {
  createGatherLogSoftmaxShader, createMarinfoldAttentionShader, createPrepareShader, createRmsNormShader,
  marinfoldRopeTable, paddedVocab,
} from "../webgpu/marinfold/model.js";
import { marinfoldInverseFrequencies } from "../cpu/marinfold/model.js";

const REAL = { layers: 24, hidden: 2048, heads: 32, kvHeads: 8, headDim: 64, inter: 8192, vocab: 2845, ctx: 8192,
  rmsEps: 1e-5, rope: { theta: 500000, factor: 8, lowFreq: 1, highFreq: 4, originalMax: 8192 } };

test("the rotary table: a prefix row at its index, every step row at the prefix length", () => {
  const inv = marinfoldInverseFrequencies(REAL), half = inv.length;
  const prefix = marinfoldRopeTable(REAL, 5, 0, 1);
  const step = marinfoldRopeTable(REAL, 4, 37, 0);
  for (let i = 0; i < half; i += 1) {
    assert.equal(prefix[i * 2], 1);       // position 0
    assert.equal(prefix[i * 2 + 1], 0);
    const angle = Math.fround(Math.fround(3) * inv[i]);
    assert.equal(prefix[(3 * half + i) * 2], Math.fround(Math.cos(angle)));
    for (let r = 1; r < 4; r += 1) {
      assert.equal(step[(r * half + i) * 2], step[i * 2]);
      assert.equal(step[(r * half + i) * 2 + 1], step[i * 2 + 1]);
    }
  }
});

test("lmHead is padded to a multiple of four columns, and the softmax reads only the vocabulary", () => {
  assert.equal(paddedVocab(2845), 2848);
  assert.equal(paddedVocab(2848), 2848);
  const code = createGatherLogSoftmaxShader({ rows: 3, vocab: 2845, stride: 2848, columns: 12 });
  assert.match(code, /v < 2845u/);
  assert.match(code, /row \* 2848u/);
});

test("the shaders build at the real widths; the step attends to its own slot, the prefill does not", () => {
  const causal = createMarinfoldAttentionShader({ rows: 32, heads: 32, kvHeads: 8, headDim: 64, slot0: 0, prefix: 0,
    causal: true });
  const step = createMarinfoldAttentionShader({ rows: 5, heads: 32, kvHeads: 8, headDim: 64, slot0: 32, prefix: 32,
    causal: false });
  assert.match(causal, /let limit = 0u \+ row \+ 1u;/);
  assert.doesNotMatch(causal, /mine/);
  assert.match(step, /let limit = 32u;/);
  assert.match(step, /let mine = 32u \+ row;/);
  assert.match(step, /head \/ 4u/);      // GQA: 32 query heads over 8
  const prepare = createPrepareShader({ rows: 5, heads: 32, kvHeads: 8, headDim: 64, slot0: 32 }, "1e-5");
  assert.match(prepare, /@workgroup_size\(64\)/);
  assert.match(prepare, /\(32u \+ row\) \* 512u/);
  assert.match(createRmsNormShader({ rows: 1, channels: 2048, firstRow: 31 }, "1e-5"), /row \+ 31u/);
  assert.throws(() => createPrepareShader({ rows: 1, heads: 2, kvHeads: 1, headDim: 48, slot0: 0 }, "1e-5"));
});
