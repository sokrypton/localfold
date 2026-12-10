/**
 * MarinFold's WebGL2 port (webgl/marinfold/) without a GPU.
 *
 * 1. The quantised weight path: the words `slabCodeWords`/`slabTableWords` lay out, read by `decode4Reference` (the
 *    GLSL `mfDecode4` transcribed), against shared/weights/dtype.js readTensorRange - EXACTLY, for int3 at 128, int4 at
 *    64, int5 at 32 and int8 at 64, at every slab offset a projection uses.
 * 2. Every program generates, declares what its dispatch binds, and uses no reserved GLSL word as a name.
 * 3. The whole readout on a TINY random Qwen3 (2 blocks, 128 wide, GQA 4/2, head 32, quantised four ways), its every
 *    draw executed by a JavaScript emulation of the kernel it names (the emulation transcribes the GLSL's indexing),
 *    against cpu/marinfold/model.js - with the prefill chunked, the step chunked, every weight split into slabs and
 *    the block rows at 8, 4 and 1. This holds the ORCHESTRATION (layouts, slabs, chunking, the cache's appends, the
 *    own-slot reads, the padded lmHead) to the reference; it cannot hold the GLSL text to the emulation - that needs a
 *    GPU: tools/gpu/check-marinfold-gpu.js.
 */
import test from "node:test";
import assert from "node:assert/strict";

import { readTensor, readTensorRange } from "../shared/weights/dtype.js";
import { numberToFloat16 } from "../shared/weights/float16.js";
import { marinfoldReadout, marinfoldWeights, predictMarinfoldContacts as cpuPredict } from "../cpu/marinfold/model.js";
import {
  attendSource, codecGlsl, projectSource, qkNormRopeSource, rmsStatsSource, rowsCopySource, scoresSource,
} from "../webgl/marinfold/kernels.js";
import {
  codecOf, decode4Reference, halfToFloat, slabCodeWords, slabTableWords,
} from "../webgl/marinfold/weights.js";
import {
  marinfoldReadoutWebGl2, predictMarinfoldContacts, releaseMarinfoldWeights,
} from "../webgl/marinfold/model.js";
import { embeddingRows, uploadMarinfoldWeights } from "../webgl/marinfold/weights.js";
import { marinfoldInverseFrequencies } from "../cpu/marinfold/model.js";
import { Mt19937_64, buildMarinfoldPrompt, marinfoldResidues } from "../shared/marinfold/prompt.js";
import { blockRepackSource } from "../webgl/kernels/linear.js";

// ------------------------------------------------------------------------------------------------- a random source
function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}
const gaussian = (rand) => () => {
  const u = Math.max(rand(), 1e-12), v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
};

// ---------------------------------------------------------------------------------- quantised records, as exported
/**
 * values -> {record, buffer}: an asymmetric packed dtype (intN, N < 8, scale and zero float16 a group) or int8
 * (symmetric, a scale a block), laid out codes | scales | zeros as tools/quantize_af3.py writes them.
 */
function quantise(values, shape, dtype, block) {
  const n = values.length, groups = Math.ceil(n / block);
  const bits = dtype === "int8" ? 8 : Number(dtype.slice(3));
  const codeBytes = Math.ceil((n * bits) / 8) + 4;
  const scaleOffset = Math.ceil(codeBytes / 4) * 4;
  const zeroOffset = scaleOffset + groups * 2 + 2;
  const buffer = new ArrayBuffer(Math.ceil((zeroOffset + groups * 2 + 4) / 4) * 4);
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  for (let g = 0; g < groups; g += 1) {
    const part = values.subarray(g * block, Math.min(n, (g + 1) * block));
    if (dtype === "int8") {
      const scaleBits = numberToFloat16(Math.max(1e-6, Math.max(...part.map(Math.abs)) / 127));
      view.setUint16(scaleOffset + g * 2, scaleBits, true);
      const scale = halfToFloat(scaleBits);
      part.forEach((v, i) => { bytes[g * block + i] = Math.max(-127, Math.min(127, Math.round(v / scale))) & 255; });
      continue;
    }
    const lo = Math.min(...part), hi = Math.max(...part), top = (1 << bits) - 1;
    const scaleBits = numberToFloat16(Math.max(1e-6, (hi - lo) / top)), zeroBits = numberToFloat16(lo);
    view.setUint16(scaleOffset + g * 2, scaleBits, true);
    view.setUint16(zeroOffset + g * 2, zeroBits, true);
    const scale = halfToFloat(scaleBits), zero = halfToFloat(zeroBits);
    part.forEach((v, i) => {
      const code = Math.max(0, Math.min(top, Math.round((v - zero) / scale)));
      const bit = (g * block + i) * bits;
      for (let b = 0; b < bits; b += 1) if (code & (1 << b)) bytes[(bit + b) >> 3] |= 1 << ((bit + b) & 7);
    });
  }
  const record = { dtype, shape, block, byteOffset: 0, scaleOffset, file: "x" };
  if (dtype !== "int8") record.zeroOffset = zeroOffset;
  return { record, buffer };
}

function floatRecord(values, shape) {
  const copy = Float32Array.from(values);
  return { record: { dtype: "float32", shape, byteOffset: 0, file: "x" }, buffer: copy.buffer };
}

test("the code words and the table decode exactly as readTensorRange, at every slab offset", () => {
  const rand = gaussian(lcg(7));
  for (const [dtype, block, out] of [["int3", 128, 256], ["int4", 64, 128], ["int5", 32, 96], ["int8", 64, 192]]) {
    const inRows = 24;
    const values = Float32Array.from({ length: inRows * out }, rand);
    const { record, buffer } = quantise(values, [inRows, out], dtype, block);
    const source = { record, buffer, byteOffset: 0 };
    const codec = codecOf(record);
    const truth = readTensor(record, buffer, 0);
    for (const k0 of [0, 4, 8, 20]) {
      if (((k0 * out * codec.bits) % 32) !== 0) continue;
      const kn = Math.min(8, inRows - k0);
      const words = slabCodeWords(source, codec, k0 * out, kn * out);
      const table = slabTableWords(source, codec, (k0 * out) / block, (kn * out) / block);
      for (let e = 0; e < kn * out; e += 4) {
        const got = decode4Reference(words, table, codec, e);
        for (let c = 0; c < 4; c += 1) {
          assert.equal(got[c], truth[k0 * out + e + c], `${dtype}@${block} slab ${k0} element ${e + c}`);
        }
      }
      // ...and the range reader agrees with the whole read
      assert.deepEqual(Array.from(readTensorRange(record, buffer, 0, k0 * out, 8)), Array.from(truth.subarray(k0 * out, k0 * out + 8)));
    }
  }
});

// ------------------------------------------------------------------------------------------ the programs, as text
const RESERVED = /\b(half|input|output|filter|sample|packed|common|partition|active|cast|class|union|long|short|double|fixed|unsigned|superp|template|this|goto|inline|public|static|extern|external|interface|namespace|using|sizeof|enum|typedef|volatile|asm|resource)\b/;
const stripComments = (glsl) => glsl.replace(/\/\/[^\n]*/g, "");

function checkProgram(source) {
  const glsl = typeof source === "string" ? source : source.code;
  assert.ok(glsl.startsWith("#version 300 es\n"), "the version line first");
  assert.match(glsl, /void main\(\) \{/);
  assert.doesNotMatch(glsl, /undefined|NaN|\[object|Infinity/);
  const code = stripComments(glsl);
  for (const [open, close] of [["{", "}"], ["(", ")"]]) {
    assert.equal(code.split(open).length, code.split(close).length, `balanced ${open}${close}`);
  }
  const reserved = code.match(RESERVED);
  assert.equal(reserved, null, `a reserved word: ${reserved?.[0]}`);
  return glsl;
}

const PROGRAMS = () => {
  const out = [rmsStatsSource(), rowsCopySource(), qkNormRopeSource(64), qkNormRopeSource(32),
    scoresSource(32, 8, 64), attendSource(32, 8, 64), scoresSource(4, 2, 32), attendSource(4, 2, 32)];
  for (const codec of [null, { bits: 3, block: 128, signed: false }, { bits: 5, block: 32, signed: false },
    { bits: 8, block: 64, signed: true }]) {
    for (const xMode of [0, 1, 2]) {
      for (const rows of [1, 2, 4, 8]) out.push(projectSource(codec, xMode, rows, true), projectSource(codec, xMode, rows, false));
    }
  }
  return out;
};

test("every program generates as GLSL ES 3.00 text with no reserved word for a name", () => {
  for (const source of PROGRAMS()) checkProgram(source);
  assert.match(codecGlsl({ bits: 8, block: 64, signed: true }), /256\.0/);
  assert.doesNotMatch(codecGlsl({ bits: 5, block: 32, signed: false }), /256\.0/);
});

// ------------------------------------------------------------------------- an Execution whose draws are JavaScript
const W = 2048;

class FakeExecution {
  constructor({ maxDrawBuffers = 8, maxTextureSize = 16384 } = {}) {
    this.maxDrawBuffers = maxDrawBuffers;
    this.gl = { MAX_TEXTURE_SIZE: "max", getParameter: () => maxTextureSize };
    const live = new Set();
    this.draws = new Map();
    this.storage = {
      live, capacity: W * maxTextureSize * 4,
      allocateWords: (words, label) => {
        const tensor = { words: true, elements: words, label, data: new Uint32Array(Math.ceil(words / 4) * 4) };
        live.add(tensor);
        return tensor;
      },
      writeWords: (tensor, words) => { tensor.data.set(words.subarray(0, tensor.data.length)); },
      write: (tensor, values) => {
        for (let i = 0; i < values.length; i += 1) {
          tensor.data[i] = tensor.half ? halfToFloat(numberToFloat16(values[i])) : values[i];
        }
      },
      drainPool: () => {},
    };
  }

  allocate(elements, label, half = false) {
    assert.ok(Number.isInteger(elements) && elements > 0, `${label}: ${elements}`);
    assert.ok(elements <= this.storage.capacity, `${label}: ${elements} past the capacity`);
    const tensor = { elements, label, half, data: new Float32Array(Math.ceil(elements / 4) * 4).fill(NaN) };
    this.storage.live.add(tensor);
    return tensor;
  }

  allocateHalf(elements, label) { return this.allocate(elements, label, true); }

  upload(values, label) {
    const tensor = this.allocate(values.length, label);
    tensor.data.set(values);
    return tensor;
  }

  read(tensor) {
    assert.ok(this.storage.live.has(tensor), `${tensor.label} read after release`);
    return tensor.data.subarray(0, tensor.elements);
  }

  release(tensor) { this.storage.live.delete(tensor); }

  dispatch(call) {
    const targets = call.outputs ?? [call.output];
    const glsl = typeof call.source === "string" ? call.source : call.source.code;
    for (const [name, tensor] of Object.entries(call.inputs ?? {})) {
      assert.ok(this.storage.live.has(tensor), `${call.label}: input ${name} (${tensor.label}) released`);
      assert.ok(!targets.includes(tensor), `${call.label}: ${name} is also a target`);
      assert.match(glsl, new RegExp(`uniform (highp )?u?sampler2D ${name};`), `${call.label}: no sampler ${name}`);
      const wantWords = /usampler2D/.test(glsl.match(new RegExp(`uniform (highp )?u?sampler2D ${name};`))[0]);
      assert.equal(tensor.words === true, wantWords, `${call.label}: ${name} bound to the wrong sampler type`);
    }
    for (const name of [...Object.keys(call.ints ?? {}), ...Object.keys(call.floats ?? {})]) {
      assert.match(glsl, new RegExp(`uniform (int|float) ${name};`), `${call.label}: no uniform ${name}`);
    }
    for (const name of Object.keys(call.optionalInts ?? {})) {
      assert.match(glsl, new RegExp(`uniform int ${name};`), `${call.label}: no uniform ${name}`);
    }
    for (const tensor of targets) assert.equal(tensor.elements, targets[0].elements);
    const u = { ...call.optionalInts, ...call.ints, ...call.floats };
    const kernel = KERNELS[call.meta.kernel];
    const fetch4 = (tensor, texel) => {
      assert.ok(texel >= 0 && texel * 4 + 3 < tensor.data.length, `${call.label}: texel ${texel} outside ${tensor.label}`);
      const v = tensor.data.subarray(texel * 4, texel * 4 + 4);
      assert.ok(tensor.words || v.every(Number.isFinite), `${call.label}: ${tensor.label} texel ${texel} was never written`);
      return v;
    };
    const texels = Math.ceil(targets[0].elements / 4);
    for (let t = 0; t < texels; t += 1) {
      const results = kernel(t, u, call.inputs, fetch4, call.meta);
      results.forEach((value, b) => targets[b].data.set(value, t * 4));
    }
    this.draws.set(call.meta.kernel, (this.draws.get(call.meta.kernel) ?? 0) + 1);
    return targets[0];
  }
}

const fetch1 = (fetch4, tensor, index) => fetch4(tensor, index >> 2)[index & 3];
const zero4 = () => [0, 0, 0, 0];
const madd = (acc, s, w) => { for (let c = 0; c < 4; c += 1) acc[c] += s * w[c]; };
const dot4 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];

/** Each kernel's main, transcribed from webgl/marinfold/kernels.js (and linear.js's repack): one texel -> targets. */
const KERNELS = {
  project(t, u, inputs, fetch4, meta) {
    const B = meta.blockRows;
    if (t >= u.RQ * u.OUT4) return Array.from({ length: B }, zero4);
    const g = meta.rowFastest ? Math.floor(t / u.RQ) : t - Math.floor(t / u.OUT4) * u.OUT4;
    const rq = meta.rowFastest ? t - g * u.RQ : Math.floor(t / u.OUT4);
    const rows = Array.from({ length: B }, (_, b) => Math.min(rq * B + b, u.ROWS - 1));
    const xs = rows.map((row) => row * u.XSTRIDE4 + u.K0_4);
    const ns = meta.xMode === 1 ? rows.map((row) => fetch1(fetch4, inputs.statsTex, row)) : null;
    const acc = rows.map(zero4);
    const weightAt = (k) => (meta.codec === null ? fetch4(inputs.weightTex, k * u.OUT4 + g)
      : decode4Reference(inputs.codeTex.data, inputs.tableTex.data, meta.codec, k * u.OUT + g * 4));
    for (let i4 = 0; i4 < u.KN4; i4 += 1) {
      const s = meta.xMode === 1 ? fetch4(inputs.scaleTex, u.K0_4 + i4) : null;
      const v = xs.map((x, b) => {
        const raw = fetch4(inputs.xTex, x + i4);
        if (meta.xMode === 0) return Array.from(raw);
        if (meta.xMode === 1) return Array.from(raw, (value, c) => value * ns[b] * s[c]);
        const up = fetch4(inputs.xTex, x + u.UP4 + i4);
        return Array.from(raw, (value, c) => (value / (1 + Math.exp(-value))) * up[c]);
      });
      for (let c = 0; c < 4; c += 1) {
        const w = weightAt(i4 * 4 + c);
        v.forEach((vb, b) => madd(acc[b], vb[c], w));
      }
    }
    return acc;
  },
  repack(t, u, inputs, fetch4, meta) {
    if (t >= u.ROWS * u.OUT4) return [zero4()];
    const B = meta.blockRows;
    const row = Math.floor(t / u.OUT4), group = t - row * u.OUT4;
    const source = meta.rowFastest ? group * u.RQ + Math.floor(row / B) : Math.floor(row / B) * u.OUT4 + group;
    const plane = row - Math.floor(row / B) * B;
    const base = meta.residual ? fetch4(inputs.residualTex, t) : zero4();
    const value = fetch4(inputs[`plane${plane}`], source);
    return [Array.from(base, (b, c) => b + value[c])];
  },
  rms(t, u, inputs, fetch4) {
    const row = t * 4;
    if (row >= u.ROWS) return [zero4()];
    const inverse = (r) => {
      let total = 0;
      for (let c = 0; c < u.C4; c += 1) { const v = fetch4(inputs.xTex, r * u.XSTRIDE4 + c); total += dot4(v, v); }
      return 1 / Math.sqrt(total / (u.C4 * 4) + u.EPS);
    };
    return [[0, 1, 2, 3].map((b) => (row + b < u.ROWS ? inverse(row + b) : 0))];
  },
  rope(t, u, inputs, fetch4, meta) {
    const D = meta.D, D4 = D / 4, HALF4 = D / 8, perRow = u.HEADS_OUT * D4;
    if (t >= u.ROWS * perRow) return [zero4()];
    const row = Math.floor(t / perRow), rest = t - row * perRow, head = Math.floor(rest / D4), q4 = rest - head * D4;
    const base = row * u.SRC4 + u.SRC_OFF4 + head * D4;
    let total = 0;
    for (let d = 0; d < D4; d += 1) { const v = fetch4(inputs.qkvTex, base + d); total += dot4(v, v); }
    const n = 1 / Math.sqrt(total / D + u.EPS);
    const low = q4 < HALF4, mate4 = low ? q4 + HALF4 : q4 - HALF4;
    const mine = Array.from(fetch4(inputs.qkvTex, base + q4), (v, c) => v * n * fetch4(inputs.scaleTex, q4)[c]);
    const mate = Array.from(fetch4(inputs.qkvTex, base + mate4), (v, c) => v * n * fetch4(inputs.scaleTex, mate4)[c]);
    const f4 = low ? q4 : mate4, csRow = row * u.CS_STEP;
    const cs = fetch4(inputs.csTex, csRow * D4 + f4), sn = fetch4(inputs.csTex, csRow * D4 + HALF4 + f4);
    return [mine.map((v, c) => (low ? v * cs[c] - mate[c] * sn[c] : v * cs[c] + mate[c] * sn[c]))];
  },
  rows(t, u, inputs, fetch4) {
    if (t >= u.OUT_ROWS * u.W4) return [zero4()];
    const row = Math.floor(t / u.W4), g = t - row * u.W4;
    if (row >= u.DST0 && row < u.DST0 + u.N) {
      return [Array.from(fetch4(inputs.srcTex, (row - u.DST0 + u.SRC0) * u.SRC4 + u.OFF4 + g))];
    }
    return [u.HAS_OLD === 1 ? Array.from(fetch4(inputs.oldTex, t)) : zero4()];
  },
  scores(t, u, inputs, fetch4, meta) {
    const { H, KVH, D } = meta, D4 = D / 4, GROUP = H / KVH;
    if (t >= u.ROWS * H * u.NKP4) return [zero4()];
    const rh = Math.floor(t / u.NKP4), j4 = t - rh * u.NKP4, row = Math.floor(rh / H), head = rh - row * H;
    const kh = Math.floor(head / GROUP), nk = u.LIM0 + row * u.LIMSTEP, qb = (row * H + head) * D4;
    const dots = zero4();
    for (let c = 0; c < 4; c += 1) {
      const j = j4 * 4 + c;
      const kind = j < nk ? 1 : (u.OWN === 1 && j === u.PC ? 2 : 0);
      if (kind === 0) continue;
      const base = kind === 1 ? (j * KVH + kh) * D4 : (row * KVH + kh) * D4;
      for (let d4 = 0; d4 < D4; d4 += 1) {
        dots[c] += dot4(fetch4(inputs.qTex, qb + d4), fetch4(kind === 1 ? inputs.kTex : inputs.kOwnTex, base + d4));
      }
    }
    return [dots.map((v) => v / Math.sqrt(D))];
  },
  attend(t, u, inputs, fetch4, meta) {
    const { H, KVH, D } = meta, D4 = D / 4, GROUP = H / KVH, perRow = H * D4;
    if (t >= u.ROWS * perRow) return [zero4()];
    const row = Math.floor(t / perRow), rest = t - row * perRow, head = Math.floor(rest / D4), c4 = rest - head * D4;
    const kh = Math.floor(head / GROUP), nk = u.LIM0 + row * u.LIMSTEP, sb = (row * H + head) * u.NKP4;
    let m = -1e30;
    for (let j = 0; j < nk; j += 1) m = Math.max(m, fetch1(fetch4, inputs.sTex, sb * 4 + j));
    let own = 0;
    if (u.OWN === 1) { own = fetch1(fetch4, inputs.sTex, sb * 4 + u.PC); m = Math.max(m, own); }
    let total = 0;
    const acc = zero4();
    for (let j = 0; j < nk; j += 1) {
      const e = Math.exp(fetch1(fetch4, inputs.sTex, sb * 4 + j) - m);
      total += e;
      madd(acc, e, fetch4(inputs.vTex, (j * KVH + kh) * D4 + c4));
    }
    if (u.OWN === 1) {
      const e = Math.exp(own - m);
      total += e;
      madd(acc, e, fetch4(inputs.vOwnTex, row * u.VOWN4 + u.VOWN_OFF4 + kh * D4 + c4));
    }
    return [acc.map((v) => v / total)];
  },
};

// ----------------------------------------------------------------------------------------------- a tiny MarinFold
const TINY = {
  layers: 2, hidden: 128, heads: 4, kvHeads: 2, headDim: 32, inter: 256, vocab: 2030, ctx: 8192, rmsEps: 1e-5,
  rope: { theta: 500000, factor: 8, lowFreq: 1, highFreq: 4, originalMax: 8192 },
  tokens: { contactsV1: 2, beginSequence: 8, beginStatements: 9, contact: 5, end: 6, nTerm: 3, cTerm: 4, unk: 1,
    pos0: 30, posCount: 2000 },
  aminoAcidTokens: Object.fromEntries([..."ARNDCQEGHILKMFPSTWYV"].map((a, i) => [a, 10 + i])),
  ring: 2000, minSeparation: 6,
};

/** An in-memory tensor store with HttpTensorStore's surface: manifest, shape, open, tensor, tensorSource, ranges. */
function tinyStore() {
  const rand = gaussian(lcg(11));
  const tensors = {};
  const buffers = {};
  const add = (name, shape, scale, dtype = "float32", block = 0, offset = 0) => {
    const n = shape.reduce((a, b) => a * b, 1);
    const values = Float32Array.from({ length: n }, () => offset + scale * rand());
    // a float PROJECTION goes up as float16 (weights.js), so its values here are float16's: both sides read one weight
    if (dtype === "float32" && shape.length === 2 && !name.includes("embed") && !name.includes("lmHead")) {
      values.forEach((v, i) => { values[i] = halfToFloat(numberToFloat16(v)); });
    }
    const { record, buffer } = dtype === "float32" ? floatRecord(values, shape) : quantise(values, shape, dtype, block);
    tensors[name] = record;
    buffers[name] = buffer;
  };
  const C = TINY.hidden, qkv = (TINY.heads + 2 * TINY.kvHeads) * TINY.headDim;
  add("mfold/embed/weights", [TINY.vocab, C], 0.5);
  const codecs = [
    { qkv: ["int5", 32], attnOut: ["int3", 128], mlpUp: ["int8", 64], mlpDown: ["float32", 0] },
    { qkv: ["int3", 128], attnOut: ["int5", 32], mlpUp: ["int5", 32], mlpDown: ["int8", 64] },
  ];
  for (let l = 0; l < TINY.layers; l += 1) {
    const at = (leaf) => `mfold/blocks/0${l}/${leaf}`;
    add(at("attnNorm/scale"), [C], 0.1, "float32", 0, 1);
    add(at("ffnNorm/scale"), [C], 0.1, "float32", 0, 1);
    add(at("qNorm/scale"), [TINY.headDim], 0.1, "float32", 0, 1);
    add(at("kNorm/scale"), [TINY.headDim], 0.1, "float32", 0, 1);
    add(at("qkv/weights"), [C, qkv], 0.12, ...codecs[l].qkv);
    add(at("attnOut/weights"), [TINY.heads * TINY.headDim, C], 0.1, ...codecs[l].attnOut);
    add(at("mlpUp/weights"), [C, 2 * TINY.inter], 0.12, ...codecs[l].mlpUp);
    add(at("mlpDown/weights"), [TINY.inter, C], 0.08, ...codecs[l].mlpDown);
  }
  add("mfold/finalNorm/scale", [C], 0.1, "float32", 0, 1);
  add("mfold/lmHead/weights", [C, TINY.vocab], 0.3);
  const opened = new Set();
  return {
    manifest: { tensors, marinfold: TINY },
    opened,
    shape: (name) => tensors[name].shape,
    open: async (name) => { opened.add(name); },
    tensor: async (name) => readTensor(tensors[name], buffers[name], 0),
    tensorSource: (name) => {
      assert.ok(opened.has(name), `${name} read before it was opened`);
      return { record: tensors[name], buffer: buffers[name], byteOffset: 0 };
    },
    tensorRangeSync: (name, first, count) => {
      assert.ok(opened.has(name), `${name} read before it was opened`);
      return readTensorRange(tensors[name], buffers[name], 0, first, count);
    },
  };
}

const SEQUENCE = "MKTAYIAKQ";      // L = 9, a prompt of P = 26

function maxDifference(a, b) {
  assert.equal(a.length, b.length);
  let worst = 0;
  for (let i = 0; i < a.length; i += 1) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  return worst;
}

test("the WebGL2 readout, its draws emulated, is the CPU reference's - chunked, slabbed, at 8, 4 and 2 block rows",
  async () => {
    const store = tinyStore();
    const residues = marinfoldResidues(SEQUENCE);
    const { ids, positionTokens } = buildMarinfoldPrompt(TINY, residues, new Mt19937_64(3));
    const reference = await marinfoldReadout(marinfoldWeights(store), TINY, ids, positionTokens, { rowChunk: 9 });
    for (const [drawBuffers, rowChunk, prefillChunk, slabElements] of [[8, 4, 7, 8192], [4, 9, 26, Infinity],
      [2, 1, 5, 16384]]) {
      const ex = new FakeExecution({ maxDrawBuffers: drawBuffers });
      ex.marinfoldRowFastest = drawBuffers !== 4;     // (both fragment orders: the 4-buffer arm takes the other)
      const weights = await uploadMarinfoldWeights(ex, store, TINY, { slabElements });
      if (slabElements === 8192) assert.ok(weights.layers[0].qkv.slabs.length > 1 && weights.lmHead.slabs.length > 1);
      const model = { config: TINY, weights, embedRows: embeddingRows(store, TINY.hidden),
        inverseFrequencies: marinfoldInverseFrequencies(TINY) };
      const lp2 = new Float64Array(SEQUENCE.length ** 2);
      let lp1 = null;
      const chunks = [];
      await marinfoldReadoutWebGl2(ex, model, ids, positionTokens, {
        rowChunk, prefillChunk,
        onChunk: (first, part, row0, rows) => {
          lp1 = first;
          chunks.push(rows);
          if (part !== null) lp2.set(part, row0 * SEQUENCE.length);
        },
      });
      const arm = `${drawBuffers} draw buffers, rows ${rowChunk}, prefill ${prefillChunk}, slabs ${slabElements}`;
      assert.deepEqual(chunks.slice(1).reduce((a, b) => a + b, 0), SEQUENCE.length, arm);
      assert.ok(maxDifference(lp1, reference.lp1) < 2e-4, `${arm}: lp1 ${maxDifference(lp1, reference.lp1)}`);
      assert.ok(maxDifference(lp2, reference.lp2) < 2e-4, `${arm}: lp2 ${maxDifference(lp2, reference.lp2)}`);
      // the readout leaves nothing but the weights behind
      const held = new Set();
      for (const layer of weights.layers) {
        for (const value of Object.values(layer)) {
          if (value.slabs) {
            for (const s of value.slabs) for (const t of [s.codes, s.table, s.weight]) if (t) held.add(t);
          } else {
            held.add(value);
          }
        }
      }
      held.add(weights.finalNorm);
      for (const s of weights.lmHead.slabs) held.add(s.weight);
      assert.deepEqual([...ex.storage.live].filter((t) => !held.has(t)).map((t) => t.label), [], arm);
    }
  });

test("predictMarinfoldContacts on WebGL2 (emulated) is the CPU's, the map growing chunk by chunk", async () => {
  const store = tinyStore();
  const ex = new FakeExecution({ maxDrawBuffers: 8 });
  const reports = [];
  const got = await predictMarinfoldContacts({
    store, sequence: SEQUENCE, ensemble: 2, seed: 5, rowChunk: 4, execution: ex,
    onProgress: (report) => { reports.push(report); },
  });
  const want = await cpuPredict({ store, sequence: SEQUENCE, ensemble: 2, seed: 5, rowChunk: 9 });
  assert.equal(got.L, SEQUENCE.length);
  let worst = 0;
  for (let k = 0; k < want.score.length; k += 1) {
    worst = Math.max(worst, Math.abs(got.score[k] - want.score[k]) / Math.max(1e-30, Math.abs(want.score[k])));
  }
  assert.ok(worst < 1e-3, `relative ${worst}`);
  const phases = reports.map((r) => r.phase);
  assert.equal(phases.filter((p) => p === "weights").length, TINY.layers * 8 + 2);
  assert.deepEqual(phases.filter((p) => p !== "weights"),
    ["prefill", "rows", "rows", "rows", "prefill", "rows", "rows", "rows", "done"]);
  assert.deepEqual(reports.filter((r) => r.phase === "rows").map((r) => r.rowsDone), [4, 8, 9, 4, 8, 9]);
  assert.equal(got.json.split("\n")[0].includes("\"n_residues\": 9"), true);
  // the weights stay for a second call on the same context, and go when asked
  const draws = ex.draws.get("project");
  await predictMarinfoldContacts({ store, sequence: SEQUENCE, ensemble: 1, seed: 5, execution: ex });
  assert.ok(ex.draws.get("project") > draws);
  releaseMarinfoldWeights(ex);
  assert.equal(ex.storage.live.size, 0);
});
