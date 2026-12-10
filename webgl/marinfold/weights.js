/**
 * MarinFold's weights on a WebGL2 context: what ./kernels.js reads, uploaded from a LocalFold tensor store.
 *
 * 🔴 1.47 B PARAMETERS, SO THE PROJECTIONS STAY QUANTISED ON THE DEVICE. A quantised bundle's codes go up as they
 * are - a word texture of the bitstream and a word table of (scale, zero) a group - and are decoded in the projection's
 * inner loop (kernels.js `codecGlsl`): int5 at group 32 is 0.75 bytes a weight, 1.1 GB for the whole network; int3 at
 * group 128 is 0.41. A float bundle (the f32 export, a developer's) goes up as float16 textures, 2.9 GB - never as
 * float32, which would be 5.9.
 *
 * 🔴 A WEIGHT LARGER THAN ONE TEXTURE IS SPLIT INTO INPUT-ROW SLABS. A texture is `TEXTURE_WIDTH x MAX_TEXTURE_SIZE`
 * texels, 2048 x 16384 on most desktops but 2048 x 4096 on some parts and 2048 x 2048 at WebGL2's guaranteed minimum,
 * and mlpUp is 2048 x 16384 = 33.5 M weights. Rows `[k0, k0 + kn)` of an `[in][out]` weight are one contiguous run of
 * the bitstream (out is a multiple of the group, so a slab starts on a group and on a 32-bit word), so a slab is its
 * own pair of textures and the projection sums its slabs (model.js `project`). At 16384 texels every MarinFold weight
 * is ONE slab.
 *
 * 🔴 AND THE HOST COPIES ARE STAGING ONLY: each slab's words are built, uploaded and dropped before the next is read,
 * so the JavaScript heap holds one slab beyond the store's own shards. (The store keeps every shard it downloaded for
 * its own life - shared/bundles/http-tensor-store.js - which is the page's business, not this module's.)
 *
 * The embedding table never reaches the device: the prompt's rows are gathered on the host (`embeddingRows`), a few
 * hundred of its 2845. The lmHead goes up as float32, its 2845 outputs padded to 2848 with zero columns that the
 * log-softmax never reads.
 */
import { CHANNELS_PER_TEXEL, TEXTURE_WIDTH } from "../runtime/context.js";
import { packedBits, tensorElements } from "../../shared/weights/dtype.js";

/** a block tensor's name in the bundle (tools/export_marinfold_model.py pads the layer to two digits) */
export const blockTensor = (layer, name) => `mfold/blocks/${String(layer).padStart(2, "0")}/${name}`;

/**
 * How a record's codes decode: {bits, block, signed, zero} for a quantised dtype, or null for float32/float16.
 * Refuses a quantised record this decoder cannot read, by name.
 */
export function codecOf(record, name = "tensor") {
  if (record.dtype === "float32" || record.dtype === "float16") return null;
  if (record.dtype === "int8") {
    if (!Number.isInteger(record.block) || !Number.isInteger(record.scaleOffset)) {
      throw new Error(`${name}: an int8 record needs a block and a scaleOffset`);
    }
    return { bits: 8, block: record.block, signed: true, zero: false };
  }
  const bits = packedBits(record.dtype);
  if (bits === null) throw new Error(`${name}: ${record.dtype} is not a dtype MarinFold's WebGL2 port decodes`);
  if (!Number.isInteger(record.block) || !Number.isInteger(record.scaleOffset)
    || !Number.isInteger(record.zeroOffset)) {
    throw new Error(`${name}: a ${record.dtype} record needs a block, a scaleOffset and a zeroOffset`);
  }
  if (((record.block * bits) % 8) !== 0) {
    throw new Error(`${name}: ${record.dtype} at group ${record.block} does not pack into whole bytes`);
  }
  return { bits, block: record.block, signed: false, zero: true };
}

/** A word array of `words` laid at the padded size a `TEXTURE_WIDTH`-wide RGBA32UI texture of them takes. */
function paddedWords(words) {
  const texels = Math.max(1, Math.ceil(words / CHANNELS_PER_TEXEL));
  const rows = Math.ceil(texels / TEXTURE_WIDTH);
  return new Uint32Array(rows * TEXTURE_WIDTH * CHANNELS_PER_TEXEL);
}

/**
 * Elements `[first, first + count)` of a quantised record's code stream, as 32-bit words from word 0 - `first * bits`
 * must be a multiple of 32 - plus one spare word past the end, which a four-code read that straddles the last word
 * fetches. Padded to the texture's rectangle.
 *
 * @param {{record: object, buffer: ArrayBuffer, byteOffset: number}} source `HttpTensorStore.tensorSource`'s
 */
export function slabCodeWords(source, codec, first, count) {
  const { buffer, byteOffset } = source;
  if (((first * codec.bits) % 32) !== 0) throw new RangeError(`a slab must start on a word: element ${first}`);
  const startByte = byteOffset + (first * codec.bits) / 8;
  const endByte = byteOffset + Math.ceil(((first + count) * codec.bits) / 8);
  const available = Math.min(endByte, buffer.byteLength) - startByte;
  const bytes = new Uint8Array(buffer, startByte, Math.max(0, available));
  const words = paddedWords(Math.ceil((endByte - startByte) / 4) + 1);
  new Uint8Array(words.buffer).set(bytes);
  return words;
}

/**
 * Groups `[firstGroup, firstGroup + groups)` of a quantised record's table, one word a group: the float16 scale's
 * bits low, the float16 zero's high - `packHalf2x16(vec2(scale, zero))`, so `unpackHalf2x16` gives both exactly.
 * int8 is symmetric: its zero is +0.
 */
export function slabTableWords(source, codec, firstGroup, groups) {
  const { record, buffer, byteOffset } = source;
  const base = record.byteOffset ?? 0;
  const scaleAt = byteOffset + (record.scaleOffset - base) + firstGroup * 2;
  const zeroAt = codec.zero ? byteOffset + (record.zeroOffset - base) + firstGroup * 2 : -1;
  const view = new DataView(buffer);
  const words = paddedWords(groups);
  for (let g = 0; g < groups; g += 1) {
    const scale = view.getUint16(scaleAt + g * 2, true);
    const zero = zeroAt < 0 ? 0 : view.getUint16(zeroAt + g * 2, true);
    words[g] = (scale | (zero << 16)) >>> 0;
  }
  return words;
}

/**
 * The GLSL decode, in JavaScript, line for line - `mfDecode4` in kernels.js - over the words `slabCodeWords` and
 * `slabTableWords` produce. It is what test/marinfold-webgl.test.js holds to shared/weights/dtype.js's readTensor,
 * because a bit offset off by one decodes to a plausible weight.
 */
export function decode4Reference(codeWords, tableWords, codec, element) {
  const { bits, block, signed } = codec;
  const mask = ((1 << bits) - 1) >>> 0;
  const bit = element * bits;
  const word = bit >> 5;
  const shift = bit & 31;
  let stream = codeWords[word] >>> shift;
  if (shift + 4 * bits > 32) stream = (stream | (codeWords[word + 1] << (32 - shift))) >>> 0;
  const codes = [0, 1, 2, 3].map((c) => (stream >>> (c * bits)) & mask);
  const group = Math.floor(element / block);
  const packed = tableWords[group];
  const scale = halfToFloat(packed & 0xffff);
  const zero = halfToFloat(packed >>> 16);
  return codes.map((code) => Math.fround(Math.fround((signed && code >= 128 ? code - 256 : code) * scale) + zero));
}

/** IEEE float16 bits to a number (unpackHalf2x16's half of the work). */
export function halfToFloat(h) {
  const sign = h & 0x8000 ? -1 : 1;
  const exponent = (h >> 10) & 0x1f;
  const mantissa = h & 0x3ff;
  if (exponent === 0) return sign * mantissa * 2 ** -24;
  if (exponent === 31) return mantissa === 0 ? sign * Infinity : NaN;
  return sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
}

/** The most texels one texture of this context holds. */
const textureTexels = (execution) => TEXTURE_WIDTH * execution.gl.getParameter(execution.gl.MAX_TEXTURE_SIZE);

/**
 * The input rows a slab of an `[inRows][out]` weight may hold: inside one texture (with the spare word), on a group
 * and word boundary, a multiple of four, and `slabElements` where a caller caps it (a test forcing slabs).
 */
export function slabRowsFor(execution, codec, inRows, out, slabElements = Infinity) {
  const cap = textureTexels(execution) * CHANNELS_PER_TEXEL - 8;     // (words or floats; a margin for the spare word)
  let elements = Math.min(slabElements, codec === null ? cap : Math.floor((cap * 32) / codec.bits),
    codec === null ? Infinity : Math.floor(2 ** 31 / codec.bits) - 1);
  if (codec !== null) elements = Math.min(elements, cap * codec.block);    // (the table: one word a group)
  let rows = Math.floor(elements / out / 4) * 4;
  // a slab boundary on a group and a 32-bit word: out % block === 0 and out % 32 === 0 make every row one
  if (rows < 4) throw new RangeError(`a weight row of ${out} does not fit this context's textures`);
  return Math.min(rows, Math.ceil(inRows / 4) * 4);
}

/**
 * One projection weight `[inRows][out]` (input-major, as the export writes it), uploaded as slabs.
 *
 * @returns {Promise<{inRows: number, out: number, out4: number, codec: object | null,
 *   slabs: {k0: number, kn: number, codes?: any, table?: any, weight?: any}[]}>}
 */
export async function uploadProjection(execution, store, name, { slabElements } = {}) {
  await store.open?.(name);
  const shape = store.shape?.(name) ?? store.manifest?.tensors?.[name]?.shape;
  if (!Array.isArray(shape) || shape.length !== 2) throw new Error(`${name}: not a two-dimensional weight`);
  const [inRows, out] = shape;
  if (inRows % 4 !== 0 || out % 4 !== 0) throw new Error(`${name}: ${inRows} x ${out} is not a multiple of four`);
  const record = store.manifest?.tensors?.[name] ?? { dtype: "float32" };
  const codec = codecOf(record, name);
  if (codec !== null) {
    if (out % codec.block !== 0 || out % 32 !== 0 || codec.block % 4 !== 0) {
      throw new Error(`${name}: ${out} outputs at group ${codec.block} - a group must divide a row and four must `
        + "divide a group, or the projection's four-output decode straddles one");
    }
    if (typeof store.tensorSource !== "function") {
      throw new Error(`${name}: this store cannot hand over its codes (no tensorSource), and decoding a quantised `
        + "1.47 B network on the host is not an option here");
    }
  }
  const rowsPer = slabRowsFor(execution, codec, inRows, out, slabElements);
  const slabs = [];
  for (let k0 = 0; k0 < inRows; k0 += rowsPer) {
    const kn = Math.min(rowsPer, inRows - k0);
    const label = `mfold.${name.slice(6)}@${k0}`;
    if (codec !== null) {
      const source = store.tensorSource(name);
      const words = slabCodeWords(source, codec, k0 * out, kn * out);
      const codes = execution.storage.allocateWords(words.length, `${label}.codes`);
      execution.storage.writeWords(codes, words);
      const groups = (kn * out) / codec.block;
      const tableWords = slabTableWords(source, codec, (k0 * out) / codec.block, groups);
      const table = execution.storage.allocateWords(tableWords.length, `${label}.table`);
      execution.storage.writeWords(table, tableWords);
      slabs.push({ k0, kn, codes, table });
    } else {
      // float: decoded a slab at a time and held as float16 (rounded to nearest by Storage.write)
      const values = await readRange(store, name, k0 * out, kn * out);
      const weight = execution.allocateHalf(kn * out, label);
      execution.storage.write(weight, values instanceof Float32Array ? values : Float32Array.from(values));
      slabs.push({ k0, kn, weight });
    }
  }
  return { inRows, out, out4: out / 4, codec: codec === null ? null : { ...codec }, slabs };
}

/** Elements `[first, first + count)` of a tensor, decoded on the host without the store keeping the result. */
export async function readRange(store, name, first, count) {
  if (typeof store.tensorRangeSync === "function") {
    await store.open?.(name);
    return store.tensorRangeSync(name, first, count);
  }
  const whole = await store.tensor(name);
  return whole.subarray(first, first + count);
}

/** A small tensor (a norm's scale), whole, as float32 on the device. */
export async function uploadSmall(execution, store, name) {
  const values = await readRange(store, name, 0, tensorElements(store.manifest?.tensors?.[name] ?? {
    shape: store.shape(name) }));
  return execution.upload(Float32Array.from(values), `mfold.${name.slice(6)}`);
}

/**
 * The lmHead `[hidden][vocab]` as float32 with its outputs padded to a multiple of four: a float "projection" of one
 * slab (or several, on a small context), its pad columns zero.
 */
export async function uploadLmHead(execution, store, name, hidden, vocab, { slabElements } = {}) {
  const out = Math.ceil(vocab / 4) * 4;
  const rowsPer = slabRowsFor(execution, null, hidden, out, slabElements);
  const slabs = [];
  for (let k0 = 0; k0 < hidden; k0 += rowsPer) {
    const kn = Math.min(rowsPer, hidden - k0);
    const values = await readRange(store, name, k0 * vocab, kn * vocab);
    const padded = new Float32Array(kn * out);
    for (let k = 0; k < kn; k += 1) padded.set(values.subarray(k * vocab, (k + 1) * vocab), k * out);
    slabs.push({ k0, kn, weight: execution.upload(padded, `mfold.lmHead@${k0}`) });
  }
  return { inRows: hidden, out, out4: out / 4, codec: null, slabs };
}

/** Rows of the embedding table gathered on the host, each id decoded once and kept for the call. */
export function embeddingRows(store, hidden) {
  const name = "mfold/embed/weights";
  const kept = new Map();
  return async (ids) => {
    const x = new Float32Array(ids.length * hidden);
    for (let r = 0; r < ids.length; r += 1) {
      let row = kept.get(ids[r]);
      if (row === undefined) {
        row = Float32Array.from(await readRange(store, name, ids[r] * hidden, hidden));
        kept.set(ids[r], row);
      }
      x.set(row, r * hidden);
    }
    return x;
  };
}

/** Every tensor a projection weight holds, released. */
export function releaseProjection(execution, projection) {
  for (const slab of projection.slabs) {
    for (const tensor of [slab.codes, slab.table, slab.weight]) if (tensor !== undefined) execution.release(tensor);
  }
}

/** The names `uploadMarinfoldWeights` reads, in order - the "weights" phase counts them. */
export function marinfoldWeightNames(config) {
  const names = [];
  for (let l = 0; l < config.layers; l += 1) {
    for (const leaf of ["attnNorm/scale", "ffnNorm/scale", "qNorm/scale", "kNorm/scale",
      "qkv/weights", "attnOut/weights", "mlpUp/weights", "mlpDown/weights"]) {
      names.push(blockTensor(l, leaf));
    }
  }
  names.push("mfold/finalNorm/scale", "mfold/lmHead/weights");
  return names;
}

/**
 * Every weight the network reads, on the device; `onLoaded(done, total)` after each tensor. A throw part-way releases
 * what was uploaded.
 */
export async function uploadMarinfoldWeights(execution, store, config, { onLoaded, signal, slabElements } = {}) {
  const total = config.layers * 8 + 2;
  let done = 0;
  const tick = () => { done += 1; onLoaded?.(done, total); };
  const layers = [];
  const weights = { layers, finalNorm: undefined, lmHead: undefined };
  try {
    for (let l = 0; l < config.layers; l += 1) {
      signal?.throwIfAborted?.();
      const small = async (leaf) => { const t = await uploadSmall(execution, store, blockTensor(l, leaf)); tick(); return t; };
      const C = config.hidden, qkv = (config.heads + 2 * config.kvHeads) * config.headDim;
      const SHAPES = { "qkv/weights": [C, qkv], "attnOut/weights": [config.heads * config.headDim, C],
        "mlpUp/weights": [C, 2 * config.inter], "mlpDown/weights": [config.inter, C] };
      const big = async (leaf) => {
        // 🔴 INPUT-MAJOR OR REFUSED: an out-major export of a square weight would read as a transposed, plausible one
        const shape = store.shape?.(blockTensor(l, leaf)) ?? store.manifest?.tensors?.[blockTensor(l, leaf)]?.shape;
        if (String(shape) !== String(SHAPES[leaf])) {
          throw new Error(`${blockTensor(l, leaf)}: shape [${shape}], not the input-major [${SHAPES[leaf]}] this port reads`);
        }
        if (store.manifest?.weightLayout !== undefined && store.manifest.weightLayout !== "inner-major") {
          throw new Error(`MarinFold on WebGL2 reads input-major ("inner-major") weights, not ${store.manifest.weightLayout}`);
        }
        const p = await uploadProjection(execution, store, blockTensor(l, leaf), { slabElements });
        tick();
        return p;
      };
      const layer = {};
      layers.push(layer);
      layer.attnNorm = await small("attnNorm/scale");
      layer.ffnNorm = await small("ffnNorm/scale");
      layer.qNorm = await small("qNorm/scale");
      layer.kNorm = await small("kNorm/scale");
      layer.qkv = await big("qkv/weights");
      layer.attnOut = await big("attnOut/weights");
      layer.mlpUp = await big("mlpUp/weights");
      layer.mlpDown = await big("mlpDown/weights");
    }
    weights.finalNorm = await uploadSmall(execution, store, "mfold/finalNorm/scale");
    tick();
    weights.lmHead = await uploadLmHead(execution, store, "mfold/lmHead/weights", config.hidden, config.vocab,
      { slabElements });
    tick();
  } catch (cause) {
    releaseMarinfoldWeightTree(execution, weights);
    throw cause;
  }
  return weights;
}

/** Release everything `uploadMarinfoldWeights` put on the device (what of it exists). */
export function releaseMarinfoldWeightTree(execution, weights) {
  for (const layer of weights.layers) {
    for (const value of Object.values(layer)) {
      if (value === undefined) continue;
      if (Array.isArray(value.slabs)) releaseProjection(execution, value);
      else execution.release(value);
    }
  }
  if (weights.finalNorm !== undefined) execution.release(weights.finalNorm);
  if (weights.lmHead !== undefined) releaseProjection(execution, weights.lmHead);
  weights.layers.length = 0;
  weights.finalNorm = undefined;
  weights.lmHead = undefined;
}
