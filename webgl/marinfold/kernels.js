/**
 * MarinFold's Qwen3 decoder in WebGL2: the GLSL. ./model.js drives these; ./weights.js uploads what they read.
 *
 * The network is colabfold-cuda's mfold/src/qwen3.cuh (and cpu/marinfold/model.js, its line-for-line CPU twin):
 *
 *     h     = RMSNorm(x; attnNorm) @ qkv                 -> [q | k | v], 32 query heads over 8 key/value heads, head 64
 *     q, k  = RMSNorm(q; qNorm), RMSNorm(k; kNorm)       PER HEAD, over the 64 of one head, BEFORE the rotation
 *     q, k  = RoPE(q, k)                                 llama3-scaled, rotate_half (d pairs with d + D/2)
 *     x     = x + attn(q, k, v) @ attnOut                causal; a step row sees the prefix and its OWN slot only
 *     x     = x + (silu(u[:inter]) * u[inter:]) @ mlpDown,   u = RMSNorm(x; ffnNorm) @ mlpUp   (GATE HALF FIRST)
 *
 * Every tensor is a LINEAR index into an RGBA32F texture (webgl/runtime/storage.js): element i at texel i / 4,
 * component i % 4, the texture W = 2048 texels wide. Every kernel below writes EVERY texel of its target, zeros past
 * the element count, because a pooled texture keeps the previous tensor's bytes.
 *
 * 🔴 THE PROJECTION IS ITS OWN KERNEL, NOT webgl/kernels/linear.js, BECAUSE THE WEIGHTS ARE INPUT-MAJOR AND
 * QUANTISED ALONG THE OUTPUT. `linear` decodes int5 codes in its inner loop only for an OUT-major `[out][in]` weight;
 * an input-major one it decodes WHOLE to float16 first (`decodedInt5`), which at 1.47 B parameters is 2.9 GB of
 * texture. In `[in][out]` the codes of one input row run along the output - so the four outputs a fragment owns are
 * four CONSECUTIVE codes of one group, which is the cheapest decode there is (one or two words, one table entry).
 * Any packed width 1-8 decodes here: the format (shared/weights/dtype.js readTensor) is one little-endian bitstream,
 * code e at bit e * bits, because a group is a whole number of bytes; int8 is the same stream, signed, zero-free.
 *
 * 🔴 AND THE GROUP TABLE IS ONE WORD A GROUP, `packHalf2x16(scale, zero)`: the scale and zero ship as float16, so the
 * word is their two bit patterns side by side and `unpackHalf2x16` is EXACT - half the bytes of the float32 pairs
 * webgl/runtime/int5.js keeps, which at int5 group 32 is 0.75 bytes a weight against 0.875.
 *
 * 🔴 AND THE RMSNorm AND THE SwiGLU ARE FOLDED INTO THE PROJECTION'S x READ (`xMode`), so neither the normalised rows
 * nor the 8192-wide gated activation is ever a tensor: mode 1 multiplies x by its row's 1/rms (a 4-row stats tensor,
 * `rmsStatsSource`) and the scale, mode 2 reads the gate and the up half of mlpUp's output and multiplies
 * silu(gate) * up. Both are the arithmetic cf-mfold does, in its order, one rounding fewer.
 *
 * Every builder is memoised (`memoSource`), its widths baked as `const int` and its lengths uniforms, so a new
 * length compiles nothing.
 */
import { ONE_TARGET, PRELUDE, memoSource, targetDeclarations } from "../runtime/execution.js";

/** `uint` component `c` of a uvec4, `c` a runtime int. */
const PICK = `
uint mfPick(uvec4 v, int c) {
  return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w;
}
uvec4 mfWords(highp usampler2D tex, int texel) {
  return texelFetch(tex, ivec2(texel % W, texel / W), 0);
}
`;

/**
 * GLSL: four consecutive weights of a quantised stream, `element` a multiple of four.
 *
 * Code e is at bit e * BITS of the slab's word stream; its group is e / BLOCK, and the group's (scale, zero) is one
 * word of `tableTex`, packHalf2x16(scale, zero). Four codes are at most 32 bits, so they lie in the word they start
 * in and, past a shift, the next one - which is in the same texel unless the first word was the texel's last.
 *
 * @param {{bits: number, block: number, signed: boolean}} codec
 */
export const codecGlsl = ({ bits, block, signed }) => `
const int BITS = ${bits};
const int BLOCK = ${block};
const uint MASK = ${(1 << bits) - 1}u;
uniform highp usampler2D codeTex;
uniform highp usampler2D tableTex;
${PICK}
vec4 mfDecode4(int element) {
  int bit = element * BITS;
  int word = bit >> 5;
  int channel = word & 3;
  int texel = word >> 2;
  uvec4 first = mfWords(codeTex, texel);
  uint lo = mfPick(first, channel);
  int shift = bit & 31;
  uint stream = lo >> uint(shift);
  if (shift + 4 * BITS > 32) {
    // (shift > 0 here, so 32 - shift is a legal shift: 4 * BITS <= 32)
    uint hi = channel == 3 ? mfWords(codeTex, texel + 1).x : mfPick(first, channel + 1);
    stream = stream | (hi << uint(32 - shift));
  }
  uvec4 codes = uvec4(stream, stream >> uint(BITS), stream >> uint(2 * BITS), stream >> uint(3 * BITS)) & uvec4(MASK);
  vec4 value = vec4(codes);
${signed ? "  value -= 256.0 * vec4(greaterThanEqual(codes, uvec4(128u)));\n" : ""}  int group = element / BLOCK;
  vec2 sz = unpackHalf2x16(mfPick(mfWords(tableTex, group >> 2), group & 3));
  return value * sz.x + sz.y;
}
`;

/**
 * The projection: `rows` rows of x (slab-local inputs [K0, K0 + 4 * KN4) of each) against one weight SLAB
 * `[KN4 * 4][OUT]`, into `blockRows` row PLANES - plane b, texel `rq * OUT4 + g`, holds row `rq * blockRows + b`,
 * outputs `4g .. 4g + 3`: webgl/kernels/linear.js's plane layout, so its `blockRepackSource` turns the planes back
 * into `[rows][OUT]` and adds the residual (or the previous slab's sum) in the same draw.
 *
 * A fragment owns four outputs of `blockRows` rows: per input it decodes four weights once and spends them on every
 * row - which is the whole point at the step's 16 rows, where the weight stream is the cost.
 *
 * 🔴 THE ROW BLOCK RUNS FASTEST (`rowFastest`, the default): texel `g * RQ + rq`, so the fragments beside each other
 * decode the SAME codes for different rows and the second read is a cache hit - linear.js's `rowFastest`, measured
 * there on its int5 path. Its objection (the repack then strides by the row-block count) is weak here: RQ is 2 at the
 * step's 16 rows and 16 at a 128-row prefill chunk. `blockRepackSource(blockRows, rowFastest, ...)` reads either.
 *
 * `codec`: {bits, block, signed} for a code stream, or null for a float weight texture `[KN4 * 4][OUT]` (RGBA32F or
 * RGBA16F, sampled the same way). `xMode`: 0 x as it is, 1 RMS-normalised (statsTex = 1/rms a row, scaleTex the
 * norm's scale), 2 SwiGLU of a `[gate | up]` row (UP4 texels apart).
 *
 * Uniforms: ROWS, OUT, OUT4, RQ (row blocks), K0_4 (the slab's first input / 4), KN4 (its inputs / 4), XSTRIDE4
 * (x's row in texels), UP4 (mode 2).
 */
const projectSourceUncached = (codec, xMode, blockRows, rowFastest = true) => {
  const each = (template) => Array.from({ length: blockRows }, (_, b) => template(b)).join("\n");
  const xRead = (b) => (xMode === 0 ? `fetch4(xTex, x${b} + i4)`
    : xMode === 1 ? `fetch4(xTex, x${b} + i4) * n${b} * s`
      : `mfSilu(fetch4(xTex, x${b} + i4)) * fetch4(xTex, x${b} + UP4 + i4)`);
  const weightAt = (k) => (codec === null ? `fetch4(weightTex, (${k}) * OUT4 + g)` : `mfDecode4((${k}) * OUT + g * 4)`);
  return `${PRELUDE}${targetDeclarations(blockRows)}
uniform sampler2D xTex;
${xMode === 1 ? "uniform sampler2D statsTex;\nuniform sampler2D scaleTex;" : ""}
${codec === null ? "uniform sampler2D weightTex;" : codecGlsl(codec)}
uniform int ROWS;
uniform int OUT;
uniform int OUT4;
uniform int RQ;
uniform int K0_4;
uniform int KN4;
uniform int XSTRIDE4;
${xMode === 2 ? "uniform int UP4;" : ""}
${xMode === 2 ? "vec4 mfSilu(vec4 v) { return v / (vec4(1.0) + exp(-v)); }" : ""}

void main() {
  int texel = linearTexel();
  if (texel >= RQ * OUT4) {
${each((b) => `    result${b} = vec4(0.0);`)}
    return;
  }
${rowFastest ? `  int g = texel / RQ;
  int rq = texel - g * RQ;` : `  int rq = texel / OUT4;
  int g = texel - rq * OUT4;`}
${each((b) => `  int row${b} = min(rq * ${blockRows} + ${b}, ROWS - 1);
  int x${b} = row${b} * XSTRIDE4 + K0_4;${xMode === 1 ? `\n  float n${b} = fetch1(statsTex, row${b});` : ""}
  vec4 a${b} = vec4(0.0);`)}
  for (int i4 = 0; i4 < KN4; ++i4) {
${xMode === 1 ? "    vec4 s = fetch4(scaleTex, K0_4 + i4);" : ""}
${each((b) => `    vec4 v${b} = ${xRead(b)};`)}
    int k = i4 * 4;
    vec4 w = ${weightAt("k")};
${each((b) => `    a${b} += v${b}.x * w;`)}
    w = ${weightAt("k + 1")};
${each((b) => `    a${b} += v${b}.y * w;`)}
    w = ${weightAt("k + 2")};
${each((b) => `    a${b} += v${b}.z * w;`)}
    w = ${weightAt("k + 3")};
${each((b) => `    a${b} += v${b}.w * w;`)}
  }
${each((b) => `  result${b} = a${b};`)}
}`;
};

/**
 * 1/rms of each row: element r of the output is `inversesqrt(mean(x[r]^2) + EPS)`, four rows a fragment - rmsNormK's
 * `rsqrtf(sum / C + eps)`. Uniforms ROWS, C4 (channels / 4), XSTRIDE4; float EPS.
 */
const rmsStatsSourceUncached = () => `${PRELUDE}${ONE_TARGET}
uniform sampler2D xTex;
uniform int ROWS;
uniform int C4;
uniform int XSTRIDE4;
uniform float EPS;

float mfRowInverse(int row) {
  float total = 0.0;
  for (int c = 0; c < C4; ++c) {
    vec4 v = fetch4(xTex, row * XSTRIDE4 + c);
    total += dot(v, v);
  }
  return inversesqrt(total / float(C4 * 4) + EPS);
}

void main() {
  int row = linearTexel() * 4;
  if (row >= ROWS) { result = vec4(0.0); return; }
  result = vec4(
    mfRowInverse(row),
    row + 1 < ROWS ? mfRowInverse(row + 1) : 0.0,
    row + 2 < ROWS ? mfRowInverse(row + 2) : 0.0,
    row + 3 < ROWS ? mfRowInverse(row + 3) : 0.0);
}`;

/**
 * The per-head RMSNorm and the rotation of one projection's q or k heads - qkNormRopeK, into a tensor of its own:
 * `[rows][HEADS_OUT][D]` from the heads at texel offset SRC_OFF4 of each `SRC4`-texel row of qkv.
 *
 * A fragment owns four dimensions of one head: it sums the head's 64 squares (16 texels; recomputed by each of the
 * head's 16 fragments, which is cheaper than a pass), normalises its own four and their rotation partners (d pairs
 * with d + D/2: rotate_half), and rotates. The (cos, sin) table is the host's, `[row][cos D/2 | sin D/2]`, and row r
 * reads table row `r * CS_STEP` - CS_STEP 0 for the step, whose rows are all at position P.
 *
 * Uniforms ROWS, HEADS_OUT, SRC4, SRC_OFF4, CS_STEP; float EPS.
 */
const qkNormRopeSourceUncached = (headDim) => `${PRELUDE}${ONE_TARGET}
const int D = ${headDim};
const int D4 = ${headDim / 4};
const int HALF4 = ${headDim / 8};
uniform sampler2D qkvTex;
uniform sampler2D scaleTex;
uniform sampler2D csTex;
uniform int ROWS;
uniform int HEADS_OUT;
uniform int SRC4;
uniform int SRC_OFF4;
uniform int CS_STEP;
uniform float EPS;

void main() {
  int texel = linearTexel();
  int perRow = HEADS_OUT * D4;
  if (texel >= ROWS * perRow) { result = vec4(0.0); return; }
  int row = texel / perRow;
  int rest = texel - row * perRow;
  int head = rest / D4;
  int q4 = rest - head * D4;
  int base = row * SRC4 + SRC_OFF4 + head * D4;
  float total = 0.0;
  for (int d = 0; d < D4; ++d) {
    vec4 v = fetch4(qkvTex, base + d);
    total += dot(v, v);
  }
  float n = inversesqrt(total / float(D) + EPS);
  bool low = q4 < HALF4;
  int mate4 = low ? q4 + HALF4 : q4 - HALF4;
  vec4 mine = fetch4(qkvTex, base + q4) * n * fetch4(scaleTex, q4);
  vec4 mate = fetch4(qkvTex, base + mate4) * n * fetch4(scaleTex, mate4);
  int frequency4 = low ? q4 : mate4;
  int csRow = row * CS_STEP;
  vec4 c = fetch4(csTex, csRow * D4 + frequency4);
  vec4 sn = fetch4(csTex, csRow * D4 + HALF4 + frequency4);
  result = low ? mine * c - mate * sn : mine * c + mate * sn;
}`;

/**
 * Rows of a source written into a target: target row t in [DST0, DST0 + N) takes source row `t - DST0 + SRC0`,
 * texels [OFF4, OFF4 + W4) of its SRC4-texel row; every other target row is `oldTex`'s (HAS_OLD 1) or zero. It is
 * the key/value cache's append (stashKvK) - the cache ping-pongs, since a draw cannot write part of a texture - and a
 * row slice. Uniforms OUT_ROWS, W4, DST0, N, SRC0, SRC4, OFF4, HAS_OLD.
 */
const rowsCopySourceUncached = () => `${PRELUDE}${ONE_TARGET}
uniform sampler2D srcTex;
uniform sampler2D oldTex;
uniform int OUT_ROWS;
uniform int W4;
uniform int DST0;
uniform int N;
uniform int SRC0;
uniform int SRC4;
uniform int OFF4;
uniform int HAS_OLD;

void main() {
  int texel = linearTexel();
  if (texel >= OUT_ROWS * W4) { result = vec4(0.0); return; }
  int row = texel / W4;
  int g = texel - row * W4;
  if (row >= DST0 && row < DST0 + N) {
    result = fetch4(srcTex, (row - DST0 + SRC0) * SRC4 + OFF4 + g);
  } else {
    result = HAS_OLD == 1 ? fetch4(oldTex, texel) : vec4(0.0);
  }
}`;

/**
 * The attention scores, `S[(r * H + h) * NKP + j] = q . k_j / sqrt(D)`, four keys a fragment - the dot products
 * attnK computes, written out so the softmax below reads each once rather than once per output dimension.
 *
 * Key j < nk(r) = LIM0 + r * LIMSTEP is cache slot j (`kTex`, `[slots][KVH][D]`); with OWN 1, key PC is the row's own
 * (`kOwnTex`, `[rows][KVH][D]`); any other j reads 0 and is never used. Prefill: LIM0 = slot0 + 1, LIMSTEP 1, OWN 0 -
 * causal over the cache this chunk was just appended to. Step: LIM0 = PC = P, LIMSTEP 0, OWN 1.
 *
 * Uniforms ROWS, NKP4 (keys per (row, head) / 4), PC, LIM0, LIMSTEP, OWN.
 */
const scoresSourceUncached = (heads, kvHeads, headDim) => `${PRELUDE}${ONE_TARGET}
const int H = ${heads};
const int KVH = ${kvHeads};
const int GROUP = ${heads / kvHeads};
const int D4 = ${headDim / 4};
const float SCALE = ${(1 / Math.sqrt(headDim)).toPrecision(10)};
uniform sampler2D qTex;
uniform sampler2D kTex;
uniform sampler2D kOwnTex;
uniform int ROWS;
uniform int NKP4;
uniform int PC;
uniform int LIM0;
uniform int LIMSTEP;
uniform int OWN;

int mfKind(int j, int nk) { return j < nk ? 1 : (OWN == 1 && j == PC ? 2 : 0); }

void main() {
  int texel = linearTexel();
  if (texel >= ROWS * H * NKP4) { result = vec4(0.0); return; }
  int rh = texel / NKP4;
  int j4 = texel - rh * NKP4;
  int row = rh / H;
  int head = rh - row * H;
  int kh = head / GROUP;
  int nk = LIM0 + row * LIMSTEP;
  int qb = (row * H + head) * D4;
  int j = j4 * 4;
  int kind0 = mfKind(j, nk);
  int kind1 = mfKind(j + 1, nk);
  int kind2 = mfKind(j + 2, nk);
  int kind3 = mfKind(j + 3, nk);
  int own = (row * KVH + kh) * D4;
  int b0 = kind0 == 1 ? (j * KVH + kh) * D4 : own;
  int b1 = kind1 == 1 ? ((j + 1) * KVH + kh) * D4 : own;
  int b2 = kind2 == 1 ? ((j + 2) * KVH + kh) * D4 : own;
  int b3 = kind3 == 1 ? ((j + 3) * KVH + kh) * D4 : own;
  vec4 dots = vec4(0.0);
  if (kind0 + kind1 + kind2 + kind3 > 0) {
    for (int d4 = 0; d4 < D4; ++d4) {
      vec4 q = fetch4(qTex, qb + d4);
      if (kind0 != 0) dots.x += dot(q, kind0 == 1 ? fetch4(kTex, b0 + d4) : fetch4(kOwnTex, b0 + d4));
      if (kind1 != 0) dots.y += dot(q, kind1 == 1 ? fetch4(kTex, b1 + d4) : fetch4(kOwnTex, b1 + d4));
      if (kind2 != 0) dots.z += dot(q, kind2 == 1 ? fetch4(kTex, b2 + d4) : fetch4(kOwnTex, b2 + d4));
      if (kind3 != 0) dots.w += dot(q, kind3 == 1 ? fetch4(kTex, b3 + d4) : fetch4(kOwnTex, b3 + d4));
    }
  }
  result = dots * SCALE;
}`;

/**
 * The softmax over a row's keys and the weighted values - the rest of attnK: out `[rows][H][D]`, four dimensions of
 * one (row, head) a fragment. Two sweeps of the row's scores (the maximum, then the weights), the values read once.
 * The cache's values are `vTex` (`[slots][KVH][D]`); the row's OWN value (OWN 1) is in `vOwnTex`, the projection's
 * qkv, at texel `row * VOWN4 + VOWN_OFF4 + kh * D4`.
 *
 * Uniforms ROWS, NKP4, PC, LIM0, LIMSTEP, OWN, VOWN4, VOWN_OFF4.
 */
const attendSourceUncached = (heads, kvHeads, headDim) => `${PRELUDE}${ONE_TARGET}
const int H = ${heads};
const int KVH = ${kvHeads};
const int GROUP = ${heads / kvHeads};
const int D4 = ${headDim / 4};
uniform sampler2D sTex;
uniform sampler2D vTex;
uniform sampler2D vOwnTex;
uniform int ROWS;
uniform int NKP4;
uniform int PC;
uniform int LIM0;
uniform int LIMSTEP;
uniform int OWN;
uniform int VOWN4;
uniform int VOWN_OFF4;

void main() {
  int texel = linearTexel();
  int perRow = H * D4;
  if (texel >= ROWS * perRow) { result = vec4(0.0); return; }
  int row = texel / perRow;
  int rest = texel - row * perRow;
  int head = rest / D4;
  int c4 = rest - head * D4;
  int kh = head / GROUP;
  int nk = LIM0 + row * LIMSTEP;
  int sb = (row * H + head) * NKP4;
  int n4 = (nk + 3) / 4;
  float m = -1e30;
  for (int j4 = 0; j4 < n4; ++j4) {
    vec4 s = fetch4(sTex, sb + j4);
    int j = j4 * 4;
    m = max(m, s.x);
    if (j + 1 < nk) m = max(m, s.y);
    if (j + 2 < nk) m = max(m, s.z);
    if (j + 3 < nk) m = max(m, s.w);
  }
  float ownScore = 0.0;
  if (OWN == 1) {
    ownScore = fetch1(sTex, sb * 4 + PC);
    m = max(m, ownScore);
  }
  float total = 0.0;
  vec4 acc = vec4(0.0);
  for (int j4 = 0; j4 < n4; ++j4) {
    vec4 s = fetch4(sTex, sb + j4);
    int j = j4 * 4;
    float e = exp(s.x - m);
    total += e;
    acc += e * fetch4(vTex, (j * KVH + kh) * D4 + c4);
    if (j + 1 < nk) {
      e = exp(s.y - m);
      total += e;
      acc += e * fetch4(vTex, ((j + 1) * KVH + kh) * D4 + c4);
    }
    if (j + 2 < nk) {
      e = exp(s.z - m);
      total += e;
      acc += e * fetch4(vTex, ((j + 2) * KVH + kh) * D4 + c4);
    }
    if (j + 3 < nk) {
      e = exp(s.w - m);
      total += e;
      acc += e * fetch4(vTex, ((j + 3) * KVH + kh) * D4 + c4);
    }
  }
  if (OWN == 1) {
    float e = exp(ownScore - m);
    total += e;
    acc += e * fetch4(vOwnTex, row * VOWN4 + VOWN_OFF4 + kh * D4 + c4);
  }
  result = acc / total;
}`;

export const projectSource = memoSource(projectSourceUncached);
export const rmsStatsSource = memoSource(rmsStatsSourceUncached);
export const qkNormRopeSource = memoSource(qkNormRopeSourceUncached);
export const rowsCopySource = memoSource(rowsCopySourceUncached);
export const scoresSource = memoSource(scoresSourceUncached);
export const attendSource = memoSource(attendSourceUncached);
