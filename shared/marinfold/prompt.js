/**
 * MarinFold's contacts-v1 prompt, the randomness it is drawn with, and the ranked record - everything about the
 * pairwise readout that is not the network. colabfold-cuda's mfold/src/mfold.cu is the twin, line for line, so that a
 * backend here run at a seed reads the SAME prompts as `cf-mfold --seed=<seed>` and can be held to its score.npy.
 *
 * The readout (MarinFold's contacts_v1/inference.py, the method behind its published numbers):
 *   lp1[i]    = log P(<p_i> | prefix, <contact>)
 *   lp2[i, j] = log P(<p_j> | prefix, <contact>, <p_i>)
 *   P[i, j]   = exp(lp1[i] + lp2[i, j]) + exp(lp1[j] + lp2[j, i])
 * from ONE prefill of the 2L + 8 token prefix and ONE batched step of L rows, each appending its own <p_i>. Both log
 * probabilities are a FULL log-softmax over the vocabulary gathered at the L position tokens, never renormalised over
 * them, each floored at log(1e-30). --ensemble=K averages P over K prompts (the ring offset and the statement order
 * redrawn each time, from one generator).
 */

export const MARINFOLD_RING = 2000;
export const MARINFOLD_MIN_SEPARATION = 6;
export const MARINFOLD_FLOOR_LOG = Math.log(1e-30);
export const MARINFOLD_DEFAULT_ENSEMBLE = 8;     // (past K = 8 the curve is flat: colabfold-cuda's mfold/README.md)
const AA_ORDER = "ARNDCQEGHILKMFPSTWYV";         // mfold::AA_ORDER - an index, the token comes from the manifest

/** std::mt19937_64, exactly: the same seed gives cf-mfold's draws, so a prompt here is that binary's prompt. */
export class Mt19937_64 {
  constructor(seed) {
    const M64 = (1n << 64n) - 1n;
    this.mt = new Array(312);
    this.mt[0] = BigInt.asUintN(64, BigInt(seed));
    for (let i = 1; i < 312; i += 1) {
      const prev = this.mt[i - 1];
      this.mt[i] = (6364136223846793005n * (prev ^ (prev >> 62n)) + BigInt(i)) & M64;
    }
    this.index = 312;
  }

  /** the next 64-bit draw, a BigInt */
  next() {
    const mt = this.mt, UPPER = 0xFFFFFFFF80000000n, LOWER = 0x7FFFFFFFn, A = 0xB5026F5AA96619E9n;
    if (this.index >= 312) {
      for (let i = 0; i < 312; i += 1) {
        const x = (mt[i] & UPPER) | (mt[(i + 1) % 312] & LOWER);
        let xa = x >> 1n;
        if (x & 1n) xa ^= A;
        mt[i] = mt[(i + 156) % 312] ^ xa;
      }
      this.index = 0;
    }
    let y = mt[this.index++];
    y ^= (y >> 29n) & 0x5555555555555555n;
    y ^= (y << 17n) & 0x71D67FFFEDA60000n;
    y ^= (y << 37n) & 0xFFF7EEE000000000n;
    y ^= y >> 43n;
    return BigInt.asUintN(64, y);
  }

  /** rng() % n, as the C++ writes it (n a positive integer) */
  below(n) { return Number(this.next() % BigInt(n)); }
}

/** a sequence as residue indices into AA_ORDER (-1 for anything else: the unknown token), whitespace skipped */
export function marinfoldResidues(sequence) {
  const out = [];
  for (const ch of sequence) {
    if (/\s/.test(ch)) continue;
    out.push(AA_ORDER.indexOf(ch.toUpperCase()));
  }
  return out;
}

/** refuses what cf-mfold refuses, with its sentences */
export function checkMarinfoldLength(residues, config) {
  const L = residues.length;
  if (L < MARINFOLD_MIN_SEPARATION + 1) {
    throw new Error(`${L} residues is too short to hold a |i - j| >= ${MARINFOLD_MIN_SEPARATION} pair`);
  }
  if (L > MARINFOLD_RING) throw new Error(`${L} residues is past contacts-v1's ${MARINFOLD_RING}-index ring`);
  if (2 * L + 9 > config.ctx) throw new Error(`${L} residues need ${2 * L + 9} tokens, past the model's ${config.ctx}`);
}

/**
 * <contacts-v1> <begin_sequence> (<p_k> <AA_k> | <n-term> <p_0> | <c-term> <p_L-1>)* <begin_statements> <contact>,
 * the statements shuffled as units and the ring offset drawn - buildPrompt in mfold.cu. `config` is
 * manifest.marinfold. Returns { ids: Int32Array (2L + 8), positionTokens: Int32Array (L) }.
 */
export function buildMarinfoldPrompt(config, residues, rng) {
  const L = residues.length, tok = config.tokens;
  const offset = rng.below(MARINFOLD_RING);
  const positionTokens = new Int32Array(L);
  for (let k = 0; k < L; k += 1) positionTokens[k] = tok.pos0 + (offset + k) % MARINFOLD_RING;
  const statements = [];
  for (let k = 0; k < L; k += 1) {
    const aa = residues[k];
    statements.push([positionTokens[k], aa < 0 ? tok.unk : config.aminoAcidTokens[AA_ORDER[aa]]]);
  }
  statements.push([tok.nTerm, positionTokens[0]]);
  statements.push([tok.cTerm, positionTokens[L - 1]]);
  for (let i = statements.length; i > 1; i -= 1) {
    const j = rng.below(i);
    [statements[i - 1], statements[j]] = [statements[j], statements[i - 1]];
  }
  const ids = new Int32Array(2 * L + 8);
  let at = 0;
  ids[at++] = tok.contactsV1;
  ids[at++] = tok.beginSequence;
  for (const [a, b] of statements) { ids[at++] = a; ids[at++] = b; }
  ids[at++] = tok.beginStatements;
  ids[at++] = tok.contact;
  return { ids, positionTokens };
}

/**
 * The running contact map a backend keeps: `sum` (L x L) gathers exp(lp1[i] + lp2[i, j]) at (i, j) AND (j, i) row by
 * row, so after all L rows of a realisation it holds exactly that realisation's P - which is what lets a page draw the
 * map filling in as the rows are computed, with no approximation once they are all done.
 */
export class MarinfoldScore {
  constructor(L) { this.L = L; this.sum = new Float64Array(L * L); this.realisations = 0; }

  /** rows [row0, row0 + rows): lp1 (L) and lp2 (rows x L, row r is position row0 + r) */
  addRows(lp1, lp2, row0, rows) {
    const L = this.L, floor = MARINFOLD_FLOOR_LOG;
    for (let r = 0; r < rows; r += 1) {
      const i = row0 + r, a = Math.max(lp1[i], floor);
      for (let j = 0; j < L; j += 1) {
        const v = Math.exp(a + Math.max(lp2[r * L + j], floor));
        this.sum[i * L + j] += v;
        this.sum[j * L + i] += v;
      }
    }
  }

  endRealisation() { this.realisations += 1; }

  /** the average over realisations so far (a partial one counted as one: the picture while it fills) */
  average(partial = false) {
    const n = Math.max(1, this.realisations + (partial ? 1 : 0));
    const out = new Float32Array(this.L * this.L);
    for (let k = 0; k < out.length; k += 1) out[k] = this.sum[k] / n;
    return out;
  }
}

/**
 * cf-mfold's contacts.json for a finished map: every |i - j| >= 6 pair ranked highest first (a stable sort, ties in
 * index order), 1-based - the file shared/af3/featurise/helico-contacts.js reads, of which Helico takes the top L.
 */
export function marinfoldContactsJson(score, L, { name = "sequence", ensemble = 1, top = 0 } = {}) {
  const pairs = [];
  for (let i = 0; i < L; i += 1) for (let j = i + MARINFOLD_MIN_SEPARATION; j < L; j += 1) pairs.push([i, j]);
  pairs.sort((p, q) => score[q[0] * L + q[1]] - score[p[0] * L + p[1]]);   // (Array.prototype.sort is stable)
  const kept = top > 0 && top < pairs.length ? pairs.slice(0, top) : pairs;
  const g = (v) => Number(Math.fround(v).toPrecision(6)).toString();
  return `{"entry_id": "${name}", "n_residues": ${L}, "min_seq_separation": ${MARINFOLD_MIN_SEPARATION}, `
    + `"method": "pairwise",\n "n_ensemble": ${ensemble}, "pairs": [`
    + kept.map(([i, j]) => `[${i + 1}, ${j + 1}]`).join(", ")
    + `],\n "score": [${kept.map(([i, j]) => g(score[i * L + j])).join(", ")}]}\n`;
}
