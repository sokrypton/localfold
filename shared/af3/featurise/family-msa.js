/**
 * Boltz-2's, IntelliFold-2's and RoseTTAFold3's MSA, built as each model's own code builds it, with the per-CELL
 * species-pairing flag the first and last read as their MSA feature's 35th column (`is_paired` / `msa_paired` /
 * `residue_is_paired`). The page used to give all three AlphaFold 3's pool and set the flag on the query row alone, so
 * every species-paired row of a complex read "unpaired".
 *
 * A port, line for line, of colabfold-cuda's cpp/featurise/boltz_pool.h and rf3_pool.h. Those were held there to the
 * genuine code on CASP17 9oeg: Boltz-2 2.2.1 (16,151 rows), IntelliFold (16,384) and atomworks 2.2.1 (10,000).
 * Every msa, deletion, paired, mask, profile and deletion-mean value was identical.
 *
 * Boltz-2 (main.py compute_msa, parse/csv.py parse_csv, featurizerv2.py construct_paired_msa):
 *   each chain's CSV is its paired rows that are not all gaps (at most 8,192), keyed by their index in the paired a3m,
 *   then its unpaired rows (without the query when there are paired ones) keyed -1, to 16,384 in all; parse_csv drops
 *   a sequence seen before and keeps 8,192 (IntelliFold-2: 16,384). Rows sharing a key across chains are laid side by
 *   side (keys most chains first, rolled over to the deepest), paired 1 on the chains the key holds; a chain the key
 *   lacks takes its next unused sequence (paired 0). Then every chain's unused rows side by side. Boltz-2's own quirks
 *   are kept: its `visited` set never matches (a paired sequence comes round again unpaired), no deletion survives
 *   prepare_msa_arrays, and the profile is over every row. IntelliFold-2 keeps deletions, takes each chain's profile
 *   and raw deletion mean over its own valid depth, and reads no paired flag.
 *
 * RoseTTAFold3 (atomworks join_multiple_msas_by_tax_id(dense=True, add_residue_is_paired_feature=True)):
 *   one a3m per protein entity (paired rows, then unpaired without the query; the first 10,000); TaxID from the header,
 *   a paired row r without one keyed 900000+r; entities joined left to right on shared TaxIDs, ordered (is the query's,
 *   TaxID, identity) descending; paired rows first, then each entity's own rows; the profile and insertion mean over
 *   unpadded cells.
 *
 * The flag rides in `batch.msaPaired` (one byte a pool cell); shared/af3/msa-draw.js carries it through a pass's draw
 * (a slot-filled cell reads 0) and the embedders read it per cell.
 */

import { chaiTokenise } from "./chai-msa.js";

const GAP = 21;

/** an A3M's records with headers, as chai_pool.h's chaiFasta reads them: a record with no sequence is kept */
export function fastaRecords(text) {
  const out = [];
  for (const raw of (text ?? "").split("\n")) {
    const line = raw.endsWith("\r") ? raw.slice(0, -1) : raw;
    if (line.startsWith(">")) out.push({ header: line.slice(1), row: "" });
    else if (out.length > 0) out[out.length - 1].row += line.replace(/\s+/g, "");
  }
  return out;
}

/** chain `chain`'s (1-based) own header out of a merged one (chai_msa.h chaiChainHeader) */
function chainHeader(header, chain) {
  const block = header.match(/^chain_[\d+]+\|(.*)$/);
  if (block !== null) return block[1];
  if (/^\d+:/.test(header)) {
    const part = header.split(/ (?=\d+:)/).find((one) => one.startsWith(`${chain}:`));
    return part === undefined ? "" : part.slice(`${chain}:`.length);
  }
  return header;
}

/**
 * Each chain's own a3m out of an alignment merged over the chains (chai_pool.h chaiSplitMerged): chain k takes
 * `lengths[k]` columns in order, with the insertions before them. A record that is only gaps in a chain is another
 * chain's row and is left out of it, except the query, and except under `keepGapRows` (a paired block, whose row
 * index is its pairing key).
 */
export function splitMerged(text, lengths, chainIds, keepGapRows = false) {
  const out = lengths.map(() => "");
  for (const [r, record] of fastaRecords(text).entries()) {
    const piece = lengths.map(() => "");
    let pending = "", chain = 0, column = 0;
    for (const ch of record.row) {
      if ((ch >= "A" && ch <= "Z") || ch === "-") {
        while (chain + 1 < lengths.length && column >= lengths[chain]) { chain += 1; column = 0; }
        piece[chain] += pending + ch; pending = ""; column += 1;
      } else if (ch >= "a" && ch <= "z") pending += ch;
    }
    if (piece.length > 0) piece[piece.length - 1] += pending;
    for (let k = 0; k < lengths.length; k += 1) {
      const gaps = ![...piece[k]].some((ch) => ch !== "-" && !(ch >= "a" && ch <= "z"));
      if (r > 0 && gaps && !keepGapRows) continue;
      out[k] += `>${chainHeader(record.header, chainIds[k])}\n${piece[k]}\n`;
    }
  }
  return out;
}

/**
 * Each fold chain's paired and unpaired a3m, from what the page holds: a merged alignment (`{paired, unpaired,
 * unpairedProfile}` or one string). The unpaired block is read BEFORE deduplication against the paired one
 * (`unpairedProfile`), which is the raw per-chain file a genuine run reads.
 */
export function perChainTexts(alignment, sequences, kinds, coversNucleic) {
  const lengths = [], ids = [];
  sequences.forEach((one, c) => {
    if (coversNucleic || (kinds[c] ?? "protein") === "protein") { lengths.push(one.length); ids.push(c + 1); }
  });
  const split = (text, keepGapRows) => {
    const out = sequences.map(() => "");
    if (text) splitMerged(text, lengths, ids, keepGapRows).forEach((one, k) => { out[ids[k] - 1] = one; });
    return out;
  };
  if (typeof alignment === "string") return { paired: sequences.map(() => ""), unpaired: split(alignment, false) };
  return {
    paired: alignment.paired ? split(alignment.paired, true) : sequences.map(() => ""),
    unpaired: split(alignment.unpairedProfile ?? alignment.unpaired ?? "", false),
  };
}

// ---------------------------------------------------------------------------------------------- Boltz-2 / IntelliFold-2

/** one chain's sequences as parse_csv leaves them (compute_msa's CSV, then parse_csv; maxSeqs its --max_msa_seqs) */
export function boltzChainMsa(paired, unpaired, maxSeqs = 8192) {
  const P = fastaRecords(paired).slice(0, 8192), U = fastaRecords(unpaired);
  const csv = [];
  P.forEach((record, i) => { if (/[^-]/.test(record.row)) csv.push({ key: i, row: record.row }); });
  const havePaired = csv.length;
  let un = U.map((record) => record.row);
  if (un.length > 16384 - havePaired) un = un.slice(0, 16384 - havePaired);
  if (havePaired && un.length > 0) un = un.slice(1);
  for (const row of un) csv.push({ key: -1, row });
  const visited = new Set();
  const out = [];
  for (const { key, row } of csv) {
    const line = row.replace(/^[ \t\r]+|[ \t\r]+$/g, "");
    if (line === "") continue;
    const flat = line.replace(/-/g, "").toUpperCase();
    if (visited.has(flat)) continue;
    visited.add(flat);
    const { tokens, deletions } = chaiTokenise(line);
    out.push({ key, tokens, deletions });
    if (out.length >= maxSeqs) break;
  }
  return out;
}

/**
 * Replaces the batch's MSA with Boltz-2's joined rows (`batch.msaPaired` a cell). `msas` one per fold chain (polymer
 * chains in order; a chain with none, empty). False, the batch untouched, when no chain has an alignment.
 * if2: IntelliFold-2's fork: deletions kept, the query row the featuriser's, each chain's profile and deletion mean
 * over its own valid depth, and no msa_paired.
 */
export function applyBoltzMsa(b, msas, if2 = false) {
  if (!msas.some((m) => m.length > 1)) return false;
  const T = b.tokens, RESTYPES = b.profile.length / T;
  const chainIds = [];
  for (let t = 0; t < T; t += 1) if (b.seqMask[t] > 0 && !chainIds.includes(b.asymId[t])) chainIds.push(b.asymId[t]);
  chainIds.sort((x, y) => x - y);
  const C = chainIds.length;
  const depth = new Array(C).fill(1), msa = new Array(C).fill(null);
  for (let c = 0; c < C; c += 1) {
    const idx = chainIds[c] - 1;
    if (idx >= 0 && idx < msas.length && msas[idx].length > 0) { msa[c] = msas[idx]; depth[c] = msas[idx].length; }
  }
  // taxonomy_map: key -> [(chain, seq)], in the order first met; kept where two or more sequences carry it
  const keyOrder = [], taxa = new Map();
  for (let c = 0; c < C; c += 1) {
    if (msa[c] === null) continue;
    for (let s = 0; s < depth[c]; s += 1) {
      const key = msa[c][s].key;
      if (key === -1) continue;
      if (!taxa.has(key)) { keyOrder.push(key); taxa.set(key, []); }
      taxa.get(key).push([c, s]);
    }
  }
  const chainsOf = (k) => new Set(taxa.get(k).map((p) => p[0])).size;
  const kept = keyOrder.filter((k) => taxa.get(k).length > 1);
  kept.sort((x, y) => chainsOf(y) - chainsOf(x));       // (Array.prototype.sort is stable)
  const available = [];
  for (let c = 0; c < C; c += 1) {
    const list = [];
    for (let s = 1; s < depth[c]; s += 1) list.push(s);
    available.push({ list, at: 0 });
  }
  const take = (c) => (available[c].at < available[c].list.length ? available[c].list[available[c].at++] : -1);
  const left = (c) => available[c].list.length - available[c].at;
  const MAX_PAIRS = 8192, MAX_TOTAL = 16384;
  const pairing = [new Array(C).fill(0)], flag = [new Array(C).fill(1)];
  outer: for (const k of kept) {
    const occ = new Map();          // chain -> its sequences under the key, chains in ascending order as Boltz's dict
    for (const [c, s] of taxa.get(k)) { if (!occ.has(c)) occ.set(c, []); occ.get(c).push(s); }
    const order = [...occ.keys()];
    let most = 0;
    for (const v of occ.values()) most = Math.max(most, v.length);
    for (let i = 0; i < most; i += 1) {
      const row = new Array(C).fill(-2), f = new Array(C).fill(0);
      for (const c of order) { const v = occ.get(c); row[c] = v[i % v.length]; f[c] = 1; }
      for (let c = 0; c < C; c += 1) if (row[c] === -2) row[c] = take(c);
      pairing.push(row); flag.push(f);
      if (pairing.length >= MAX_PAIRS) break outer;
    }
  }
  let most = 0;
  for (let c = 0; c < C; c += 1) most = Math.max(most, left(c));
  const unpairedRows = Math.min(MAX_TOTAL - Math.min(MAX_TOTAL, pairing.length), most);
  for (let r = 0; r < unpairedRows; r += 1) {
    const row = new Array(C).fill(-1);
    for (let c = 0; c < C; c += 1) if (left(c) > 0) row[c] = take(c);
    pairing.push(row); flag.push(new Array(C).fill(0));
    if (pairing.length >= MAX_TOTAL) break;
  }
  pairing.length = Math.min(pairing.length, MAX_TOTAL); flag.length = pairing.length;
  // the cells: each token's chain and residue column; the query row the batch's own (a ligand's UNK); a chain without
  // an alignment its query and then gaps
  const R = pairing.length;
  const chainOf = new Int32Array(T).fill(-1);
  for (let t = 0; t < T; t += 1) chainOf[t] = chainIds.indexOf(b.asymId[t]);
  const query = Int8Array.from(b.msa.subarray(0, T));
  if (!if2) for (let t = 0; t < T; t += 1) if (b.isLigand?.[t] && b.seqMask[t] > 0) query[t] = 20;
  const outMsa = new Int8Array(R * T).fill(GAP), mask = new Uint8Array(R * T), del = new Uint8Array(R * T);
  const paired = new Uint8Array(R * T);
  for (let r = 0; r < R; r += 1) {
    for (let t = 0; t < T; t += 1) {
      const c = chainOf[t];
      if (c < 0 || !(b.seqMask[t] > 0)) continue;
      const at = r * T + t;
      mask[at] = 1;
      paired[at] = flag[r][c];
      const s = pairing[r][c];
      if (r === 0) { outMsa[at] = query[t]; continue; }
      if (s < 0 || msa[c] === null) continue;
      const one = msa[c][s], col = b.residueIndex[t] - 1;
      if (col >= 0 && col < one.tokens.length) {
        outMsa[at] = one.tokens[col];
        if (if2) del[at] = Math.min(one.deletions[col], 255);
      }
    }
  }
  b.sequences = R; b.msa = outMsa; b.msaMask = mask; b.deletionMatrix = del; b.pairedRows = 0;
  if (if2) delete b.msaPaired; else b.msaPaired = paired;
  if (if2) {
    for (let t = 0; t < T; t += 1) {
      const c = chainOf[t];
      if (c < 0) continue;
      const rows = Math.min(depth[c], R);
      const counts = new Float64Array(RESTYPES);
      let d = 0;
      for (let r = 0; r < rows; r += 1) {
        const v = outMsa[r * T + t];
        if (v >= 0 && v < RESTYPES) counts[v] += 1;
        d += del[r * T + t];
      }
      for (let k = 0; k < RESTYPES; k += 1) b.profile[t * RESTYPES + k] = counts[k] / rows;
      b.deletionMean[t] = d / rows;
    }
    return true;
  }
  // the profile over every row (a one-hot mean, the gap its own class); the deletion mean zero
  for (let t = 0; t < T; t += 1) {
    const counts = new Float64Array(RESTYPES);
    for (let r = 0; r < R; r += 1) { const v = outMsa[r * T + t]; if (v >= 0 && v < RESTYPES) counts[v] += 1; }
    for (let k = 0; k < RESTYPES; k += 1) b.profile[t * RESTYPES + k] = counts[k] / R;
    b.deletionMean[t] = 0;
  }
  return true;
}

// ------------------------------------------------------------------------------------------------------ RoseTTAFold3

function taxId(description, fallback) {
  const m = description.match(/TaxID=(\d+)/);
  if (m !== null) return m[1];
  return fallback < 0 ? "" : String(fallback);
}

/** one entity's a3m rows, parsed (capitals and '-' columns, the lower-case before a column its count) */
function rf3EntityMsa(paired, unpaired, sequence) {
  const P = fastaRecords(paired), U = fastaRecords(unpaired);
  const strip = (s) => s.replace(/^[ \t\r]+|[ \t\r]+$/g, "");
  const rows = [];
  P.forEach((record, r) => rows.push([strip(record.row), taxId(record.header, r ? 900000 + r : -1)]));
  for (let r = rows.length === 0 ? 0 : 1; r < U.length; r += 1) rows.push([strip(U[r].row), taxId(U[r].header, -1)]);
  let kept = rows.filter((one) => one[0] !== "");
  if (kept.length === 0) kept = [[sequence, ""]];
  kept = kept.slice(0, 10000);
  const parsed = kept.map((one) => chaiTokenise(one[0]));
  const width = Math.max(0, ...parsed.map((one) => one.tokens.length));
  const m = { rows: kept.length, width, msa: new Int32Array(kept.length * width).fill(GAP),
              ins: new Int32Array(kept.length * width), padded: new Uint8Array(kept.length * width),
              tax: ["query", ...kept.slice(1).map((one) => one[1])], anyPaired: new Uint8Array(kept.length), isPaired: null };
  parsed.forEach((one, r) => one.tokens.forEach((token, k) => {
    m.msa[r * width + k] = token; m.ins[r * width + k] = one.deletions[k];
  }));
  return m;
}

function rf3Join(a, b) {
  const inB = new Set(b.tax), shared = new Set(a.tax.filter((t) => t !== "" && inB.has(t)));
  const matched = (m) => {
    const idx = [];
    for (let r = 0; r < m.rows; r += 1) if (shared.has(m.tax[r])) idx.push(r);
    const sim = idx.map((row) => {
      let same = 0;
      for (let k = 0; k < m.width; k += 1) same += m.msa[row * m.width + k] === m.msa[k] ? 1 : 0;
      return same / m.width;
    });
    const order = idx.map((_, i) => i);
    order.sort((x, y) => {
      const qx = m.tax[idx[x]] === m.tax[0] ? 1 : 0, qy = m.tax[idx[y]] === m.tax[0] ? 1 : 0;
      if (qx !== qy) return qx - qy;
      if (m.tax[idx[x]] !== m.tax[idx[y]]) return m.tax[idx[x]] < m.tax[idx[y]] ? -1 : 1;
      return sim[x] < sim[y] ? -1 : sim[x] > sim[y] ? 1 : 0;
    });
    return order.reverse().map((i) => idx[i]);
  };
  const numbered = (m, rows) => {
    const seen = new Map();
    return rows.map((r) => { const t = m.tax[r], n = seen.get(t) ?? 0; seen.set(t, n + 1); return `${t}_${n}`; });
  };
  const ia = matched(a), ib = matched(b);
  const na = numbered(a, ia), nb = numbered(b, ib);
  const sa = new Set(na), sb = new Set(nb);
  const ia2 = ia.filter((_, i) => sb.has(na[i])), ib2 = ib.filter((_, i) => sa.has(nb[i]));
  const usedA = new Set(ia2), usedB = new Set(ib2);
  const ua = [], ub = [];
  for (let r = 0; r < a.rows; r += 1) if (!usedA.has(r)) ua.push(r);
  for (let r = 0; r < b.rows; r += 1) if (!usedB.has(r)) ub.push(r);
  const width = a.width + b.width, rows = ia2.length + ua.length + ub.length;
  const o = { rows, width, msa: new Int32Array(rows * width).fill(GAP), ins: new Int32Array(rows * width),
              padded: new Uint8Array(rows * width).fill(1), tax: [], anyPaired: [], isPaired: null };
  const put = (to, m, from, off) => {
    for (let k = 0; k < m.width; k += 1) {
      const d = to * width + off + k, s = from * m.width + k;
      o.msa[d] = m.msa[s]; o.ins[d] = m.ins[s]; o.padded[d] = m.padded[s];
    }
  };
  let r = 0;
  for (let i = 0; i < ia2.length; i += 1, r += 1) {
    put(r, a, ia2[i], 0); put(r, b, ib2[i], a.width); o.tax.push(a.tax[ia2[i]]); o.anyPaired.push(1);
  }
  for (const u of ua) { put(r, a, u, 0); o.tax.push(a.tax[u]); o.anyPaired.push(a.anyPaired[u] ?? 0); r += 1; }
  for (const u of ub) { put(r, b, u, a.width); o.tax.push(b.tax[u]); o.anyPaired.push(0); r += 1; }
  return o;
}

/** the dense join over the entities, back into each entity's own columns (with its isPaired) */
function rf3JoinByTaxId(msas) {
  let out = msas[0];
  for (let e = 1; e < msas.length; e += 1) out = rf3Join(out, msas[e]);
  const pairedRows = [], unpairedRows = [];
  for (let r = 0; r < out.rows; r += 1) (out.anyPaired[r] ? pairedRows : unpairedRows).push(r);
  const bounds = [0];
  for (const m of msas) bounds.push(bounds[bounds.length - 1] + m.width);
  const keep = msas.map(() => []);
  let depth = 0;
  msas.forEach((_, e) => {
    for (const r of unpairedRows) {
      let gaps = true;
      for (let k = bounds[e]; k < bounds[e + 1] && gaps; k += 1) gaps = out.msa[r * out.width + k] === GAP;
      if (!gaps) keep[e].push(r);
    }
    depth = Math.max(depth, keep[e].length);
  });
  return msas.map((src, e) => {
    const width = src.width, rows = pairedRows.length + depth;
    const m = { rows, width, msa: new Int32Array(rows * width).fill(GAP), ins: new Int32Array(rows * width),
                padded: new Uint8Array(rows * width).fill(1), isPaired: new Uint8Array(rows * width) };
    let r = 0;
    const take = (from, paired) => {
      for (let k = 0; k < width; k += 1) {
        const d = r * width + k, s = from * out.width + bounds[e] + k;
        m.msa[d] = out.msa[s]; m.ins[d] = out.ins[s]; m.padded[d] = paired ? out.padded[s] : 0;
        m.isPaired[d] = paired && !out.padded[s] ? 1 : 0;
      }
      r += 1;
    };
    for (const p of pairedRows) take(p, true);
    for (const u of keep[e]) take(u, false);
    return m;
  });
}

/**
 * Replaces the batch's MSA with RoseTTAFold3's (`batch.msaPaired` a cell); `paired`/`unpaired` one a3m per fold chain.
 * False, the batch untouched, when no protein chain has an alignment.
 */
export function applyRf3Msa(b, sequences, kinds, paired, unpaired) {
  const T = b.tokens, RESTYPES = b.profile.length / T;
  const keys = [], chainEntity = new Map();
  let entities = [];
  sequences.forEach((sequence, c) => {
    if ((kinds[c] ?? "protein") !== "protein") return;
    const pp = paired[c] ?? "", up = unpaired[c] ?? "";
    if (fastaRecords(pp).length < 2 && fastaRecords(up).length < 2) return;
    const key = `${sequence}\u0000${pp}\u0000${up}`;
    let at = keys.indexOf(key);
    if (at < 0) { keys.push(key); entities.push(rf3EntityMsa(pp, up, sequence)); at = keys.length - 1; }
    chainEntity.set(c, at);
  });
  if (entities.length === 0) return false;
  if (entities.length > 1) entities = rf3JoinByTaxId(entities);
  else entities[0].isPaired = new Uint8Array(entities[0].rows * entities[0].width);
  let rows = 1;
  for (const e of entities) rows = Math.max(rows, e.rows);
  const query = Int8Array.from(b.msa.subarray(0, T));
  for (let t = 0; t < T; t += 1) if (query[t] === GAP) query[t] = b.aatype[t];
  // an atomised residue (several tokens on one residue) reads no alignment
  const perResidue = new Map();
  for (let t = 0; t < T; t += 1) {
    const k = `${b.asymId[t]}:${b.residueIndex[t]}`;
    perResidue.set(k, (perResidue.get(k) ?? 0) + 1);
  }
  const atomised = new Uint8Array(T);
  for (let t = 0; t < T; t += 1) atomised[t] = b.seqMask[t] > 0 && perResidue.get(`${b.asymId[t]}:${b.residueIndex[t]}`) > 1 ? 1 : 0;
  const outMsa = new Int8Array(rows * T).fill(GAP), mask = new Uint8Array(rows * T);
  const pairedCells = new Uint8Array(rows * T), padded = new Uint8Array(rows * T).fill(1), ins = new Int32Array(rows * T);
  for (let t = 0; t < T; t += 1) {
    outMsa[t] = query[t]; padded[t] = 0; pairedCells[t] = 1;
    if (b.seqMask[t] > 0) for (let r = 0; r < rows; r += 1) mask[r * T + t] = 1;
  }
  for (const c of [...chainEntity.keys()].sort((x, y) => x - y)) {
    const m = entities[chainEntity.get(c)];
    const sel = [];
    for (let t = 0; t < T; t += 1) if (b.seqMask[t] > 0 && b.asymId[t] === c + 1 && !atomised[t]) sel.push(t);
    let colMax = -1;
    for (const t of sel) colMax = Math.max(colMax, b.residueIndex[t] - 1);
    for (let r = 1; r < m.rows; r += 1) {
      if (m.width > colMax) {
        for (const t of sel) {
          const col = b.residueIndex[t] - 1, at = r * T + t, s = r * m.width + col;
          outMsa[at] = m.msa[s]; ins[at] = m.ins[s]; padded[at] = m.padded[s]; pairedCells[at] = m.isPaired[s];
        }
      } else for (const t of sel) padded[r * T + t] = 0;
    }
  }
  const del = new Uint8Array(rows * T);
  for (let k = 0; k < ins.length; k += 1) del[k] = Math.min(ins[k], 255);
  // the profile and the insertion mean over the unpadded cells
  for (let t = 0; t < T; t += 1) {
    const counts = new Float64Array(RESTYPES);
    let d = 0, live = 0;
    for (let r = 0; r < rows; r += 1) {
      const at = r * T + t;
      if (padded[at]) continue;
      live += 1; d += ins[at];
      counts[Math.min(Math.max(outMsa[at], 0), RESTYPES - 1)] += 1;
    }
    live = Math.max(live, 1);
    for (let k = 0; k < RESTYPES; k += 1) b.profile[t * RESTYPES + k] = counts[k] / live;
    b.deletionMean[t] = d / live;
  }
  b.sequences = rows; b.msa = outMsa; b.msaMask = mask; b.deletionMatrix = del; b.msaPaired = pairedCells;
  b.pairedRows = 0;
  return true;
}
