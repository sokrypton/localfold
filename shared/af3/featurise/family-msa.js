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
  // a job's own per-chain texts (mergeJobAlignments), as they are - the native exporter's chainPaired / chainUnpaired
  // (af3_export.h), which every family builder there reads whenever the job carries alignments
  if (alignment.perChain !== undefined) return { paired: alignment.perChain.paired.slice(), unpaired: alignment.perChain.unpaired.slice() };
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
    // (atomworks transforms the mean as it does each cell's count - msa.py featurize_msa_like_af3:
    // `ins_mean = transform_ins_counts(ins_mean)`, 2/pi atan(m/3); RF3 reads deletion_mean that way)
    b.deletionMean[t] = 2 / Math.PI * Math.atan(d / live / 3);
  }
  b.sequences = rows; b.msa = outMsa; b.msaMask = mask; b.deletionMatrix = del; b.msaPaired = pairedCells;
  b.pairedRows = 0;
  return true;
}

// ------------------------------------------------------------------------------- Protenix-2 / Mol-1 / OpenDDE

/*
 * Their MSA as genuine Protenix builds it (protenix/data/msa/msa_featurizer.py FeatureAssemblyLine, msa_utils.py
 * MSAPairingEngine, msa_pair_as_unpair True; Mol-1's and OpenDDE's MSA code is Protenix's line for line) -
 * colabfold-cuda's protenix_pool.h, twin for twin. Pairing is by SPECIES from each description (a UniProt entry name or
 * a ColabFold UniRef100 header's taxon), not ColabFold's rows: on CASP17 9yw4 only 573 of its 2,791 paired rows were
 * the port's old ones. Held to genuine Protenix on 9yw4 and 9oeg: every row, deletion, profile and deletion-mean value,
 * with rows of EQUAL rank kept in their order - numpy breaks a float32 tie however its SIMD sort lands (x86 AVX2 and
 * aarch64 disagree), so genuine Protenix has no one answer there.
 */

/** numpy's generic aquicksort over a comparator (npysort quicksort.cpp; heapsort past its depth limit) */
function npArgsort(num, less) {
  const a = Array.from({ length: num }, (_, i) => i);
  if (num < 2) return a;
  const heapsort = (lo, n) => {
    const at = (i) => lo + i - 1;
    for (let l = n >> 1; l > 0; l -= 1) {
      const tmp = a[at(l)]; let i = l, j = l << 1;
      while (j <= n) {
        if (j < n && less(a[at(j)], a[at(j + 1)])) j += 1;
        if (less(tmp, a[at(j)])) { a[at(i)] = a[at(j)]; i = j; j += j; } else break;
      }
      a[at(i)] = tmp;
    }
    for (; n > 1;) {
      const tmp = a[at(n)]; a[at(n)] = a[at(1)]; n -= 1;
      let i = 1, j = 2;
      while (j <= n) {
        if (j < n && less(a[at(j)], a[at(j + 1)])) j += 1;
        if (less(tmp, a[at(j)])) { a[at(i)] = a[at(j)]; i = j; j += j; } else break;
      }
      a[at(i)] = tmp;
    }
  };
  const swap = (x, y) => { const t = a[x]; a[x] = a[y]; a[y] = t; };
  let cdepth = 0;
  for (let n = num; n > 1; n = Math.floor(n / 2)) cdepth += 1;
  cdepth *= 2;
  let pl = 0, pr = num - 1;
  const stack = [], depth = [];
  for (;;) {
    if (cdepth < 0) heapsort(pl, pr - pl + 1);
    else {
      while (pr - pl > 15) {
        const pm = pl + ((pr - pl) >> 1);
        if (less(a[pm], a[pl])) swap(pm, pl);
        if (less(a[pr], a[pm])) swap(pr, pm);
        if (less(a[pm], a[pl])) swap(pm, pl);
        const vp = a[pm];
        let pi = pl, pj = pr - 1;
        swap(pm, pj);
        for (;;) {
          do pi += 1; while (less(a[pi], vp));
          do pj -= 1; while (less(vp, a[pj]));
          if (pi >= pj) break;
          swap(pi, pj);
        }
        swap(pi, pr - 1);
        if (pi - pl < pr - pi) { stack.push(pi + 1, pr); pr = pi - 1; } else { stack.push(pl, pi - 1); pl = pi + 1; }
        cdepth -= 1; depth.push(cdepth);
      }
      for (let pi = pl + 1; pi <= pr; pi += 1) {
        const vi = a[pi]; let pj = pi;
        while (pj > pl && less(vi, a[pj - 1])) { a[pj] = a[pj - 1]; pj -= 1; }
        a[pj] = vi;
      }
    }
    if (stack.length === 0) break;
    pr = stack.pop(); pl = stack.pop(); cdepth = depth.pop();
  }
  return a;
}

const F32 = new Float32Array(1), U32 = new Uint32Array(F32.buffer);
const bitsOf = (x) => { F32[0] = x; return U32[0]; };
const fromBits = (u) => { U32[0] = u >>> 0; return F32[0]; };
/** a float32 fused multiply-add, rounded once: the float64 product of two float32s is exact, two-sum gives the add's
 * error, and the float32 rounding of the exact sum is taken by stepping from fround(t) where the error decides it */
function fmaf(a, b, c) {
  const p = a * b, t = p + c, bp = t - p, err = (p - (t - bp)) + (c - bp);
  let r = Math.fround(t);
  if (!Number.isFinite(r) || err === 0 && t === r) return r;
  const exact = (t - r) + err;                 // the exact sum minus r (both terms small; computed exactly enough)
  if (exact === 0) return r;
  const up = fromBits(r >= 0 ? bitsOf(r) + 1 : bitsOf(r) - 1);
  const down = fromBits(r > 0 ? bitsOf(r) - 1 : r < 0 ? bitsOf(r) + 1 : 0x80000001);
  const next = exact > 0 ? (r >= 0 ? up : down) : (r >= 0 ? down : up);
  const half = Math.abs(next - r) / 2;
  if (Math.abs(exact) > half) return next;
  if (Math.abs(exact) < half) return r;
  return (bitsOf(r) & 1) === 0 ? r : next;     // a tie: to even
}
/** numpy 2.x's float32 log on x86 AVX2 + FMA (loops_exponent_log simd_log_FLOAT), positive normal x - bit for bit */
export function npLogf(x) {
  const u = bitsOf(x);
  let e = Math.fround(((u >>> 23) & 0xff) - 126);
  let y = fromBits(((u & 0x7fffff) | (126 << 23)) >>> 0);
  if (y <= Math.fround(0.707106781186547524401)) { y = Math.fround(y + y); e = Math.fround(e - 1); }
  y = Math.fround(y - 1);
  const f = Math.fround;
  let num = fmaf(f(2.589979117907922693523e-02), y, f(3.808837741388407920751e-01));
  num = fmaf(num, y, f(1.480000633576506585156e+00)); num = fmaf(num, y, f(2.112677543073053063722e+00));
  num = fmaf(num, y, f(9.999999999999998702752e-01)); num = fmaf(num, y, 0);
  let den = fmaf(f(5.875095403124574342950e-03), y, f(1.546476374983906719538e-01));
  den = fmaf(den, y, f(9.864942958519418960339e-01)); den = fmaf(den, y, f(2.453006071784736363091e+00));
  den = fmaf(den, y, f(2.612677543073109236779e+00)); den = fmaf(den, y, 1);
  return fmaf(e, f(0.693147180559945309417232121458176568), Math.fround(num / den));
}
/** numpy's float32 pairwise sum (an axis reduction) */
function npPairwiseSum(a, from = 0, n = a.length) {
  const f = Math.fround;
  if (n < 8) { let r = 0; for (let i = 0; i < n; i += 1) r = f(r + a[from + i]); return r; }
  if (n <= 128) {
    const r = a.slice(from, from + 8).map(f);
    let i = 8;
    for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j += 1) r[j] = f(r[j] + a[from + i + j]);
    let res = f(f(f(r[0] + r[1]) + f(r[2] + r[3])) + f(f(r[4] + r[5]) + f(r[6] + r[7])));
    for (; i < n; i += 1) res = f(res + a[from + i]);
    return res;
  }
  let n2 = Math.floor(n / 2); n2 -= n2 % 8;
  return f(npPairwiseSum(a, from, n2) + npPairwiseSum(a, from + n2, n - n2));
}

/** protenix/data/tools/common.py parse_fasta: lines stripped, blank and '#' lines skipped */
function pxParse(text) {
  const seqs = [], descs = [];
  for (const raw of (text ?? "").split("\n")) {
    const line = raw.replace(/^[ \t\r\f\v]+|[ \t\r\f\v]+$/g, "");
    if (line === "" || line.startsWith("#")) continue;
    if (line.startsWith(">")) { descs.push(line.slice(1)); seqs.push(""); } else if (seqs.length > 0) seqs[seqs.length - 1] += line;
  }
  return { seqs, descs };
}
/** RawMsa._deduplicate_sequences: a sequence repeating an earlier one, lower-case letters aside, goes */
function pxDedup(m) {
  const seqs = [], descs = [], seen = new Set();
  m.seqs.forEach((s, i) => { const key = s.replace(/[a-z]/g, ""); if (!seen.has(key)) { seen.add(key); seqs.push(s); descs.push(m.descs[i]); } });
  return { seqs, descs };
}
/** MSAPairingEngine.get_species_ids */
function pxSpecies(d) {
  d = d.trim();
  const uniprot = d.match(/^(?:tr|sp)\|[A-Z0-9]{6,10}(?:_\d+)?\|(?:[A-Z0-9]{1,10}_)([A-Z0-9]{1,5})/);
  if (uniprot !== null) return uniprot[1];
  const uniref = d.match(/^UniRef100_[^_]+_([^_/]+)/);
  return uniref === null ? "" : uniref[1];
}
/** Protenix's codes (20 amino acids, UNK 20, RNA A G C U N 21-25, DNA 26-30, gap 31); -1 an insertion */
function pxCode(c, kind) {
  if (c === "-") return 31;
  if (kind === "rna") return { A: 21, G: 22, C: 23, U: 24, N: 25 }[c] ?? -1;
  if (kind === "dna") return { A: 26, G: 27, C: 28, T: 29, N: 30 }[c] ?? -1;
  const special = { B: 3, Z: 6, U: 4, J: 20, O: 20, X: 20 }[c];
  if (special !== undefined) return special;
  const k = "ARNDCQEGHILKMFPSTWYV".indexOf(c);
  return c.length === 1 && k >= 0 ? k : -1;
}
const PX_TO_AF3 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 30, 26, 27, 28, 29, 30, 21];
/** RawMsa.featurize: the columns the query's mapped characters make; anything unmapped an insertion */
function pxFeaturize(m, kind) {
  const rows = m.seqs.length;
  let cols = 0;
  for (const c of m.seqs[0]) if (pxCode(c, kind) >= 0) cols += 1;
  const msa = new Int32Array(rows * cols), del = new Int32Array(rows * cols), species = [];
  m.seqs.forEach((s, r) => {
    let col = 0, ins = 0;
    for (const c of s) {
      const v = pxCode(c, kind);
      if (v < 0) { ins += 1; continue; }
      if (col < cols) { msa[r * cols + col] = v; del[r * cols + col] = ins; }
      col += 1; ins = 0;
    }
    species.push(pxSpecies(m.descs[r]));
  });
  return { rows, cols, msa, del, species };
}

/**
 * Replaces the batch's MSA with Protenix's; `chains` one per fold chain: {sequence, kind, paired, unpaired}. False, the
 * batch untouched, when no protein chain has an alignment.
 */
export function applyProtenixMsa(b, chains) {
  const T = b.tokens, C = chains.length, RESTYPES = b.profile.length / T;
  if (!chains.some((c) => c.kind === "protein" && (pxParse(c.unpaired).seqs.length > 1 || pxParse(c.paired).seqs.length > 1))) return false;
  const needPairing = new Set(chains.filter((c) => c.kind === "protein").map((c) => c.sequence)).size > 1;
  const MAX = 16384, MAXP = MAX / 2, PER_SPECIES = 600;
  const up = [], pp = [], prof = [], delMean = [];
  chains.forEach((ch) => {
    const polymer = ["protein", "rna", "dna"].includes(ch.kind);
    const skip = !polymer || ch.sequence.length <= 4;
    let u = ch.unpaired ?? "";
    const p = ch.paired ?? "";
    if (ch.kind === "protein" && p !== "") {                          // msa_pair_as_unpair
      const joined = pxDedup(pxParse(p + (p.endsWith("\n") ? "" : "\n") + u));
      u = joined.seqs.map((s, i) => `>${joined.descs[i]}\n${s}\n`).join("");
    }
    const withQuery = (m) => (m.seqs.length > 0 ? m : { seqs: [ch.sequence], descs: ["Original query"] });
    const kind = polymer ? ch.kind : "protein";
    const um = withQuery(pxDedup(pxParse(!skip && (ch.kind === "protein" || ch.kind === "rna") ? u : "")));
    const pm = withQuery(pxParse(!skip && needPairing && ch.kind === "protein" ? p : ""));
    const uf = pxFeaturize(um, kind), pf = pxFeaturize(pm, kind);
    up.push(uf); pp.push(pf);
    const L = uf.cols, pr = new Float64Array(L * 32), dm = new Float64Array(L);
    for (let r = 0; r < uf.rows; r += 1) for (let k = 0; k < L; k += 1) { pr[k * 32 + uf.msa[r * L + k]] += 1; dm[k] += uf.del[r * L + k]; }
    for (let i = 0; i < pr.length; i += 1) pr[i] /= uf.rows;
    for (let k = 0; k < L; k += 1) dm[k] /= uf.rows;
    prof.push(pr); delMean.push(dm);
  });
  // pairing by species, then the unpaired rows a paired row repeats dropped
  let pairedRows = pp.map((f) => Array.from({ length: f.rows }, (_, r) => r));
  if (needPairing) {
    const speciesRows = chains.map(() => new Map()), speciesOrder = [], speciesChains = new Map(), speciesMin = new Map();
    pp.forEach((f, c) => {
      const ids = f.species;
      if (ids.length === 0 || (ids.length === 1 && !ids[0])) return;
      const order = npArgsort(ids.length, (x, y) => ids[x] < ids[y]);
      const uniq = [];
      for (const i of order) {
        if (uniq.length === 0 || uniq[uniq.length - 1] !== ids[i]) uniq.push(ids[i]);
        if (!speciesRows[c].has(ids[i])) speciesRows[c].set(ids[i], []);
        speciesRows[c].get(ids[i]).push(i);
      }
      for (const s of uniq) {
        if (!speciesChains.has(s)) { speciesOrder.push(s); speciesChains.set(s, 0); }
        speciesChains.set(s, speciesChains.get(s) + 1);
        speciesMin.set(s, Math.min(speciesMin.get(s) ?? PER_SPECIES, speciesRows[c].get(s).length));
      }
    });
    const byCount = new Map();
    for (const s of speciesOrder) if (s && speciesChains.get(s) > 1) {
      const n = speciesChains.get(s);
      if (!byCount.has(n)) byCount.set(n, []);
      byCount.get(n).push(s);
    }
    const rows = [new Array(C).fill(0)];
    let total = 0;
    for (const count of [...byCount.keys()].sort((x, y) => y - x)) {
      const block = [];
      for (const s of byCount.get(count)) {
        for (let k = 0; k < speciesMin.get(s); k += 1) {
          block.push(chains.map((_, c) => (speciesRows[c].has(s) ? speciesRows[c].get(s)[k] : -1)));
        }
      }
      const rank = block.map((row) => npPairwiseSum(row.map((v) => npLogf(Math.fround(Math.abs(v) + Math.fround(1e-10))))));
      // (rows of EQUAL rank keep their order - see above)
      const order = block.map((_, i) => i).sort((x, y) => (rank[x] < rank[y] ? -1 : rank[x] > rank[y] ? 1 : 0));
      for (const i of order) rows.push(block[i]);
      total += block.length;
      if (total >= MAXP) break;
    }
    rows.length = Math.min(rows.length, MAXP);
    pairedRows = chains.map((_, c) => rows.map((row) => row[c]));
  }
  const pairedCell = (c, i, k, del) => {
    const r = pairedRows[c][i];
    if (r < 0) return del ? 0 : 31;
    return del ? pp[c].del[r * pp[c].cols + k] : pp[c].msa[r * pp[c].cols + k];
  };
  const unpairedKeep = up.map((f, c) => {
    const L = f.cols, seen = new Set();
    if (needPairing) {
      for (let i = 0; i < pairedRows[c].length; i += 1) {
        let key = ""; for (let k = 0; k < L; k += 1) key += String.fromCharCode(65 + pairedCell(c, i, k, false));
        seen.add(key);
      }
    }
    const keep = [];
    for (let r = 0; r < f.rows; r += 1) {
      let key = ""; for (let k = 0; k < L; k += 1) key += String.fromCharCode(65 + f.msa[r * L + k]);
      if (!needPairing || !seen.has(key)) keep.push(r);
    }
    return keep;
  });
  const keepPaired = [];
  for (let i = 0; i < pairedRows[0].length; i += 1) {
    let gaps = true;
    for (let c = 0; c < C && gaps; c += 1) for (let k = 0; k < pp[c].cols && gaps; k += 1) gaps = pairedCell(c, i, k, false) === 31;
    if (!gaps) keepPaired.push(i);
  }
  const ps = Math.min(keepPaired.length, MAXP);
  const us = unpairedKeep.map((keep) => Math.max(0, Math.min(keep.length, MAX - ps)));
  const maxP = ps, maxU = Math.max(...us), R = maxP + maxU;
  const chainOf = new Int32Array(T).fill(-1), colOf = new Int32Array(T).fill(-1);
  for (let t = 0; t < T; t += 1) {
    if (b.seqMask[t] > 0 && b.asymId[t] >= 1 && b.asymId[t] <= C && (b.residueOfToken?.[t] ?? 0) >= 0) {
      chainOf[t] = b.asymId[t] - 1; colOf[t] = b.residueIndex[t] - 1;
    }
  }
  const query = Int8Array.from(b.msa.subarray(0, T));
  const msa = new Int8Array(R * T).fill(21), del = new Uint8Array(R * T);
  const readsMsa = (c) => chains[c].kind === "protein" || chains[c].kind === "rna";
  for (let t = 0; t < T; t += 1) {
    const c = chainOf[t], k = colOf[t];
    msa[t] = query[t];
    if (!(c >= 0 && k >= 0 && k < up[c].cols && readsMsa(c))) continue;
    for (let r = 0; r < R; r += 1) {
      const at = r * T + t;
      let code = 31, d = 0;
      if (r < maxP) { code = pairedCell(c, keepPaired[r], k, false); d = pairedCell(c, keepPaired[r], k, true); }
      else if (r - maxP < us[c]) {
        const row = unpairedKeep[c][r - maxP];
        code = up[c].msa[row * up[c].cols + k]; d = up[c].del[row * up[c].cols + k];
      }
      msa[at] = r === 0 ? query[t] : PX_TO_AF3[code]; del[at] = Math.min(d, 127);
    }
  }
  // Protenix's patch: a non-protein chain's rows that are all gap in its columns read its query
  const tokensOfChain = new Map();
  for (let t = 0; t < T; t += 1) if (b.seqMask[t] > 0) {
    if (!tokensOfChain.has(b.asymId[t])) tokensOfChain.set(b.asymId[t], []);
    tokensOfChain.get(b.asymId[t]).push(t);
  }
  for (const [asym, toks] of tokensOfChain) {
    const c = asym - 1;
    if (c >= 0 && c < C && chains[c].kind === "protein") continue;
    for (let r = 1; r < R; r += 1) {
      if (toks.every((t) => msa[r * T + t] === 21)) for (const t of toks) msa[r * T + t] = query[t];
    }
  }
  const mask = new Uint8Array(R * T).fill(1);
  for (let t = 0; t < T; t += 1) if (!(b.seqMask[t] > 0)) for (let r = 0; r < R; r += 1) mask[r * T + t] = 0;
  b.sequences = R; b.msa = msa; b.deletionMatrix = del; b.msaMask = mask; b.pairedRows = maxP;
  for (let t = 0; t < T; t += 1) {
    const c = chainOf[t], k = colOf[t];
    if (c < 0 || k < 0 || k >= up[c].cols || !readsMsa(c)) continue;
    const acc = new Float64Array(RESTYPES);
    for (let j = 0; j < 32; j += 1) acc[PX_TO_AF3[j]] += prof[c][k * 32 + j];
    for (let j = 0; j < RESTYPES; j += 1) b.profile[t * RESTYPES + j] = acc[j];
    b.deletionMean[t] = delMean[c][k];
  }
  return true;
}
