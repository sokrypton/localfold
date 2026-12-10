/**
 * chai-1's MSA rows as genuine chai-lab 0.6.1 assembles them, row for row - colabfold-cuda's cpp/featurise/chai_pool.h,
 * twin for twin (test:featurise holds the two to the same bytes). Not AlphaFold 3's pool with chai's features over it,
 * which is what af3-any-model's _chai_msa reads, and which on CASP17 9oeg read 16,383 rows (7,964 species-paired, then
 * every unpaired row, the paired ones' duplicates included) where chai-lab reads 11,237.
 *
 * From a per-chain table (the a3m route, chai_lab/data/parsing/msas/aligned_pqt.py merge_a3m_in_directory: the file's
 * first record the query, the rest one database - uniref90 - and no pairing key; or the ColabFold-server route,
 * chai_lab/data/dataset/msas/colabfold.py: the paired rows keyed by their index, then the unpaired rows not among
 * them, the database by the header), chai-lab:
 *   - groupby(source_database).head(quota - 1) - the groups in SORTED name order - and then sort_values by the
 *     database's priority, which is numpy's argsort(kind="quicksort"): an introsort, NOT stable, so the rows of one
 *     database come out permuted, deterministically (npArgsortQuick below);
 *   - pairs (pair_and_merge_msas) on the (key, edit-distance rank) every chain of depth > 1 has, at most 8,192, puts
 *     them first, the rest in order, cuts each chain at 16,384 rows, pads to the deepest and joins over the tokens;
 *   - drops the joined rows that repeat one before them (drop_duplicates over the tokens).
 * Every cell keeps its database and its pairing key: MSADataSource is 4 (none) on a masked cell or the query, and
 * IsPairedMSA is a cell whose key is the row's first token's, on a live cell with a key.
 */

/** numpy's npysort heapsort.cpp aheapsort_ over a[lo .. lo + n), 1-based as numpy writes it */
function npAheapsort(v, a, lo, n) {
  const get = (i) => a[lo + i - 1];
  const set = (i, x) => { a[lo + i - 1] = x; };
  for (let l = n >> 1; l > 0; l -= 1) {
    const tmp = get(l);
    let i = l, j = l << 1;
    while (j <= n) {
      if (j < n && v[get(j)] < v[get(j + 1)]) j += 1;
      if (v[tmp] < v[get(j)]) { set(i, get(j)); i = j; j += j; } else break;
    }
    set(i, tmp);
  }
  while (n > 1) {
    const tmp = get(n); set(n, get(1)); n -= 1;
    let i = 1, j = 2;
    while (j <= n) {
      if (j < n && v[get(j)] < v[get(j + 1)]) j += 1;
      if (v[tmp] < v[get(j)]) { set(i, get(j)); i = j; j += j; } else break;
    }
    set(i, tmp);
  }
}

/** numpy's npysort quicksort.cpp aquicksort_, which pandas' sort_values reaches through nargsort: SMALL_QUICKSORT 15,
 * median of three, the depth limit 2 * floor(log2 n) */
export function npArgsortQuick(v) {
  const num = v.length;
  const a = Array.from({ length: num }, (_, i) => i);
  if (num < 2) return a;
  let cdepth = 0;
  for (let n = num; n > 1; n >>= 1) cdepth += 1;
  cdepth *= 2;
  let pl = 0, pr = num - 1;
  const stack = [], depth = [];
  const swap = (x, y) => { const t = a[x]; a[x] = a[y]; a[y] = t; };
  for (;;) {
    if (cdepth < 0) {
      npAheapsort(v, a, pl, pr - pl + 1);
    } else {
      while (pr - pl > 15) {
        const pm = pl + ((pr - pl) >> 1);
        if (v[a[pm]] < v[a[pl]]) swap(pm, pl);
        if (v[a[pr]] < v[a[pm]]) swap(pr, pm);
        if (v[a[pm]] < v[a[pl]]) swap(pm, pl);
        const vp = v[a[pm]];
        let pi = pl, pj = pr - 1;
        swap(pm, pj);
        for (;;) {
          do pi += 1; while (v[a[pi]] < vp);
          do pj -= 1; while (vp < v[a[pj]]);
          if (pi >= pj) break;
          swap(pi, pj);
        }
        swap(pi, pr - 1);
        if (pi - pl < pr - pi) { stack.push(pi + 1, pr); pr = pi - 1; }
        else { stack.push(pl, pi - 1); pl = pi + 1; }
        cdepth -= 1;
        depth.push(cdepth);
      }
      for (let pi = pl + 1; pi <= pr; pi += 1) {
        const vi = a[pi], vp = v[vi];
        let pj = pi;
        while (pj > pl && vp < v[a[pj - 1]]) { a[pj] = a[pj - 1]; pj -= 1; }
        a[pj] = vi;
      }
    }
    if (stack.length === 0) break;
    pr = stack.pop(); pl = stack.pop(); cdepth = depth.pop();
  }
  return a;
}

/** Bio.SeqIO's fasta records: [header, sequence], the sequence the following lines joined with whitespace removed */
export function chaiFasta(text) {
  const out = [];
  for (const raw of (text ?? "").split("\n")) {
    const line = raw.endsWith("\r") ? raw.slice(0, -1) : raw;
    if (line.startsWith(">")) out.push([line.slice(1), ""]);
    else if (out.length > 0) out[out.length - 1][1] += line.replace(/\s+/g, "");
  }
  return out;
}

const allGap = (s) => ![...s].some((ch) => ch !== "-");

/** chain `chain`'s (1-based) own header out of a merged one (chai_msa.h chaiChainHeader): `chain_1+2|desc`, ColabFold's
 * tab-joined paired header (DUMMY for a chain with no hit, its hits sharing one database), `1:desc 2:desc`, or itself */
export function chaiChainHeader(header, chain) {
  const block = header.match(/^chain_[\d+]+\|(.*)$/);
  if (block !== null) return block[1];
  const hit = header.indexOf("\tUniRef");
  if (header.startsWith("DUMMY\t") && hit >= 0) return header.slice(hit + 1);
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
export function chaiSplitMerged(text, lengths, chainIds, keepGapRows = false) {
  const out = lengths.map(() => "");
  chaiFasta(text).forEach(([header, row], r) => {
    const piece = lengths.map(() => "");
    let pending = "", chain = 0, column = 0;
    for (const ch of row) {
      if ((ch >= "A" && ch <= "Z") || ch === "-") {
        while (chain + 1 < lengths.length && column >= lengths[chain]) { chain += 1; column = 0; }
        piece[chain] += pending + ch; pending = ""; column += 1;
      } else if (ch >= "a" && ch <= "z") pending += ch;
    }
    if (piece.length > 0) piece[piece.length - 1] += pending;
    for (let k = 0; k < lengths.length; k += 1) {
      const gaps = ![...piece[k]].some((ch) => ch !== "-" && !(ch >= "a" && ch <= "z"));
      if (r > 0 && gaps && !keepGapRows) continue;
      out[k] += `>${chaiChainHeader(header, chainIds[k])}\n${piece[k]}\n`;
    }
  });
  return out;
}

/** the a3m route: one file, its first record the query and the rest `source`, no key */
export function chaiA3mTable(a3m, source = "uniref90") {
  return chaiFasta(a3m).map(([, seq], i) => ({ seq, source: i === 0 ? "query" : source, key: "" }));
}

/** the ColabFold-server route (colabfold.py): the paired rows that are not all gaps, keyed by their index in the paired
 * a3m; then the unpaired rows after the first, neither all gaps nor among the paired ones; the database uniref90 for a
 * UniRef header, else bfd_uniclust; the first row named query whatever it is (with no paired rows that is the first
 * HIT - chai-lab 0.6.1 drops the query of a single-protein job, and so does this) */
export function chaiServerTable(paired, unpaired) {
  const rows = [], keys = [], pairedSeqs = new Set();
  chaiFasta(paired).forEach((record, i) => {
    if (allGap(record[1])) return;
    rows.push(record); keys.push(String(i)); pairedSeqs.add(record[1]);
  });
  chaiFasta(unpaired).forEach((record, i) => {
    if (i === 0 || allGap(record[1]) || pairedSeqs.has(record[1])) return;
    rows.push(record); keys.push("");
  });
  return rows.map(([header, seq], i) => ({
    seq, source: i === 0 ? "query" : header.startsWith("UniRef") ? "uniref90" : "bfd_uniclust", key: keys[i],
  }));
}

const PRIORITY = new Map([["query", -1], ["uniref90", 0], ["uniprot", 1], ["bfd_uniclust", 2], ["BFD", 3], ["mgnify", 4]]);
const QUOTA = new Map([["uniref90", 10000], ["uniprot", 50000], ["bfd_uniclust", 1000000], ["BFD", 5000], ["mgnify", 5000]]);

/** msa_dataset_source_to_int, the query to none (chai-1) */
export function chaiSourceInt(source) {
  return { bfd_uniclust: 0, mgnify: 1, uniref90: 2, uniprot: 3 }[source] ?? 4;
}

/** aligned_pqt.py parse_aligned_pqt_to_msa_context: the quota over the groups in sorted name order, then the sort */
export function chaiParse(table) {
  const groups = new Map();
  for (const row of table) {
    if (!groups.has(row.source)) groups.set(row.source, []);
    groups.get(row.source).push(row);
  }
  const names = [...groups.keys()].sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
  const q = [];
  for (const name of names) {
    const take = (QUOTA.get(name) ?? 1000000) - 1;
    q.push(...groups.get(name).slice(0, take));
  }
  return npArgsortQuick(q.map((row) => PRIORITY.get(row.source) ?? 5)).map((i) => q[i]);
}

/**
 * The joined MSA (pair_and_merge_msas, then drop_duplicates). `chains` one context a chain - {depth, width, tokens,
 * deletions, key, source, mask}, row-major over the chain's tokens - `tokenOf` each context's batch tokens.
 */
export function chaiJoin(chains, tokenOf, tokens) {
  const PAD = 31;                    // chai's ':' (32) in this port's alphabet, whose gap 21 is chai's 31
  const FULL_DEPTH = 16384, MAX_PAIRED = 8192;
  // prepair_ukey: (key, rank among the chain's rows with that key by edit distance to its query) -> row
  const QUERY = "-999,-999";
  const ukeys = [], order = [];
  for (const m of chains) {
    const byKey = new Map();         // key -> [edit distance, row]
    for (let r = 1; r < m.depth; r += 1) {
      let edits = 0;
      for (let k = 0; k < m.width; k += 1) edits += m.tokens[r * m.width + k] !== m.tokens[k] ? 1 : 0;
      const key = m.key[r * m.width];
      if (!byKey.has(key)) byKey.set(key, []);
      byKey.get(key).push([edits, r]);
    }
    const rankOf = new Map();
    for (const [key, list] of byKey) {
      // torch.argsort over the edits, zipped with the rows in their own order (chai's: the argsort's VALUES, not the
      // inverse permutation, so with ties or more than one row a key the rank is the sort's index)
      const idx = list.map((_, i) => i).sort((x, y) => list[x][0] - list[y][0]);   // (stable)
      list.forEach((one, i) => rankOf.set(one[1], `${key},${idx[i]}`));
    }
    const u = new Map([[QUERY, 0]]), o = [QUERY];
    for (let r = 1; r < m.depth; r += 1) {
      if (m.key[r * m.width] < 0) continue;
      const one = rankOf.get(r);
      if (!u.has(one)) o.push(one);
      u.set(one, r);
    }
    ukeys.push(u); order.push(o);
  }
  const nMsas = chains.filter((m) => m.depth > 1).length;
  const count = new Map(), seen = [];
  for (const o of order) for (const u of o) { if (!count.has(u)) seen.push(u); count.set(u, (count.get(u) ?? 0) + 1); }
  const selected = [];
  for (const u of seen) if (count.get(u) >= nMsas && selected.length < MAX_PAIRED) selected.push(u);
  // each chain's rows: the selected ones (a missing one a padding row), then the rest in order, cut at FULL_DEPTH
  const rows = [];
  let depth = 0;
  chains.forEach((m, c) => {
    const used = new Set(), list = [];
    for (const u of selected) {
      const r = ukeys[c].has(u) ? ukeys[c].get(u) : -1;
      list.push(r); used.add(r);
    }
    for (let r = 0; r < m.depth; r += 1) if (!used.has(r)) list.push(r);
    if (list.length > FULL_DEPTH) list.length = FULL_DEPTH;
    rows.push(list);
    depth = Math.max(depth, list.length);
  });
  const n = depth * tokens;
  const tok = new Int32Array(n).fill(PAD), del = new Int32Array(n), src = new Int32Array(n).fill(4);
  const key = new Int32Array(n).fill(-1), mask = new Uint8Array(n);
  chains.forEach((m, c) => {
    rows[c].forEach((r, i) => {
      if (r < 0) return;
      for (let k = 0; k < m.width; k += 1) {
        const at = i * tokens + tokenOf[c][k], from = r * m.width + k;
        tok[at] = m.tokens[from]; del[at] = m.deletions[from]; src[at] = m.source[from]; key[at] = m.key[from];
        mask[at] = m.mask[from];
      }
    });
  });
  // drop_duplicates over the joined tokens: the first of each, in order
  const distinct = new Set(), kept = [];
  for (let r = 0; r < depth; r += 1) {
    const row = tok.subarray(r * tokens, (r + 1) * tokens).join(",");
    if (distinct.has(row)) continue;
    distinct.add(row); kept.push(r);
  }
  const out = {
    depth: kept.length,
    tokens: new Int32Array(kept.length * tokens), deletions: new Int32Array(kept.length * tokens),
    mask: new Uint8Array(kept.length * tokens), source: new Int32Array(kept.length * tokens),
    paired: new Int32Array(kept.length * tokens),
  };
  kept.forEach((r, i) => {
    out.tokens.set(tok.subarray(r * tokens, (r + 1) * tokens), i * tokens);
    out.deletions.set(del.subarray(r * tokens, (r + 1) * tokens), i * tokens);
    out.mask.set(mask.subarray(r * tokens, (r + 1) * tokens), i * tokens);
    for (let t = 0; t < tokens; t += 1) {
      const at = r * tokens + t;
      // MSADataSource: the query (5) and a masked cell are none (4); IsPairedMSA: a live cell with a key that is the
      // row's first token's
      out.source[i * tokens + t] = mask[at] ? src[at] : 4;
      out.paired[i * tokens + t] = mask[at] && key[at] >= 0 && key[at] === key[r * tokens] ? 1 : 0;
    }
  });
  return out;
}
