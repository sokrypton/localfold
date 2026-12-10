/**
 * chai-1's MSA inputs, once there is an alignment: chai-lab's own rows (chai-pool.js - colabfold-cuda's chai_pool.h -
 * the quota, the pairing on (key, edit-distance rank), the join and drop_duplicates), every cell with its database
 * (`msaSource`) and IsPairedMSA (`msaPaired`); the profile and deletion mean over each chain's own rows after the quota,
 * deduplicated, counted in chai's uint8 (a count wraps at 256 before it is normalised by their sum); every chain that is
 * not a protein with an alignment chai's single-sequence context - its sequence string through the PROTEIN a3m
 * tokeniser, so a DNA A/C/G/T reads ALA/CYS/GLY/THR - and a ligand's tokens one UNK row of their own.
 *
 * 🔴 AND A QUERY-ONLY ALIGNMENT IS NO ALIGNMENT (ColabFold ebbd90d): with no row anywhere that is not a chain's own
 * query, chai-1 takes its single-sequence path, as it does with none - `applyChaiMsa` returns false.
 *
 * cuda/cpp/featurise/chai_msa.h is the native twin; test:featurise holds the two to the same bytes.
 */

import { chaiA3mTable, chaiFasta, chaiJoin, chaiParse, chaiServerTable, chaiSourceInt, chaiSplitMerged }
  from "./chai-pool.js";
import { perChainTexts } from "./family-msa.js";

const PROTEIN = "ARNDCQEGHILKMFPSTWYV";
const GAP = 21, UNK = 20;

/** chai's a3m tokeniser over one row: capitals and '-' are columns (another capital is X, 20), a lower-case letter is a
 * deletion counted before the next column (capped at 255), anything else is skipped */
export function chaiTokenise(row, width = Infinity) {
  const tokens = [], deletions = [];
  let lower = 0;
  for (const ch of row) {
    const code = ch.charCodeAt(0);
    if ((code >= 65 && code <= 90) || ch === "-") {
      if (tokens.length >= width) break;
      const index = PROTEIN.indexOf(ch);
      tokens.push(ch === "-" ? GAP : index >= 0 ? index : 20);
      deletions.push(Math.min(lower, 255));
      lower = 0;
    } else if (code >= 97 && code <= 122) {
      lower += 1;
    }
  }
  while (Number.isFinite(width) && tokens.length < width) { tokens.push(GAP); deletions.push(0); }
  return { tokens, deletions };
}

/**
 * Each chain's chai-lab table from what the featuriser holds (af3_export.h's chai-1 branch): each chain's own alignment
 * - a job's own unpairedMsa, else that chain's rows out of the merged alignment - and, with ColabFold's paired rows (a
 * complex's search, or a job's pairedMsa), chai-lab's ColabFold-server route (chaiServerTable: the paired rows keyed
 * by their row); else the a3m route. An empty table for a chain with none.
 */
export function chaiTables(alignment, chains, coversNucleic) {
  const lengths = [], ids = [];
  for (const chain of chains) {
    // (a merged header numbers the alignment's chains, not the job's)
    if (coversNucleic || chain.kind === "protein") { lengths.push(chain.sequence.length); ids.push(lengths.length); }
  }
  const covered = (chain) => coversNucleic || chain.kind === "protein";
  const spread = (split) => { let at = 0; return chains.map((chain) => (covered(chain) ? split[at++] : "")); };
  let own, pairedOwn;
  if (typeof alignment === "object" && alignment.perChain !== undefined) {
    const texts = perChainTexts(alignment, chains.map((chain) => chain.sequence), chains.map((chain) => chain.kind),
      coversNucleic, false);
    own = texts.unpaired; pairedOwn = texts.paired;
  } else {
    const text = typeof alignment === "string" ? alignment
      : alignment.unpairedProfile ?? alignment.unpaired ?? alignment.paired ?? "";
    own = spread(chaiSplitMerged(text, lengths, ids));
    pairedOwn = typeof alignment === "object" && (alignment.paired ?? null) !== null
      ? spread(chaiSplitMerged(alignment.paired, lengths, ids, true)) : [];
  }
  const serverRoute = pairedOwn.some((text, c) => c < chains.length && chains[c].kind === "protein"
    && chaiFasta(text).length > 1);
  return chains.map((chain, c) => {
    if (chain.kind !== "protein" || c >= own.length) return [];
    if (!own[c] && (c >= pairedOwn.length || chaiFasta(pairedOwn[c]).length < 2)) return [];   // (no rows of either kind)
    if (!serverRoute) return chaiA3mTable(own[c]);
    const p = c < pairedOwn.length && pairedOwn[c] ? pairedOwn[c] : `>query\n${chain.sequence}\n`;
    return chaiServerTable(p, own[c]);
  });
}

/**
 * @param batch featuriseProtein's batch, rewritten in place
 * @param chains the polymer chains in order: {sequence, kind}
 * @param tables each chain's chai-lab table (chaiTables), empty for a chain with none
 * @param coversNucleic the alignment's columns span every polymer chain, not the protein ones alone
 * @returns false, the batch untouched, where no chain has a row but its own query: the caller's no-alignment path
 */
export function applyChaiMsa(batch, chains, tables, coversNucleic) {
  const { tokens } = batch;
  const RESTYPES = batch.profile.length / tokens;
  const keyIds = new Map();
  const contexts = [], tokenOf = [];
  let any = false;
  chains.forEach((chain, c) => {
    const mine = [];
    for (let t = 0; t < tokens; t += 1) if (batch.asymId[t] === c + 1) mine.push(t);
    tokenOf.push(mine);
    const width = mine.length;
    const aligned = chain.kind === "protein" && c < tables.length && tables[c].length > 0
      && (coversNucleic || chain.kind === "protein");
    let rows = [], parsed = [];
    if (aligned) {
      parsed = chaiParse(tables[c]);
      rows = parsed.map((one) => chaiTokenise(one.seq, chain.sequence.length));
      const query = chaiTokenise(chain.sequence).tokens.join(",");
      if (rows.some((row) => row.tokens.join(",") !== query)) any = true;
    } else {
      // chai's single-sequence context: the sequence string (one letter a residue, modified or not) through the
      // PROTEIN a3m tokeniser - a DNA A/C/G/T reads ALA/CYS/GLY/THR - as the query row, the query's database
      rows = [chaiTokenise(chain.sequence)];
      parsed = [{ seq: "", source: "query", key: "" }];
    }
    const depth = rows.length, n = depth * width;
    const m = { depth, width, tokens: new Int32Array(n), deletions: new Int32Array(n), key: new Int32Array(n),
                source: new Int32Array(n), mask: new Uint8Array(n).fill(1) };
    for (let r = 0; r < depth; r += 1) {
      let key = -1;
      if (parsed[r].key !== "") {
        if (!keyIds.has(parsed[r].key)) keyIds.set(parsed[r].key, keyIds.size);
        key = keyIds.get(parsed[r].key);
      }
      const source = chaiSourceInt(parsed[r].source);
      for (let k = 0; k < width; k += 1) {
        const col = Math.min(batch.residueIndex[mine[k]] - 1, rows[r].tokens.length - 1);
        const at = r * width + k;
        m.tokens[at] = col >= 0 ? rows[r].tokens[col] : GAP;
        m.deletions[at] = col >= 0 ? rows[r].deletions[col] : 0;
        m.key[at] = key; m.source[at] = source;
      }
    }
    contexts.push(m);
  });
  if (!any) return false;
  // a ligand chain's own context, as chai-lab's get_msa_contexts_for_seq builds one for any chain that is not a protein
  // with an MSA (MSAContext.create_single_seq): one query row, UNK, live - joined and deduplicated with the rest
  {
    const ligandTokens = new Map();
    for (let t = 0; t < tokens; t += 1) {
      if (!batch.isLigand?.[t] || !batch.seqMask[t]) continue;
      if (!ligandTokens.has(batch.asymId[t])) ligandTokens.set(batch.asymId[t], []);
      ligandTokens.get(batch.asymId[t]).push(t);
    }
    for (const asym of [...ligandTokens.keys()].sort((x, y) => x - y)) {
      const ts = ligandTokens.get(asym), n = ts.length;
      contexts.push({ depth: 1, width: n, tokens: new Int32Array(n).fill(UNK), deletions: new Int32Array(n),
                      key: new Int32Array(n).fill(-1), source: new Int32Array(n).fill(chaiSourceInt("query")),
                      mask: new Uint8Array(n).fill(1) });
      tokenOf.push(ts);
    }
  }
  const joined = chaiJoin(contexts, tokenOf, tokens);
  batch.sequences = joined.depth;
  batch.msa = Int8Array.from(joined.tokens);
  batch.msaMask = Uint8Array.from(joined.mask);
  batch.deletionMatrix = Uint8Array.from(joined.deletions, (d) => Math.min(d, 255));
  batch.msaSource = joined.source;
  batch.msaPaired = joined.paired;
  batch.pairedRows = 0;
  // the profile and deletion mean: each chain's own rows, deduplicated, counted in chai's uint8 (a count wraps at 256
  // before it is normalised by their sum: MSAProfileGenerator's scatter_add), the mean over the same rows
  chains.forEach((_, c) => {
    const m = contexts[c];
    if (m.width === 0) return;
    const seen = new Set(), kept = [];
    for (let r = 0; r < m.depth; r += 1) {
      const row = m.tokens.subarray(r * m.width, (r + 1) * m.width).join(",");
      if (!seen.has(row)) { seen.add(row); kept.push(r); }
    }
    for (let k = 0; k < m.width; k += 1) {
      const counts = new Array(RESTYPES).fill(0);
      let deletions = 0;
      for (const r of kept) {
        const v = m.tokens[r * m.width + k];
        if (v >= 0 && v < RESTYPES) counts[v] += 1;
        deletions += m.deletions[r * m.width + k];
      }
      let total = 0;
      for (let q = 0; q < RESTYPES; q += 1) { counts[q] %= 256; total += counts[q]; }
      const t = tokenOf[c][k];
      for (let q = 0; q < RESTYPES; q += 1) batch.profile[t * RESTYPES + q] = counts[q] / Math.max(total, 1);
      batch.deletionMean[t] = deletions / kept.length;
    }
  });
  // a ligand token: UNK in the query row, masked padding in the others, UNK's profile
  for (let t = 0; t < tokens; t += 1) {
    if (!batch.isLigand?.[t] || !batch.seqMask[t]) continue;
    batch.msa[t] = UNK;
    for (let row = 1; row < batch.sequences; row += 1) batch.msa[row * tokens + t] = 31;
    for (let k = 0; k < RESTYPES; k += 1) batch.profile[t * RESTYPES + k] = k === UNK ? 1 : 0;
  }
  return true;
}
