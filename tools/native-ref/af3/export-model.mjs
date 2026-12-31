// Everything the CUDA AlphaFold 3 reads, in one file: the weights as this repository's
// loaders structure them, the featurised batch, and af3-any-model's own tensors to check
// each stage against.
//
//   python3 tools/serve.py 8791 &
//   node --js-float16array --max-old-space-size=24000 cuda/af3/export-model.mjs cuda/af3/data
//
// Writes <dir>/model.bin (raw little-endian 4-byte elements) and <dir>/model.idx, one line
// per entry:   t <name> <offset> <length>   float32
//              i <name> <offset> <length>   int32
//              m <name> <value>             a number (booleans as 0/1)
// Names are paths through the JS objects: trunk.pairformerBlocks.3.pairAttention1.qProjection.
//
// 🔴 WALKED, NOT LISTED. The JS weight objects carry the dialect's tensor set - an optional
// bias is null in one model and present in the next - and a hand-written list is the
// allow-list this repository keeps paying for. Every typed array under the object is written.
import { writeFileSync, mkdirSync, readFileSync, openSync, writeSync, closeSync, renameSync } from "node:fs";

const repo = new URL("../../..", import.meta.url).pathname.replace(/\/$/, "");
// (the fetch shim is installed once a process, guarded on a global: this file may be imported more than once -
// tools that load it as a module do)
const args = process.argv.slice(2);
const KNOWN_OPTIONS = new Set([
  "bundle", "oracle-model", "batch", "sequence", "job", "ligands", "smiles",
  "oracles", "family", "a3m", "paired-a3m", "kinds", "modify", "template",
  "template-search-chains", "max-msa", "seed",
]);
const KNOWN_FLAGS = new Set([
  "weights-only", "no-weights", "search-templates", "search", "no-span-chains",
]);
for (const arg of args) {
  if (arg.startsWith("--")) {
    const eq = arg.indexOf("=");
    const name = eq === -1 ? arg.slice(2) : arg.slice(2, eq);
    if (!KNOWN_OPTIONS.has(name) && !KNOWN_FLAGS.has(name)) {
      throw new Error(`unknown option: --${name}`);
    }
  } else if (arg.startsWith("-") && arg !== "-") {
    throw new Error(`unknown option: ${arg}`);
  }
}
const ASCII_TRIM_RE = /^[ \t\n\r\v\f]+|[ \t\n\r\v\f]+$/g;
const asciiTrim = (s) => s.replace(ASCII_TRIM_RE, "");
const positional = args.filter((a) => !a.startsWith("-") || a === "-");
if (positional.length > 1) throw new Error(`unexpected extra argument: ${positional[1]}`);
const out = positional[0] ?? `${repo}/cuda/af3/data`;
if (asciiTrim(out) === "") throw new Error("empty output directory");
const option = (name, fallback) => {
  if (args.includes(`--${name}`)) throw new Error(`--${name}: missing value (use --${name}=<value>)`);
  const matches = args.filter((a) => a.startsWith(`--${name}=`));
  if (matches.length > 1) throw new Error(`--${name}: specified more than once`);
  return matches[0]?.slice(name.length + 3) ?? fallback;
};
const flag = (name) => {
  if (args.some((a) => a.startsWith(`--${name}=`))) {
    throw new Error(`--${name} takes no value (use --${name} on its own)`);
  }
  const matches = args.filter((a) => a === `--${name}`);
  if (matches.length > 1) throw new Error(`--${name}: specified more than once`);
  return matches.length === 1;
};
const DECIMAL_RE = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
const HEX_FLOAT_RE = /^([+-]?)0[xX]([0-9a-fA-F]*)(?:\.([0-9a-fA-F]*))?(?:[pP]([+-]?\d+))?$/;
const _hexF64View = new DataView(new ArrayBuffer(8));
const bitsToFloat64 = (bits) => {
  _hexF64View.setBigUint64(0, bits, false);
  return _hexF64View.getFloat64(0, false);
};
const parseHexFloat = (trimmed) => {
  const m = HEX_FLOAT_RE.exec(trimmed);
  if (!m || (m[2].length === 0 && (m[3]?.length ?? 0) === 0)) return NaN;
  const signBit = m[1] === "-" ? 1n : 0n;
  const rawDigits = (m[2] + (m[3] ?? "")).replace(/^0+/, "");
  if (rawDigits === "") return signBit ? -0 : 0;
  const exp = (m[4] !== undefined ? BigInt(m[4].replace(/^\+/, "")) : 0n) - 4n * BigInt(m[3]?.length ?? 0);
  const leadBits = 32 - Math.clz32(parseInt(rawDigits[0], 16));
  const totalBits = leadBits + 4 * (rawDigits.length - 1);
  const e2Big = exp + BigInt(totalBits - 1);
  if (e2Big > 1023n) return signBit ? -Infinity : Infinity;
  if (e2Big < -1075n) return signBit ? -0 : 0;
  let e2 = Number(e2Big);
  const isNormal = e2 >= -1022;
  const prec = isNormal ? 53 : e2 + 1075;
  const shift = totalBits - prec;
  let kept;
  let half = 0n;
  let sticky = false;
  if (shift <= 0) {
    kept = BigInt(`0x${rawDigits}`) << BigInt(-shift);
  } else {
    const keepHex = Math.min(rawDigits.length, 16);
    const dropped = rawDigits.length - keepHex;
    const headVal = BigInt(`0x${rawDigits.slice(0, keepHex)}`);
    const headShift = shift - 4 * dropped;
    const tailNonZero = dropped > 0 && /[1-9a-fA-F]/.test(rawDigits.slice(keepHex));
    kept = headVal >> BigInt(headShift);
    half = (headVal >> BigInt(headShift - 1)) & 1n;
    const belowMask = (1n << BigInt(headShift - 1)) - 1n;
    sticky = ((headVal & belowMask) !== 0n) || tailNonZero;
  }
  if (half === 1n && (sticky || (kept & 1n) === 1n)) kept += 1n;
  if (isNormal) {
    if (kept === (1n << 53n)) {
      kept >>= 1n;
      e2 += 1;
    }
    if (e2 > 1023) return signBit ? -Infinity : Infinity;
    return bitsToFloat64((signBit << 63n) | (BigInt(e2 + 1023) << 52n) | (kept & 0xfffffffffffffn));
  }
  return bitsToFloat64((signBit << 63n) | kept);
};
const splitStrict = (raw, sep, flagName, what) => {
  if (raw === null) return [];
  if (raw.replace(ASCII_TRIM_RE, "") === "") throw new Error(`${flagName}: empty ${what} list`);
  const parts = raw.split(sep).map((s) => s.replace(ASCII_TRIM_RE, ""));
  if (parts.some((s) => s === "")) {
    if (parts.every((s) => s === "")) throw new Error(`${flagName}: empty ${what} list`);
    throw new Error(`${flagName}=${raw}: empty ${what} entry`);
  }
  return parts;
};
const VALID_CHAIN_KINDS = new Set(["protein", "dna", "rna"]);
// Match native jsnum.h:131-159 jsNumberOf: ASCII-trimmed decimal/scientific/0x-hex/Infinity, "" -> 0, no 0b/0o.
const parseJsNumberOf = (raw) => {
  const trimmed = raw.replace(ASCII_TRIM_RE, "");
  if (trimmed === "") return 0;
  if (/^0[xX][0-9a-fA-F]+$/.test(trimmed)) return Number(trimmed);
  if (/^[+-]?Infinity$/.test(trimmed)) return Number(trimmed);
  if (DECIMAL_RE.test(trimmed)) return Number(trimmed);
  return NaN;
};
// Match native job.h:45-61 jsToNumber (std::strtod on ASCII-trimmed strings): supports C99 hex floats, rejects 0b/0o and Unicode whitespace.
const parseJobSeedNumber = (val) => {
  if (val === null) return 0;
  if (typeof val === "boolean") return val ? 1 : 0;
  if (typeof val === "number") return val;
  if (typeof val === "string") {
    const trimmed = val.replace(ASCII_TRIM_RE, "");
    if (trimmed === "") return 0;
    const hex = parseHexFloat(trimmed);
    if (!Number.isNaN(hex)) return hex;
    if (DECIMAL_RE.test(trimmed)) return Number(trimmed);
    return NaN;
  }
  if (Array.isArray(val)) {
    return val.length === 0 ? 0 : (val.length === 1 ? parseJobSeedNumber(val[0]) : NaN);
  }
  return NaN;
};
// Whole-string finite ASCII decimal/scientific parser for --seed and --max-msa:
// stricter than jsnum.h:91-115 jsParseFloat's prefix parse; rejects empty, trailing garbage, 0x/0b/0o, Infinity, and Unicode whitespace.
const parseJsDecimalNumber = (raw) => {
  const trimmed = raw.replace(ASCII_TRIM_RE, "");
  if (trimmed === "") return NaN;
  if (DECIMAL_RE.test(trimmed)) return Number(trimmed);
  return NaN;
};
// Match native msa.h:100-105 validateA3mQuery for per-chain / inline --job alignments.
const validatePerChainA3mQuery = (parseA3m, text, expectedSeq, anyLetter = false) => {
  const parsed = parseA3m(text, { anyLetter });
  const expected = parseA3m(`>query\n${expectedSeq.toUpperCase()}\n`, { anyLetter }).query;
  if (parsed.query !== expected) throw new Error("MSA query is not its sequence");
};
// Match native msa.h:481-502 af3MsaFromA3m single-block validation with AF3_MSA_CODES (X fallback).
const validateSingleBlockA3mQuery = (parseA3m, msaCodes, text, expectedSeq) => {
  const parsed = parseA3m(text);
  const expected = expectedSeq.toUpperCase();
  if (parsed.length !== expected.length) throw new Error("MSA query has wrong aligned length");
  const codeOf = (ch) => msaCodes[ch] ?? msaCodes.X;
  for (let c = 0; c < parsed.length; c += 1) {
    if (codeOf(parsed.query[c]) !== codeOf(expected[c])) {
      throw new Error("MSA query is not its sequence");
    }
  }
};
const parseTemplatePartSyntax = (rawPart, spec) => {
  const part = asciiTrim(rawPart);
  if (part === "") throw new Error(`--template=${spec}: empty template part`);
  const baseStart = Math.max(part.lastIndexOf("/"), part.lastIndexOf("\\")) + 1;
  let at = -1;
  for (let i = part.indexOf("@", baseStart); i !== -1; i = part.indexOf("@", i + 1)) {
    if (part.slice(baseStart, i).includes(":")) {
      at = i;
      break;
    }
  }
  if (at === -1 && part.lastIndexOf(":") <= baseStart) {
    for (let i = part.indexOf("@"); i !== -1; i = part.indexOf("@", i + 1)) {
      const prefix = part.slice(0, i);
      const prefixSlash = Math.max(prefix.lastIndexOf("/"), prefix.lastIndexOf("\\"));
      if (prefix.indexOf(":", prefixSlash + 1) !== -1) {
        at = i;
        break;
      }
    }
  }
  const where = at === -1 ? part : part.slice(0, at);
  const lastSlash = Math.max(where.lastIndexOf("/"), where.lastIndexOf("\\"));
  const cut = where.lastIndexOf(":");
  if (cut <= 0 || cut <= lastSlash + 1) {
    throw new Error(`--template=${spec}: expected <path>:<chain>[@<0-based query chain>]`);
  }
  const path = where.slice(0, cut);
  const chain = where.slice(cut + 1) || undefined;
  const target = at === -1 ? "0" : part.slice(at + 1);
  const index = at !== -1 && target.replace(ASCII_TRIM_RE, "") === "" ? NaN : parseJsNumberOf(target);
  if (!Number.isSafeInteger(index) || index < 0 || index > 0x7fffffff) {
    throw new Error(`--template: "@${target}" is not a chain number, from 0 (as in a.pdb:A@0+b.pdb:A@1)`);
  }
  return { raw: part, path, chain, index };
};
const parseModifySpecSyntax = (spec) => {
  const parts = spec.split("@");
  if (parts.length < 2 || parts.length > 3) {
    throw new Error(`--modify=${spec} names no residue: CODE@<position, from 1>[@<chain number, from 0>]`);
  }
  const rawCode = parts[0];
  const code = rawCode.toUpperCase();
  const position = parts[1].replace(ASCII_TRIM_RE, "") === "" ? NaN : parseJsNumberOf(parts[1]);
  const chain = parts.length === 3
    ? (parts[2].replace(ASCII_TRIM_RE, "") === "" ? NaN : parseJsNumberOf(parts[2]))
    : 0;
  if (code === "" || /\s/.test(code) || !Number.isSafeInteger(position) || position < 1 || position > 0x7fffffff
      || !Number.isSafeInteger(chain) || chain < 0 || chain > 0x7fffffff) {
    throw new Error(`--modify=${spec} names no residue: CODE@<position, from 1>[@<chain number, from 0>]`);
  }
  return { raw: spec, code, position, chain };
};
// --weights-only writes the weights alone (once, for every input: `af3 <batch dir> --weights=<dir>`);
// --no-weights writes the input alone (the dialect then comes from --family=<model>, or the bundle's manifest:
// a fold from af3-any-model's published blob has no manifest)
const weightsOnly = flag("weights-only"), noWeights = flag("no-weights");
if (weightsOnly && noWeights) throw new Error("--weights-only and --no-weights cannot be combined");
const rawFamily = option("family", null);
if (rawFamily !== null && asciiTrim(rawFamily) === "") throw new Error("--family: empty model family");
// the bundle: a URL, or a path on disk (the default - no server needed: fetch reads file:// here)
const rawBundle = option("bundle", null);
if (rawBundle !== null && asciiTrim(rawBundle) === "") throw new Error("--bundle: empty bundle path");
const bundleArg = rawBundle ?? `${repo}/model-af3-full-f32/manifest.json`;
const bundle = /^https?:/.test(bundleArg) ? bundleArg : new URL(`file://${bundleArg.startsWith("/") ? "" : process.cwd() + "/"}${bundleArg}`).href;
if (globalThis.EXPORT_FETCH_SHIM === undefined) {    // once per process (the server re-imports this file)
  globalThis.EXPORT_FETCH_SHIM = true;
  const networkFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    const href = typeof url === "string" ? url : url.url ?? String(url);
    if (!href.startsWith("file:")) return networkFetch(url, init);
    const bytes = readFileSync(new URL(href));
    return new Response(bytes, { status: 200, headers: { "content-length": String(bytes.length) } });
  };
}
// --oracle-model=<name>: that model's own reference batch and oracles (oracle-dumps/af3-batch-<name>-6mrr.json,
// af3-oracle-{trunk,denoise,confidence}-<name>.json) - with its bundle (--bundle)
const rawOracleModel = option("oracle-model", null);
if (rawOracleModel !== null && asciiTrim(rawOracleModel) === "") throw new Error("--oracle-model: empty model name");
const oracleModel = rawOracleModel ?? "alphafold3";
const rawBatch = option("batch", null);
const batchPath = rawBatch ?? `${repo}/oracle-dumps/af3-batch-${oracleModel}-6mrr.json`;
const rawSequence = option("sequence", null);
const rawJob = option("job", null);
const rawLigands = option("ligands", null);
const rawSmiles = option("smiles", null);
const rawA3m = option("a3m", null), rawPairedA3m = option("paired-a3m", null);
const rawKinds = option("kinds", null);
const rawModify = option("modify", null);
const rawTemplate = option("template", null);
const rawSearchChains = option("template-search-chains", null);
const maxMsaArg = option("max-msa", null);
const rawSeed = option("seed", null);
const wantsSearchTemplates = flag("search-templates");
const wantsSearch = flag("search") || wantsSearchTemplates;
const noSpanChains = flag("no-span-chains");
const hasExplicitInput = rawSequence !== null || rawJob !== null
  || rawLigands !== null || rawSmiles !== null;
const rawOracles = option("oracles", null);
const oracles = (rawOracles ?? (hasExplicitInput ? "" : "trunk,denoise,stages,structural,realdenoise,confidence"))
  .split(",").filter(Boolean);

// Validate CLI flags, conflicts, and job/input options up front before creating the output directory,
// opening the weight bundle, reading A3M/dump files, running --search, or fetching CCDs.
const TEMPLATES = 4;                    // the padded slot count every family folds with
let sequence = "";
let jobRequest = null;
let jobSeeds = [];
let jobSeedValue;
let jobSeed = "20260831";               // the conformers' seed without --seed: the job's modelSeeds[0] (af3_export.h)
let jobUserCcd = null;                  // the job's own component definitions (userCCD), mmCIF
const jobTemplates = [];                // [slot k] -> the job's k-th template of each chain
let ligandCodes = [];
let smiles = [];
let maxSequences;
let seedArg = null;
let searchChains = [];
let a3mPaths = [];
let pairedA3mPaths = [];
let cliKinds = [];
let parsedModifySpecs = [];
let parsedTemplateSlots = [];

if (weightsOnly) {
  if (hasExplicitInput || rawBatch !== null || rawA3m !== null || rawPairedA3m !== null
      || rawKinds !== null || rawModify !== null || rawTemplate !== null || rawSearchChains !== null
      || maxMsaArg !== null || rawSeed !== null || wantsSearch || noSpanChains
      || rawFamily !== null || rawOracleModel !== null || rawOracles !== null) {
    throw new Error("--weights-only cannot be combined with input, alignment, template, batch, family, or oracle options");
  }
} else {
  if (rawSequence !== null) {
    sequence = rawSequence.replace(ASCII_TRIM_RE, "").toUpperCase();
    if (sequence === "" || sequence.split(":").some((s) => s === "")) {
      throw new Error("--sequence: empty sequence");
    }
  }
  if (rawJob !== null && asciiTrim(rawJob) === "") throw new Error("--job: empty job path");
  if (rawBatch !== null && asciiTrim(rawBatch) === "") throw new Error("--batch: empty batch path");
  if (rawBatch !== null && hasExplicitInput) {
    throw new Error("--batch cannot be combined with --sequence, --job, --ligands, or --smiles");
  }
  if (rawJob !== null && rawSequence !== null) throw new Error("--job and --sequence both name the input");
  if (rawJob !== null && rawKinds !== null) {
    throw new Error("the job names its chain kinds; --kinds would replace them");
  }
  ligandCodes = splitStrict(rawLigands, ",", "--ligands", "ligand");
  smiles = splitStrict(rawSmiles, "|", "--smiles", "SMILES");
  if (maxMsaArg !== null) {
    const parsed = parseJsDecimalNumber(maxMsaArg);
    if (!Number.isFinite(parsed) || !Number.isInteger(parsed) || parsed < 1 || parsed > 0x7fffffff) {
      throw new Error(`--max-msa=${maxMsaArg}: want a whole number >= 1`);
    }
    if (!hasExplicitInput) throw new Error("--max-msa needs an explicit input (--sequence, --job, --ligands, or --smiles)");
    maxSequences = parsed;
  }
  if (rawSeed !== null) {
    const parsed = parseJsDecimalNumber(rawSeed);
    if (!Number.isFinite(parsed)) throw new Error(`--seed=${rawSeed}: want a finite number`);
    if (!hasExplicitInput) throw new Error("--seed needs an explicit input (--sequence, --job, --ligands, or --smiles)");
    seedArg = parsed;
  }
  if (rawSearchChains !== null) {
    const parts = splitStrict(rawSearchChains, ",", "--template-search-chains", "chain");
    const seenSearchChains = new Set();
    for (const part of parts) {
      const parsed = /^\d+$/.test(part) ? Number(part) : NaN;
      if (!Number.isSafeInteger(parsed) || parsed > 0x7fffffff) {
        throw new Error(`--template-search-chains=${rawSearchChains}: invalid chain index ${part}`);
      }
      if (seenSearchChains.has(parsed)) {
        throw new Error(`--template-search-chains=${rawSearchChains}: duplicate chain index ${parsed}`);
      }
      seenSearchChains.add(parsed);
      searchChains.push(parsed);
    }
  }
  if (wantsSearch && (rawA3m !== null || rawPairedA3m !== null)) {
    throw new Error("--search and an alignment both name the MSA");
  }
  if (searchChains.length > 0 && !wantsSearch) {
    throw new Error("--template-search-chains needs --search: the hits come from that search");
  }
  if (wantsSearchTemplates && (rawTemplate !== null || searchChains.length > 0)) {
    throw new Error("--search-templates and other templates both name the slots");
  }
  // Pure CLI syntax checks for polymer-targeted options run before opening --job, while
  // ligand-only / dump invocations (no --sequence and no --job) report missing polymer chains directly.
  if (rawSequence !== null || rawJob !== null) {
    a3mPaths = splitStrict(rawA3m, ",", "--a3m", "path");
    pairedA3mPaths = splitStrict(rawPairedA3m, ",", "--paired-a3m", "path");
    if (rawKinds !== null) {
      if (asciiTrim(rawKinds) === "") throw new Error("--kinds: empty chain kind list");
      const rawKindParts = rawKinds.split(",").map((s) => asciiTrim(s));
      if (rawKindParts.every((s) => s === "")) throw new Error("--kinds: empty chain kind list");
      for (const k of rawKindParts) {
        if (!VALID_CHAIN_KINDS.has(k)) throw new Error(`--kinds takes protein, dna or rna, not '${k}'`);
      }
      cliKinds = rawKindParts;
    }
    const modifySpecs = splitStrict(rawModify, ",", "--modify", "modification");
    const seenCliModify = new Set();
    parsedModifySpecs = modifySpecs.map((spec) => {
      const parsed = parseModifySpecSyntax(spec);
      const key = `${parsed.chain}:${parsed.position}`;
      if (seenCliModify.has(key)) {
        throw new Error(`--modify=${spec}: two modifications on residue ${parsed.position} of chain ${parsed.chain}`);
      }
      seenCliModify.add(key);
      return parsed;
    });
    const templateSpecs = splitStrict(rawTemplate, ",", "--template", "template");
    if (templateSpecs.length > TEMPLATES) throw new Error("at most four template slots");
    if (templateSpecs.length + (searchChains.length > 0 ? 1 : 0) > TEMPLATES) {
      throw new Error("at most four template slots");
    }
    parsedTemplateSlots = templateSpecs.map((spec, k) => {
      if (spec.includes("&") && spec.includes("+")) {
        throw new Error(`template slot ${k} joins parts with both "+" and "&"`);
      }
      const packed = spec.includes("&");
      const parts = spec.split(packed ? "&" : "+").map((part) => parseTemplatePartSyntax(part, spec));
      return { packed, parts };
    });
  }
  if (rawJob !== null) {
    const { jobFromJson, liftJobTemplates } = await import(`${repo}/js/fold/input/job-json.js`);
    const { expandEntities } = await import(`${repo}/js/fold/input/entities.js`);
    // AlphaFold 3's data pipeline writes its alignments INTO the job (unpairedMsa / pairedMsa per
    // chain): the page's reader returns them per chain copy (job.alignments), merged below through
    // the page's own mergeJobAlignments.
    const raw = JSON.parse(readFileSync(rawJob, "utf8"));
    const jobs = Array.isArray(raw) ? raw : [raw];
    // The TEMPLATES, every one of them: AF3's data pipeline writes up to twenty a chain into the job
    // and folds the first four, chain i's k-th in slot k, where the page's reader takes one a chain -
    // so they are lifted out here, per chain copy, and built below (jobTemplates)
    if (Array.isArray(jobs[0]?.sequences)
        && jobs[0].sequences.every((entry) => {
          if (entry === null || typeof entry !== "object" || Array.isArray(entry)) return false;
          const first = Object.entries(entry)[0];
          if (!first) return true;
          const [kind, body] = first;
          if (!["protein", "rna", "dna"].includes(kind) || body === undefined) return true;
          return body !== null && typeof body === "object" && !Array.isArray(body);
        })) {
      let polymerCopy = 0;
      const nonArrayTemplates = [];
      for (const entry of jobs[0].sequences) {
        const [kind, body] = Object.entries(entry)[0] ?? [];
        if (!["protein", "rna", "dna"].includes(kind) || body === undefined) continue;
        const copies = Array.isArray(body.id) ? body.id.length : 1;
        if (kind !== "protein") { polymerCopy += copies; continue; }
        if (body.templates !== undefined && body.templates !== null && !Array.isArray(body.templates)) {
          nonArrayTemplates.push([body, body.templates]);
          polymerCopy += copies;
          continue;
        }
        for (let c = 0; c < copies; c += 1) {
          for (const [k, t] of (Array.isArray(body.templates) ? body.templates : []).slice(0, TEMPLATES).entries()) {
            if (t === null || typeof t !== "object" || Array.isArray(t) || typeof t.mmcif !== "string") {
              throw new Error(`template ${k} of chain ${polymerCopy}: give the mmCIF inline`);
            }
          }
          polymerCopy += 1;
        }
      }
      jobTemplates.push(...liftJobTemplates(raw));
      for (const [body, tpl] of nonArrayTemplates) body.templates = tpl;
    }
    // every modelSeed, where the page folds the first: af3 runs each (src/af3.cu, --seeds)
    const rawModelSeeds = jobs[0]?.modelSeeds;
    const seeds = rawModelSeeds === undefined || rawModelSeeds === null
      ? []
      : (Array.isArray(rawModelSeeds) ? rawModelSeeds : [rawModelSeeds]).map(parseJobSeedNumber);
    // Match native job.h:965 jsToNumber for modelSeeds[0] when it is a strtod-valid hex/hex-float string
    // (such as "+0x20" or "0x1p4") that JS Number() inside jobFromJson would otherwise reject.
    let jobInput = raw;
    if (jobs[0] !== null && typeof jobs[0] === "object" && !Array.isArray(jobs[0])
        && rawModelSeeds !== undefined && rawModelSeeds !== null && seeds.length > 0) {
      const rawFirst = Array.isArray(rawModelSeeds) ? rawModelSeeds[0] : rawModelSeeds;
      if (Number.isFinite(seeds[0]) && seeds[0] >= 0 && !Number.isFinite(Number(rawFirst))) {
        const patchedSeeds = Array.isArray(rawModelSeeds) ? [seeds[0], ...rawModelSeeds.slice(1)] : seeds[0];
        const patchedFirst = { ...jobs[0], modelSeeds: patchedSeeds };
        jobInput = Array.isArray(raw) ? [patchedFirst, ...raw.slice(1)] : patchedFirst;
      }
    }
    const job = jobFromJson(JSON.stringify(jobInput));
    for (const s of seeds) if (!Number.isInteger(s) || s < 0) throw new Error(`modelSeeds: ${s} is not a seed`);
    for (const note of job.notes) {
      if (seeds.length > 1 && /seeds in the file; folding the first/.test(note)) console.log(`job: ${seeds.length} seeds, each folded`);
      else console.log(`job: ${note}`);
    }
    if (seeds.length > 1) jobSeeds = seeds;
    jobRequest = expandEntities(job.entities);
    jobUserCcd = job.userCcd ?? null;
    sequence = jobRequest.sequence;
    if (job.alignments !== undefined) {
      const { mergeJobAlignments } = await import(`${repo}/js/shared/input/chains.js`);
      if (job.alignments.unpaired.length === jobRequest.chains.length
          && job.alignments.paired.length === jobRequest.chains.length) {
        const { parseA3m } = await import(`${repo}/js/shared/input/a3m.js`);
        for (let i = 0; i < jobRequest.chains.length; i += 1) {
          const kind = jobRequest.chainKinds[i];
          const expected = jobRequest.chains[i];
          for (const text of [job.alignments.unpaired[i], job.alignments.paired[i]]) {
            if (!text || text.trim() === "") continue;
            validatePerChainA3mQuery(parseA3m, text, expected, kind !== "protein");
          }
        }
      }
      const { alignment, msaColumnKinds } = mergeJobAlignments(job.alignments, jobRequest.chains, jobRequest.chainKinds);
      jobRequest.alignment = alignment;
      jobRequest.msaColumnKinds = msaColumnKinds;
      console.log(`job: inline alignments for ${job.alignments.unpaired.filter(Boolean).length} chains (unpaired),`
        + ` ${job.alignments.paired.filter(Boolean).length} (paired)`);
    }
    if (job.seed !== undefined) { jobSeedValue = job.seed; jobSeed = String(job.seed); }
    console.log(`job ${job.name ?? "(unnamed)"}: ${jobRequest.chains.length} chains (${jobRequest.chainKinds.join(", ")}),`
      + ` ${jobRequest.ligandCodes.length} ligands, ${jobRequest.modifications.length} modifications,`
      + ` ${(jobRequest.bonds ?? []).length} bonds${job.seed === undefined ? "" : `, seed ${job.seed}`}`);
  }
  if (sequence === "") {
    if (rawA3m !== null || rawPairedA3m !== null) {
      throw new Error("--a3m/--paired-a3m need a polymer chain; this input has no polymer sequence");
    }
    if (rawKinds !== null) throw new Error("--kinds needs a polymer chain; this input has no polymer sequence");
    if (rawModify !== null) throw new Error("--modify needs a polymer chain; this input has no polymer sequence");
    if (rawTemplate !== null) {
      throw new Error("--template needs a polymer query sequence (--sequence or a --job with polymer chains)");
    }
    if (wantsSearch) throw new Error("--search: no protein chain to search for");
  } else {
    const allChains = sequence.split(":");
    if (cliKinds.length > allChains.length) {
      throw new Error(`--kinds=${rawKinds}: got ${cliKinds.length} kinds for ${allChains.length} polymer chain(s)`);
    }
    const allKinds = jobRequest?.chainKinds ?? allChains.map((_, i) => cliKinds[i] ?? "protein");
    const proteins = allChains.filter((_, i) => allKinds[i] === "protein");
    if (jobRequest?.alignment && (rawA3m !== null || rawPairedA3m !== null)) {
      throw new Error("the job carries its alignments; --a3m would replace them");
    }
    if (wantsSearch && (jobRequest?.alignment || rawA3m !== null || rawPairedA3m !== null)) {
      throw new Error("--search and an alignment both name the MSA");
    }
    if ((a3mPaths.length > 0 || pairedA3mPaths.length > 0) && proteins.length === 0) {
      throw new Error("one MSA is required per protein chain");
    }
    if (a3mPaths.length > 1 && a3mPaths.length !== proteins.length) {
      throw new Error("one MSA is required per protein chain");
    }
    if (pairedA3mPaths.length > 1 && pairedA3mPaths.length !== proteins.length) {
      throw new Error("one MSA is required per protein chain");
    }
    if (jobTemplates.length > 0 && parsedTemplateSlots.length > 0) {
      throw new Error("the job carries its templates; --template would replace them");
    }
    if ((jobRequest?.templates ?? []).some((t) => t.kind !== "upload") && !wantsSearchTemplates) {
      const search = jobRequest.templates.find((t) => t.kind !== "upload");
      throw new Error(`chain ${search.chain}: the job asks for a template search - run with --search-templates,`
        + " or give the structure with --template=<file>:<chain>@<query chain>");
    }
    if (wantsSearchTemplates && (parsedTemplateSlots.length > 0 || jobTemplates.length > 0 || searchChains.length > 0)) {
      throw new Error("--search-templates and other templates both name the slots");
    }
    if (parsedTemplateSlots.length + jobTemplates.length + (searchChains.length > 0 ? 1 : 0) > TEMPLATES) {
      throw new Error("at most four template slots");
    }
    for (const slot of parsedTemplateSlots) {
      for (const part of slot.parts) {
        if (part.index >= allChains.length) {
          throw new Error(`--template=${part.raw}: query chain ${part.index} out of range (have ${allChains.length} polymer chain(s))`);
        }
        if (allKinds[part.index] !== "protein") {
          throw new Error(`--template=${part.raw}: Only a protein chain can take a template`);
        }
      }
    }
    if (parsedModifySpecs.length > 0) {
      const jobModifySites = new Set((jobRequest?.modifications ?? []).map((m) => `${m.chain}:${m.position}`));
      for (const mod of parsedModifySpecs) {
        if (mod.chain >= allChains.length || mod.position > allChains[mod.chain].length) {
          throw new Error(`--modify=${mod.raw} names no residue: CODE@<position, from 1>[@<chain number, from 0>]`);
        }
        if (jobModifySites.has(`${mod.chain}:${mod.position}`)) {
          throw new Error(`--modify=${mod.raw}: two modifications on residue ${mod.position} of chain ${mod.chain}`);
        }
      }
    }
    if (wantsSearch) {
      if (proteins.length === 0) {
        throw new Error("--search: no protein chain to search for");
      }
      for (const chain of searchChains) {
        if (chain >= allChains.length) {
          throw new Error(`--template-search-chains=${rawSearchChains}: chain ${chain} out of range (have ${allChains.length} polymer chain(s))`);
        }
        if (allKinds[chain] !== "protein") {
          throw new Error(`--template-search-chains=${rawSearchChains}: chain ${chain} is ${allKinds[chain] ?? "unknown"}, not protein`);
        }
      }
    }
  }
}

const { openAf3Store, trunkWeights, trunkDepths, confidenceWeights } =
  await import(`${repo}/js/shared/af3/weights/weights.js`);
const { diffusionWeights, atomReference, targetFeatureWeights } =
  await import(`${repo}/js/shared/af3/weights/diffusion-weights.js`);
const { batchFromDump } = await import(`${repo}/js/shared/af3/featurise/batch-from-dump.js`);

const entries = [];         // [kind, name, typedArray | number]
const seen = new WeakSet();
const add = (name, value) => {
  if (value === null || value === undefined) return;
  if (typeof value === "number") { entries.push(["m", name, value]); return; }
  if (typeof value === "boolean") { entries.push(["m", name, value ? 1 : 0]); return; }
  if (ArrayBuffer.isView(value)) {
    const isFloat = value instanceof Float32Array || value instanceof Float64Array
      || (typeof Float16Array !== "undefined" && value instanceof Float16Array);
    entries.push([isFloat ? "t" : "i", name, isFloat ? Float32Array.from(value) : Int32Array.from(value)]);
    return;
  }
  if (typeof value !== "object" || seen.has(value)) return;
  seen.add(value);
  if (Array.isArray(value)) {
    if (value.every((v) => typeof v === "number")) {
      entries.push(["t", name, Float32Array.from(value)]);
      return;
    }
    value.forEach((v, i) => add(`${name}.${i}`, v));
    return;
  }
  for (const key in value) {
    let v;
    try { v = value[key]; } catch { continue; }
    if (typeof v === "function" || typeof v === "string") continue;
    // (a modified residue's CCD stereocentres are read through chiralKeys, which is not exported either - entries.h)
    if (key === "stereo" && /\.modifiedSpans\.\d+\.atoms\.\d+$/.test(name)) continue;
    add(`${name}.${key}`, v);
  }
};

let dialect;
let modelName;
if (noWeights) {
  const { dialectFor } = await import(`${repo}/js/shared/af3/dialect.js`);
  const family = rawFamily === null ? "" : asciiTrim(rawFamily);
  const manifest = family === "" ? JSON.parse(Buffer.from(await (await fetch(bundle)).arrayBuffer()).toString("utf8")) : null;
  modelName = family === "" ? manifest?.model?.name : family;
  dialect = dialectFor(modelName);
} else {
  const store = await openAf3Store(bundle);
  modelName = store.manifest?.model?.name;
  const depths = trunkDepths(store);
  const trunk = await trunkWeights(store, depths.pairformerBlocks, depths.msaBlocks);
  dialect = trunk.dialect;
  add("trunk", trunk);
  add("diffusion", await diffusionWeights(store));
  if (trunk.dialect.structuralTokens) {
    // OpenDDE: the structural-token expander, its refiner and its own confidence head
    const { structuralExpanderWeights, structuralRefinerWeights, openddeConfidenceWeights } =
      await import(`${repo}/js/shared/af3/weights/weights.js`);
    add("expander", await structuralExpanderWeights(store));
    add("refiner", { blocks: await structuralRefinerWeights(store) });
    add("ddeConfidence", await openddeConfidenceWeights(store));
  } else {
    add("confidence", await confidenceWeights(store));
  }
  add("targetFeat", await targetFeatureWeights(store));
  add("atomReference", await atomReference(store));
}

let batch = null;
let linkBonds = null;                   // the LINK records' bonds, where the featuriser renames an end (mseRenamedBonds)
if (!weightsOnly) {
// The batch: featurised here from --sequence (chains joined by ":") and an optional --a3m,
// through the same function the page and fold.js use; or from an AlphaFold 3 job JSON (--job),
// read by the page's own reader (js/fold/input/job-json.js, js/fold/input/entities.js); otherwise read from an AF3
// batch dump.
let searchedHits = null, searchedProteinAt = null;   // --search's template hits, by protein chain
if (jobSeeds.length > 1) {
  entries.push(["m", "job.seeds.count", jobSeeds.length]);
  jobSeeds.forEach((s, i) => entries.push(["m", `job.seeds.${i}`, s]));
}
if (jobSeedValue !== undefined) entries.push(["m", "job.seed", jobSeedValue]);
if (hasExplicitInput) {
  const { af3BatchFromA3m } = await import(`${repo}/js/shared/af3/featurise/batch.js`);
  const { featuriserDialect } = await import(`${repo}/js/shared/af3/dialect.js`);
  let kinds = cliKinds.join(",");
  // --a3m=<one path per chain, comma-separated> and --paired-a3m=<the same for the paired block>,
  // merged exactly as js/tools/gpu/fold.js and the page merge them; a single path is a monomer's
  const { mergeRowAlignedChainA3ms } = await import(`${repo}/js/shared/input/chains.js`);
  const { parseA3m, unixLineEnds } = await import(`${repo}/js/shared/input/a3m.js`);
  const { AF3_MSA_CODES } = await import(`${repo}/js/shared/af3/featurise/msa-features.js`);
  const texts = (paths) => (paths.length === 0 ? null : paths.map((path) => unixLineEnds(readFileSync(path, "utf8"))));
  const merge = (list) => (list === null ? null : (list.length === 1 ? list[0] : mergeRowAlignedChainA3ms(list)));
  let unpaired = texts(a3mPaths), paired = texts(pairedA3mPaths);
  // a complex's saved search (<out>.a3m): its paired block, then from ">query_unpaired" its unpaired one (af3_export.h)
  if (paired === null && unpaired?.length === 1) {
    const splitAt = unpaired[0].indexOf("\n>query_unpaired\n");
    if (splitAt !== -1) {
      paired = [unpaired[0].slice(0, splitAt + 1)];
      unpaired = [unpaired[0].slice(splitAt + 1)];
    }
  }
  const validatePerChainList = (list, proteinChains) => {
    if (list === null || list.length <= 1) return;
    if (list.length !== proteinChains.length) throw new Error("MSA query has wrong aligned length");
    for (let c = 0; c < proteinChains.length; c += 1) {
      validatePerChainA3mQuery(parseA3m, list[c], proteinChains[c]);
    }
  };
  const validateBlockList = (list, proteinChains) => {
    if (list === null) return;
    if (list.length === 1) {
      if (list[0].trim() === "") return;
      validateSingleBlockA3mQuery(parseA3m, AF3_MSA_CODES, list[0], proteinChains.join(""));
    } else {
      if (list.length !== proteinChains.length) throw new Error("MSA query has wrong aligned length");
      for (let c = 0; c < proteinChains.length; c += 1) {
        if (list[c].trim() === "") continue;
        validateSingleBlockA3mQuery(parseA3m, AF3_MSA_CODES, list[c], proteinChains[c]);
      }
    }
  };
  if ((unpaired !== null || paired !== null) && sequence !== "") {
    const allChains = sequence.split(":");
    const chainKinds = jobRequest?.chainKinds ?? allChains.map((_, i) => cliKinds[i] ?? "protein");
    const proteinChains = allChains.filter((_, i) => chainKinds[i] === "protein");
    let validatedUnpaired = false;
    let validatedPaired = false;
    // Validate multi-file per-chain A3Ms before merging (af3_export.h:813-818)
    if (unpaired !== null && unpaired.length > 1) {
      validatePerChainList(unpaired, proteinChains);
      validatedUnpaired = true;
    }
    if (paired !== null && paired.length > 1) {
      validatePerChainList(paired, proteinChains);
      validatedPaired = true;
    }
    // a ColabFold complex A3M: its paired block and each chain's own rows, a copy taking its chain's (af3_export.h,
    // colabfold-cpp 9b0064e, 5eb2e39; js/shared/af3/featurise/colabfold-a3m.js)
    if (paired === null && unpaired?.length === 1 && proteinChains.length > 1) {
      const { colabFoldComplex } = await import(`${repo}/js/shared/af3/featurise/colabfold-a3m.js`);
      const complex = colabFoldComplex(unpaired[0], proteinChains);
      if (complex !== null) ({ unpaired, paired } = complex);
    }
    // Validate single-file (or split ColabFold / saved-search) alignment query aligned length and sequence (msa.h:498-502)
    if (!validatedUnpaired) validateBlockList(unpaired, proteinChains);
    if (!validatedPaired) validateBlockList(paired, proteinChains);
  }
  let alignment = jobRequest?.alignment ?? (unpaired === null && paired === null ? null
    : (paired === null && unpaired.length === 1 ? unpaired[0] : { paired: merge(paired), unpaired: merge(unpaired) }));
  // --search: the protein chains' alignments from the ColabFold MMseqs2 server, through the page's
  // own client and merge (js/shared/input/mmseqs2-api.js) - AF3's data pipeline step, as the page runs it;
  // it sends the sequences to api.colabfold.com, so it is asked for, never assumed
  if (wantsSearch) {
    const { generateMmseqs2Msa, generateMmseqs2ComplexMsa } = await import(`${repo}/js/shared/input/mmseqs2-api.js`);
    const allChains = sequence.split(":");
    const allKinds = jobRequest?.chainKinds ?? allChains.map((_, i) => cliKinds[i] ?? "protein");
    // (the protein chains only, in order: without nucleic coverage the featuriser maps the alignment's
    // columns onto the protein residues and skips the nucleic ones, wherever they sit)
    const proteins = allChains.filter((_, i) => allKinds[i] === "protein");
    const t0 = performance.now();
    let searchedA3m;
    if (proteins.length === 1) {
      const searched = await generateMmseqs2Msa(proteins[0], {});
      alignment = searched.a3m;
      searchedHits = searched.templateHits;
    } else {
      const searched = await generateMmseqs2ComplexMsa(proteins, { model: "af3" });
      alignment = searched.blocks;
      searchedHits = searched.templateHits;
      searchedA3m = searched.a3m;
    }
    searchedProteinAt = allKinds.flatMap((kind, i) => (kind === "protein" ? [i] : []));
    // (the alignment as the search returned it, for whoever shows the alignment: a complex's merged, paired
    // block first, as the page keeps it)
    mkdirSync(out, { recursive: true });
    writeFileSync(`${out}/search.a3m`, typeof alignment === "string" ? alignment : searchedA3m);
    console.log(`search: ${proteins.length} protein chain(s) from api.colabfold.com in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  }
  // --ligands=GOL,ATP (CCD codes, fetched from the RCSB), --smiles=OCC(O)CO|..., --kinds=protein,dna
  // (one per ":"-chain), --modify=SEP@3[@chain] (the position as js/tools/gpu/probe-modified.js takes it, chain index from 0)
  const { ccdUrl, parseCcdComponent, ligandChain } = await import(`${repo}/js/shared/af3/featurise/ccd-component.js`);
  const { nameSmilesLigands, smilesComponent, rdkitAromatic } = await import(`${repo}/js/shared/chem/component.js`);
  // a job's own userCCD first (each data_ block one component), then the RCSB
  const userComponents = new Map();
  if (jobUserCcd) {
    for (const block of jobUserCcd.split(/^(?=data_)/m).filter((b) => b.trim().startsWith("data_"))) {
      const component = parseCcdComponent(block);
      userComponents.set(component.code.toUpperCase(), component);
    }
    console.log(`job: userCCD defines ${[...userComponents.keys()].join(", ")}`);
  }
  const { CROSSLINKER_COMPONENTS } = await import(`${repo}/js/shared/chem/crosslinkers.js`);
  const ccd = async (code) => {
    const upper = code.toUpperCase();
    if (userComponents.has(upper)) return userComponents.get(upper);
    // a crosslinker's bridge is built in (js/fold/af3/model.js)
    if (CROSSLINKER_COMPONENTS[upper] !== undefined) return parseCcdComponent(CROSSLINKER_COMPONENTS[upper]);
    const response = await fetch(ccdUrl(upper));
    if (!response.ok) throw new Error(`could not fetch ${code}: ${response.status}`);
    const component = parseCcdComponent(await response.text());
    return dialect?.rdkitCcdBonds === true ? rdkitAromatic(component) : component;
  };
  const ligands = [];
  const modifications = [];
  if (jobRequest !== null) {           // the page's own resolution (js/fold/af3/model.js)
    for (const entry of jobRequest.ligandCodes) {
      ligands.push(typeof entry === "string" ? await ccd(entry)
        : entry.codes ? ligandChain(await Promise.all(entry.codes.map(ccd)))     // a glycan: one chain
        : await smilesComponent(entry.smiles, { code: entry.code ?? "LIG" }));
    }
    for (const m of jobRequest.modifications) {
      modifications.push({ chain: m.chain, position: m.position, ...(await ccd(m.code)) });
    }
    kinds = jobRequest.chainKinds.join(",");
  }
  for (const code of ligandCodes) ligands.push(await ccd(code));
  if (smiles.length > 0) {
    const smilesNames = nameSmilesLigands(smiles);
    for (let i = 0; i < smiles.length; i += 1) ligands.push(await smilesComponent(smiles[i], { code: smilesNames[i] }));
  }
  // (a ligand appended to a job takes the first chain label no job chain holds - colabfold-cpp af3_export.h appendChainIds)
  if (jobRequest?.chainIds !== undefined) {
    const { appendChainIds } = await import(`${repo}/js/fold/input/entities.js`);
    jobRequest.chainIds = appendChainIds(jobRequest.chainIds, ligandCodes.length + smiles.length);
  }
  for (const mod of parsedModifySpecs) {
    modifications.push({ chain: mod.chain, position: mod.position, ...(await ccd(mod.code)) });
  }
  // (a family reading MSE as methionine moves a declared bond on its selenium to SD, and the LINK records below are
  // written from those bonds - colabfold-cpp af3_export.h hands featuriseProtein request.bonds to rewrite)
  if (jobRequest?.bonds !== undefined) {
    const { mseRenamedBonds } = await import(`${repo}/js/shared/af3/featurise/featurise.js`);
    const renamed = mseRenamedBonds(sequence, { ...featuriserDialect(dialect), ligands, modifications, bonds: jobRequest.bonds });
    if (renamed !== null) linkBonds = renamed.bonds;
  }
  batch = af3BatchFromA3m(sequence, alignment, {
    ...(maxSequences === undefined ? {} : { maxSequences }),   // --msa cap; absent, batch.js uses dialect.msaDepth ?? 1024
    ...(jobRequest?.msaColumnKinds === undefined ? {} : { msaColumnKinds: jobRequest.msaColumnKinds }),
    seed: seedArg ?? Number(jobSeed),
    ...featuriserDialect(dialect),
    ...(ligands.length === 0 ? {} : { ligands }),
    ...(modifications.length === 0 ? {} : { modifications }),
    ...(kinds === "" ? {} : { chainKinds: kinds.split(",") }),
    ...(jobRequest?.bonds === undefined ? {} : { bonds: jobRequest.bonds }),
    ...(jobRequest?.coordinationBonds === undefined ? {} : { coordinationBonds: jobRequest.coordinationBonds }),
    ...(jobRequest?.polymerCyclic === undefined ? {} : { polymerCyclic: jobRequest.polymerCyclic }),
    // (each chain's id, which rf3 numbers its units by: colabfold-cpp af3_export.h hands featuriseProtein chainIds)
    ...(jobRequest?.chainIds === undefined ? {} : { chainIds: jobRequest.chainIds }),
    ...(jobRequest?.constraints === undefined || jobRequest.constraints.length === 0
      ? {} : { constraints: jobRequest.constraints, modelName: modelName ?? "this model" }),
  }).batch;
} else {
  batch = batchFromDump(JSON.parse(readFileSync(batchPath, "utf8")));
}
// 🔴 chai-1's token-bond feature is the job's DECLARED covalent bonds alone (chai-lab TokenBondRestraint: its
// restraints and glycan links, never a ligand's own CCD bonds) - the featuriser's `declaredBondMatrix`, absent with
// none declared - through both halves of bond_loss_input_proj (no bias): chai1_bond_trunk into the trunk pair,
// chai1_structure_bond into the diffusion's. The bond matrix the featuriser builds holds every ligand bond and must
// not reach either.
if (dialect?.chaiTokenEmbedding === true) delete batch.bondMatrix;
// ...and the MSA pool packed, an int32 a cell where `msa`, `msaMask` and `deletionMatrix` stood (msa-draw.js packMsa)
{
  const { packMsa } = await import(`${repo}/js/shared/af3/msa-draw.js`);
  const exported = {};
  // (chiralKeys is read by the stereocentres below, not as a batch tensor; outputAsymId follows the batch;
  // chains/chainKinds are string metadata arrays omitted from model.idx even when empty on ligand-only inputs -
  // cuda/cpp/featurise entries.h addBatch and af3_export.h)
  // (Boltz-2's and RoseTTAFold3's per-cell species-pairing flag rides in each packed cell, bit 17 - boltz_pool.h,
  // rf3_pool.h - where chai-1's stays a tensor of its own: entries.h)
  const pairedBits = batch.msaPaired !== undefined && dialect?.chaiMsaFeatures !== true;
  const constraintKeys = new Set([
    "contactConditioning", "contactThreshold", "contactState",
    "tokenDistanceRestraint", "tokenPairPocketRestraint",
  ]);
  const skipKeys = new Set([
    "msaMask", "deletionMatrix", "chiralKeys", "outputAsymId", "chains", "chainKinds",
  ]);
  const emitConstraints = () => {
    // (entries.h emits constraint tensors as float32 immediately before ligandSpans; JS builds contactConditioning
    // as Int32Array, whereas native CUDA/Metal read it as float32 "t")
    if (batch.contactConditioning !== undefined) {
      exported.contactConditioning = Float32Array.from(batch.contactConditioning);
      exported.contactThreshold = batch.contactThreshold;
    }
    if (batch.contactState !== undefined) exported.contactState = Float32Array.from(batch.contactState);
    if (batch.tokenDistanceRestraint !== undefined) {
      exported.tokenDistanceRestraint = batch.tokenDistanceRestraint;
      exported.tokenPairPocketRestraint = batch.tokenPairPocketRestraint;
    }
  };
  let constraintsEmitted = false;
  for (const key in batch) {
    if (key === "ligandSpans") {
      emitConstraints();
      constraintsEmitted = true;
    }
    if (key === "msa") {
      exported.msaPacked = packMsa(batch.msa, batch.msaMask, batch.deletionMatrix);
      if (pairedBits) {
        for (let k = 0; k < exported.msaPacked.length; k += 1) if (batch.msaPaired[k]) exported.msaPacked[k] |= 1 << 17;
        exported.msaPairedBits = 1;
      }
    } else if (pairedBits && key === "msaPaired") continue;
    else if (constraintKeys.has(key) || skipKeys.has(key)) continue;
    else exported[key] = batch[key];
  }
  if (!constraintsEmitted) emitConstraints();
  add("batch", exported);
  add("batch.outputAsymId", batch.outputAsymId);
}
// chai1's tokens read ESM2 3B, which native runs (cuda/plm/esm2.cuh, --esm-bundle): each protein chain's token ids and
// every token's row (js/shared/af3/featurise/esm2-input.js) - unless the batch already carries the embeddings (a dump's)
if (dialect?.chaiTokenEmbedding === true && batch.esmEmbeddings === undefined) {
  const { esm2Inputs } = await import(`${repo}/js/shared/af3/featurise/esm2-input.js`);
  const e = esm2Inputs(batch);
  add("esm.ids", e.ids); add("esm.chainLengths", e.chainLengths); add("esm.tokenRow", e.tokenRow);
}
// each token's contact class (js/shared/af3/featurise/contact-classes.js); the binary counts the page's contact
// thresholds in bins against its OWN distogram (cuda/af3/src/trunk.cuh, contactBinsDevice) - the bin count is the
// model's (64, rf3 65, OpenDDE 96), and counting it here against one bundle cut every family on AF3's grid
{
  const { af3ContactClasses } = await import(`${repo}/js/shared/af3/featurise/contact-classes.js`);
  add("batch.contactClasses", af3ContactClasses(batch, batch.tokens));
}
// OpenDDE's second token space: after the trunk each standard residue becomes a backbone and a
// sidechain token, and the diffusion and its confidence head run on those (js/webgpu/af3/fold.js)
if (dialect.structuralTokens) {
  const { structuralLayout, structuralBatch } = await import(`${repo}/js/shared/af3/featurise/structural-tokens.js`);
  const { structuralPairFeatures } = await import(`${repo}/js/cpu/af3/structure/structural-expander.js`);
  const layout = structuralLayout(batch);
  const sb = structuralBatch(batch, layout);
  const features = structuralPairFeatures(layout, batch.asymId);
  const keep = ["tokens", "dense", "subsets", "atomCount", "shape", "aatype", "residueIndex", "tokenIndex", "asymId",
    "entityId", "symId", "seqMask", "refPos", "refMask", "refElement", "refCharge", "refAtomNameChars", "refSpaceUid",
    "predDenseAtomMask", "bondMatrix", "residueOfToken", "tokenAtomsToQueries", "queriesToTokenAtoms", "queriesToKeys",
    "tokensToQueries", "tokensToKeys", "tokenAtomsToPseudoBeta", "features"];
  add("sbatch", Object.fromEntries(keep.map((k) => [k, sb[k]])));
  add("structural.parent", Int32Array.from(layout.parent));
  add("structural.role", Int32Array.from(layout.role));
  add("structural.residueAtomGather", Int32Array.from(layout.residueAtomGather));
  add("structural.residueRepToken", Int32Array.from(layout.residueRepToken));
  for (const k of ["sameParent", "twin", "prevBackbone", "nextBackbone", "rolePairType"]) {
    add(`structural.${k}`, Int32Array.from(features[k]));
  }
}
// --template=<pdb or cif>:<chain>[@<query chain index>], comma-separated, one slot each (at most
// four). Parts share ONE slot two ways:
//   "+"  one structure placing several chains - e.g. 1brs.pdb:A@0+1brs.pdb:D@1 - and the merged slot
//        may speak across the chains it covers (--no-span-chains masks the cross-chain block): a
//        MULTI-CHAIN template;
//   "&"  each chain's own template packed into one slot as AF3 puts every chain's k-th in slot k, the
//        cross-chain block always masked - what the worker sends for the page's rows.
// A slot uses one or the other. Each part is built by the page's own buildTemplate.
const { templateGeometry, multichainMaskFor, coverageOf } =
  await import(`${repo}/js/shared/af3/featurise/template-features.js`);
const { geometrySlot } = await import(`${repo}/js/shared/af3/featurise/template-input.js`);
const { templatePolicyFor } = await import(`${repo}/js/shared/af3/dialect.js`);
const slots = [];                       // {slot, mask}
if (parsedTemplateSlots.length > 0) {
  const { buildTemplate, templateDropReason } = await import(`${repo}/js/fold/input/template-source.js`);
  const { mergeTemplateSlots, shareAtomisedTemplate } = await import(`${repo}/js/shared/af3/featurise/template-input.js`);
  // (a batch read from a dump names no query: buildTemplate would map the template residue for residue onto the
  // tokens - 5CAJ's 261 onto a 255-token dump, every residue after the first gap one place off - so it is refused)
  const chains = sequence.split(":");
  // which token each chain's residue occupies (a modified residue or ligand shifts them)
  const tokenOfResidue = new Int32Array(batch.chainOfResidue.length).fill(-1);
  batch.residueOfToken.forEach((residue, token) => {
    if (residue >= 0 && tokenOfResidue[residue] === -1) tokenOfResidue[residue] = token;
  });
  const residuesOfChain = [];
  Array.from(batch.chainOfResidue).forEach((chain, residue) => (residuesOfChain[chain] ??= []).push(residue));
  parsedTemplateSlots.forEach(({ packed, parts: slotParts }, k) => {
    const parts = slotParts.map(({ path, chain, index }) => {
      const built = buildTemplate({
        text: readFileSync(path, "utf8"), chain, query: chains[index], tokens: batch.tokens, minConfidence: 0,
        tokenOf: (residue) => tokenOfResidue[(residuesOfChain[index] ?? [])[residue] ?? -1] ?? -1,
        policy: templatePolicyFor(dialect),
        ...(dialect.rosettafold3TemplateFeatures === true ? { atomizedCenters: batch.modifiedSpans } : {}),
      });
      if (built === null) { console.log(`template ${k}: ${path} chain ${chain} dropped (${templateDropReason(templatePolicyFor(dialect))})`); return null; }
      if (dialect.rosettafold3TemplateFeatures !== true) shareAtomisedTemplate(built.slot, batch.residueOfToken);
      console.log(`template ${k}: ${path} chain ${chain} -> query chain ${index},`
        + ` ${built.coverage.residues}/${built.coverage.of} residues`);
      return built.slot;
    }).filter((one) => one !== null);
    if (parts.length === 0) return;
    const slot = parts.length === 1 ? parts[0] : mergeTemplateSlots(parts);
    const spanChains = parts.length > 1 && !packed && !noSpanChains;
    slots.push({ slot, mask: multichainMaskFor(batch.asymId, batch.tokens,
                                               { coverage: coverageOf(slot, batch.tokens), spanChains }) });
  });
}
// Template slots built from structures this run was handed rather than given on the command line:
// a job's own templates and --search-templates' hits. Each part by the page's buildTemplate, every
// chain's k-th in slot k as AF3 puts them, the cross-chain block masked (AF3's template embedder pairs
// residues of one chain only).
const extraSlotParts = [];               // [slot k][part] = {text, chainId, chain, mapping}
// ...a job's own templates (they were ignored, then one a chain): every chain's k-th in slot k, up to
// four, each with its queryIndices / templateIndices mapping when the job gives one
if (jobTemplates.length > 0) {
  for (const parts of jobTemplates) extraSlotParts.push(parts);
}
// ...--search-templates: each protein chain's best four hits from the same MMseqs2 search, fetched
// from the server as the page fetches its one
if (wantsSearchTemplates) {
  const { fetchMmseqs2Templates } = await import(`${repo}/js/shared/input/mmseqs2-api.js`);
  const perChain = [...(searchedHits ?? new Map())].map(([at, found]) => [searchedProteinAt[at] ?? at, found.slice(0, TEMPLATES)]);
  const structures = await fetchMmseqs2Templates(perChain.flatMap(([, found]) => found.map((hit) => hit.target)));
  for (let k = 0; k < TEMPLATES; k += 1) {
    const parts = [];
    for (const [chain, found] of perChain) {
      const hit = found[k];
      if (hit === undefined) continue;
      const text = structures.get(hit.id);
      if (text === undefined) throw new Error(`no structure came back for ${hit.target}`);
      parts.push({ text, chainId: hit.chain, chain, label: `search hit ${hit.target}` });
    }
    if (parts.length > 0) extraSlotParts.push(parts);
  }
  if (extraSlotParts.length === 0) console.log("search: no template hits");
}
// ...--template-search-chains=<fold chains>: the page's "from the MSA search" template (app/app.js): each
// listed chain's BEST hit from the same search, every chain's in ONE slot as AF3 packs a chain's first
// template (js/fold/af3/model.js packTemplateSlots) - a slot a chain refused six copies of a homomer; a
// chain the search found nothing for is an error, as it is on the page
if (searchChains.length > 0) {
  const { fetchMmseqs2Templates } = await import(`${repo}/js/shared/input/mmseqs2-api.js`);
  const hits = new Map([...searchedHits].map(([at, found]) => [searchedProteinAt[at] ?? at, found]));
  const parts = [];
  for (const chain of searchChains) {
    const best = (hits.get(chain) ?? [])[0];
    if (best === undefined) throw new Error(`the search found no template for chain ${chain + 1}`);
    const text = (await fetchMmseqs2Templates([best.target])).get(best.id);
    if (text === undefined) throw new Error(`no structure came back for ${best.target}`);
    parts.push({ text, chainId: best.chain, chain, label: `search hit ${best.target}` });
  }
  extraSlotParts.push(parts);
}
if (extraSlotParts.length > 0) {
  const { buildTemplate, templateDropReason } = await import(`${repo}/js/fold/input/template-source.js`);
  const { mergeTemplateSlots, shareAtomisedTemplate } = await import(`${repo}/js/shared/af3/featurise/template-input.js`);
  const chains = sequence.split(":");
  const tokenOfResidue = new Int32Array(batch.chainOfResidue.length).fill(-1);
  batch.residueOfToken.forEach((residue, token) => {
    if (residue >= 0 && tokenOfResidue[residue] === -1) tokenOfResidue[residue] = token;
  });
  const residuesOfChain = [];
  Array.from(batch.chainOfResidue).forEach((chain, residue) => (residuesOfChain[chain] ??= []).push(residue));
  extraSlotParts.forEach((partsOfSlot, k) => {
    const parts = partsOfSlot.map((t) => {
      const built = buildTemplate({
        text: t.text, chain: t.chainId, query: chains[t.chain], tokens: batch.tokens, minConfidence: 0,
        ...(t.mapping === undefined ? {} : { mapping: t.mapping }),
        tokenOf: (residue) => tokenOfResidue[(residuesOfChain[t.chain] ?? [])[residue] ?? -1] ?? -1,
        policy: templatePolicyFor(dialect),
        ...(dialect.rosettafold3TemplateFeatures === true ? { atomizedCenters: batch.modifiedSpans } : {}),
      });
      if (built === null) { console.log(`template ${k}: ${t.label} dropped (${templateDropReason(templatePolicyFor(dialect))})`); return null; }
      if (dialect.rosettafold3TemplateFeatures !== true) shareAtomisedTemplate(built.slot, batch.residueOfToken);
      console.log(`template ${k}: ${t.label} -> query chain ${t.chain}, ${built.coverage.residues}/${built.coverage.of} residues`
        + (!t.mapping ? "" : templatePolicyFor(dialect).realign === "boltz_offset"
          ? " (aligned as Boltz-2 aligns it, not by the job's mapping)" : " (the job's mapping)"));
      return built.slot;
    }).filter((one) => one !== null);
    if (parts.length === 0) return;
    const slot = parts.length === 1 ? parts[0] : mergeTemplateSlots(parts);
    slots.push({ slot, mask: multichainMaskFor(batch.asymId, batch.tokens,
                                               { coverage: coverageOf(slot, batch.tokens), spanChains: false }) });
  });
}
// (Protenix, Mol-1, OpenDDE: each chain padded with zero slots - protenixSlotPadding)
if (dialect.protenixTemplateSlots === true && slots.length > 1) {
  const { protenixSlotPadding } = await import(`${repo}/js/shared/af3/featurise/template-input.js`);
  protenixSlotPadding(slots.map((one) => one.slot), batch.asymId).forEach((slot, k) => { slots[k].slot = slot; });
}
// opendde_v2 (unknownMasked): a masked unknown polymer token carries no template atoms and, at a protein one, the UNK
// restype (20) - in every real slot and, below, in every empty one (colabfold-cpp af3_export.h; js/cpu/af3/trunk/template.js)
let maskedTokens = [], maskedNucleic = null;
if (dialect.unknownMasked === true) {
  const { unknownMaskedTokens, isNucleicOf, maskUnknownTemplateSlot } = await import(`${repo}/js/shared/af3/featurise/template-input.js`);
  maskedTokens = unknownMaskedTokens(batch);
  maskedNucleic = isNucleicOf(batch);
  for (const one of slots) one.slot = maskUnknownTemplateSlot(one.slot, maskedTokens, maskedNucleic);
}
// rf3's chirality term reads the stereocentres - four dense atom slots and an ideal improper
// dihedral each - as the page's fold does (js/webgpu/af3/fold.js)
if (dialect.chiralCentres === true) {
  const { chiralCentres } = await import(`${repo}/js/shared/af3/featurise/template-features.js`);
  const chirals = chiralCentres(batch.aatype, batch.predDenseAtomMask, batch.tokens, batch.dense,
                                batch.chiralKeys ?? null, batch.refPos ?? null);
  add("chiral.centers", Int32Array.from(chirals.centers));
  add("chiral.angles", Float32Array.from(chirals.angles));
  add("chiral.count", chirals.count);
}
// The template embedder's PASSES, built as the page's trunk builds them (template.js): each
// a repeat weight and either - the fused embedder (protenix2, boltz2, rf3) - its feature columns,
// or - the nine-projection one - an aatype and, for a real template, its geometry. Empty slots
// fold into one or two passes (an empty slot carries the GAP restype in one slot under protenix's
// featuriser and 0 elsewhere), rf3 averages every present template's features into one pass, and
// boltz2 weighs an empty slot zero.
{
  const fused = dialect.fusedTemplateLayout != null || dialect.boltz2TemplateFeatures === true
    || dialect.rosettafold3TemplateFeatures === true;
  const width = dialect.boltz2TemplateFeatures ? 109 : dialect.rosettafold3TemplateFeatures ? 66
    : dialect.fusedTemplateLayout ? dialect.fusedTemplateLayout.distogramBins + 1 + 2 * dialect.fusedTemplateLayout.restypes + 4 : 0;
  const { fusedTemplateFeatures, fusedTemplateFeaturesSparse, sparseTemplateFeatures } =
    fused ? await import(`${repo}/js/shared/af3/featurise/template-fused-features.js`) : {};
  if (slots.length > TEMPLATES) throw new Error(`${slots.length} template slots; every family folds with at most ${TEMPLATES}`);
  const passes = [];
  if (dialect.templateFeatureMeanOnePass === true) {
    const present = slots.filter(({ slot }) => Array.prototype.some.call(slot.atomMask, (v) => v > 0));
    let features = fusedTemplateFeatures(undefined, batch.tokens, width, dialect, undefined, false);
    if (present.length > 0) {
      features = fusedTemplateFeatures(present[0].slot, batch.tokens, width, dialect, present[0].mask, false);
      // (each pair from the first slot that covers it - js/webgpu/af3/trunk/template.js, colabfold-cpp 90c1397)
      for (const more of present.slice(1)) {
        const f = fusedTemplateFeatures(more.slot, batch.tokens, width, dialect, more.mask, false);
        for (let pair = 0; pair < batch.tokens * batch.tokens; pair += 1) {
          if (features[pair * width + 64] > 0) continue;
          features.set(f.subarray(pair * width, (pair + 1) * width), pair * width);
        }
      }
    }
    passes.push({ repeat: TEMPLATES, features, aatype: new Int32Array(batch.tokens) });
  } else {
    for (const { slot, mask } of slots) passes.push({ repeat: 1, slot, mask });
    const empty = TEMPLATES - slots.length, gap = dialect.emptyTemplateAatype ?? null;
    // (openbind0: every empty slot GAP, not the first alone - templateGapWhereNoAtoms)
    if (empty > 0 && dialect.templateGapWhereNoAtoms === true) passes.push({ repeat: empty, emptyAatype: 21 });
    // (opendde_v2: with no template at all, every empty slot GAP, not the first alone - emptyTemplateGapAll)
    else if (empty > 0 && slots.length === 0 && dialect.emptyTemplateGapAll === true) passes.push({ repeat: empty, emptyAatype: 21 });
    else if (empty > 0 && gap !== null && (slots.length === 0 || dialect.protenixTemplateSlots !== true)) {
      passes.push({ repeat: 1, emptyAatype: gap });
      if (empty > 1) passes.push({ repeat: empty - 1, emptyAatype: 0 });
    } else if (empty > 0) passes.push({ repeat: empty, emptyAatype: 0 });
  }
  passes.forEach((pass, k) => {
    const real = pass.slot !== undefined;
    // (chai1 masks each template's output by its own coverage and divides by the PRESENT templates, so an
    // empty slot contributes exactly zero - af3-any-model template_modules.py)
    const covered = !((dialect.templateVisibilityByCoverage === true || dialect.chaiTemplates === true)
      && !real && pass.features === undefined);
    add(`template.${k}.repeat`, covered ? pass.repeat : 0);
    // (chai: a template residue with no atoms is the GAP restype, 21 - template_modules.py)
    const residueCovered = (token) => {
      for (let a = 0; a < batch.dense; a += 1) if (pass.slot.atomMask[token * batch.dense + a] > 0) return true;
      return false;
    };
    // (AF3: a chain this template does not cover is zeros, not the gap - templateUncoveredChainGap off, cpp af3_export.h)
    const coveredChains = real && dialect.templateUncoveredChainGap !== true
      ? new Set(Array.from(pass.slot.aatype).flatMap((v, token) => (v !== 21 ? [batch.asymId[token]] : [])))
      : null;
    add(`template.${k}.aatype`, real ? Int32Array.from(pass.slot.aatype, (v, token) =>
      (coveredChains !== null && !coveredChains.has(batch.asymId[token]) ? 0
        : (dialect.chaiTemplates === true || dialect.templateGapWhereNoAtoms === true) && !residueCovered(token) ? 21 : v))
      : (pass.aatype ?? (() => {
        const aatype = new Int32Array(batch.tokens).fill(pass.emptyAatype ?? 0);
        for (const t of maskedTokens) if (!maskedNucleic[t]) aatype[t] = 20;   // (opendde_v2: a masked protein token UNK)
        return aatype;
      })()));
    if (fused) {
      // the feature columns sparse - a row's nonzero (column, value) pairs, K the most any row has, the rest -1 - and
      // scattered back on the device into the dense matrix the projection reads: dense they were 108 floats a pair
      // in every pass, an empty one included (protenix2 at 1,020 tokens: a 1.3 GB input and 4.9 s of export)
      // (the page's own sparse form - js/webgpu/af3/trunk/template.js, sparseTemplateFeatures - split into the
      // native port's columns and values)
      const gap = (pass.emptyAatype ?? 0) !== 0;
      const packed = pass.features !== undefined ? sparseTemplateFeatures(pass.features, width)
        : fusedTemplateFeaturesSparse(real ? pass.slot : undefined, batch.tokens, width, dialect, real ? pass.mask : undefined, gap);
      const K = packed[0], rows = (packed.length - 1) / (2 * K);
      const idx = new Int32Array(rows * K), val = new Float32Array(rows * K), words = new Uint32Array(val.buffer);
      for (let e = 0; e < rows * K; e += 1) { idx[e] = packed[1 + 2 * e] | 0; words[e] = packed[2 + 2 * e]; }
      add(`template.${k}.featuresIdx`, idx);
      add(`template.${k}.featuresVal`, val);
      add(`template.${k}.featuresK`, K);
    } else if (real) {
      const g = templateGeometry(geometrySlot(pass.slot, templatePolicyFor(dialect)), pass.mask, batch.tokens, undefined,
                                 { ...templatePolicyFor(dialect), chai: dialect.chaiTemplates === true });
      // the distogram as each pair's bin (-1 for none): it is one-hot, and as 4-byte floats it was 156 bytes a pair -
      // 160 MB at 1,020 tokens, whose conversion, copy and write were 0.63 s of the export where the geometry is 0.16
      const bins = g.distogram.length / (batch.tokens * batch.tokens), bin = new Int32Array(batch.tokens * batch.tokens).fill(-1);
      for (let p = 0; p < bin.length; p += 1) {
        for (let b = 0; b < bins; b += 1) {
          const v = g.distogram[p * bins + b];
          if (v === 0) continue;
          if (v !== 1 || bin[p] !== -1) throw new Error(`template ${k}'s distogram is not one-hot at pair ${p}`);
          bin[p] = b;
        }
      }
      add(`template.${k}.distogramBin`, bin);
      add(`template.${k}.distogramBins`, bins);
      add(`template.${k}.pseudoBetaMask2d`, g.pseudoBetaMask2d);
      add(`template.${k}.unitVector`, g.unitVector);
      add(`template.${k}.backboneMask2d`, g.backboneMask2d);
      if (dialect.chaiTemplates === true) {
        // (chai-1 masks each template's stack output by template_mask_i & template_mask_j - resolved, aligned residues,
        // the CB or not, and NO chain term: its trunk ANDs template_input_masks with token_pair_mask only. cpp
        // af3_export.h is the twin.)
        const coverage = coverageOf(pass.slot, batch.tokens);
        const mask = new Float32Array(batch.tokens * batch.tokens);
        for (let i = 0; i < batch.tokens; i += 1) for (let j = 0; j < batch.tokens; j += 1) mask[i * batch.tokens + j] = coverage[i] * coverage[j];
        add(`template.${k}.coverageMask2d`, mask);
      }
    }
  });
  add("template.passes", passes.length);
  // 🔴 THE TEMPLATE TERM'S DIVISOR: AF3 divides by every slot (padded to four), chai-1 and boltz2 by the templates they
  // HAVE - boltz2's TemplateV2Module: template_mask.any(dim=2).sum().clamp(min=1), its empty slots weighed zero. Divided
  // by four, boltz2's one template reached the trunk at a quarter of native's amplitude: native Boltz-2 2.2.1's template
  // update on 5CAJ self-templated was this port's times 3.997 (relRMS 2.1e-2 after the scale), and the fold went to a
  // second state at the N-terminus and loop 159-163 - 1.6-2.3 A against native's 0.26-0.43. af3-any-model's own
  // Boltz2TemplateEmbedding divides by the present count already (mean_present); the slot count is its AF3 path's
  add("template.templates", dialect.chaiTemplates === true || dialect.templateVisibilityByCoverage === true
    ? Math.max(1, slots.length) : TEMPLATES);
  add("template.featureWidth", width);
  add("template.outerResidual", dialect.templateStackOuterResidual === true);
}
// chain_ids.txt: the job's chain ids in asym order, one a line - what the native writers name chains by (colabfold-cpp
// standalone.h writeChainIds); always written, empty for a --sequence input
mkdirSync(out, { recursive: true });
writeFileSync(`${out}/chain_ids.txt`, (jobRequest?.chainIds ?? []).map((id) => `${id}\n`).join(""));
// The PDB's records as the page writes them (js/webgpu/af3/fold.js toPdb: chains, HETATM ligands under
// their codes, modified residues, CONECT), with each atom's dense slot as its x coordinate so the
// native writer knows which coordinates go where.
try {
  const { toPdb } = await import(`${repo}/js/shared/af3/structure/pdb.js`);
  const slots = new Float32Array(batch.tokens * batch.dense * 3);
  for (let i = 0; i < batch.tokens * batch.dense; i += 1) slots[i * 3] = i;
  // (and the job's declared bonds as LINK records: the native writer copies them, so the fold's PDB draws them)
  writeFileSync(`${out}/template.pdb`, toPdb(batch, slots, null, { links: linkBonds ?? jobRequest?.bonds, chainIds: jobRequest?.chainIds }) + "\n");
} catch (error) {
  console.log(`no PDB template (${error.message}); the native writer will name residues itself`);
}
// The oracle's own z_init/target_feat etc., by stage.
const flat = (record) => Float32Array.from(Array.isArray(record.data) ? record.data.flat(Infinity) : record.data);
for (const which of oracles) {
  // realdenoise: a real fold's trunk conditioning and structure, re-noised (sigma 2) - the
  // denoise oracle's own inputs are random and cannot judge a 16-bit path.
  const path = which === "realdenoise" ? `${repo}/oracle-dumps/af3-real-denoise-${oracleModel}-n2.0.json`
    : `${repo}/oracle-dumps/af3-oracle-${which}-${oracleModel}.json`;
  let oracle;
  try { oracle = JSON.parse(readFileSync(path, "utf8")); } catch { continue; }
  const walk = (prefix, object) => {
    for (const [key, value] of Object.entries(object ?? {})) {
      if (value && typeof value === "object" && "data" in value && "shape" in value) {
        add(`oracle.${which}.${prefix}${key}`, flat(value));
        add(`oracle.${which}.${prefix}${key}.rank`, value.shape.length);
        value.shape.forEach((d, i) => add(`oracle.${which}.${prefix}${key}.shape${i}`, d));
      } else if (value && typeof value === "object" && !Array.isArray(value)) {
        walk(`${prefix}${key}.`, value);
      } else if (typeof value === "number") {
        add(`oracle.${which}.${prefix}${key}`, value);
      }
    }
  };
  walk("", oracle);
}

}
let offset = 0;
const lines = [];
for (const [kind, name, value] of entries) {
  if (kind === "m") { lines.push(`m ${name} ${value}`); continue; }
  lines.push(`${kind} ${name} ${offset} ${value.length}`);
  offset += value.length;
}
mkdirSync(out, { recursive: true });
const fd = openSync(`${out}/model.bin`, "w");
for (const [kind, , value] of entries) {
  if (kind !== "m") writeSync(fd, Buffer.from(value.buffer, value.byteOffset, value.byteLength));
}
closeSync(fd);
// the index last and atomically: `af3 --wait-input` starts before this script and waits for it
writeFileSync(`${out}/model.idx.tmp`, lines.join("\n") + "\n");
renameSync(`${out}/model.idx.tmp`, `${out}/model.idx`);
console.log(`${entries.length} entries, ${(offset * 4 / 1048576).toFixed(0)} MiB` + (batch ? `, tokens ${batch.tokens}` : " (weights only)"));
