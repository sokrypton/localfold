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
const out = args.find((a) => !a.startsWith("--")) ?? `${repo}/cuda/af3/data`;
const option = (name, fallback) =>
  args.find((a) => a.startsWith(`--${name}=`))?.slice(name.length + 3) ?? fallback;
// the bundle: a URL, or a path on disk (the default - no server needed: fetch reads file:// here)
const bundleArg = option("bundle", `${repo}/model-af3-full-f32/manifest.json`);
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
const oracleModel = option("oracle-model", "alphafold3");
const batchPath = option("batch", `${repo}/oracle-dumps/af3-batch-${oracleModel}-6mrr.json`);
const oracles = (option("oracles", option("sequence", "") === "" && option("job", "") === "" ? "trunk,denoise,stages,structural,realdenoise,confidence" : ""))
  .split(",").filter(Boolean);

const { openAf3Store, trunkWeights, trunkDepths, confidenceWeights } =
  await import(`${repo}/js/shared/af3/weights/weights.js`);
const { diffusionWeights, atomReference, targetFeatureWeights } =
  await import(`${repo}/js/shared/af3/weights/diffusion-weights.js`);
const { batchFromDump } = await import(`${repo}/js/shared/af3/featurise/batch-from-dump.js`);

mkdirSync(out, { recursive: true });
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

// --weights-only writes the weights alone (once, for every input: `af3 <batch dir> --weights=<dir>`);
// --no-weights writes the input alone (the dialect then comes from --family=<model>, or the bundle's manifest:
// a fold from af3-any-model's published blob has no manifest)
const weightsOnly = args.includes("--weights-only"), noWeights = args.includes("--no-weights");
let dialect;
if (noWeights) {
  const { dialectFor } = await import(`${repo}/js/shared/af3/dialect.js`);
  const family = option("family", "");
  const manifest = family === "" ? JSON.parse(Buffer.from(await (await fetch(bundle)).arrayBuffer()).toString("utf8")) : null;
  dialect = dialectFor(family === "" ? manifest?.model?.name : family);
} else {
  const store = await openAf3Store(bundle);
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
let sequence = option("sequence", "");
let jobRequest = null;
let searchedHits = null, searchedProteinAt = null;   // --search's template hits, by protein chain
const jobTemplates = [];                // [slot k] -> the job's k-th template of each chain
let jobSeed = "20260831";               // the conformers' seed without --seed: the job's modelSeeds[0] (af3_export.h)
let jobUserCcd = null;                  // the job's own component definitions (userCCD), mmCIF
if (option("job", "") !== "") {
  if (sequence !== "") throw new Error("--job and --sequence both name the input");
  const { jobFromJson } = await import(`${repo}/js/fold/input/job-json.js`);
  const { expandEntities } = await import(`${repo}/js/fold/input/entities.js`);
  // AlphaFold 3's data pipeline writes its alignments INTO the job (unpairedMsa / pairedMsa per
  // chain): the page's reader returns them per chain copy (job.alignments), merged below through
  // the page's own mergeJobAlignments.
  const raw = JSON.parse(readFileSync(option("job", ""), "utf8"));
  const jobs = Array.isArray(raw) ? raw : [raw];
  // The TEMPLATES, every one of them: AF3's data pipeline writes up to twenty a chain into the job
  // and folds the first four, chain i's k-th in slot k, where the page's reader takes one a chain -
  // so they are lifted out here, per chain copy, and built below (jobTemplates)
  const { liftJobTemplates } = await import(`${repo}/js/fold/input/job-json.js`);
  jobTemplates.push(...liftJobTemplates(raw));
  const job = jobFromJson(JSON.stringify(raw));
  // every modelSeed, where the page folds the first: af3 runs each (src/af3.cu, --seeds)
  const seeds = [jobs[0]?.modelSeeds ?? []].flat().map(Number);
  for (const s of seeds) if (!Number.isInteger(s) || s < 0) throw new Error(`modelSeeds: ${s} is not a seed`);
  for (const note of job.notes) {
    if (seeds.length > 1 && /seeds in the file; folding the first/.test(note)) console.log(`job: ${seeds.length} seeds, each folded`);
    else console.log(`job: ${note}`);
  }
  if (seeds.length > 1) {
    entries.push(["m", "job.seeds.count", seeds.length]);
    seeds.forEach((s, i) => entries.push(["m", `job.seeds.${i}`, s]));
  }
  jobRequest = expandEntities(job.entities);
  jobUserCcd = job.userCcd ?? null;
  sequence = jobRequest.sequence;
  if (job.alignments !== undefined) {
    const { mergeJobAlignments } = await import(`${repo}/js/shared/input/chains.js`);
    const { alignment, msaColumnKinds } = mergeJobAlignments(job.alignments, jobRequest.chains, jobRequest.chainKinds);
    jobRequest.alignment = alignment;
    jobRequest.msaColumnKinds = msaColumnKinds;
    console.log(`job: inline alignments for ${job.alignments.unpaired.filter(Boolean).length} chains (unpaired),`
      + ` ${job.alignments.paired.filter(Boolean).length} (paired)`);
  }
  if (job.seed !== undefined) { entries.push(["m", "job.seed", job.seed]); jobSeed = String(job.seed); }
  console.log(`job ${job.name ?? "(unnamed)"}: ${jobRequest.chains.length} chains (${jobRequest.chainKinds.join(", ")}),`
    + ` ${jobRequest.ligandCodes.length} ligands, ${jobRequest.modifications.length} modifications,`
    + ` ${(jobRequest.bonds ?? []).length} bonds${job.seed === undefined ? "" : `, seed ${job.seed}`}`);
}
if (sequence !== "" || jobRequest !== null) {
  const { af3BatchFromA3m } = await import(`${repo}/js/shared/af3/featurise/batch.js`);
  const { featuriserDialect } = await import(`${repo}/js/shared/af3/dialect.js`);
  // --a3m=<one path per chain, comma-separated> and --paired-a3m=<the same for the paired block>,
  // merged exactly as js/tools/gpu/fold.js and the page merge them; a single path is a monomer's
  const { mergeRowAlignedChainA3ms } = await import(`${repo}/js/shared/input/chains.js`);
  const texts = (spec) => (spec === "" ? null : spec.split(",").map((path) => readFileSync(path.trim(), "utf8")));
  const merge = (list) => (list === null ? null : (list.length === 1 ? list[0] : mergeRowAlignedChainA3ms(list)));
  let unpaired = texts(option("a3m", "")), paired = texts(option("paired-a3m", ""));
  if (jobRequest?.alignment && (unpaired || paired)) throw new Error("the job carries its alignments; --a3m would replace them");
  // a ColabFold complex A3M: its paired block and each chain's own rows, a copy taking its chain's (af3_export.h,
  // colabfold-cpp 9b0064e, 5eb2e39; js/shared/af3/featurise/colabfold-a3m.js)
  if (paired === null && unpaired?.length === 1) {
    const { colabFoldComplex } = await import(`${repo}/js/shared/af3/featurise/colabfold-a3m.js`);
    const chainSeqs = sequence === "" ? [] : sequence.split(":");
    const kinds = jobRequest?.chainKinds ?? (option("kinds", "") === "" ? chainSeqs.map(() => "protein")
      : option("kinds", "").split(","));
    const complex = colabFoldComplex(unpaired[0], chainSeqs.filter((_, i) => kinds[i] === "protein"));
    if (complex !== null) ({ unpaired, paired } = complex);
  }
  let alignment = jobRequest?.alignment ?? (unpaired === null && paired === null ? null
    : (paired === null && unpaired.length === 1 ? unpaired[0] : { paired: merge(paired), unpaired: merge(unpaired) }));
  // --search: the protein chains' alignments from the ColabFold MMseqs2 server, through the page's
  // own client and merge (js/shared/input/mmseqs2-api.js) - AF3's data pipeline step, as the page runs it;
  // it sends the sequences to api.colabfold.com, so it is asked for, never assumed
  if (args.includes("--search") || args.includes("--search-templates")) {
    if (alignment !== null) throw new Error("--search and an alignment both name the MSA");
    const { generateMmseqs2Msa, generateMmseqs2ComplexMsa } = await import(`${repo}/js/shared/input/mmseqs2-api.js`);
    const allChains = sequence === "" ? [] : sequence.split(":");
    const allKinds = jobRequest?.chainKinds ?? (option("kinds", "") === "" ? allChains.map(() => "protein") : option("kinds", "").split(","));
    // (the protein chains only, in order: without nucleic coverage the featuriser maps the alignment's
    // columns onto the protein residues and skips the nucleic ones, wherever they sit)
    const proteins = allChains.filter((_, i) => allKinds[i] === "protein");
    if (proteins.length === 0) throw new Error("--search: no protein chain to search for");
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
    const response = await fetch(ccdUrl(code));
    if (!response.ok) throw new Error(`could not fetch ${code}: ${response.status}`);
    const component = parseCcdComponent(await response.text());
    return dialect?.rdkitCcdBonds === true ? rdkitAromatic(component) : component;
  };
  const ligands = [];
  const modifications = [];
  let kinds = option("kinds", "");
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
  for (const code of option("ligands", "").split(",").filter(Boolean)) ligands.push(await ccd(code));
  const smiles = option("smiles", "").split("|").filter(Boolean);
  const smilesNames = nameSmilesLigands(smiles);
  for (let i = 0; i < smiles.length; i += 1) ligands.push(await smilesComponent(smiles[i], { code: smilesNames[i] }));
  // (a ligand appended to a job takes the first chain label no job chain holds - colabfold-cpp af3_export.h appendChainIds)
  if (jobRequest?.chainIds !== undefined) {
    const { appendChainIds } = await import(`${repo}/js/fold/input/entities.js`);
    jobRequest.chainIds = appendChainIds(jobRequest.chainIds, option("ligands", "").split(",").filter(Boolean).length + smiles.length);
  }
  const modifyChainCount = sequence === "" ? 0 : sequence.split(":").length;
  for (const spec of option("modify", "").split(",").filter(Boolean)) {
    const parts = spec.split("@");
    if (parts.length < 2 || parts.length > 3) {
      throw new Error(`invalid --modify "${spec}": expected CODE@position[@chain]`);
    }
    const [code, at, rawChain] = parts;
    if (!code) throw new Error(`invalid --modify "${spec}": missing CCD code`);
    if (!/^\d+$/.test(at)) throw new Error(`invalid --modify "${spec}": position must be an integer >= 1`);
    const position = Number(at);
    if (!Number.isSafeInteger(position) || position < 1) {
      throw new Error(`invalid --modify "${spec}": position must be an integer >= 1`);
    }
    let chainIndex = 0;
    if (rawChain !== undefined) {
      if (!/^\d+$/.test(rawChain)) throw new Error(`invalid --modify "${spec}": chain must be an integer >= 0`);
      chainIndex = Number(rawChain);
      if (!Number.isSafeInteger(chainIndex) || chainIndex < 0) {
        throw new Error(`invalid --modify "${spec}": chain must be an integer >= 0`);
      }
    }
    if (modifyChainCount === 0) {
      throw new Error(`invalid --modify "${spec}": job has no polymer chains`);
    }
    if (chainIndex >= modifyChainCount) {
      throw new Error(`invalid --modify "${spec}": chain ${chainIndex} out of range (0..${modifyChainCount - 1})`);
    }
    modifications.push({ chain: chainIndex, position, ...(await ccd(code)) });
  }
  // (a family reading MSE as methionine moves a declared bond on its selenium to SD, and the LINK records below are
  // written from those bonds - colabfold-cpp af3_export.h hands featuriseProtein request.bonds to rewrite)
  if (jobRequest?.bonds !== undefined) {
    const { mseRenamedBonds } = await import(`${repo}/js/shared/af3/featurise/featurise.js`);
    const renamed = mseRenamedBonds(sequence, { ...featuriserDialect(dialect), ligands, modifications, bonds: jobRequest.bonds });
    if (renamed !== null) linkBonds = renamed.bonds;
  }
  batch = af3BatchFromA3m(sequence, alignment, {
    maxSequences: Number(option("max-msa", "1024")),     // AF3's num_msa (evoformer.py), and af3's --msa cap
    ...(jobRequest?.msaColumnKinds === undefined ? {} : { msaColumnKinds: jobRequest.msaColumnKinds }),
    seed: Number(option("seed", jobSeed)),
    ...featuriserDialect(dialect),
    ...(ligands.length === 0 ? {} : { ligands }),
    ...(modifications.length === 0 ? {} : { modifications }),
    ...(kinds === "" ? {} : { chainKinds: kinds.split(",") }),
    ...(jobRequest?.bonds === undefined ? {} : { bonds: jobRequest.bonds }),
    ...(jobRequest?.coordinationBonds === undefined ? {} : { coordinationBonds: jobRequest.coordinationBonds }),
    // (each chain's id, which rf3 numbers its units by: colabfold-cpp af3_export.h hands featuriseProtein chainIds)
    ...(jobRequest?.chainIds === undefined ? {} : { chainIds: jobRequest.chainIds }),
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
  // (chiralKeys is read by the stereocentres below, not as a batch tensor; outputAsymId follows the batch -
  // cuda/cpp/featurise entries.h addBatch and af3_export.h)
  // (Boltz-2's and RoseTTAFold3's per-cell species-pairing flag rides in each packed cell, bit 17 - boltz_pool.h,
  // rf3_pool.h - where chai-1's stays a tensor of its own: entries.h)
  const pairedBits = batch.msaPaired !== undefined && dialect?.chaiMsaFeatures !== true;
  for (const key in batch) {
    if (key === "msa") {
      exported.msaPacked = packMsa(batch.msa, batch.msaMask, batch.deletionMatrix);
      if (pairedBits) {
        for (let k = 0; k < exported.msaPacked.length; k += 1) if (batch.msaPaired[k]) exported.msaPacked[k] |= 1 << 17;
        exported.msaPairedBits = 1;
      }
    } else if (pairedBits && key === "msaPaired") continue;
    else if (!["msaMask", "deletionMatrix", "chiralKeys", "outputAsymId"].includes(key)) exported[key] = batch[key];
  }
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
const templateSpecs = option("template", "").split(",").filter(Boolean);
const TEMPLATES = 4;                    // the padded slot count every family folds with
if (templateSpecs.length > TEMPLATES) throw new Error("at most four template slots");
const { templateGeometry, multichainMaskFor, coverageOf } =
  await import(`${repo}/js/shared/af3/featurise/template-features.js`);
const { geometrySlot } = await import(`${repo}/js/shared/af3/featurise/template-input.js`);
const { templatePolicyFor } = await import(`${repo}/js/shared/af3/dialect.js`);
const slots = [];                       // {slot, mask}
if (templateSpecs.length > 0) {
  const { buildTemplate, templateDropReason } = await import(`${repo}/js/fold/input/template-source.js`);
  const { templatePolicyFor } = await import(`${repo}/js/shared/af3/dialect.js`);
  const { mergeTemplateSlots, shareAtomisedTemplate } = await import(`${repo}/js/shared/af3/featurise/template-input.js`);
  // (a batch read from a dump names no query: buildTemplate would map the template residue for residue onto the
  // tokens - 5CAJ's 261 onto a 255-token dump, every residue after the first gap one place off - so it is refused)
  if (sequence === "" && jobRequest === null) throw new Error("--template needs the query it aligns to: --sequence or --job, not a --batch dump");
  const chains = sequence === "" ? [] : sequence.split(":");
  // which token each chain's residue occupies (a modified residue or ligand shifts them)
  const tokenOfResidue = new Int32Array(batch.chainOfResidue.length).fill(-1);
  batch.residueOfToken.forEach((residue, token) => {
    if (residue >= 0 && tokenOfResidue[residue] === -1) tokenOfResidue[residue] = token;
  });
  const residuesOfChain = [];
  Array.from(batch.chainOfResidue).forEach((chain, residue) => (residuesOfChain[chain] ??= []).push(residue));
  templateSpecs.forEach((spec, k) => {
    const packed = spec.includes("&");
    if (packed && spec.includes("+")) throw new Error(`template slot ${k} joins parts with both "+" and "&"`);
    const parts = spec.split(packed ? "&" : "+").map((part) => {
      const atParts = part.split("@");
      if (atParts.length > 2) {
        throw new Error(`invalid --template "${part}": expected <file>:<chain>[@<query chain index>]`);
      }
      const [where, target = "0"] = atParts;
      const cut = where.lastIndexOf(":");
      if (cut <= 0) {
        throw new Error(`invalid --template "${part}": expected <file>:<chain>[@<query chain index>]`);
      }
      if (!/^\d+$/.test(target)) {
        throw new Error(`invalid --template "${part}": query chain index must be an integer >= 0`);
      }
      const path = where.slice(0, cut), chain = where.slice(cut + 1) || undefined, index = Number(target);
      if (chains.length === 0) {
        throw new Error(`invalid --template "${part}": job has no polymer chains`);
      }
      if (!Number.isSafeInteger(index) || index < 0 || index >= chains.length) {
        throw new Error(`invalid --template "${part}": query chain index ${target} out of range (0..${chains.length - 1})`);
      }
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
    const spanChains = parts.length > 1 && !packed && !args.includes("--no-span-chains");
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
  if (templateSpecs.length > 0) throw new Error("the job carries its templates; --template would replace them");
  for (const parts of jobTemplates) extraSlotParts.push(parts);
}
// (a job asking for a template SEARCH - the server dialect's useStructureTemplate - is refused: there is
// no search unless --search-templates asks for one)
if ((jobRequest?.templates ?? []).some((t) => t.kind !== "upload") && !args.includes("--search-templates")) {
  const search = jobRequest.templates.find((t) => t.kind !== "upload");
  throw new Error(`chain ${search.chain}: the job asks for a template search - run with --search-templates,`
    + " or give the structure with --template=<file>:<chain>@<query chain>");
}
// ...--search-templates: each protein chain's best four hits from the same MMseqs2 search, fetched
// from the server as the page fetches its one
if (args.includes("--search-templates")) {
  if (templateSpecs.length > 0 || extraSlotParts.length > 0) throw new Error("--search-templates and other templates both name the slots");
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
const searchChains = option("template-search-chains", "").split(",").filter(Boolean).map((raw) => {
  if (!/^\d+$/.test(raw)) {
    throw new Error(`invalid --template-search-chains entry "${raw}": expected an integer >= 0`);
  }
  const idx = Number(raw);
  if (!Number.isSafeInteger(idx) || idx < 0) {
    throw new Error(`invalid --template-search-chains entry "${raw}": expected an integer >= 0`);
  }
  return idx;
});
if (searchChains.length > 0) {
  if (searchedHits === null) throw new Error("--template-search-chains needs --search: the hits come from that search");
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
  const { templatePolicyFor } = await import(`${repo}/js/shared/af3/dialect.js`);
  const { mergeTemplateSlots, shareAtomisedTemplate } = await import(`${repo}/js/shared/af3/featurise/template-input.js`);
  const chains = sequence === "" ? [] : sequence.split(":");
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
      : (pass.aatype ?? new Int32Array(batch.tokens).fill(pass.emptyAatype ?? 0)));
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
const fd = openSync(`${out}/model.bin`, "w");
for (const [kind, , value] of entries) {
  if (kind !== "m") writeSync(fd, Buffer.from(value.buffer, value.byteOffset, value.byteLength));
}
closeSync(fd);
// the index last and atomically: `af3 --wait-input` starts before this script and waits for it
writeFileSync(`${out}/model.idx.tmp`, lines.join("\n") + "\n");
renameSync(`${out}/model.idx.tmp`, `${out}/model.idx`);
console.log(`${entries.length} entries, ${(offset * 4 / 1048576).toFixed(0)} MiB` + (batch ? `, tokens ${batch.tokens}` : " (weights only)"));
