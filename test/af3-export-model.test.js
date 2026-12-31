/**
 * Regression tests for tools/native-ref/af3/export-model.mjs:
 *  - ligand/SMILES-only inputs (--smiles, --job with no polymers) featurise instead of falling back to a dump,
 *    omit empty metadata arrays (chains, chainKinds), and reject polymer-only flags (--a3m, --paired-a3m, --modify, --template),
 *  - omitting --max-msa delegates batch.numMsa to dialect.msaDepth (e.g. 1280 for opendde, 16384 for boltz2)
 *    while invalid/empty --max-msa and empty --smiles/--ligands fail loudly,
 *  - --job constraints are forwarded to applyConstraints (emitted as float32 "t" before batch.ligandSpans for
 *    boltz2 and chai1 matching cuda/cpp/featurise/entries.h, and refused for unsupported families).
 */
import { strict as assert } from "node:assert";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";

const REPO = fileURLToPath(new URL("..", import.meta.url)).replace(/\/$/, "");
const SCRIPT = join(REPO, "tools/native-ref/af3/export-model.mjs");
const NODE_FLAGS = process.execArgv.filter((arg) => arg === "--js-float16array");

function parseIdx(idxPath) {
  const scalars = new Map();
  const tensors = new Map();
  const order = [];
  for (const line of readFileSync(idxPath, "utf8").split("\n")) {
    if (!line) continue;
    const [kind, name, a, b] = line.split(" ");
    order.push(name);
    if (kind === "m") scalars.set(name, Number(a));
    else if (kind === "t" || kind === "i") tensors.set(name, { kind, offset: Number(a), length: Number(b) });
  }
  return { scalars, tensors, order };
}

function readFloat32Tensor(outDir, tensor) {
  assert.equal(tensor.kind, "t", "expected float32 tensor kind 't'");
  const buf = readFileSync(join(outDir, "model.bin"));
  const byteOffset = tensor.offset * 4;
  return new Float32Array(buf.buffer, buf.byteOffset + byteOffset, tensor.length);
}

function runExport(args) {
  return execFileSync(process.execPath, [...NODE_FLAGS, SCRIPT, ...args], {
    cwd: REPO,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  });
}

describe("tools/native-ref/af3/export-model.mjs", () => {
  it("featurises --smiles-only inputs without falling back to the 6mrr oracle dump or emitting empty chains metadata", () => {
    const dir = mkdtempSync(join(tmpdir(), "lf-export-smiles-"));
    try {
      const outDir = join(dir, "out");
      runExport([outDir, "--no-weights", "--family=alphafold3", "--smiles=CCO"]);
      const { scalars, tensors } = parseIdx(join(outDir, "model.idx"));
      assert.equal(scalars.get("batch.tokens"), 3);
      assert.equal(scalars.get("batch.ligandSpans.0.from"), 0);
      assert.equal(scalars.get("batch.numMsa"), 1024);
      assert.equal(tensors.has("batch.chains"), false, "batch.chains must not be emitted on ligand-only input");
      assert.equal(tensors.has("batch.chainKinds"), false, "batch.chainKinds must not be emitted on ligand-only input");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("featurises ligand-only --job JSON inputs without polymer chains", () => {
    const dir = mkdtempSync(join(tmpdir(), "lf-export-ligjob-"));
    try {
      const jobPath = join(dir, "lig_only.json");
      writeFileSync(jobPath, JSON.stringify({
        name: "ethanol-only",
        modelSeeds: [1],
        sequences: [{ ligand: { id: "A", smiles: "CCO" } }],
      }));
      const outDir = join(dir, "out");
      runExport([outDir, "--no-weights", "--family=boltz2", `--job=${jobPath}`]);
      const { scalars, tensors } = parseIdx(join(outDir, "model.idx"));
      assert.equal(scalars.get("batch.tokens"), 3);
      assert.equal(scalars.get("batch.ligandSpans.0.from"), 0);
      assert.equal(scalars.get("batch.numMsa"), 16384);
      assert.equal(tensors.has("batch.chains"), false);
      assert.equal(tensors.has("batch.chainKinds"), false);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("rejects polymer-only CLI flags on ligand-only inputs and empty --smiles/--ligands lists", () => {
    const dir = mkdtempSync(join(tmpdir(), "lf-export-ligerr-"));
    try {
      const a3mPath = join(dir, "q.a3m");
      writeFileSync(a3mPath, ">q\nGWSTE\n");
      const outDir = join(dir, "out");

      const missingA3m = join(dir, "does-not-exist.a3m");
      assert.throws(
        () => runExport([outDir, "--no-weights", "--family=alphafold3", "--smiles=CCO", `--a3m=${a3mPath}`]),
        (err) => /--a3m\/--paired-a3m need a polymer chain/.test(err.stderr ?? err.message),
      );
      assert.throws(
        () => runExport([outDir, "--no-weights", "--family=alphafold3", "--smiles=CCO", `--a3m=${missingA3m}`]),
        (err) => /--a3m\/--paired-a3m need a polymer chain/.test(err.stderr ?? err.message),
      );
      assert.throws(
        () => runExport([outDir, "--no-weights", "--family=alphafold3", "--smiles=CCO", `--paired-a3m=${a3mPath}`]),
        (err) => /--a3m\/--paired-a3m need a polymer chain/.test(err.stderr ?? err.message),
      );
      assert.throws(
        () => runExport([outDir, "--no-weights", "--family=alphafold3", "--smiles=CCO", `--paired-a3m=${missingA3m}`]),
        (err) => /--a3m\/--paired-a3m need a polymer chain/.test(err.stderr ?? err.message),
      );
      assert.throws(
        () => runExport([outDir, "--no-weights", "--family=alphafold3", "--smiles=CCO", "--modify=SEP@1"]),
        (err) => /--modify needs a polymer chain/.test(err.stderr ?? err.message),
      );
      assert.throws(
        () => runExport([outDir, "--no-weights", "--family=alphafold3", "--smiles=CCO", "--kinds=dna"]),
        (err) => /--kinds needs a polymer chain/.test(err.stderr ?? err.message),
      );
      assert.throws(
        () => runExport([outDir, "--no-weights", "--family=alphafold3", "--smiles=CCO", "--template=missing.pdb:A"]),
        (err) => /--template needs a polymer query sequence/.test(err.stderr ?? err.message),
      );
      for (const emptyArgs of [
        ["--smiles="],
        ["--sequence=GWSTE", "--smiles="],
        ["--smiles=|||"],
      ]) {
        assert.throws(
          () => runExport([outDir, "--no-weights", "--family=alphafold3", ...emptyArgs]),
          (err) => /--smiles: empty SMILES list/.test(err.stderr ?? err.message),
          `expected ${emptyArgs.join(" ")} to throw`,
        );
      }
      for (const emptyArgs of [
        ["--ligands="],
        ["--sequence=GWSTE", "--ligands="],
        ["--ligands=,,,"],
      ]) {
        assert.throws(
          () => runExport([outDir, "--no-weights", "--family=alphafold3", ...emptyArgs]),
          (err) => /--ligands: empty ligand list/.test(err.stderr ?? err.message),
          `expected ${emptyArgs.join(" ")} to throw`,
        );
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("uses dialect.msaDepth when --max-msa is omitted, accepts decimal/scientific whole numbers, and rejects invalid --max-msa", () => {
    const dir = mkdtempSync(join(tmpdir(), "lf-export-msa-"));
    try {
      const outBoltz = join(dir, "boltz-default");
      runExport([outBoltz, "--no-weights", "--family=boltz2", "--sequence=GWSTE"]);
      assert.equal(parseIdx(join(outBoltz, "model.idx")).scalars.get("batch.numMsa"), 16384);

      const outOpenDde = join(dir, "opendde-default");
      runExport([outOpenDde, "--no-weights", "--family=opendde", "--sequence=GWSTE"]);
      assert.equal(parseIdx(join(outOpenDde, "model.idx")).scalars.get("batch.numMsa"), 1280);

      for (const [raw, expected] of [["64", 64], ["1e2", 100], [" 32 ", 32], ["64.0", 64]]) {
        const outOverride = join(dir, `override-${expected}-${raw.trim().replace(/[^a-zA-Z0-9]/g, "_")}`);
        runExport([outOverride, "--no-weights", "--family=boltz2", "--sequence=GWSTE", `--max-msa=${raw}`]);
        assert.equal(parseIdx(join(outOverride, "model.idx")).scalars.get("batch.numMsa"), expected);
      }

      for (const bad of ["", "   ", "0", "-5", "1.5", "abc", "0x10", "0X10", "0b10", "0o10", "\u00a04", "Infinity", "NaN", "2147483648"]) {
        assert.throws(
          () => runExport([join(dir, `bad-${bad.trim() || "empty"}`), "--no-weights", "--family=boltz2", "--sequence=GWSTE", `--max-msa=${bad}`]),
          (err) => /want a whole number >= 1/.test(err.stderr ?? err.message),
          `expected --max-msa=${bad} to throw`,
        );
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("emits float32 constraint tensors before batch.ligandSpans for boltz2 and chai1 and refuses unsupported models", () => {
    const dir = mkdtempSync(join(tmpdir(), "lf-export-constraints-"));
    try {
      const jobPath = join(dir, "constrained.json");
      writeFileSync(jobPath, JSON.stringify({
        name: "constrained",
        modelSeeds: [1],
        sequences: [
          { protein: { id: "A", sequence: "GWSTE" } },
          { protein: { id: "B", sequence: "LEKHR" } },
        ],
        constraints: [
          { contact: { token1: ["A", 1], token2: ["B", 2], maxDistance: 6.5 } },
          { pocket: { binder: "A", contacts: [["B", 4]], maxDistance: 9.25 } },
        ],
      }));

      // Boltz-2: contactConditioning & contactThreshold are float32 ("t") placed right before ligandSpans.
      const outBoltz = join(dir, "boltz");
      runExport([outBoltz, "--no-weights", "--family=boltz2", `--job=${jobPath}`]);
      const boltz = parseIdx(join(outBoltz, "model.idx"));
      const ccMeta = boltz.tensors.get("batch.contactConditioning");
      const ctMeta = boltz.tensors.get("batch.contactThreshold");
      assert.ok(ccMeta && ctMeta, "expected boltz2 contactConditioning and contactThreshold tensors");
      assert.equal(ccMeta.kind, "t", "contactConditioning must be exported as float32 ('t') for native CUDA/Metal");
      assert.equal(ctMeta.kind, "t", "contactThreshold must be exported as float32 ('t')");
      assert.equal(ccMeta.length, 100);
      assert.equal(ctMeta.length, 100);
      const boltzLigIdx = boltz.order.findIndex((n) => n === "batch.ligandSpans" || n.startsWith("batch.ligandSpans."));
      assert.ok(boltzLigIdx > 0, "expected batch.ligandSpans in model.idx");
      assert.equal(boltz.order.indexOf("batch.contactConditioning"), boltzLigIdx - 2);
      assert.equal(boltz.order.indexOf("batch.contactThreshold"), boltzLigIdx - 1);

      const cc = readFloat32Tensor(outBoltz, ccMeta);
      const ct = readFloat32Tensor(outBoltz, ctMeta);
      // Tokens: A[1..5] => 0..4, B[1..5] => 5..9.
      // Contact A:1 (0) <-> B:2 (6) => class 4 (CONTACT), threshold 6.5.
      assert.equal(cc[0 * 10 + 6], 4);
      assert.equal(cc[6 * 10 + 0], 4);
      assert.equal(ct[0 * 10 + 6], 6.5);
      assert.equal(ct[6 * 10 + 0], 6.5);
      // Pocket binder A (0..4), contact B:4 (8) => [binder, pocket]=3 (BINDER>POCKET), [pocket, binder]=2 (POCKET>BINDER), threshold 9.25.
      assert.equal(cc[2 * 10 + 8], 3);
      assert.equal(cc[8 * 10 + 2], 2);
      assert.equal(ct[2 * 10 + 8], 9.25);
      assert.equal(ct[8 * 10 + 2], 9.25);
      // Unconstrained pair => class 1 (UNSELECTED), threshold 0.
      assert.equal(cc[0 * 10 + 1], 1);
      assert.equal(ct[0 * 10 + 1], 0);

      // Chai-1: tokenDistanceRestraint & tokenPairPocketRestraint are float32 ("t") placed right before ligandSpans.
      const outChai = join(dir, "chai1");
      runExport([outChai, "--no-weights", "--family=chai1", `--job=${jobPath}`]);
      const chai = parseIdx(join(outChai, "model.idx"));
      const tdMeta = chai.tensors.get("batch.tokenDistanceRestraint");
      const tpMeta = chai.tensors.get("batch.tokenPairPocketRestraint");
      assert.ok(tdMeta && tpMeta, "expected chai1 restraint tensors");
      assert.equal(tdMeta.kind, "t");
      assert.equal(tpMeta.kind, "t");
      assert.equal(tdMeta.length, 100);
      assert.equal(tpMeta.length, 100);
      const chaiLigIdx = chai.order.findIndex((n) => n === "batch.ligandSpans" || n.startsWith("batch.ligandSpans."));
      assert.ok(chaiLigIdx > 0);
      assert.equal(chai.order.indexOf("batch.tokenDistanceRestraint"), chaiLigIdx - 2);
      assert.equal(chai.order.indexOf("batch.tokenPairPocketRestraint"), chaiLigIdx - 1);

      const td = readFloat32Tensor(outChai, tdMeta);
      const tp = readFloat32Tensor(outChai, tpMeta);
      // Chai-1 contact is directed: [token1=0, token2=6] = 6.5, reverse = -1.
      assert.equal(td[0 * 10 + 6], 6.5);
      assert.equal(td[6 * 10 + 0], -1);
      // Chai-1 pocket is [pocket=8, binder=0..4] = 9.25, reverse = -1.
      assert.equal(tp[8 * 10 + 2], 9.25);
      assert.equal(tp[2 * 10 + 8], -1);

      // Unsupported model (alphafold3) refuses job constraints with the model name.
      const outAf3 = join(dir, "af3");
      assert.throws(
        () => runExport([outAf3, "--no-weights", "--family=alphafold3", `--job=${jobPath}`]),
        (err) => /alphafold3 was not trained with pocket or contact conditioning/.test(err.stderr ?? err.message),
      );
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("validates CLI flags and conflicts up front before fetching CCDs, reading A3M/dump files, or searching", () => {
    const dir = mkdtempSync(join(tmpdir(), "lf-export-upfront-"));
    try {
      const fakeCcd = "NONEXISTENT_CCD_UPFRONT_CHECK";
      const missingBatch = join(dir, "missing-dump.json");
      const missingA3m = join(dir, "missing.a3m");
      const alignedJobPath = join(dir, "aligned-job.json");
      writeFileSync(alignedJobPath, JSON.stringify({
        name: "aligned",
        modelSeeds: [1],
        sequences: [{
          protein: {
            id: "A",
            sequence: "GWSTE",
            unpairedMsa: ">q\nGWSTE\n",
          },
        }],
      }));
      const cases = [
        // Ligand-only upfront checks (before fetching fakeCcd or hitting network)
        ["bad-max-msa", [`--ligands=${fakeCcd}`, "--max-msa=0"], /want a whole number >= 1/],
        ["modify-ligand-only", [`--ligands=${fakeCcd}`, "--modify=SEP@1"], /--modify needs a polymer chain/],
        ["modify-comma-only", [`--ligands=${fakeCcd}`, "--modify=,"], /--modify needs a polymer chain/],
        ["template-ligand-only", [`--ligands=${fakeCcd}`, "--template=missing.pdb:A"], /--template needs a polymer query sequence/],
        ["template-comma-only", [`--ligands=${fakeCcd}`, "--template=,"], /--template needs a polymer query sequence/],
        ["kinds-ligand-only", [`--ligands=${fakeCcd}`, "--kinds=protein"], /--kinds needs a polymer chain/],
        ["a3m-ligand-only", [`--ligands=${fakeCcd}`, `--a3m=${missingA3m}`], /--a3m\/--paired-a3m need a polymer chain/],
        ["search-ligand-only", ["--smiles=CCO", "--search"], /--search: no protein chain to search for/],
        ["search-templates-ligand-only", ["--smiles=CCO", "--search-templates"], /--search: no protein chain to search for/],
        ["search-chains-ligand-only", [`--ligands=${fakeCcd}`, "--template-search-chains=0"], /--template-search-chains needs --search/],
        ["empty-smiles-with-ccd", [`--ligands=${fakeCcd}`, "--smiles=|"], /--smiles: empty SMILES list/],
        ["empty-ligands-with-smiles", ["--ligands=,", "--smiles=CCO"], /--ligands: empty ligand list/],
        // Empty explicit input flags
        ["empty-sequence", ["--sequence="], /--sequence: empty sequence/],
        ["empty-sequence-colon", ["--sequence=:"], /--sequence: empty sequence/],
        ["empty-sequence-gap", ["--sequence=GWSTE::ACDEF"], /--sequence: empty sequence/],
        ["bare-valued-option", ["--sequence"], /--sequence: missing value/],
        ["valued-bool-flag", ["--sequence=GWSTE", "--search=1"], /--search takes no value/],
        ["bad-seed", ["--sequence=GWSTE", "--seed=abc"], /--seed=abc: want a finite number/],
        ["empty-seed", ["--sequence=GWSTE", "--seed="], /--seed=: want a finite number/],
        ["whitespace-seed", ["--sequence=GWSTE", "--seed=   "], /--seed=   : want a finite number/],
        ["infinity-seed", ["--sequence=GWSTE", "--seed=Infinity"], /--seed=Infinity: want a finite number/],
        ["binary-seed", ["--sequence=GWSTE", "--seed=0b10"], /--seed=0b10: want a finite number/],
        ["hex-seed", ["--sequence=GWSTE", "--seed=0x10"], /--seed=0x10: want a finite number/],
        ["hex-upper-seed", ["--sequence=GWSTE", "--seed=0X10"], /--seed=0X10: want a finite number/],
        ["octal-seed", ["--sequence=GWSTE", "--seed=0o10"], /--seed=0o10: want a finite number/],
        ["nbsp-seed", ["--sequence=GWSTE", "--seed=\u00a01"], /--seed=.*1: want a finite number/],
        ["empty-job", ["--job="], /--job: empty job path/],
        ["empty-batch", ["--batch="], /--batch: empty batch path/],
        ["empty-a3m-polymer", ["--sequence=GWSTE", "--a3m=,"], /--a3m: empty path list/],
        ["empty-paired-a3m-polymer", ["--sequence=GWSTE", "--paired-a3m=,"], /--paired-a3m: empty path list/],
        ["empty-kinds-polymer", ["--sequence=GWSTE", "--kinds=,"], /--kinds: empty chain kind list/],
        ["empty-modify-polymer", ["--sequence=GWSTE", "--modify=,"], /--modify: empty modification list/],
        ["empty-template-polymer", ["--sequence=GWSTE", "--template=,"], /--template: empty template list/],
        ["bad-modify-syntax", ["--sequence=GWSTE", `--ligands=${fakeCcd}`, "--modify=SEP"], /--modify=SEP names no residue: CODE@<position, from 1>\[@<chain number, from 0>\]/],
        ["bad-modify-position", ["--sequence=GWSTE", `--ligands=${fakeCcd}`, "--modify=SEP@9"], /--modify=SEP@9 names no residue: CODE@<position, from 1>\[@<chain number, from 0>\]/],
        ["bad-modify-chain", ["--sequence=GWSTE", `--ligands=${fakeCcd}`, "--modify=SEP@1@2"], /--modify=SEP@1@2 names no residue: CODE@<position, from 1>\[@<chain number, from 0>\]/],
        ["empty-search-chains", ["--sequence=GWSTE", "--template-search-chains=,"], /--template-search-chains: empty chain list/],
        ["bad-search-chains", ["--sequence=GWSTE", "--template-search-chains=abc"], /--template-search-chains=abc: invalid chain index/],
        ["search-chains-oob", ["--sequence=GWSTE", "--search", "--template-search-chains=2"], /--template-search-chains=2: chain 2 out of range/],
        ["search-chains-non-protein", ["--sequence=GWSTE:ACGT", "--kinds=protein,dna", "--search", "--template-search-chains=1"], /--template-search-chains=1: chain 1 is dna, not protein/],
        ["search-templates-with-search-chains", ["--sequence=GWSTE", "--search-templates", "--template-search-chains=0"], /--search-templates and other templates both name the slots/],
        ["four-templates-plus-search-chains", ["--sequence=GWSTE", "--template=a:A,b:A,c:A,d:A", "--search", "--template-search-chains=0"], /at most four template slots/],
        // --batch combined with explicit inputs
        ["batch-with-smiles", [`--batch=${missingBatch}`, "--smiles=CCO"], /--batch cannot be combined with/],
        ["batch-with-ligands", [`--batch=${missingBatch}`, `--ligands=${fakeCcd}`], /--batch cannot be combined with/],
        ["batch-with-sequence", [`--batch=${missingBatch}`, "--sequence=GWSTE"], /--batch cannot be combined with/],
        ["batch-with-job", [`--batch=${missingBatch}`, `--job=${alignedJobPath}`], /--batch cannot be combined with/],
        // Dump mode rejects featuriser/MSA/template flags up front before reading --batch
        ["dump-bad-max-msa", [`--batch=${missingBatch}`, "--max-msa=0"], /want a whole number >= 1/],
        ["dump-valid-max-msa", [`--batch=${missingBatch}`, "--max-msa=64"], /--max-msa needs an explicit input/],
        ["dump-template", [`--batch=${missingBatch}`, "--template=missing.pdb:A"], /--template needs a polymer query sequence/],
        ["dump-a3m", [`--batch=${missingBatch}`, `--a3m=${missingA3m}`], /--a3m\/--paired-a3m need a polymer chain/],
        ["dump-paired-a3m", [`--batch=${missingBatch}`, `--paired-a3m=${missingA3m}`], /--a3m\/--paired-a3m need a polymer chain/],
        ["dump-kinds", [`--batch=${missingBatch}`, "--kinds=protein"], /--kinds needs a polymer chain/],
        ["dump-modify", [`--batch=${missingBatch}`, "--modify=SEP@1"], /--modify needs a polymer chain/],
        ["dump-search", [`--batch=${missingBatch}`, "--search"], /--search: no protein chain to search for/],
        ["dump-search-templates", [`--batch=${missingBatch}`, "--search-templates"], /--search: no protein chain to search for/],
        ["dump-search-chains", [`--batch=${missingBatch}`, "--template-search-chains=0"], /--template-search-chains needs --search/],
        // Polymer input conflicts validated before reading A3M, fetching CCDs, or searching
        ["polymer-too-many-templates", ["--sequence=GWSTE", `--ligands=${fakeCcd}`, "--template=a:A,b:A,c:A,d:A,e:A"], /at most four template slots/],
        ["polymer-mixed-template-sep", ["--sequence=GWSTE", `--ligands=${fakeCcd}`, "--template=a:A+b:B&c:C"], /joins parts with both "\+" and "&"/],
        ["polymer-search-with-a3m", ["--sequence=GWSTE", `--a3m=${missingA3m}`, "--search"], /--search and an alignment both name the MSA/],
        ["polymer-search-templates-with-template", ["--sequence=GWSTE", "--template=a:A", "--search-templates"], /--search-templates and other templates both name the slots/],
        ["polymer-search-chains-no-search", ["--sequence=GWSTE", `--ligands=${fakeCcd}`, "--template-search-chains=0"], /--template-search-chains needs --search/],
        ["polymer-dna-search", ["--sequence=ACGT", "--kinds=dna", `--ligands=${fakeCcd}`, "--search"], /--search: no protein chain to search for/],
        ["job-with-kinds", [`--job=${alignedJobPath}`, "--kinds=protein"], /the job names its chain kinds; --kinds would replace them/],
        ["job-with-a3m-conflict", [`--job=${alignedJobPath}`, `--a3m=${missingA3m}`], /the job carries its alignments; --a3m would replace them/],
        ["job-with-search-conflict", [`--job=${alignedJobPath}`, "--search"], /--search and an alignment both name the MSA/],
        // v7 strict CLI validation: unknown/duplicate flags, empty segments, kinds/modify/template bounds, --seed in dump mode, --weights-only conflicts
        ["unknown-option", ["--sequence=GWSTE", "--bogus-flag=1"], /unknown option: --bogus-flag/],
        ["unknown-bool-flag", ["--sequence=GWSTE", "--bogus-flag"], /unknown option: --bogus-flag/],
        ["duplicate-option", ["--sequence=GWSTE", "--sequence=ACDEF"], /--sequence: specified more than once/],
        ["extra-positional", ["extra-dir", "--sequence=GWSTE"], /unexpected extra argument: extra-dir/],
        ["weights-only-and-no-weights", ["--weights-only"], /--weights-only and --no-weights cannot be combined/],
        ["empty-family", ["--sequence=GWSTE", "--family="], /--family: empty model family/],
        ["empty-bundle", ["--sequence=GWSTE", "--bundle="], /--bundle: empty bundle path/],
        ["empty-oracle-model", ["--sequence=GWSTE", "--oracle-model="], /--oracle-model: empty model name/],
        ["dump-valid-seed", [`--batch=${missingBatch}`, "--seed=1"], /--seed needs an explicit input/],
        ["kinds-leading-empty", ["--sequence=GWSTE:ACGT", "--kinds=,dna"], /--kinds takes protein, dna or rna, not ''/],
        ["kinds-trailing-empty", ["--sequence=GWSTE:ACGT", "--kinds=protein,"], /--kinds takes protein, dna or rna, not ''/],
        ["kinds-invalid-name", ["--sequence=GWSTE:ACGT", "--kinds=protein,lipid"], /--kinds takes protein, dna or rna, not 'lipid'/],
        ["kinds-too-many", ["--sequence=GWSTE", "--kinds=protein,dna"], /got 2 kinds for 1 polymer chain/],
        ["a3m-leading-empty", ["--sequence=GWSTE:ACDEF", `--a3m=,${missingA3m}`], /--a3m=.*: empty path entry/],
        ["a3m-trailing-empty", ["--sequence=GWSTE:ACDEF", `--a3m=${missingA3m},`], /--a3m=.*: empty path entry/],
        ["a3m-too-many", ["--sequence=GWSTE", `--a3m=${missingA3m},${missingA3m}`], /one MSA is required per protein chain/],
        ["a3m-dna-only", ["--sequence=ACGT", "--kinds=dna", `--a3m=${missingA3m}`], /one MSA is required per protein chain/],
        ["a3m-protein-dna-two", ["--sequence=GWSTE:ACGT", "--kinds=protein,dna", `--a3m=${missingA3m},${missingA3m}`], /one MSA is required per protein chain/],
        ["paired-a3m-empty-entry", ["--sequence=GWSTE:ACDEF", `--paired-a3m=,${missingA3m}`], /--paired-a3m=.*: empty path entry/],
        ["paired-a3m-dna-only", ["--sequence=ACGT", "--kinds=dna", `--paired-a3m=${missingA3m}`], /one MSA is required per protein chain/],
        ["ligands-empty-entry", ["--sequence=GWSTE", "--ligands=GOL,"], /--ligands=GOL,: empty ligand entry/],
        ["smiles-empty-entry", ["--sequence=GWSTE", "--smiles=CCO|"], /--smiles=CCO\|: empty SMILES entry/],
        ["modify-empty-entry", ["--sequence=GWSTE", "--modify=SEP@1,"], /--modify=SEP@1,: empty modification entry/],
        ["modify-duplicate-site", ["--sequence=GWSTE", `--ligands=${fakeCcd}`, "--modify=SEP@1,TPO@1"], /two modifications on residue 1 of chain 0/],
        ["modify-zero-pos", ["--sequence=GWSTE", "--modify=SEP@0"], /--modify=SEP@0 names no residue/],
        ["modify-oob-pos", ["--sequence=GWSTE", "--modify=SEP@6"], /--modify=SEP@6 names no residue/],
        ["modify-oob-chain", ["--sequence=GWSTE", "--modify=SEP@1@1"], /--modify=SEP@1@1 names no residue/],
        ["modify-binary-pos", ["--sequence=GWSTE", "--modify=SEP@0b10"], /--modify=SEP@0b10 names no residue/],
        ["modify-octal-pos", ["--sequence=GWSTE", "--modify=SEP@0o3"], /--modify=SEP@0o3 names no residue/],
        ["modify-inner-space-code", ["--sequence=GWSTE", "--modify=SEP @1"], /--modify=SEP @1 names no residue/],
        ["template-empty-slot", ["--sequence=GWSTE", "--template=a.pdb:A,"], /--template=a\.pdb:A,: empty template entry/],
        ["template-empty-part", ["--sequence=GWSTE", "--template=a.pdb:A+"], /--template=a\.pdb:A\+: empty template part/],
        ["template-missing-colon", ["--sequence=GWSTE", "--template=a.pdb"], /expected <path>:<chain>\[@<0-based query chain>\]/],
        ["template-windows-drive-no-chain", ["--sequence=GWSTE", "--template=C:\\dir\\a.pdb"], /expected <path>:<chain>\[@<0-based query chain>\]/],
        ["template-unix-dir-colon-no-chain", ["--sequence=GWSTE", "--template=dir:1/a.pdb"], /expected <path>:<chain>\[@<0-based query chain>\]/],
        ["template-empty-path", ["--sequence=GWSTE", "--template=:A@0"], /expected <path>:<chain>\[@<0-based query chain>\]/],
        ["template-dir-empty-basename", ["--sequence=GWSTE", "--template=dir/:A@0"], /expected <path>:<chain>\[@<0-based query chain>\]/],
        ["template-bad-chain-index", ["--sequence=GWSTE", "--template=a.pdb:A@abc"], /--template: "@abc" is not a chain number, from 0/],
        ["template-colon-in-target-bad", ["--sequence=GWSTE", "--template=a.pdb:A@bad:0"], /--template: "@bad:0" is not a chain number, from 0/],
        ["template-colon-in-target-num", ["--sequence=GWSTE", "--template=a.pdb:A@1:2"], /--template: "@1:2" is not a chain number, from 0/],
        ["template-double-at-target", ["--sequence=GWSTE", "--template=a.pdb:A@0@1"], /--template: "@0@1" is not a chain number, from 0/],
        ["template-binary-chain-index", ["--sequence=GWSTE", "--template=a.pdb:A@0b1"], /--template: "@0b1" is not a chain number, from 0/],
        ["template-octal-chain-index", ["--sequence=GWSTE", "--template=a.pdb:A@0o1"], /--template: "@0o1" is not a chain number, from 0/],
        ["template-nbsp-chain-index", ["--sequence=GWSTE", "--template=a.pdb:A@\u00a00"], /--template: "@.*0" is not a chain number, from 0/],
        ["template-index-int32-max", ["--sequence=GWSTE", "--template=a.pdb:A@2147483647"], /query chain 2147483647 out of range/],
        ["template-index-int32-overflow", ["--sequence=GWSTE", "--template=a.pdb:A@2147483648"], /--template: "@2147483648" is not a chain number, from 0/],
        ["template-chain-oob", ["--sequence=GWSTE", "--template=a.pdb:A@1"], /query chain 1 out of range/],
        ["template-non-protein-chain", ["--sequence=GWSTE:ACGT", "--kinds=protein,dna", "--template=a.pdb:A@1"], /Only a protein chain can take a template/],
        ["search-chains-empty-entry", ["--sequence=GWSTE:ACDEF", "--search", "--template-search-chains=0,"], /empty chain entry/],
        ["search-chains-duplicate", ["--sequence=GWSTE:ACDEF", "--search", "--template-search-chains=0,0"], /duplicate chain index 0/],
        ["search-chains-int32-max", ["--sequence=GWSTE", "--search", "--template-search-chains=2147483647"], /chain 2147483647 out of range/],
        ["search-chains-int32-overflow", ["--sequence=GWSTE", "--search", "--template-search-chains=2147483648"], /invalid chain index 2147483648/],
        // v8 strict CLI validation: single-dash unknown flags, duplicate bool flags, pure syntax before reading --job
        ["single-dash-unknown", ["--sequence=GWSTE", "-x"], /unknown option: -x/],
        ["single-dash-flag-value", ["--sequence=GWSTE", "-seq=GWSTE"], /unknown option: -seq/],
        ["duplicate-bool-flag", ["--sequence=GWSTE", "--search", "--search"], /--search: specified more than once/],
        ["job-not-opened-on-bad-template-syntax", [`--job=${join(dir, "missing-job.json")}`, "--template=a.pdb"], /expected <path>:<chain>\[@<0-based query chain>\]/],
        ["job-not-opened-on-bad-modify-syntax", [`--job=${join(dir, "missing-job.json")}`, "--modify=SEP"], /--modify=SEP names no residue/],
        ["job-not-opened-on-empty-a3m-entry", [`--job=${join(dir, "missing-job.json")}`, "--a3m=a.a3m,"], /--a3m=a\.a3m,: empty path entry/],
      ];
      for (const [label, extraArgs, expected] of cases) {
        const caseOut = join(dir, label);
        const baseFlags = label === "empty-family" ? ["--no-weights"] : ["--no-weights", "--family=boltz2"];
        assert.throws(
          () => runExport([caseOut, ...baseFlags, ...extraArgs]),
          (err) => expected.test(err.stderr ?? err.message),
          `expected ${label} to fail up front matching ${expected}`,
        );
        assert.equal(existsSync(caseOut), false, `${label} must not create output directory on CLI failure`);
      }

      // Pure CLI validation also runs before opening --bundle or creating out when --no-weights is not set.
      const missingBundle = join(dir, "nonexistent-manifest.json");
      for (const [label, extraArgs, expected] of [
        ["bundle-not-opened-on-weights-only-input", [`--bundle=${missingBundle}`, "--weights-only", "--sequence=GWSTE"], /--weights-only cannot be combined/],
        ["bundle-not-opened-on-weights-only-family", [`--bundle=${missingBundle}`, "--weights-only", "--family=boltz2"], /--weights-only cannot be combined/],
        ["bundle-not-opened-on-weights-only-oracle-model", [`--bundle=${missingBundle}`, "--weights-only", "--oracle-model=boltz2"], /--weights-only cannot be combined/],
        ["bundle-not-opened-on-weights-only-oracles", [`--bundle=${missingBundle}`, "--weights-only", "--oracles=trunk"], /--weights-only cannot be combined/],
        ["bundle-not-opened-on-bad-kinds", [`--bundle=${missingBundle}`, "--sequence=GWSTE", "--kinds=bogus"], /--kinds takes protein, dna or rna/],
        ["bundle-not-opened-on-unknown-flag", [`--bundle=${missingBundle}`, "--sequence=GWSTE", "--nope=1"], /unknown option: --nope/],
        ["bundle-not-opened-on-dup-weights-only", [`--bundle=${missingBundle}`, "--weights-only", "--weights-only"], /--weights-only: specified more than once/],
      ]) {
        const caseOut = join(dir, label);
        assert.throws(
          () => runExport([caseOut, ...extraArgs]),
          (err) => expected.test(err.stderr ?? err.message),
          `expected ${label} to fail before opening --bundle`,
        );
        assert.equal(existsSync(caseOut), false, `${label} must not create output directory`);
      }

      // Duplicate modification against a job's own modification is rejected up front.
      const modJobPath = join(dir, "mod-job.json");
      writeFileSync(modJobPath, JSON.stringify({
        name: "mod-job",
        modelSeeds: [1],
        sequences: [{
          protein: {
            id: "A",
            sequence: "GWSTE",
            modifications: [{ ptmType: "SEP", ptmPosition: 3 }],
          },
        }],
      }));
      const modDupOut = join(dir, "job-mod-dup");
      assert.throws(
        () => runExport([modDupOut, "--no-weights", "--family=boltz2", `--job=${modJobPath}`, `--ligands=${fakeCcd}`, "--modify=TPO@3"]),
        (err) => /two modifications on residue 3 of chain 0/.test(err.stderr ?? err.message),
      );
      assert.equal(existsSync(modDupOut), false);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("validates --a3m/--paired-a3m query length and sequence against protein chains", () => {
    const dir = mkdtempSync(join(tmpdir(), "lf-export-a3m-"));
    try {
      const goodA = join(dir, "a.a3m");
      const badLen = join(dir, "badlen.a3m");
      const badSeq = join(dir, "badseq.a3m");
      writeFileSync(goodA, ">query\nGWSTE\n>hit\nGWSTD\n");
      writeFileSync(badLen, ">query\nGWST\n>hit\nGWSD\n");
      writeFileSync(badSeq, ">query\nACDEF\n>hit\nACDEG\n");

      assert.throws(
        () => runExport([join(dir, "out-len"), "--no-weights", "--family=alphafold3", "--sequence=GWSTE", `--a3m=${badLen}`]),
        (err) => /MSA query has wrong aligned length/.test(err.stderr ?? err.message),
      );
      assert.throws(
        () => runExport([join(dir, "out-seq"), "--no-weights", "--family=alphafold3", "--sequence=GWSTE", `--a3m=${badSeq}`]),
        (err) => /MSA query is not its sequence/.test(err.stderr ?? err.message),
      );
      assert.throws(
        () => runExport([join(dir, "out-perchain-seq"), "--no-weights", "--family=alphafold3", "--sequence=GWSTE:GWSTE", `--a3m=${goodA},${badSeq}`]),
        (err) => /MSA query is not its sequence/.test(err.stderr ?? err.message),
      );

      const goodOut = join(dir, "out-good");
      runExport([goodOut, "--no-weights", "--family=alphafold3", "--sequence=GWSTE", `--a3m=${goodA}`]);
      const { scalars } = parseIdx(join(goodOut, "model.idx"));
      assert.equal(scalars.get("batch.tokens"), 5);

      // Lowercase --sequence with CRLF A3M and finite negative/float --seed exports cleanly.
      const crlfA = join(dir, "crlf.a3m");
      writeFileSync(crlfA, ">query\r\nGWSTE\r\n>hit\r\nGWSTD\r\n");
      const lowerOut = join(dir, "out-lower");
      runExport([lowerOut, "--no-weights", "--family=alphafold3", "--sequence=gwste", `--a3m=${crlfA}`, "--seed=-1"]);
      assert.equal(parseIdx(join(lowerOut, "model.idx")).scalars.get("batch.tokens"), 5);
      const floatSeedOut = join(dir, "out-float-seed");
      runExport([floatSeedOut, "--no-weights", "--family=alphafold3", "--sequence=GWSTE", "--seed=1.5"]);
      assert.equal(parseIdx(join(floatSeedOut, "model.idx")).scalars.get("batch.tokens"), 5);

      // Saved-search A3M (<out>.a3m with \n>query_unpaired\n, including CRLF) splits into paired + unpaired blocks.
      const savedSearch = join(dir, "saved-search.a3m");
      writeFileSync(
        savedSearch,
        ">query\r\nGWSTEACDEF\r\n>p1\r\nGWSTDACDEG\r\n>query_unpaired\r\nGWSTEACDEF\r\n>u1\r\nGWSTD-----\r\n>u2\r\n-----ACDEG\r\n",
      );
      const savedOut = join(dir, "out-saved");
      runExport([savedOut, "--no-weights", "--family=alphafold3", "--sequence=GWSTE:ACDEF", `--a3m=${savedSearch}`]);
      assert.equal(parseIdx(join(savedOut, "model.idx")).scalars.get("batch.tokens"), 10);

      // Saved-search A3M with wrong query in the unpaired or paired half is rejected after splitting.
      const badSavedSearch = join(dir, "bad-saved-search.a3m");
      writeFileSync(
        badSavedSearch,
        ">query\nGWSTEACDEF\n>p1\nGWSTDACDEG\n>query_unpaired\nGWSTEZZZZZ\n>u1\nGWSTD-----\n",
      );
      assert.throws(
        () => runExport([join(dir, "out-bad-saved"), "--no-weights", "--family=alphafold3", "--sequence=GWSTE:ACDEF", `--a3m=${badSavedSearch}`]),
        (err) => /MSA query is not its sequence/.test(err.stderr ?? err.message),
      );
      const badSavedPaired = join(dir, "bad-saved-paired.a3m");
      writeFileSync(badSavedPaired, ">query\nGWSTE\n>query_unpaired\nGWSTEACDEF\n");
      assert.throws(
        () => runExport([join(dir, "out-bad-saved-p"), "--no-weights", "--family=alphafold3", "--sequence=GWSTE:ACDEF", `--a3m=${badSavedPaired}`]),
        (err) => /MSA query has wrong aligned length/.test(err.stderr ?? err.message),
      );

      // Empty/whitespace-only single A3M block is treated as absent, matching native af3_export.h / msa.h.
      const goodSingleA3m = join(dir, "good-single.a3m");
      const emptyA3m = join(dir, "empty.a3m");
      const savedEmptyPaired = join(dir, "saved-empty-paired.a3m");
      writeFileSync(goodSingleA3m, ">q\nGWSTE\n>h1\nGWSTD\n");
      writeFileSync(emptyA3m, "\n  \n");
      writeFileSync(savedEmptyPaired, "\n>query_unpaired\nGWSTEACDEF\n>u1\nGWSTDACDEG\n");
      const outEmptyPaired = join(dir, "out-empty-paired");
      runExport([outEmptyPaired, "--no-weights", "--family=alphafold3", "--sequence=GWSTE", `--a3m=${goodSingleA3m}`, `--paired-a3m=${emptyA3m}`]);
      assert.equal(parseIdx(join(outEmptyPaired, "model.idx")).scalars.get("batch.tokens"), 5);
      const outSavedEmptyPaired = join(dir, "out-saved-empty-paired");
      runExport([outSavedEmptyPaired, "--no-weights", "--family=alphafold3", "--sequence=GWSTE:ACDEF", `--a3m=${savedEmptyPaired}`]);
      assert.equal(parseIdx(join(outSavedEmptyPaired, "model.idx")).scalars.get("batch.tokens"), 10);

      // ColabFold complex A3M: matches native af3_export.h:831 parity (multi-chain width mismatch refused on single chain,
      // single-chain homodimer header accepted when query matches monomer, two-chain complex split and accepted).
      const complexA3m = join(dir, "complex.a3m");
      writeFileSync(
        complexA3m,
        "#5,5\t1,1\r\n>101\t102\r\nGWSTEACDEF\r\n>p1\t102\r\nGWSTDACDEG\r\n>101\r\nGWSTE-----\r\n>u1\r\nGWSTG-----\r\n>102\r\n-----ACDEF\r\n>u2\r\n-----ACDEA\r\n",
      );
      assert.throws(
        () => runExport([join(dir, "out-complex-single"), "--no-weights", "--family=alphafold3", "--sequence=GWSTE", `--a3m=${complexA3m}`]),
        (err) => /MSA query has wrong aligned length/.test(err.stderr ?? err.message),
      );
      const homodimerComplexA3m = join(dir, "homodimer.a3m");
      writeFileSync(homodimerComplexA3m, "#5\t2\n>101\nGWSTE\n>h1\nGWSTD\n");
      const outHomoSingle = join(dir, "out-homo-single");
      runExport([outHomoSingle, "--no-weights", "--family=alphafold3", "--sequence=GWSTE", `--a3m=${homodimerComplexA3m}`]);
      assert.equal(parseIdx(join(outHomoSingle, "model.idx")).scalars.get("batch.tokens"), 5);
      const complexOut = join(dir, "out-complex");
      runExport([complexOut, "--no-weights", "--family=alphafold3", "--sequence=gwste:acdef", `--a3m=${complexA3m}`]);
      assert.equal(parseIdx(join(complexOut, "model.idx")).scalars.get("batch.tokens"), 10);

      // Undersized ColabFold complex A3M (2-chain A3M given to 3 protein chains) throws MSA aligned length error, not TypeError.
      assert.throws(
        () => runExport([join(dir, "out-complex-undersized"), "--no-weights", "--family=alphafold3", "--sequence=GWSTE:ACDEF:MNPQR", `--a3m=${complexA3m}`]),
        (err) => /MSA query has wrong aligned length/.test(err.stderr ?? err.message) && !/TypeError/.test(err.stderr ?? err.message),
      );

      // Split ColabFold complex A3M validates query with AF3_MSA_CODES (O -> X fallback), matching native af3_export.h + msa.h.
      const complexCodeOfA3m = join(dir, "complex-codeof.a3m");
      writeFileSync(
        complexCodeOfA3m,
        "#5,5\t1,1\n>101\t102\nGWXTEACDEF\n>p1\t102\nGWSTDACDEG\n>101\nGWXTE-----\n>102\n-----ACDEF\n",
      );
      const outComplexCodeOf = join(dir, "out-complex-codeof");
      runExport([outComplexCodeOf, "--no-weights", "--family=alphafold3", "--sequence=GWOTE:ACDEF", `--a3m=${complexCodeOfA3m}`]);
      assert.equal(parseIdx(join(outComplexCodeOf, "model.idx")).scalars.get("batch.tokens"), 10);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("exports valid --template specs including paths with '@' in directory names", () => {
    const dir = mkdtempSync(join(tmpdir(), "lf-export-tmpl-"));
    try {
      const tmplDir = join(dir, "user@host");
      const outDir = join(dir, "out");
      const pdbPath = join(tmplDir, "mini.pdb");
      mkdirSync(tmplDir, { recursive: true });
      writeFileSync(pdbPath, [
        "ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00 20.00           N",
        "ATOM      2  CA  GLY A   1       1.458   0.000   0.000  1.00 20.00           C",
        "ATOM      3  C   GLY A   1       2.009   1.420   0.000  1.00 20.00           C",
        "ATOM      4  O   GLY A   1       1.251   2.390   0.000  1.00 20.00           O",
        "ATOM      5  N   TRP A   2       3.320   1.550   0.000  1.00 20.00           N",
        "ATOM      6  CA  TRP A   2       3.950   2.860   0.000  1.00 20.00           C",
        "ATOM      7  C   TRP A   2       5.460   2.750   0.000  1.00 20.00           C",
        "ATOM      8  O   TRP A   2       6.050   1.670   0.000  1.00 20.00           O",
        "ATOM      9  CB  TRP A   2       3.500   3.700   1.200  1.00 20.00           C",
        "ATOM     10  N   SER A   3       6.080   3.920   0.000  1.00 20.00           N",
        "ATOM     11  CA  SER A   3       7.530   4.020   0.000  1.00 20.00           C",
        "ATOM     12  C   SER A   3       8.100   5.430   0.000  1.00 20.00           C",
        "ATOM     13  O   SER A   3       7.350   6.400   0.000  1.00 20.00           O",
        "ATOM     14  CB  SER A   3       8.100   3.100   1.100  1.00 20.00           C",
        "ATOM     15  N   THR A   4       9.420   5.550   0.000  1.00 20.00           N",
        "ATOM     16  CA  THR A   4      10.050   6.860   0.000  1.00 20.00           C",
        "ATOM     17  C   THR A   4      11.560   6.750   0.000  1.00 20.00           C",
        "ATOM     18  O   THR A   4      12.150   5.670   0.000  1.00 20.00           O",
        "ATOM     19  CB  THR A   4       9.600   7.700   1.200  1.00 20.00           C",
        "ATOM     20  N   GLU A   5      12.180   7.920   0.000  1.00 20.00           N",
        "ATOM     21  CA  GLU A   5      13.630   8.020   0.000  1.00 20.00           C",
        "ATOM     22  C   GLU A   5      14.200   9.430   0.000  1.00 20.00           C",
        "ATOM     23  O   GLU A   5      13.450  10.400   0.000  1.00 20.00           O",
        "ATOM     24  CB  GLU A   5      14.200   7.100   1.100  1.00 20.00           C",
        "END",
      ].join("\n") + "\n");
      runExport([outDir, "--no-weights", "--family=alphafold3", "--sequence=GWSTE", `--template=${pdbPath}:A@0`]);
      const { scalars, tensors } = parseIdx(join(outDir, "model.idx"));
      assert.equal(scalars.get("batch.tokens"), 5);
      assert.ok(tensors.has("template.0.distogramBin"), "expected real template slot 0 distogramBin");
      assert.equal(scalars.get("template.0.repeat"), 1);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("validates inline --job alignments before merging and allows userCCD / crosslinker codes in --modify", () => {
    const dir = mkdtempSync(join(tmpdir(), "lf-export-v10-"));
    try {
      // Inline --job alignment with wrong query length is rejected (msa.h:100-105 validateA3mQuery).
      const badLenJob = join(dir, "bad-len-job.json");
      writeFileSync(badLenJob, JSON.stringify({
        name: "bad-len",
        modelSeeds: [1],
        sequences: [{ protein: { id: "A", sequence: "GWSTE", unpairedMsa: ">q\nGWST\n" } }],
      }));
      assert.throws(
        () => runExport([join(dir, "out-bad-len"), "--no-weights", "--family=alphafold3", `--job=${badLenJob}`]),
        (err) => /MSA query is not its sequence/.test(err.stderr ?? err.message),
      );

      // Inline --job alignment with wrong query sequence (paired or unpaired) is rejected.
      const badSeqJob = join(dir, "bad-seq-job.json");
      writeFileSync(badSeqJob, JSON.stringify({
        name: "bad-seq",
        modelSeeds: [1],
        sequences: [{ protein: { id: "A", sequence: "GWSTE", pairedMsa: ">q\nACDEF\n" } }],
      }));
      assert.throws(
        () => runExport([join(dir, "out-bad-seq"), "--no-weights", "--family=alphafold3", `--job=${badSeqJob}`]),
        (err) => /MSA query is not its sequence/.test(err.stderr ?? err.message),
      );

      // Inline --job RNA alignment with valid U/A/G/C query exports cleanly, while mismatched RNA query is refused.
      const goodRnaJob = join(dir, "good-rna-job.json");
      writeFileSync(goodRnaJob, JSON.stringify({
        name: "good-rna",
        modelSeeds: [1],
        sequences: [{ rna: { id: "A", sequence: "ACGU", unpairedMsa: ">q\nACGU\n>h1\nACGA\n" } }],
      }));
      const outGoodRna = join(dir, "out-good-rna");
      runExport([outGoodRna, "--no-weights", "--family=alphafold3", `--job=${goodRnaJob}`]);
      assert.equal(parseIdx(join(outGoodRna, "model.idx")).scalars.get("batch.tokens"), 4);

      const badRnaJob = join(dir, "bad-rna-job.json");
      writeFileSync(badRnaJob, JSON.stringify({
        name: "bad-rna",
        modelSeeds: [1],
        sequences: [{ rna: { id: "A", sequence: "ACGU", unpairedMsa: ">q\nGGGG\n" } }],
      }));
      assert.throws(
        () => runExport([join(dir, "out-bad-rna"), "--no-weights", "--family=alphafold3", `--job=${badRnaJob}`]),
        (err) => /MSA query is not its sequence/.test(err.stderr ?? err.message),
      );

      // Exact normalized query check matches native msa.h validateA3mQuery: RNA N vs T is refused
      // (AF3 JSON only allows unpairedMsa on protein and rna entries).
      const rnaUnknownSwapJob = join(dir, "rna-unknown-swap.json");
      writeFileSync(rnaUnknownSwapJob, JSON.stringify({
        name: "rna-n-vs-t",
        modelSeeds: [1],
        sequences: [{ rna: { id: "A", sequence: "ACGN", unpairedMsa: ">q\nACGT\n" } }],
      }));
      assert.throws(
        () => runExport([join(dir, "out-rna-n-vs-t"), "--no-weights", "--family=alphafold3", `--job=${rnaUnknownSwapJob}`]),
        (err) => /MSA query is not its sequence/.test(err.stderr ?? err.message),
      );

      // --modify accepts a >5-char custom CCD code defined in the job's userCCD and a built-in crosslinker code (XL-DSS).
      const customUserCcd = [
        "data_MY_PTM_1",
        "_chem_comp.id MY_PTM_1",
        "_chem_comp.type 'L-peptide linking'",
        "loop_",
        "_chem_comp_atom.comp_id",
        "_chem_comp_atom.atom_id",
        "_chem_comp_atom.type_symbol",
        "_chem_comp_atom.charge",
        "_chem_comp_atom.pdbx_aromatic_flag",
        "_chem_comp_atom.pdbx_leaving_atom_flag",
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal",
        "_chem_comp_atom.pdbx_model_Cartn_y_ideal",
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal",
        "MY_PTM_1 N N 0 N N -1.458 0.000 0.000",
        "MY_PTM_1 CA C 0 N N 0.000 0.000 0.000",
        "MY_PTM_1 C C 0 N N 0.551 1.420 0.000",
        "MY_PTM_1 O O 0 N N -0.207 2.390 0.000",
        "MY_PTM_1 CB C 0 N N 0.500 -0.700 1.200",
        "loop_",
        "_chem_comp_bond.comp_id",
        "_chem_comp_bond.atom_id_1",
        "_chem_comp_bond.atom_id_2",
        "_chem_comp_bond.value_order",
        "_chem_comp_bond.pdbx_aromatic_flag",
        "MY_PTM_1 N CA SING N",
        "MY_PTM_1 CA C SING N",
        "MY_PTM_1 C O DOUB N",
        "MY_PTM_1 CA CB SING N",
      ].join("\n") + "\n";
      const customModJob = join(dir, "custom-mod-job.json");
      writeFileSync(customModJob, JSON.stringify({
        name: "custom-mod",
        modelSeeds: [1],
        userCCD: customUserCcd,
        sequences: [{ protein: { id: "A", sequence: "GWSTE" } }],
      }));
      const outCustomMod = join(dir, "out-custom-mod");
      runExport([outCustomMod, "--no-weights", "--family=alphafold3", `--job=${customModJob}`, "--modify=MY_PTM_1@3"]);
      assert.equal(parseIdx(join(outCustomMod, "model.idx")).scalars.get("batch.tokens"), 9);

      // Crosslinker bridge code (>5 chars, contains '-') is also accepted by --modify and lowercase --ligands=xl-dss.
      const outXlMod = join(dir, "out-xl-mod");
      runExport([outXlMod, "--no-weights", "--family=alphafold3", "--sequence=GWSTE", "--modify=XL-DSS@3"]);
      assert.ok(parseIdx(join(outXlMod, "model.idx")).scalars.get("batch.tokens") > 5);

      const outXlLig = join(dir, "out-xl-lig");
      runExport([outXlLig, "--no-weights", "--family=alphafold3", "--sequence=GWSTE", "--ligands=xl-dss"]);
      assert.ok(parseIdx(join(outXlLig, "model.idx")).scalars.get("batch.tokens") > 5);

      // userCCD redefining a COMMON_MODIFICATIONS code bypasses the built-in parent residue check.
      const sepOverrideJob = join(dir, "sep-override-job.json");
      writeFileSync(sepOverrideJob, JSON.stringify({
        name: "sep-override",
        modelSeeds: [1],
        userCCD: customUserCcd.replaceAll("MY_PTM_1", "SEP"),
        sequences: [{ protein: { id: "A", sequence: "GWSTE" } }],
      }));
      const outSepOverride = join(dir, "out-sep-override");
      runExport([outSepOverride, "--no-weights", "--family=alphafold3", `--job=${sepOverrideJob}`, "--modify=SEP@4"]);
      assert.equal(parseIdx(join(outSepOverride, "model.idx")).scalars.get("batch.tokens"), 9);

      // v12/v13 native parity: --job modelSeeds rejects JS 0b/0o string literals and Unicode whitespace
      // (job.h:45-61 jsToNumber) while accepting hex/decimal strings; --modify/--template follow jsnum.h:131-159
      // jsNumberOf (accepting 0x hex, rejecting 0b/0o); --max-msa/--seed follow jsParseFloat (rejecting 0x/0b/0o
      // and Unicode whitespace); --sequence preserves inner whitespace around ':' (af3_export.h:652);
      // multi-chain per-chain --a3m rejects wrong length with "MSA query is not its sequence" (msa.h:100-105);
      // single-block --a3m maps unknown letters via AF3_MSA_CODES.X fallback (msa.h:481-502).
      for (const badSeed of ["0b10", "0o10", "\u00a01", [1, 2], -1, 1.5]) {
        const badSeedJob = join(dir, `bad-seed-${String(badSeed).replace(/[^a-z0-9]/gi, "_")}.json`);
        writeFileSync(badSeedJob, JSON.stringify({
          name: "bad-seed",
          modelSeeds: [1, badSeed],
          sequences: [{ protein: { id: "A", sequence: "GWSTE" } }],
        }));
        assert.throws(
          () => runExport([join(dir, `out-bad-seed-${String(badSeed).replace(/[^a-z0-9]/gi, "_")}`), "--no-weights", "--family=alphafold3", `--job=${badSeedJob}`]),
          (err) => /modelSeeds: .* is not a seed/.test(err.stderr ?? err.message),
          `expected modelSeeds [${badSeed}] to be rejected`,
        );
      }

      const hexSeedJob = join(dir, "hex-seed-job.json");
      writeFileSync(hexSeedJob, JSON.stringify({
        name: "hex-seed",
        modelSeeds: [["+0x20"], "0x10", "0x1p4", "+0x1.8p2", "0x10.", "0x.8p1"],
        sequences: [{ protein: { id: "A", sequence: "GWSTE" } }],
      }));
      const outHexSeed = join(dir, "out-hex-seed");
      runExport([outHexSeed, "--no-weights", "--family=alphafold3", `--job=${hexSeedJob}`]);
      const hexIdx = parseIdx(join(outHexSeed, "model.idx"));
      assert.equal(hexIdx.scalars.get("job.seed"), 32);
      assert.equal(hexIdx.scalars.get("job.seeds.count"), 6);
      assert.equal(hexIdx.scalars.get("job.seeds.0"), 32);
      assert.equal(hexIdx.scalars.get("job.seeds.1"), 16);
      assert.equal(hexIdx.scalars.get("job.seeds.2"), 16);
      assert.equal(hexIdx.scalars.get("job.seeds.3"), 6);
      assert.equal(hexIdx.scalars.get("job.seeds.4"), 16);
      assert.equal(hexIdx.scalars.get("job.seeds.5"), 1);

      // Fractional C99 hex-float seed at index 0 is rejected (af3_export.h:711).
      const fracHexSeedJob = join(dir, "frac-hex-seed-job.json");
      writeFileSync(fracHexSeedJob, JSON.stringify({
        name: "frac-hex-seed",
        modelSeeds: ["0x1.8p0"],
        sequences: [{ protein: { id: "A", sequence: "GWSTE" } }],
      }));
      assert.throws(
        () => runExport([join(dir, "out-frac-hex-seed"), "--no-weights", "--family=alphafold3", `--job=${fracHexSeedJob}`]),
        (err) => /modelSeeds: 1\.5 is not a seed/.test(err.stderr ?? err.message),
      );

      // --template targets containing '/' after '@' with no basename ':' are rejected up front,
      // directories containing both ':' and '@' (e.g. dir:1@foo/a.cif:A) are parsed cleanly,
      // and trailing Unicode whitespace (NBSP) is not silently stripped on --template, --modify, or --kinds.
      for (const [label, flagArg, pat] of [
        ["template-slash-in-target", "--template=dir/a.pdb:A@1/2", /--template: "@1\/2" is not a chain number, from 0/],
        ["template-trailing-at", "--template=a.pdb:A@", /--template: "@" is not a chain number, from 0/],
        ["template-trailing-at-space", "--template=a.pdb:A@   ", /--template: "@" is not a chain number, from 0/],
        ["template-trailing-nbsp", "--template=a.pdb:A@0\u00a0", /--template: "@0.*" is not a chain number, from 0/],
        ["modify-trailing-at", "--modify=SEP@1@", /--modify=SEP@1@ names no residue/],
        ["modify-trailing-at-space", "--modify=SEP@1@  ", /--modify=SEP@1@ names no residue/],
        ["modify-trailing-nbsp", "--modify=SEP@1\u00a0", /--modify=SEP@1.* names no residue/],
        ["kinds-nbsp", "--kinds=\u00a0protein", /--kinds takes protein, dna or rna/],
      ]) {
        assert.throws(
          () => runExport([join(dir, `out-${label}`), "--no-weights", "--family=alphafold3", "--sequence=GWSTE", flagArg]),
          (err) => pat.test(err.stderr ?? err.message),
          `expected ${label} (${flagArg}) to throw`,
        );
      }

      // Directory names containing both ':' and '@' do not hijack basename '@<queryChain>' parsing.
      const weirdDir = join(dir, "dir:1@foo");
      mkdirSync(weirdDir, { recursive: true });
      const weirdTpl = join(weirdDir, "tpl.pdb");
      writeFileSync(weirdTpl, [
        "ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00 20.00           N",
        "ATOM      2  CA  GLY A   1       1.458   0.000   0.000  1.00 20.00           C",
        "ATOM      3  C   GLY A   1       2.009   1.420   0.000  1.00 20.00           C",
        "ATOM      4  O   GLY A   1       1.251   2.390   0.000  1.00 20.00           O",
        "END",
      ].join("\n") + "\n");
      const outWeirdTpl = join(dir, "out-weird-dir-tpl");
      runExport([outWeirdTpl, "--no-weights", "--family=alphafold3", "--sequence=GWSTE", `--template=${weirdTpl}:A@0`]);
      assert.equal(parseIdx(join(outWeirdTpl, "model.idx")).scalars.get("batch.tokens"), 5);
      const outWeirdTplImplicit = join(dir, "out-weird-dir-tpl-implicit");
      runExport([outWeirdTplImplicit, "--no-weights", "--family=alphafold3", "--sequence=GWSTE", `--template=${weirdTpl}:A`]);
      assert.equal(parseIdx(join(outWeirdTplImplicit, "model.idx")).scalars.get("batch.tokens"), 5);

      // Non-array protein templates in --job are preserved for jobFromJson to reject (not silently stripped by liftJobTemplates).
      for (const [label, badTemplates] of [
        ["object-templates", { mmcif: "data_x" }],
        ["string-templates", "not-a-list"],
        ["number-templates", 42],
      ]) {
        const badTplJob = join(dir, `${label}.json`);
        writeFileSync(badTplJob, JSON.stringify({
          name: label,
          modelSeeds: [1],
          sequences: [{ protein: { id: "A", sequence: "GWSTE", templates: badTemplates } }],
        }));
        assert.throws(
          () => runExport([join(dir, `out-${label}`), "--no-weights", "--family=alphafold3", `--job=${badTplJob}`]),
          (err) => /templates is not a list/.test(err.stderr ?? err.message),
          `expected ${label} to be refused by jobFromJson`,
        );
      }

      // Exact IEEE-754 single rounding in parseHexFloat:
      // 0x1p-1075 ties to even (0 -> valid seed 0), while 0x1.000000000000000000001p-1075 rounds up to 2^-1074 (non-integer -> rejected).
      const subnormalTieJob = join(dir, "subnormal-tie-seed.json");
      writeFileSync(subnormalTieJob, JSON.stringify({
        name: "subnormal-tie",
        modelSeeds: ["0x1p-1075", "0x1.00000000000008p52", "0x1.00000000000008000000000000001p52"],
        sequences: [{ protein: { id: "A", sequence: "GWSTE" } }],
      }));
      const outSubnormalTie = join(dir, "out-subnormal-tie");
      runExport([outSubnormalTie, "--no-weights", "--family=alphafold3", `--job=${subnormalTieJob}`]);
      const tieIdx = parseIdx(join(outSubnormalTie, "model.idx"));
      assert.equal(tieIdx.scalars.get("job.seeds.0"), 0);
      assert.equal(tieIdx.scalars.get("job.seeds.1"), 4503599627370496);
      assert.equal(tieIdx.scalars.get("job.seeds.2"), 4503599627370497);

      const subnormalStickyJob = join(dir, "subnormal-sticky-seed.json");
      writeFileSync(subnormalStickyJob, JSON.stringify({
        name: "subnormal-sticky",
        modelSeeds: [1, "0x1.000000000000000000001p-1075"],
        sequences: [{ protein: { id: "A", sequence: "GWSTE" } }],
      }));
      assert.throws(
        () => runExport([join(dir, "out-subnormal-sticky"), "--no-weights", "--family=alphafold3", `--job=${subnormalStickyJob}`]),
        (err) => /modelSeeds: .* is not a seed/.test(err.stderr ?? err.message),
      );

      // Malformed job sequences (non-array, null entry, or null body) are refused cleanly by jobFromJson rather than TypeError in liftJobTemplates.
      for (const [label, badSequences] of [
        ["non-array-seq", 123],
        ["null-entry-seq", [null]],
        ["null-body-seq", [{ protein: null }]],
      ]) {
        const badJob = join(dir, `${label}.json`);
        writeFileSync(badJob, JSON.stringify({ name: label, modelSeeds: [1], sequences: badSequences }));
        assert.throws(
          () => runExport([join(dir, `out-${label}`), "--no-weights", "--family=alphafold3", `--job=${badJob}`]),
          (err) => !/TypeError:/.test(err.stderr ?? err.message),
          `expected ${label} to fail with clean job refusal, not TypeError`,
        );
      }

      // --max-msa follows jsParseFloat parity: rejects hex 0x10 / 0X10 as well as 0b/0o.
      for (const badMsa of ["0x10", "0X10", "0b100", "0o10"]) {
        assert.throws(
          () => runExport([join(dir, `out-bad-msa-${badMsa}`), "--no-weights", "--family=alphafold3", "--sequence=GWSTE", `--max-msa=${badMsa}`]),
          (err) => /want a whole number >= 1/.test(err.stderr ?? err.message),
        );
      }

      // --sequence trims outer whitespace only (af3_export.h:652): inner whitespace around ':' is rejected as invalid sequence or kept verbatim (not silently stripped into two clean chains).
      assert.throws(
        () => runExport([join(dir, "out-empty-chain"), "--no-weights", "--family=alphafold3", "--sequence=GWSTE::ACDEF"]),
        (err) => /--sequence: empty sequence/.test(err.stderr ?? err.message),
      );

      // Per-chain multi-file --a3m rejects wrong aligned length with "MSA query is not its sequence" (msa.h:100-105).
      const chain1Good = join(dir, "c1.a3m");
      const chain2Short = join(dir, "c2-short.a3m");
      writeFileSync(chain1Good, ">q1\nGWSTE\n>h1\nGWSTD\n");
      writeFileSync(chain2Short, ">q2\nACDE\n>h2\nACDF\n");
      assert.throws(
        () => runExport([join(dir, "out-perchain-short"), "--no-weights", "--family=alphafold3", "--sequence=GWSTE:ACDEF", `--a3m=${chain1Good},${chain2Short}`]),
        (err) => /MSA query is not its sequence/.test(err.stderr ?? err.message),
      );

      // Single-block --a3m matches AF3_MSA_CODES (msa.h:481-502): O/J map to X (20), B->D (3), U->C (4).
      const xFallbackA3m = join(dir, "x-fallback.a3m");
      writeFileSync(xFallbackA3m, ">q\nGWXTE\n>h\nGWSTD\n");
      const outXFallback = join(dir, "out-x-fallback");
      runExport([outXFallback, "--no-weights", "--family=alphafold3", "--sequence=GWOTE", `--a3m=${xFallbackA3m}`]);
      assert.equal(parseIdx(join(outXFallback, "model.idx")).scalars.get("batch.tokens"), 5);
      const bFallbackA3m = join(dir, "b-fallback.a3m");
      writeFileSync(bFallbackA3m, ">q\nGWDTE\n>h\nGWSTD\n");
      const outBFallback = join(dir, "out-b-fallback");
      runExport([outBFallback, "--no-weights", "--family=alphafold3", "--sequence=GWBTE", `--a3m=${bFallbackA3m}`]);
      assert.equal(parseIdx(join(outBFallback, "model.idx")).scalars.get("batch.tokens"), 5);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
