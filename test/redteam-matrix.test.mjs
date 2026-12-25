/**
 * Parametrized red-team matrix: sweeps programmatic PDB, mmCIF, JSON, and A3M
 * inputs across models, dialects, chemistry, templates, constraints, archives,
 * and covalent token layouts.
 */
import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  AF3_FAMILIES, ALL_ATOM_FAMILIES, BIOEMU2_FAMILIES, NATIVE_AF3_FAMILIES, SINGLE_SEQUENCE_FAMILIES,
  bioemu2ContactsFromRows, bioemu2DeclaredBonds, buildFoldArchive, buildTemplate,
  entitiesProblem, expandEntities, foldModificationRows, foldsAsSingleSequence, graphFamily,
  jobFromJson, jobInputJson, mergeAtom37Templates, mergeJobAlignments, modificationRows,
  msasFromArchive, parseA3m, readZip, structureChains, templatesFromArchive, tokenLayoutFrom,
  writeZip,
} from "../js/fold/index.js";
import { chainLetter } from "../js/fold/input/entities.js";
import { jobRequestJson } from "../js/fold/input/job-json.js";
import { dialectFor, featuriserDialect } from "../js/shared/af3/dialect.js";
import { featuriseProtein } from "../js/shared/af3/featurise/featurise.js";

const AA3 = { A: "ALA", C: "CYS", D: "ASP", E: "GLU", G: "GLY", K: "LYS", L: "LEU", M: "MET", N: "ASN", S: "SER", T: "THR", V: "VAL" };
const BB = [["N", -0.6], ["CA", 0], ["C", 0.6], ["O", 1.2]];

function synthStruct(chains, fmt, { bFactor = () => 88, authOffset = 0, altLocs = false } = {}) {
  const rows = fmt === "cif"
    ? [
      "data_rt", "loop_",
      ..."_atom_site.group_PDB _atom_site.id _atom_site.label_atom_id _atom_site.label_alt_id _atom_site.label_comp_id _atom_site.label_asym_id _atom_site.auth_asym_id _atom_site.label_seq_id _atom_site.auth_seq_id _atom_site.Cartn_x _atom_site.Cartn_y _atom_site.Cartn_z _atom_site.B_iso_or_equiv _atom_site.type_symbol".split(" "),
    ]
    : [];
  let n = 1;
  for (const [ch, seq] of chains) {
    for (let i = 0; i < seq.length; i += 1) {
      const res = AA3[seq[i]] ?? "ALA";
      const x = (i * 3.8).toFixed(3);
      const bf = bFactor(ch, i).toFixed(2);
      const conformers = altLocs && i === 1 ? [["A", 0], ["B", 0.25]] : [[fmt === "cif" ? "." : " ", 0]];
      for (const [alt, dz] of conformers) {
        for (const [at, dy] of BB) {
          rows.push(fmt === "cif"
            ? `ATOM ${n++} ${at} ${alt} ${res} ${ch} ${ch} ${i + 1} ${i + 1 + authOffset} ${x} ${dy.toFixed(3)} ${dz.toFixed(3)} ${bf} ${at[0]}`
            : `ATOM  ${String(n++).padStart(5)}  ${at.padEnd(3)}${alt}${res} ${ch[0]}${String(i + 1 + authOffset).padStart(4)}    ${x.padStart(8)}${dy.toFixed(3).padStart(8)}${dz.toFixed(3).padStart(8)}  1.00${bf.padStart(6)}           ${at[0]}`);
        }
      }
    }
    if (fmt === "pdb") rows.push("TER");
  }
  return `${rows.join("\n")}${fmt === "pdb" ? "\nEND\n" : "\n"}`;
}

describe("Red-team matrix: PDB/mmCIF templates, mappings, confidence filters & multi-chain merges", () => {
  const pdb = synthStruct([["A", "ACDESGKL"], ["B", "MVACDE"]], "pdb");
  const cif = synthStruct([["A", "ACDESGKL"], ["B", "MVACDE"]], "cif", { authOffset: 100, altLocs: true });
  const multiLetterCif = synthStruct([["AA", "ACDESGKL"], ["AB", "MVACDE"]], "cif", { authOffset: 200 });

  for (const [label, text, expectedChains, chain, query, offset, minConfidence] of [
    ["PDB A", pdb, ["A", "B"], "A", "ACDESGKL", 0, 50],
    ["PDB B", pdb, ["A", "B"], "B", "MVACDE", 8, 50],
    ["mmCIF A (auth offset + altLocs)", cif, ["A", "B"], "A", "ACDESGKL", 0, 0],
    ["mmCIF B (auth offset + altLocs)", cif, ["A", "B"], "B", "MVACDE", 8, 0],
    ["mmCIF multi-letter chain AA", multiLetterCif, ["AA", "AB"], "AA", "ACDESGKL", 0, 0],
    ["mmCIF multi-letter chain AB", multiLetterCif, ["AA", "AB"], "AB", "MVACDE", 8, 0],
  ]) {
    it(`parses chains and builds atom37 template from ${label}`, () => {
      assert.deepEqual(structureChains(text).map((c) => c.chain), expectedChains);
      const built = buildTemplate({ text, chain, query, offset, tokens: 14, minConfidence, layout: "atom37" });
      assert.equal(built.slot.covered, query.length);
      assert.ok(built.slot.atoms >= query.length * 4);
    });
  }

  it("merges PDB + mmCIF atom37 templates across chains", () => {
    const a = buildTemplate({ text: pdb, chain: "A", query: "ACDESGKL", offset: 0, tokens: 14, minConfidence: 50, layout: "atom37" });
    const b = buildTemplate({ text: cif, chain: "B", query: "MVACDE", offset: 8, tokens: 14, minConfidence: 0, layout: "atom37" });
    assert.equal(mergeAtom37Templates([a, b], 14).slot.covered, 14);
  });

  it("enforces minConfidence B-factor gating, explicit mappings, out-of-range refusal & Boltz-2 realign", () => {
    const mixedPdb = synthStruct([["A", "ACDESGKL"]], "pdb", { bFactor: (_ch, i) => (i < 2 ? 20 : 88) });
    assert.equal(buildTemplate({ text: mixedPdb, chain: "A", query: "ACDESGKL", tokens: 8, minConfidence: 0 }).slot.covered, 8);
    assert.equal(buildTemplate({ text: mixedPdb, chain: "A", query: "ACDESGKL", tokens: 8, minConfidence: 50 }).slot.covered, 6);

    const mapping = [[0, 2], [1, 3], [2, 4]];
    const explicit = buildTemplate({ text: cif, chain: "A", query: "ACDESGKL", tokens: 8, mapping });
    assert.equal(explicit.slot.covered, 3);
    assert.throws(
      () => buildTemplate({ text: cif, chain: "A", query: "ACDESGKL", tokens: 8, mapping: [] }),
      /covers none of the chain/,
    );

    const shortPdb = synthStruct([["A", "ACDE"]], "pdb");
    assert.throws(
      () => buildTemplate({ text: shortPdb, chain: "A", query: "ACDESGKL", tokens: 8, mapping: [[0, 0], [5, 5]] }),
      /template index 5 is past its 4 residues/,
    );

    const pdbWithSeqres = `SEQRES   1 A    8  ALA CYS ASP GLU SER GLY LYS LEU\n${synthStruct([["A", "ACDESGKL"]], "pdb")}`;
    const boltz = buildTemplate({
      text: pdbWithSeqres, chain: "A", query: "ACDESGKL", tokens: 8,
      mapping, policy: { realign: "boltz_offset" },
    });
    assert.equal(boltz.slot.covered, 8);
  });
});

describe("Red-team matrix: JSON dialects, chemistry, constraints & adversarial rejections", () => {
  for (const [name, entities, dialect] of [
    [
      "server dimer + PTM + ligand",
      [
        { type: "protein", value: "ACDESGKL", copies: 2, modifications: [{ code: "SEP", position: 5 }] },
        { type: "ligand", value: "ATP", copies: 1 },
      ],
      "alphafoldserver",
    ],
    [
      "open aromatic SMILES case preservation",
      [
        { type: "protein", value: "ACDESGKL", copies: 1 },
        { type: "smiles", value: "c1ccccc1", copies: 1 },
      ],
      "alphafold3",
    ],
    [
      "open multi-CCD glycan + modified DNA + RNA",
      [
        { type: "dna", value: "ACGT", copies: 1, modifications: [{ code: "5CM", position: 2 }] },
        { type: "rna", value: "AUGC", copies: 1 },
        { type: "ligand", value: "NAG,BMA", copies: 1 },
      ],
      "alphafold3",
    ],
    [
      "open covalent bond + contact + pocket + DSSO crosslink",
      [
        { type: "protein", value: "ACDESGKL", copies: 1 },
        { type: "ligand", value: "ZN", copies: 1 },
        { type: "bond", value: "A2:SG > B1:ZN", copies: 1 },
        { type: "contact", value: "A1 - B1:ZN @ 6", copies: 1 },
        { type: "pocket", value: "B: A2, A5 @ 7", copies: 1 },
        { type: "crosslink", value: "DSSO: A5 - A7", copies: 1 },
      ],
      "alphafold3",
    ],
  ]) {
    it(`round-trips job JSON (${name})`, () => {
      assert.equal(entitiesProblem(entities), null);
      const req = jobRequestJson({ name: "rt", seed: 7, entities });
      const back = jobFromJson(req);
      assert.deepEqual([JSON.parse(req)[0].dialect, back.seed, entitiesProblem(back.entities)], [dialect, 7, null]);
      if (entities.some((e) => e.type === "smiles")) {
        assert.equal(back.entities.find((e) => e.type === "smiles")?.value, "c1ccccc1");
      }
      const openText = jobInputJson({ name: "rt", seed: 7, entities });
      const { constraints } = expandEntities(entities);
      if (entities.some((e) => e.type === "pocket")) {
        assert.throws(() => bioemu2ContactsFromRows(constraints, openText), /not pockets/);
      }
      if (entities.some((e) => e.type === "contact")) {
        assert.equal(bioemu2ContactsFromRows(constraints.filter((c) => c.kind === "contact"), openText)?.length, 1);
      }
      if (entities.some((e) => e.type === "bond")) {
        assert.ok(bioemu2DeclaredBonds(JSON.parse(openText)).length >= 1);
      }
    });
  }

  it("round-trips open AF3 inline template queryIndices/templateIndices into expandEntities mapping", () => {
    const cif = synthStruct([["A", "ACDESGKL"]], "cif");
    const openJob = JSON.stringify({
      name: "tpl-map", dialect: "alphafold3", version: 2, modelSeeds: [1],
      sequences: [{ protein: { id: "A", sequence: "ACDESGKL", templates: [{ mmcif: cif, queryIndices: [0, 1, 2], templateIndices: [2, 3, 4] }] } }],
    });
    const parsed = jobFromJson(openJob);
    const expanded = expandEntities(parsed.entities);
    assert.deepEqual(expanded.templates[0].mapping, [[0, 2], [1, 3], [2, 4]]);
  });

  for (const [label, badJson] of [
    ["empty JSON array", "[]"],
    ["missing sequences", JSON.stringify({ name: "bad", dialect: "alphafold3", version: 2 })],
    ["empty protein sequence", JSON.stringify({ name: "bad", dialect: "alphafold3", version: 2, sequences: [{ protein: { id: "A", sequence: "" } }] })],
    ["invalid JSON syntax", "{not json"],
  ]) {
    it(`rejects malformed job JSON (${label})`, () => {
      assert.throws(() => jobFromJson(badJson));
    });
  }

  it("assigns Excel-style multi-letter chain letters past Z", () => {
    assert.deepEqual([chainLetter(0), chainLetter(25), chainLetter(26), chainLetter(27), chainLetter(702)], ["A", "Z", "AA", "AB", "AAA"]);
  });
});

describe("Red-team matrix: A3M alignments, archives, model routing & RF3 covalent token layouts", () => {
  const pdb = synthStruct([["A", "ACDESGKL"]], "pdb");
  const cif = synthStruct([["A", "ACDESGKL"]], "cif");

  it("sweeps A3M parsing, single-sequence detection, pairing, ZIP archives, modifications & model routing", async () => {
    const a3mA = ">qA\nACDESGKL\n>h1\nACDE-GKL\n";
    const a3mB = ">qB\nMVACDE\n>h2\nMVACDK\n";
    assert.deepEqual(
      [parseA3m(a3mA).depth, foldsAsSingleSequence(">q\nACDE\n", "ACDE"), foldsAsSingleSequence(a3mA, "ACDESGKL")],
      [2, true, false],
    );
    const merged = mergeJobAlignments({ unpaired: [a3mA, a3mB], paired: [null, null] }, ["ACDESGKL", "MVACDE"], ["protein", "protein"]);
    assert.ok(merged.alignment.unpaired.includes("ACDESGKLMVACDE"));

    const archive = buildFoldArchive({
      stem: "rt", model: "AlphaFold 3", sequence: "ACDESGKL",
      entities: [{ type: "protein", value: "ACDESGKL", copies: 1 }],
      prediction: { pdb, chainLengths: [8], confidence: { meanPlddt: 88.5, ptm: 0.81 } },
      msas: { unpaired: [a3mA], paired: [undefined] },
      templates: [{ text: cif, chain: 0, chainId: "A", source: "s.cif" }],
      settings: { seed: 7 },
    });
    const files = await readZip(await writeZip(archive));
    assert.deepEqual([msasFromArchive(files).chains, templatesFromArchive(files).length], [1, 1]);

    for (const fam of [...AF3_FAMILIES, ...NATIVE_AF3_FAMILIES, ...SINGLE_SEQUENCE_FAMILIES, ...BIOEMU2_FAMILIES]) {
      assert.equal(typeof graphFamily(fam), "string");
    }
    assert.ok(ALL_ATOM_FAMILIES.length > 0);
    const modRows = modificationRows([{ type: "protein", value: "ACDESGKL", copies: 2, modifications: [{ code: "SEP", position: 5 }] }]);
    assert.equal(foldModificationRows(modRows)[0].modifications[0].code, "SEP");
  });

  it("preserves RF3 polymer chain identity in outputAsymId for covalent protein-glycan complexes", () => {
    const nag = {
      code: "NAG",
      atoms: [
        { name: "C1", element: 6, charge: 0, x: 0, y: 0, z: 0 },
        { name: "O5", element: 8, charge: 0, x: 1.4, y: 0, z: 0 },
      ],
      bonds: [{ from: 0, to: 1, order: 1 }],
    };
    const rf3 = featuriserDialect(dialectFor("rosettafold3"));
    const batch = featuriseProtein("GSNTAM", {
      ...rf3, ligands: [nag], chainIds: ["A", "B"],
      bonds: [{ from: { asym: 0, residue: 3, atom: "ND2" }, to: { asym: 1, residue: 1, atom: "C1" } }],
    });
    const mergedLayout = tokenLayoutFrom(batch.asymId, batch.residueIndex);
    assert.equal(mergedLayout.chainIds[2], "B");
    const outputLayout = tokenLayoutFrom(batch.outputAsymId ?? batch.asymId, batch.residueIndex);
    const polymerTokens = outputLayout.chainIds.length - 2;
    assert.ok(polymerTokens > 6);
    assert.ok(outputLayout.chainIds.slice(0, polymerTokens).every((c) => c === "A"));
    assert.deepEqual([...new Set(outputLayout.resIds.slice(0, polymerTokens))], [1, 2, 3, 4, 5, 6]);
    assert.deepEqual(outputLayout.chainIds.slice(polymerTokens), ["B", "B"]);

    const n = outputLayout.chainIds.length;
    const archive = buildFoldArchive({
      stem: "rf3_cov", model: "RoseTTAFold3", sequence: "GSNTAM",
      entities: [{ type: "protein", value: "GSNTAM", copies: 1 }, { type: "ligand", value: "NAG", copies: 1 }],
      prediction: {
        pdb: synthStruct([["A", "GSNTAM"]], "pdb"), chainLengths: [6], tokens: outputLayout,
        confidence: {
          plddt: new Float32Array(n).fill(90), meanPlddt: 90, ptm: 0.8,
          predictedAlignedError: new Float32Array(n * n).fill(1),
        },
      },
    });
    const fullKey = [...archive.keys()].find((k) => k.endsWith("_full_data_0.json"));
    const full = JSON.parse(archive.get(fullKey));
    assert.ok(full.token_chain_ids.slice(0, polymerTokens).every((c) => c === "A"));
    assert.deepEqual([...new Set(full.token_res_ids.slice(0, polymerTokens))], [1, 2, 3, 4, 5, 6]);
    assert.deepEqual(full.token_chain_ids.slice(polymerTokens), ["B", "B"]);
  });
});
