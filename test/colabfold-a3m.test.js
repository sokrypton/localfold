import { describe, expect, it } from "./harness.js";
import { colabFoldChainTexts, colabFoldComplexProblem } from "../shared/af3/featurise/colabfold-a3m.js";
import { parseA3m } from "../shared/input/a3m.js";

// ColabFold's complex A3M: `#<lengths>\t<copies>`, the paired block from `>101\t102`, then each chain's own rows
// padded with gaps (colabfold 1.6.3 input.py:51-86). test:featurise holds shared/af3/featurise/colabfold-a3m.js to cf-af3's
// bytes (the colabfold-complex cases); this is the page's per-chain shape and the one-row refusal.
const A = "ACDEFG", B = "KLMN";
const FILE = [
  "#6,4\t1,1",
  ">101\t102", A + B,
  ">p1", "ACDEFA" + "KLMQ",
  ">p2", "------" + "KLMA",     // (no partner for A: its row is gaps there, and keeps its index)
  ">101", A + "----",
  ">u1", "ACDqEFG" + "----",
  ">102", "------" + B,
  ">u2", "------" + "KLAN",
].join("\n") + "\n";

describe("ColabFold complex A3M", () => {
  it("keeps the paired block row-aligned and gives each chain its own rows", () => {
    const { chainA3ms, pairedA3ms } = colabFoldChainTexts(FILE, [A, B]);
    expect(pairedA3ms.map((text) => parseA3m(text).sequences)).toEqual([
      [A, "ACDEFA", "------"], [B, "KLMQ", "KLMA"]]);
    expect(chainA3ms.map((text) => parseA3m(text).sequences.slice(-1)[0])).toEqual(["ACDEFG", "KLAN"]);
    expect(chainA3ms.every((text) => !parseA3m(text).sequences.slice(1).some((row) => /^-+$/.test(row)))).toBe(true);
  });

  it("gives every copy its own chain's rows (A:A:B)", () => {
    const { chainA3ms, pairedA3ms } = colabFoldChainTexts(FILE, [A, A, B]);
    expect(chainA3ms.length).toBe(3);
    expect(chainA3ms[0]).toBe(chainA3ms[1]);
    expect(pairedA3ms[0]).toBe(pairedA3ms[1]);
    expect(parseA3m(pairedA3ms[2]).query).toBe(B);
  });

  it("leaves any other file alone", () => {
    expect(colabFoldChainTexts(`>q\n${A}${B}\n`, [A, B])).toBe(null);
    expect(colabFoldChainTexts(FILE, [A + B])).toBe(null);
  });

  // 🔴 over ONE row its `#` line is all that says it is a complex, and the query winning folded it as a fused chain
  it("refuses a complex's file over one chain, and only a complex's", () => {
    expect(colabFoldComplexProblem(FILE)).toMatch(/ColabFold complex's alignment/);
    expect(colabFoldComplexProblem("#6\t2\n>101\nACDEFG\n")).toMatch(/ColabFold complex's alignment/);
    expect(colabFoldComplexProblem("#6\t1\n>101\nACDEFG\n")).toBe(null);
    expect(colabFoldComplexProblem(">101\nACDEFG\n")).toBe(null);
  });
});
