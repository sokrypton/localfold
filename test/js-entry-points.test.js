/**
 * The page reaches colabfold-js (the submodule at js/) through two files and no others: js/fold/index.js, the
 * page API, and js/webgpu/index.js, the kernels (which only dev.html's benchmark uses).
 *
 * That is what lets colabfold-js reorganise itself without a change here: everything behind those two files is
 * its own business, and the names they export are the contract. A page file that imports past them couples this
 * repository to colabfold-js's layout again, which is exactly what the split was for - so it fails here, naming
 * the file and the import. If the page needs something those files do not export, export it there (in
 * colabfold-js) and bump the pin.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const ENTRY_POINTS = new Set(["js/fold/index.js", "js/webgpu/index.js"]);

const pageFiles = [
  ...readdirSync(join(ROOT, "app")).filter((name) => name.endsWith(".js")).map((name) => join(ROOT, "app", name)),
  join(ROOT, "index.html"),
  join(ROOT, "dev.html"),
];

// Static and dynamic imports, and <script src>: every way a page file can load a module.
const SPECIFIER = /(?:\bfrom\s*|\bimport\s*\(\s*|\bimport\s+|<script[^>]*\bsrc\s*=\s*)["'`]([^"'`]+)["'`]/g;

test("the page imports colabfold-js through its two entry points only", () => {
  const reached = [];
  const past = [];
  for (const file of pageFiles) {
    for (const [, spec] of readFileSync(file, "utf8").matchAll(SPECIFIER)) {
      const target = spec.startsWith("/") ? join(ROOT, spec) : resolve(dirname(file), spec);
      const path = relative(ROOT, target).split("\\").join("/");
      if (!path.startsWith("js/")) continue;
      reached.push(path);
      if (!ENTRY_POINTS.has(path)) past.push(`${relative(ROOT, file)} imports ${spec}`);
    }
  }
  // A rule that stops matching passes by finding nothing: the page does import colabfold-js, through both files.
  assert.ok(reached.includes("js/fold/index.js") && reached.includes("js/webgpu/index.js"),
    `found ${reached.length} imports of js/, not both entry points`);
  assert.deepEqual(past, [], `${past.length} page imports reach past colabfold-js's entry points`);
});
