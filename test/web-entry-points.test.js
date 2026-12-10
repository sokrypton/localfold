/**
 * The page reaches colabfold-web (the submodule at web/) through two files and no others: web/fold/index.js, the
 * page API, and web/webgpu/index.js, the kernels (which only dev.html's benchmark uses).
 *
 * That is what lets colabfold-web reorganise itself without a change here: everything behind those two files is
 * its own business, and the names they export are the contract. A page file that imports past them couples this
 * repository to colabfold-web's layout again, which is exactly what the split was for - so it fails here, naming
 * the file and the import. If the page needs something those files do not export, export it there (in
 * colabfold-web) and bump the pin.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const ENTRY_POINTS = new Set(["web/fold/index.js", "web/webgpu/index.js"]);

const pageFiles = [
  ...readdirSync(join(ROOT, "app")).filter((name) => name.endsWith(".js")).map((name) => join(ROOT, "app", name)),
  join(ROOT, "index.html"),
  join(ROOT, "dev.html"),
];

// Static and dynamic imports, and <script src>: every way a page file can load a module.
const SPECIFIER = /(?:\bfrom\s*|\bimport\s*\(\s*|\bimport\s+|<script[^>]*\bsrc\s*=\s*)["'`]([^"'`]+)["'`]/g;

test("the page imports colabfold-web through its two entry points only", () => {
  const reached = [];
  const past = [];
  for (const file of pageFiles) {
    for (const [, spec] of readFileSync(file, "utf8").matchAll(SPECIFIER)) {
      const target = spec.startsWith("/") ? join(ROOT, spec) : resolve(dirname(file), spec);
      const path = relative(ROOT, target).split("\\").join("/");
      if (!path.startsWith("web/")) continue;
      reached.push(path);
      if (!ENTRY_POINTS.has(path)) past.push(`${relative(ROOT, file)} imports ${spec}`);
    }
  }
  // A rule that stops matching passes by finding nothing: the page does import colabfold-web, through both files.
  assert.ok(reached.includes("web/fold/index.js") && reached.includes("web/webgpu/index.js"),
    `found ${reached.length} imports of web/, not both entry points`);
  assert.deepEqual(past, [], `${past.length} page imports reach past colabfold-web's entry points`);
});
