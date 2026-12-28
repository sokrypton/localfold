from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil

REPO = Path(__file__).resolve().parents[2]


def _load_build_site():
    spec = importlib.util.spec_from_file_location("localfold_build_site", REPO / "tools" / "build_site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_js_parity_errors_detects_stray_and_missing_files(tmp_path):
    build_site = _load_build_site()
    root = tmp_path / "src"
    out = tmp_path / "dist"
    for tree in build_site.DIRECTORIES:
        (root / tree).mkdir(parents=True, exist_ok=True)
        (root / tree / "mod.js").write_text("export const ok = 1;\n")
        shutil.copytree(root / tree, out / tree)

    assert build_site.js_parity_errors(root, out) == []

    # Dropped vendor files are allowed to be absent from dist/
    vendor_rel = Path("app/vendor/unused.js")
    (root / vendor_rel).parent.mkdir(parents=True, exist_ok=True)
    (root / vendor_rel).write_text("// unused\n")
    assert build_site.js_parity_errors(root, out, dropped={vendor_rel}) == []
    assert any("missing" in e for e in build_site.js_parity_errors(root, out))
    (root / vendor_rel).unlink()

    # Stray checkpoint file and deleted source file under js/shared are both caught
    stray = out / "js" / "shared" / ".ipynb_checkpoints" / "stale-checkpoint.js"
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.write_text("export const stale = 1;\n")
    (out / "js" / "shared" / "mod.js").unlink()

    errors = build_site.js_parity_errors(root, out)
    assert any("stale-checkpoint.js" in e and "not a source file" in e for e in errors)
    assert any("mod.js" in e and "missing" in e for e in errors)


def test_checkout_directories_all_have_authored_js():
    build_site = _load_build_site()
    for tree in build_site.DIRECTORIES:
        assert list((REPO / tree).rglob("*.js")), f"expected .js files under {tree}/"
