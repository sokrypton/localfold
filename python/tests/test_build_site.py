"""Focused unit tests for tools/build_site.py JS parity check."""
from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_build_site():
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("localfold_build_site", root / "tools" / "build_site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _populate_trees(base: Path, directories):
    for tree in directories:
        target = base / tree / "sample.js"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("export const x = 1;\n")


def test_js_parity_errors_checks_all_copied_directories(tmp_path):
    build_site = _load_build_site()
    root = tmp_path / "root"
    out = tmp_path / "dist"
    _populate_trees(root, build_site.DIRECTORIES)
    _populate_trees(out, build_site.DIRECTORIES)

    # Matching trees pass cleanly.
    assert build_site.js_parity_errors(root, out) == []

    # Hidden checkpoint under source is ignored; if leaked into dist, flagged.
    cp = root / "js/shared/.ipynb_checkpoints/sample-checkpoint.js"
    cp.parent.mkdir(parents=True)
    cp.write_text("stale")
    assert build_site.js_parity_errors(root, out) == []

    leaked = out / "js/webgpu/stray.js"
    leaked.write_text("stray")
    errors = build_site.js_parity_errors(root, out)
    assert any("js/webgpu" in err and "stray.js" in err for err in errors)
    leaked.unlink()

    # Missing file in dist is caught.
    (out / "js/fold/sample.js").unlink()
    errors = build_site.js_parity_errors(root, out)
    assert any("js/fold" in err and "missing sample.js" in err for err in errors)
    (out / "js/fold/sample.js").write_text("export const x = 1;\n")

    # Intentionally dropped vendor file is allowed when listed in `dropped`.
    vendor_src = root / "app/vendor/unused.js"
    vendor_src.parent.mkdir(parents=True, exist_ok=True)
    vendor_src.write_text("unused")
    assert build_site.js_parity_errors(root, out, dropped={Path("app/vendor/unused.js")}) == []
    assert build_site.js_parity_errors(root, out) != []
    vendor_src.unlink()

    # Empty source tree is reported instead of silently passing.
    (root / "js/cpu/sample.js").unlink()
    (out / "js/cpu/sample.js").unlink()
    errors = build_site.js_parity_errors(root, out)
    assert any("js/cpu" in err and "no .js files" in err for err in errors)
