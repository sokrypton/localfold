"""Regression tests for worker.py hardening (LF-7..LF-10)."""

import io
import json
import os
import subprocess
import sys

import pytest

from localfold import worker as lf_worker


@pytest.mark.parametrize(
    "family,controls,schedule",
    [
        ("bioemu2", {"bioemu2-mode": "structure\n--injected=1"}, {}),
        ("bioemu2", {"bioemu2-mode": "bogus"}, {}),
        ("bioemu2", {"bioemu2-mode": "structure", "random-seed": -7}, {}),
        ("bioemu2", {"bioemu2-mode": "structure", "recycles": -5}, {}),
        ("bioemu2", {"bioemu2-mode": "structure", "bioemu2-samples": 0}, {}),
        ("bioemu2", {"bioemu2-mode": "structure", "bioemu2-samples": True}, {}),
        ("bioemu2", {"bioemu2-mode": "structure"}, {"steps": -10}),
        ("bioemu2", {"bioemu2-mode": "structure"}, {"steps": False}),
        ("bioemu2", {"bioemu2-mode": "propagate", "bioemu2-lag": "nan"}, {}),
        ("bioemu2", {"bioemu2-mode": "propagate", "bioemu2-lag": "inf"}, {}),
        ("bioemu2", {"bioemu2-mode": "propagate", "bioemu2-propagation-steps": 0}, {}),
        ("monomer", {"tolerance": "nan"}, {}),
        ("monomer", {"tolerance": -0.5}, {}),
        ("monomer", {"recycles": -3}, {}),
        ("af3", {"recycles": "nope"}, {}),
        ("af3", {"af3-count": -4}, {}),
        ("af3", {}, {"steps": False}),
        ("ef2-fast", {}, {"steps": False}),
    ],
)
def test_worker_refuses_invalid_controls(tmp_path, monkeypatch, family, controls, schedule):
    monkeypatch.setattr(lf_worker, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(lf_worker, "OUT", io.StringIO())
    monkeypatch.setattr(
        lf_worker,
        "model_weights",
        lambda name, *_a, **_kw: [str(tmp_path / "weights.bin"), str(tmp_path / "tower.bin")]
        if str(name).startswith("ef2")
        else [str(tmp_path / "weights.bin")],
    )
    monkeypatch.setattr(lf_worker, "featuriser", lambda name: f"/fake/{name}")
    monkeypatch.setattr(lf_worker, "binary", lambda name: f"/fake/{name}")
    monkeypatch.setattr(lf_worker, "featurise", lambda *_a, **_kw: None)

    class _DummyServer:
        key = ("dummy", family)

        def fold(self, *_a, **_kw):
            raise AssertionError("fold should never be reached for invalid controls")

    monkeypatch.setattr(lf_worker.Worker, "server_for", lambda self, *_a, **_kw: _DummyServer())
    monkeypatch.setattr(lf_worker.Worker, "evict", lambda self, *_a, **_kw: None)

    job = {
        "family": family,
        "job": json.dumps({"name": "t", "sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}]}),
        "controls": controls,
        "schedule": schedule,
        "bioemu2Frame": "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n",
    }
    w = lf_worker.Worker()
    with pytest.raises(lf_worker.Refused):
        w.fold(job)


@pytest.mark.parametrize(
    "text,key,expected_flat",
    [
        ('{"pae": [[0.1, 0.2], [0.3, 0.4]], "x": 1}', "pae", [0.1, 0.2, 0.3, 0.4]),
        ('{"pae":[[0.1,0.2],[0.3,0.4]],"x":1}', "pae", [0.1, 0.2, 0.3, 0.4]),
        ('{\n  "pae": [\n    [0.1, 0.2],\n    [0.3, 0.4]\n  ],\n  "x": 1\n}', "pae", [0.1, 0.2, 0.3, 0.4]),
        ('{"pae": [[]], "x": 1}', "pae", []),
        ('{"other": 1}', "pae", None),
        ('{"pae": [[0.1, 0.2', "pae", None),
    ],
)
def test_flat_matrix_handles_whitespace_and_truncation(text, key, expected_flat):
    cleaned, flat = lf_worker.flat_matrix(text, key)
    if expected_flat is None:
        assert flat is None
        assert cleaned == text
    else:
        assert json.loads(flat) == expected_flat
        assert json.loads(cleaned)[key] is None


def test_emit_tuple_path_avoids_placeholder_collision_and_preserves_caller_dict(monkeypatch):
    buf = io.StringIO()
    monkeypatch.setattr(lf_worker, "OUT", buf)
    payload = {
        "status": "\x00pae",
        "pdb": "REMARK \x00pae \x00contacts",
        "confidence": {"predictedAlignedError": None, "contactProbs": None},
    }
    lf_worker.emit(
        "result",
        payload,
        raw={
            ("confidence", "predictedAlignedError"): "[0.1, 0.2]",
            ("confidence", "contactProbs"): "[0.9, 0.8]",
        },
    )
    parsed = json.loads(buf.getvalue())
    assert parsed["payload"]["status"] == "\x00pae"
    assert parsed["payload"]["pdb"] == "REMARK \x00pae \x00contacts"
    assert parsed["payload"]["confidence"]["predictedAlignedError"] == [0.1, 0.2]
    assert parsed["payload"]["confidence"]["contactProbs"] == [0.9, 0.8]
    assert payload["confidence"]["predictedAlignedError"] is None


def test_emit_rejects_ambiguous_legacy_placeholder(monkeypatch):
    monkeypatch.setattr(lf_worker, "OUT", io.StringIO())
    with pytest.raises(ValueError, match="ambiguous"):
        lf_worker.emit(
            "result",
            {"status": "\x00pae", "confidence": {"predictedAlignedError": "\x00pae"}},
            raw={"\x00pae": "[0.1, 0.2]"},
        )


def test_emit_rejects_empty_tuple_path(monkeypatch):
    monkeypatch.setattr(lf_worker, "OUT", io.StringIO())
    with pytest.raises(ValueError, match="raw path"):
        lf_worker.emit("result", {"a": 1}, raw={(): "[1, 2]"})


def test_server_and_multiserver_close_release_log_fd(tmp_path, monkeypatch):
    monkeypatch.setattr(lf_worker, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(lf_worker, "REPO", str(tmp_path))

    srv = lf_worker.Server(("af3", "t1"), [sys.executable, "-c", "import sys; sys.exit(0)"])
    srv.proc.wait(timeout=5)
    assert not srv.log.closed
    srv.close()
    assert srv.log.closed

    msrv = lf_worker.MultiServer(
        ("af2", "m1", "all"),
        [[sys.executable, "-c", "import sys; sys.exit(0)"]],
    )
    msrv.proc.wait(timeout=5)
    assert not msrv.log.closed
    msrv.close()
    assert msrv.log.closed


def test_server_init_closes_log_if_popen_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(lf_worker, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(lf_worker, "REPO", str(tmp_path))
    opened = []
    real_open = open

    def tracking_open(path, *a, **kw):
        handle = real_open(path, *a, **kw)
        if str(path).endswith("server.log"):
            opened.append(handle)
        return handle

    monkeypatch.setattr("builtins.open", tracking_open)
    with pytest.raises(OSError):
        lf_worker.Server(("af3", "missing"), [os.path.join(str(tmp_path), "does-not-exist")])
    assert len(opened) == 1
    assert opened[0].closed


@pytest.mark.parametrize(
    "chain_id,ok",
    [
        (None, True),
        ("", True),
        ("A", True),
        ("A_1", True),
        ("A-1", True),
        ("A@0+/etc/passwd:A", False),
        ("A,B", False),
        ("A+B", False),
        ("A&B", False),
        ("A:B", False),
        ("..", False),
        (".", False),
        ("A/B", False),
        ("A\n", False),
        ("\nA", False),
    ],
)
def test_validate_template_entry_chain_id(tmp_path, chain_id, ok):
    tdir = tmp_path / "templates"
    tdir.mkdir()
    tfile = tdir / "template-0.pdb"
    tfile.write_text("END\n")
    entry = {"chain": 0, "kind": "upload", "file": str(tfile), "chainId": chain_id, "source": "t.pdb"}
    if ok:
        lf_worker._validate_template_entry(entry, str(tdir))
    else:
        with pytest.raises(lf_worker.Refused, match="template chain ID"):
            lf_worker._validate_template_entry(entry, str(tdir))


def test_validate_template_entry_blocks_path_escape_and_symlink(tmp_path):
    tdir = tmp_path / "templates"
    tdir.mkdir()
    outside = tmp_path / "secret.pdb"
    outside.write_text("SECRET\n")
    link = tdir / "link.pdb"
    link.symlink_to(outside)

    with pytest.raises(lf_worker.Refused, match="escapes work directory"):
        lf_worker._validate_template_entry({"chain": 0, "file": str(outside), "chainId": "A"}, str(tdir))
    with pytest.raises(lf_worker.Refused, match="escapes work directory"):
        lf_worker._validate_template_entry({"chain": 0, "file": str(link), "chainId": "A"}, str(tdir))
    with pytest.raises(lf_worker.Refused, match="invalid template file path"):
        lf_worker._validate_template_entry({"chain": 0, "file": str(tdir / "bad:name.pdb"), "chainId": "A"}, str(tdir))


def test_clear_stale_work_ignores_unicode_and_overflow_pids(tmp_path, monkeypatch):
    tag = f"testw3lf3-{os.getpid()}"
    monkeypatch.setattr(lf_worker, "NATIVE", tag)
    bad_unicode = f"/tmp/localfold-{tag}-1\xb2"
    bad_overflow = f"/tmp/localfold-{tag}-{'9' * 25}"
    os.makedirs(bad_unicode, exist_ok=True)
    os.makedirs(bad_overflow, exist_ok=True)
    try:
        lf_worker.clear_stale_work()
        assert os.path.isdir(bad_unicode)
        assert os.path.isdir(bad_overflow)
    finally:
        for p in (bad_unicode, bad_overflow):
            if os.path.isdir(p):
                os.rmdir(p)


def test_emit_sanitizes_non_finite_floats_plain_and_raw(monkeypatch):
    buf = io.StringIO()
    monkeypatch.setattr(lf_worker, "OUT", buf)

    def _forbid(constant):
        raise AssertionError(f"unexpected non-finite constant: {constant}")

    lf_worker.emit("result", {"confidence": {"ptm": float("nan"), "vals": [1.0, float("inf"), float("-inf")]}})
    lf_worker.emit(
        "result",
        {"confidence": {"ptm": float("nan"), "pae": None}},
        raw={("confidence", "pae"): "[0.1, 0.2]"},
    )
    lines = buf.getvalue().strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0], parse_constant=_forbid)
    second = json.loads(lines[1], parse_constant=_forbid)
    assert first["payload"]["confidence"] == {"ptm": None, "vals": [1.0, None, None]}
    assert second["payload"]["confidence"] == {"ptm": None, "pae": [0.1, 0.2]}


def test_sweep_key_distinguishes_base_family_and_replay_resets_job_started(monkeypatch):
    job_json = json.dumps({"sequences": [{"protein": {"id": ["A", "B"], "sequence": "ACDEF"}}]})
    base = {"job": job_json, "entities": [], "controls": {"af2Model": "all", "msa-mode": "none"}}
    k_mono1 = lf_worker.sweep_key({**base, "family": "monomer"})
    k_mono2 = lf_worker.sweep_key({**base, "family": "monomer-2"})
    k_multi1 = lf_worker.sweep_key({**base, "family": "multimer"})
    k_multi2 = lf_worker.sweep_key({**base, "family": "multimer-2"})
    assert k_mono1 == k_mono2
    assert k_multi1 == k_multi2
    assert k_mono1 != k_multi1

    buf = io.StringIO()
    monkeypatch.setattr(lf_worker, "OUT", buf)
    w = lf_worker.Worker()
    w.sweep = {
        "key": k_mono2,
        "frames": {},
        "results": {2: {"pdb": "END\n", "confidence": {}, "total": 10.0, "foldMs": 5.0}},
    }
    lf_worker.JOB_STARTED[0] = 0.0
    w.replay({**base, "family": "monomer-2"}, "monomer", "af2", 2)
    assert lf_worker.JOB_STARTED[0] > 1_000_000_000.0
    dev_events = [
        json.loads(line)["payload"]
        for line in buf.getvalue().splitlines()
        if json.loads(line)["kind"] == "dev"
    ]
    assert dev_events and all(0 <= ev.get("at", 0) < 5000 for ev in dev_events)


def test_worker_main_registers_sweep_dir_in_atexit(monkeypatch):
    registered = []
    monkeypatch.setattr(lf_worker, "clear_stale_work", lambda: None)
    monkeypatch.setattr(lf_worker, "emit", lambda *a, **kw: None)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    import atexit as _atexit
    monkeypatch.setattr(_atexit, "register", lambda fn: registered.append(fn))

    removed = []
    monkeypatch.setattr(lf_worker.shutil, "rmtree", lambda p, ignore_errors=False: removed.append(p))
    lf_worker.main()
    assert len(registered) == 1
    registered[0]()
    assert lf_worker.WORK + "-sweep" in removed


@pytest.mark.parametrize(
    "family,controls",
    [
        ("monomer-bogus", {}),
        ("monomer--1", {}),
        ("monomer-", {}),
        ("monomer-6", {}),
        ("monomer-\xb2", {}),
        ("monomer-" + ("1" * 5000), {}),
        ("monomer", {"af2Model": "-1"}),
        ("monomer", {"af2Model": "bogus"}),
        ("monomer", {"af2Model": "6"}),
        ("monomer", {"af2Model": "\xb2"}),
        ("monomer", {"af2Model": True}),
        ("af3", {"max-msa": "abc:def"}),
        ("af3", {"max-msa": "0:0"}),
        ("af3", {"max-msa": "-5:10"}),
        ("af3", {"max-msa": "512:-1"}),
        ("af3", {"max-msa": "1:2:3"}),
        ("af3", {"max-msa": "\xb2:10"}),
        ("af3", {"max-msa": 0}),
        ("af3", {"max-msa": 128.5}),
    ],
)
def test_worker_refuses_invalid_af2_and_max_msa_controls(tmp_path, monkeypatch, family, controls):
    monkeypatch.setattr(lf_worker, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(lf_worker, "OUT", io.StringIO())
    monkeypatch.setattr(lf_worker, "binary", lambda _p: "/bin/false")
    monkeypatch.setattr(lf_worker, "featuriser", lambda _n: "/bin/false")
    monkeypatch.setattr(lf_worker, "featurise", lambda *a, **kw: "")
    job = {
        "family": family,
        "job": json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "ACDEF"}}]}),
        "controls": controls,
    }
    with pytest.raises(lf_worker.Refused):
        lf_worker.Worker().fold(job)


@pytest.mark.parametrize(
    "controls,expected_pair,expected_flag",
    [
        ({}, (512, 1024), []),
        ({"max-msa": ""}, (512, 1024), []),
        ({"max-msa": "256"}, (256, 1024), ["--max-msa=256"]),
        ({"max-msa": "128:256"}, (128, 256), ["--max-msa=128"]),
        ({"max-msa": "128:0"}, (128, 0), ["--max-msa=128"]),
        ({"max-msa": 128}, (128, 1024), ["--max-msa=128"]),
        ({"max-msa": 128.0}, (128, 1024), ["--max-msa=128"]),
    ],
)
def test_max_msa_valid_values_preserved(controls, expected_pair, expected_flag):
    assert lf_worker.parse_max_msa(controls) == expected_pair
    assert lf_worker.max_msa_override(controls) == expected_flag


@pytest.mark.parametrize("bad_json", ['["not-a-dict"]', '{"bad": 1}'])
def test_worker_fold_refuses_non_dict_template_entries(tmp_path, monkeypatch, bad_json):
    monkeypatch.setattr(lf_worker, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(lf_worker, "OUT", io.StringIO())
    monkeypatch.setattr(lf_worker, "binary", lambda _p: "/bin/false")
    monkeypatch.setattr(lf_worker, "featuriser", lambda _n: "/bin/false")
    monkeypatch.setattr(lf_worker, "featurise", lambda *a, **kw: bad_json)
    job = {
        "family": "af3",
        "job": json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "ACDEF"}}]}),
        "entities": [{"type": "protein", "copies": 1, "value": "ACDEF", "template": {"kind": "upload", "source": "A"}}],
        "controls": {},
    }
    with pytest.raises(lf_worker.Refused, match="invalid template"):
        lf_worker.Worker().fold(job)


def test_server_and_worker_share_sanitize_json():
    from localfold import server as lf_server
    assert lf_worker._sanitize_json is lf_server._sanitize_json
