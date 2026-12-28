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


def test_w5l_01_collect_and_emit_sanitize_non_finite_matrices_and_plddt(tmp_path, monkeypatch):
    pdb_path = tmp_path / "out.pdb"
    pdb_path.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\nEND\n")
    (tmp_path / "out_confidences.json").write_text(
        '{"token_chain_ids":["A","A"],"token_res_ids":[1,2],'
        '"token_plddts":[nan,90.0],'
        '"pae":[[nan,-inf],[Infinity,1.5]],'
        '"contact_probs":[[inf,0.25],[0.25,NaN]]}'
    )
    (tmp_path / "out_summary_confidences.json").write_text('{"ptm":NaN,"iptm":inf}')

    buf = io.StringIO()
    monkeypatch.setattr(lf_worker, "OUT", buf)
    w = lf_worker.Worker()
    w.device = "test-gpu"
    res = w.collect(
        str(pdb_path),
        "af3",
        "af3",
        {"job": json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "AA"}}]})},
        1.2,
    )
    raw = res.pop("_raw", None)
    lf_worker.emit("result", res, raw=raw)

    def _forbid(constant):
        raise AssertionError(f"non-finite JSON constant emitted: {constant}")

    parsed = json.loads(buf.getvalue().strip(), parse_constant=_forbid)
    conf = parsed["payload"]["confidence"]
    assert conf["predictedAlignedError"] == [None, None, None, 1.5]
    assert conf["contactProbs"] == [None, 0.25, 0.25, None]
    assert conf["plddt"] == [None, 90.0]
    assert conf["meanPlddt"] == 90.0
    assert conf["ptm"] is None
    assert "nan" not in parsed["payload"]["status"].lower()

    # All non-finite pLDDT values must omit pLDDT from status instead of formatting "pLDDT nan".
    (tmp_path / "out_confidences.json").write_text(
        '{"token_chain_ids":["A"],"token_res_ids":[1],"token_plddts":[nan]}'
    )
    res_all_nan = w.collect(
        str(pdb_path),
        "af3",
        "af3",
        {"job": json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "A"}}]})},
        1.0,
    )
    assert res_all_nan["confidence"]["meanPlddt"] is None
    assert "pLDDT" not in res_all_nan["status"]

    with pytest.raises(ValueError):
        lf_worker.emit("result", {"x": None}, raw={("x",): "{not valid json"})


@pytest.mark.parametrize(
    "marker_text",
    ["0", "-1", "-42", str(10**30), str(2**31), "+123", "1_23", "\u0661\u0662", "", "notapid"],
)
def test_w5l_04_building_rejects_invalid_and_special_pids(tmp_path, monkeypatch, marker_text):
    marker = tmp_path / "build.pid"
    marker.write_text(marker_text)
    monkeypatch.setattr(lf_worker, "BUILD_MARKER", str(marker))
    kill_calls = []
    monkeypatch.setattr(lf_worker.os, "kill", lambda pid, sig: kill_calls.append((pid, sig)))
    assert lf_worker.building() is False
    assert kill_calls == []


def test_w5l_04_building_accepts_live_pid(tmp_path, monkeypatch):
    marker = tmp_path / "build.pid"
    marker.write_text(str(os.getpid()))
    monkeypatch.setattr(lf_worker, "BUILD_MARKER", str(marker))
    assert lf_worker.building() is True


@pytest.mark.parametrize("done_text", ["corrupted", "1.5", "", "not-an-int\n"])
def test_w5l_08_server_and_multiserver_handle_malformed_done_without_valueerror(tmp_path, done_text):
    import warnings

    class _AliveProc:
        def poll(self):
            return None

    # Server.fold
    srv = lf_worker.Server.__new__(lf_worker.Server)
    srv.key = ("af3",)
    srv.dir = str(tmp_path / "srv")
    os.makedirs(srv.dir)
    srv.log = open(os.path.join(srv.dir, "server.log"), "w")
    srv.log.write("serving\n")
    srv.log.flush()
    srv.ready = None
    srv.proc = _AliveProc()
    srv.count = 0
    base = os.path.join(srv.dir, "000001")
    with open(base + ".log", "w") as handle:
        handle.write("partial log\n")
    with open(base + ".done", "w") as handle:
        handle.write(done_text)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            with pytest.raises(RuntimeError, match="the fold failed: partial log"):
                srv.fold("in.bin", ["--out=x.pdb"])
            import gc
            gc.collect()
            assert not [w for w in caught if issubclass(w.category, ResourceWarning)]
    finally:
        srv.log.close()

    # MultiServer.fold_all
    msrv = lf_worker.MultiServer.__new__(lf_worker.MultiServer)
    msrv.key = ("af2",)
    msrv.dir = str(tmp_path / "msrv")
    lane = os.path.join(msrv.dir, "lane0")
    os.makedirs(lane)
    msrv.lanes = [lane]
    msrv.log = open(os.path.join(msrv.dir, "server.log"), "w")
    msrv.log.write("serving\n")
    msrv.log.flush()
    msrv.ready = None
    msrv.proc = _AliveProc()
    msrv.count = 0
    mbase = os.path.join(lane, "000001")
    with open(mbase + ".log", "w") as handle:
        handle.write("Error: bad input\n")
    with open(mbase + ".done", "w") as handle:
        handle.write(done_text)
    try:
        out = msrv.fold_all("in.bin", [["--out=x.pdb"]])
        assert len(out) == 1
        assert isinstance(out[0][2], lf_worker.Refused)
        assert "bad input" in str(out[0][2])
    finally:
        msrv.log.close()


def test_w5l_07_notebook_startup_breaks_early_and_recovers_on_rerun():
    import queue as _queue
    import threading as _threading
    import time as _time

    nb_path = os.path.join(lf_worker.REPO, "notebooks", "localfold.ipynb")
    with open(nb_path) as handle:
        nb = json.load(handle)
    src = "".join(nb["cells"][0]["source"])
    start_idx = src.index("def _drain(stream, sink):")
    end_idx = src.index("    # Belt to the service's braces:")
    snippet = src[start_idx:end_idx]

    class _FakeProc:
        def __init__(self, lines):
            self.stdout = io.StringIO(lines)
            self._rc = 1 if not lines else 0

        def poll(self):
            return self._rc

        def terminate(self):
            self._rc = -15

        def kill(self):
            self._rc = -9

        def wait(self, timeout=None):
            return self._rc

    attempts = [0]

    def _popen(*_a, **_kw):
        attempts[0] += 1
        if attempts[0] == 1:
            return _FakeProc("")
        return _FakeProc('BACKEND {"token": "tok123", "gpu": "Test GPU"}\n')

    fake_sub = type("Sub", (), {"Popen": staticmethod(_popen), "PIPE": -1, "STDOUT": -2, "TimeoutExpired": subprocess.TimeoutExpired})
    ns = {
        "os": os,
        "sys": sys,
        "json": json,
        "time": _time,
        "queue": _queue,
        "threading": _threading,
        "subprocess": fake_sub,
        "_paths": {},
        "PORT": 8710,
        "CACHE": ".",
    }
    t0 = _time.monotonic()
    with pytest.raises(SystemExit):
        exec(snippet, ns)
    assert _time.monotonic() - t0 < 2.0
    assert ns["_localfold_service"] is None
    assert ns["TOKEN"] is None

    # Re-running the cell after failure must restart the service and populate TOKEN/ADAPTER.
    exec(snippet, ns)
    assert attempts[0] == 2
    assert ns["TOKEN"] == "tok123"
    assert ns["ADAPTER"] == "Test GPU"
