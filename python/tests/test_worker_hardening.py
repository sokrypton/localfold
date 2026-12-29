"""Focused unit tests for python/localfold/worker.py hardening."""
from __future__ import annotations

import atexit
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from localfold import worker as w


def test_sweep_key_includes_base_family():
    base_job = {"job": '{"sequences":[]}', "controls": {"af2Model": "all"}}
    m1 = w.sweep_key({**base_job, "family": "monomer"})
    m2 = w.sweep_key({**base_job, "family": "monomer-2"})
    u2 = w.sweep_key({**base_job, "family": "multimer-2"})
    assert m1 == m2
    assert m2 != u2


def _make_fake_server(tmp_path, done_text, log_text):
    server = object.__new__(w.Server)
    server.key = ("af3", "af3")
    server.dir = str(tmp_path)
    server.log = (tmp_path / "server.log").open("w")
    server.log.write("af3: serving\n")
    server.log.flush()
    server.started = time.time()
    server.ready = time.time()
    server.reported = False
    server.count = 0

    class DummyProc:
        def poll(self):
            return None

    server.proc = DummyProc()
    # Pre-create the outputs for job 000001 so fold() returns immediately.
    (tmp_path / "000001.log").write_text(log_text)
    (tmp_path / "000001.done").write_text(done_text)
    return server


@pytest.mark.parametrize("done_text", ["", "corrupt\n", "0.0\n", "1a\n"])
def test_server_fold_handles_corrupt_done_file(tmp_path, done_text):
    server = _make_fake_server(tmp_path, done_text, "Error: bad inputs\n")
    try:
        with pytest.raises(w.Refused, match="bad inputs"):
            server.fold("/tmp/in", [])
    finally:
        server.log.close()

    d2 = tmp_path / "rt"
    d2.mkdir()
    server2 = _make_fake_server(d2, done_text, "boom line\n")
    try:
        with pytest.raises(RuntimeError, match="the fold failed: boom line"):
            server2.fold("/tmp/in", [])
    finally:
        server2.log.close()


def test_multiserver_fold_all_handles_corrupt_done_file(tmp_path):
    ms = object.__new__(w.MultiServer)
    ms.key = ("af2", "monomer", "all")
    ms.dir = str(tmp_path)
    lane0 = tmp_path / "lane0"
    lane1 = tmp_path / "lane1"
    lane0.mkdir()
    lane1.mkdir()
    ms.lanes = [str(lane0), str(lane1)]
    ms.log = (tmp_path / "server.log").open("w")
    ms.log.write("serving\nserving\n")
    ms.log.flush()
    ms.started = time.time()
    ms.ready = time.time()
    ms.reported = False
    ms.count = 0

    class DummyProc:
        def poll(self):
            return None

    ms.proc = DummyProc()
    (lane0 / "000001.log").write_text("ok\n")
    (lane0 / "000001.done").write_text("0\n")
    (lane1 / "000001.log").write_text("Error: lane refused\n")
    (lane1 / "000001.done").write_text("not-an-int\n")

    try:
        out = ms.fold_all("/tmp/in", [[], []])
        assert out[0][2] is None
        assert isinstance(out[1][2], w.Refused)
        assert "lane refused" in str(out[1][2])
    finally:
        ms.log.close()


def test_server_and_multiserver_close_log_handles(tmp_path, monkeypatch):
    monkeypatch.setattr(w, "WORK", str(tmp_path / "work"))

    # Live process closed cleanly -> log closed.
    s = w.Server(("af3", "test"), [sys.executable, "-c", "import time; time.sleep(30)"])
    assert not s.log.closed
    s.proc.kill()
    s.proc.wait()
    s.close()
    assert s.log.closed

    # MultiServer close -> log closed.
    ms = w.MultiServer(("af2", "test", "all"), [[sys.executable, "-c", "import time; time.sleep(30)"]])
    assert not ms.log.closed
    ms.proc.kill()
    ms.proc.wait()
    ms.close()
    assert ms.log.closed

    # Popen failure in __init__ -> log closed, no leaked handle.
    opened = []
    real_open = open

    def tracking_open(path, mode="r", *a, **kw):
        handle = real_open(path, mode, *a, **kw)
        if str(path).endswith("server.log") and "w" in mode:
            opened.append(handle)
        return handle

    monkeypatch.setattr("builtins.open", tracking_open)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(OSError("no exec")))
    with pytest.raises(OSError, match="no exec"):
        w.Server(("af3", "fail"), ["/nonexistent"])
    assert len(opened) == 1 and opened[0].closed

    with pytest.raises(OSError, match="no exec"):
        w.MultiServer(("af2", "fail", "all"), [["/nonexistent"]])
    assert len(opened) == 2 and opened[1].closed


def test_server_for_closes_dead_server(monkeypatch):
    monkeypatch.setattr(w, "device_name", lambda: "stub")
    monkeypatch.setattr(w, "emit", lambda *a, **k: None)

    class DeadServer:
        def __init__(self):
            self.closed = False
            self.proc = type("P", (), {"poll": lambda self: 1})()

        def close(self):
            self.closed = True

    class LiveServer:
        def __init__(self):
            self.proc = type("P", (), {"poll": lambda self: None})()

    dead = DeadServer()
    live = LiveServer()
    worker = w.Worker()
    key = ("af3", "af3")
    worker.servers[key] = dead

    got = worker.server_for(key, ["fake"], residues=10, make=lambda: live)
    assert got is live
    assert dead.closed is True


def test_atexit_cleans_sweep_directory(tmp_path, monkeypatch):
    work = tmp_path / "localfold-work"
    for suffix in ("", "-serve", "-sweep"):
        d = Path(str(work) + suffix)
        d.mkdir()
        (d / "marker").write_text("x")

    registered = []
    monkeypatch.setattr(w, "WORK", str(work))
    monkeypatch.setattr(w, "clear_stale_work", lambda: None)
    monkeypatch.setattr(w, "emit", lambda *a, **k: None)
    monkeypatch.setattr(w, "device_name", lambda: "stub")
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(atexit, "register", lambda fn, *a, **k: registered.append((fn, a, k)))

    w.main()
    assert registered, "main() did not register an atexit handler"
    for fn, args, kwargs in registered:
        fn(*args, **kwargs)

    for suffix in ("", "-serve", "-sweep"):
        assert not Path(str(work) + suffix).exists(), f"{suffix or 'WORK'} was not cleaned up"


def test_replay_updates_job_started(monkeypatch):
    events = []
    monkeypatch.setattr(w, "emit", lambda kind, payload, raw=None: events.append((kind, payload)))
    monkeypatch.setattr(w, "device_name", lambda: "stub")

    worker = w.Worker()
    worker.sweep = {
        "key": "k",
        "results": {2: {"status": "ok", "_raw": None}},
        "frames": {2: None},
    }
    w.JOB_STARTED[0] = time.time() - 60.0
    before = time.time()
    result = worker.replay({"frames": False}, "monomer", "af2", 2)

    assert result["status"] == "ok"
    assert w.JOB_STARTED[0] >= before - 0.1
    dev_events = [payload for kind, payload in events if kind == "dev"]
    assert dev_events and 0 <= dev_events[0]["at"] < 5000


@pytest.mark.parametrize("raw_seed", [0, "", None])
def test_seed_zero_remains_one_and_flat_matrix_stays_fast_path(tmp_path, monkeypatch, raw_seed):
    # Regression guard for approved scope: keep seed 0 -> 1 and flat_matrix fast path.
    seen_flags = []
    monkeypatch.setattr(w, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(w, "device_name", lambda: "stub")
    monkeypatch.setattr(w, "emit", lambda *a, **k: None)
    monkeypatch.setattr(w, "model_weights", lambda *a, **k: ["/w/bundle"])
    monkeypatch.setattr(w, "binary", lambda port: "/bin/cf-" + port)
    monkeypatch.setattr(w, "featuriser", lambda name: "/bin/" + name)
    monkeypatch.setattr(w, "local_ccd", lambda: [])

    class StopEarly(Exception):
        pass

    def fake_featurise(cmd, *a, **k):
        seen_flags.extend(cmd)
        raise StopEarly()

    class StubServer:
        key = ("af2", "monomer", 1)
        proc = type("P", (), {"poll": lambda self: None})()

    monkeypatch.setattr(w, "featurise", fake_featurise)
    worker = w.Worker()
    monkeypatch.setattr(worker, "server_for", lambda *a, **k: StubServer())

    job = {
        "family": "monomer",
        "job": json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}]}),
        "controls": {"random-seed": raw_seed, "msa-mode": "none"},
    }
    with pytest.raises(StopEarly):
        worker.fold(job)
    assert "--seed=1" in seen_flags

    cleaned, flat = w.flat_matrix('{"pae": [[1.25, 2.50],\n[3.75, 4.00]], "ok": true}', "pae")
    assert json.loads(cleaned) == {"pae": None, "ok": True}
    assert json.loads(flat) == [1.25, 2.5, 3.75, 4.0]
