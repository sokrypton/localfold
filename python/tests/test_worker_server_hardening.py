"""Regression tests for Worker WORK validation, server generation ownership, and BioEmu-2 lag checks."""
import json
import os
import threading
import time

import pytest

from localfold import server, worker


class _PipeProc:
    """Minimal Popen double backed by real OS pipes so _read runs on a real blocking thread."""

    def __init__(self):
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        self._in_r = os.fdopen(in_r, "r", buffering=1)
        self.stdin = os.fdopen(in_w, "w", buffering=1)
        self.stdout = os.fdopen(out_r, "r", buffering=1)
        self._out_w = os.fdopen(out_w, "w", buffering=1)
        self.pid = 999999
        self._alive = True

    def poll(self):
        return None if self._alive else 0

    def emit(self, event):
        self._out_w.write(json.dumps(event) + "\n")
        self._out_w.flush()

    def close_stdout(self):
        self._alive = False
        if not self._out_w.closed:
            self._out_w.close()

    def cleanup(self):
        for stream in (self._out_w, self.stdin, self._in_r, self.stdout):
            try:
                if not stream.closed:
                    stream.close()
            except OSError:
                pass


def _wait_until(predicate, timeout=2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


@pytest.mark.parametrize("bad_job", [
    None,
    [],
    {"family": "af3"},
    {"family": "af3", "job": ""},
    {"family": "af3", "job": "   "},
    {"family": "af3", "job": 123},
    {"family": "af3", "job": "{not json"},
    {"family": "af3", "job": "[]"},
    {"family": "af3", "job": '{"sequences": "bad"}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": 42}}]}'},
    {"family": "af3", "job": "{}", "entities": "not-a-list"},
])
def test_worker_fold_validates_before_clearing_work(tmp_path, monkeypatch, bad_job):
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    sentinel = work_dir / "sentinel.txt"
    sentinel.write_text("do-not-delete")
    monkeypatch.setattr(worker, "WORK", str(work_dir))
    monkeypatch.setattr(worker, "emit", lambda *_a, **_k: None)

    wk = worker.Worker.__new__(worker.Worker)
    wk.device = "test"
    wk.sweep = None
    with pytest.raises(worker.Refused):
        wk.fold(bad_job)
    assert sentinel.exists() and sentinel.read_text() == "do-not-delete"


def test_server_delayed_stopped_worker_cannot_clear_active_worker(monkeypatch):
    monkeypatch.setattr(server, "EVENTS", [])
    monkeypatch.setattr(server, "EVENT_BASE", 0)
    monkeypatch.setattr(server, "FOLDING", {"on": False, "gen": 0})
    monkeypatch.setattr(server, "kill_group", lambda proc: None)

    procs = [_PipeProc(), _PipeProc()]
    readers = []

    class ControlledWorker(server.Worker):
        def _start(self):
            self.proc_id += 1
            proc_id = self.proc_id
            proc = procs[len(readers)]
            self.proc = proc
            t = threading.Thread(target=self._read, args=(proc, proc_id), daemon=True)
            readers.append(t)
            t.start()

    w = ControlledWorker()
    try:
        # Fold 1 starts on Worker A
        with server.MAIL_LOCK:
            server.FOLDING["gen"] += 1
            gen_a = server.FOLDING["gen"]
            server.FOLDING["on"] = True
        w.fold({"job": "A"})
        proc_a = procs[0]

        # Stop Fold 1 (Worker A's stdout stays open to simulate buffered delayed lines)
        assert w.stop(expected_gen=gen_a) is True
        assert server.FOLDING["on"] is False

        # Fold 2 starts on Worker B
        with server.MAIL_LOCK:
            server.FOLDING["gen"] += 1
            server.FOLDING["on"] = True
        w.fold({"job": "B"})
        proc_b = procs[1]
        assert server.FOLDING["on"] is True

        # Worker A delivers delayed status, delayed result, and EOF while Worker B is active
        proc_a.emit({"kind": "status", "payload": "stale-A", "at": 1})
        proc_a.emit({"kind": "result", "payload": {"pdb": "STALE_A"}, "at": 2})
        proc_a.close_stdout()
        readers[0].join(timeout=2.0)
        assert not readers[0].is_alive()

        # Worker B is still active and none of Worker A's stale events were published
        assert server.FOLDING["on"] is True
        assert all(ev.get("payload") != "stale-A" for ev in server.EVENTS)
        assert all(ev.get("payload") != {"pdb": "STALE_A"} for ev in server.EVENTS)

        # Worker B emits its own status and result -> published and lowers FOLDING["on"]
        proc_b.emit({"kind": "status", "payload": "live-B", "at": 3})
        proc_b.emit({"kind": "result", "payload": {"pdb": "LIVE_B"}, "at": 4})
        assert _wait_until(lambda: not server.FOLDING["on"])
        assert any(ev.get("payload") == "live-B" for ev in server.EVENTS)
        assert server.EVENTS[-1]["payload"] == {"pdb": "LIVE_B"}

        # A stale stop for Fold 2 after it already finished does nothing
        assert w.stop(expected_gen=server.FOLDING["gen"]) is False
        assert server.EVENTS[-1]["payload"] == {"pdb": "LIVE_B"}

        # Fold 3 reuses resident Worker B -> events still publish and complete cleanly
        with server.MAIL_LOCK:
            server.FOLDING["gen"] += 1
            server.FOLDING["on"] = True
        w.fold({"job": "B2"})
        proc_b.emit({"kind": "result", "payload": {"pdb": "LIVE_B2"}, "at": 5})
        assert _wait_until(lambda: not server.FOLDING["on"])
        assert server.EVENTS[-1]["payload"] == {"pdb": "LIVE_B2"}

        # Mid-fold crash on active Worker B emits exit error and lowers FOLDING["on"]
        with server.MAIL_LOCK:
            server.FOLDING["gen"] += 1
            server.FOLDING["on"] = True
        w.fold({"job": "B3"})
        proc_b.close_stdout()
        readers[1].join(timeout=2.0)
        assert server.FOLDING["on"] is False
        assert server.EVENTS[-1]["payload"] == {"error": "the native worker exited"}
    finally:
        for p in procs:
            p.cleanup()


def test_bioemu2_lag_validation_non_vacuous_with_positive_control(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "WORK", str(tmp_path))
    monkeypatch.setattr(worker, "emit", lambda *_a, **_k: None)
    monkeypatch.setattr(worker, "dev", lambda *_a, **_k: None)
    monkeypatch.setattr(worker, "model_weights", lambda *_a: ["/w"])
    monkeypatch.setattr(worker, "binary", lambda name: f"/bin/{name}")
    monkeypatch.setattr(worker, "featuriser", lambda name: f"/stub/{name}")
    monkeypatch.setattr(worker, "local_ccd", lambda: [])
    seen = []
    monkeypatch.setattr(worker, "featurise", lambda cmd, *_a, **_k: seen.append(cmd))

    wk = worker.Worker.__new__(worker.Worker)
    wk.device = "test"
    wk.server_for = lambda *_a, **_k: object()

    for bad_lag in (0, "0", -1, float("nan"), "nan", float("inf"), "inf", "bad", False, True):
        with pytest.raises(worker.Refused, match="the propagation lag must be a positive number of nanoseconds"):
            wk.bioemu2(
                {"bioemu2Frame": "ATOM\n", "job": "{}"},
                {"bioemu2-mode": "propagate", "bioemu2-lag": bad_lag},
                [], "/dev/null", 1, 1, None, [], None,
            )
    assert seen == []
    assert not (tmp_path / "frame.pdb").exists()

    for good_lag, expected_flag in ((1, "--lag-ns=1.0"), (2, "--lag-ns=2.0"), ("2.5", "--lag-ns=2.5"), (None, "--lag-ns=1.0")):
        wk.bioemu2(
            {"bioemu2Frame": "ATOM\n", "job": "{}"},
            {"bioemu2-mode": "propagate", "bioemu2-lag": good_lag},
            [], "/dev/null", 1, 1, None, [], None,
        )
        assert expected_flag in seen[-1]
