"""Regression tests for Worker WORK validation, server generation ownership, and BioEmu-2 lag checks."""
import json
import os
import subprocess
import threading
import time

import pytest

from localfold import server, worker


class _PipeProc:
    """Minimal Popen double backed by real OS pipes so _read runs on a real blocking thread."""

    def __init__(self, wait_fn=None):
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        self._in_r = os.fdopen(in_r, "r", buffering=1)
        self.stdin = os.fdopen(in_w, "w", buffering=1)
        self.stdout = os.fdopen(out_r, "r", buffering=1)
        self._out_w = os.fdopen(out_w, "w", buffering=1)
        self.pid = 999999
        self._alive = True
        self._wait_fn = wait_fn
        self.wait_timeouts = []

    def poll(self):
        return None if self._alive else 0

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        if self._wait_fn is not None:
            return self._wait_fn(timeout)
        return 0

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
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": "bad"}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [123]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": ""}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": "   "}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": 123}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": null}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcifPath": "/tmp/t.cif"}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": "data_x", "mmcifPath": "/tmp/t.cif"}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": null, "mmcifPath": "/tmp/t.cif"}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": "data_x", "queryIndices": []}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": "data_x", "templateIndices": []}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": "data_x", "queryIndices": null, "templateIndices": null}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": "data_x", "queryIndices": null}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": "data_x", "templateIndices": null}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": "data_x", "queryIndices": [0, 1], "templateIndices": [0]}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": "data_x", "queryIndices": [-1], "templateIndices": [0]}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": "data_x", "queryIndices": [true], "templateIndices": [0]}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "templates": [{"mmcif": "data_x", "queryIndices": [0], "templateIndices": null}]}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "unpairedMsa": 123}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "pairedMsa": []}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "unpairedMsaPath": "/tmp/a.a3m"}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "unpairedMsaPath": ""}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"sequence": "ACDE", "pairedMsaPath": "/tmp/p.a3m"}}]}'},
    {"family": "af3", "job": '{"sequences": [{"rna": {"sequence": "ACGU", "unpairedMsa": {}}}]}'},
    {"family": "af3", "job": '{"sequences": [{"rna": {"sequence": "ACGU", "unpairedMsaPath": "/tmp/r.a3m"}}]}'},
    {"family": "af3", "job": '{"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}]}',
     "controls": {"msa-mode": "upload"}, "msas": {"unpaired": [">q\nACDE\n", ">q\nACDE\n"]}},
    {"family": "af3", "job": '{"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}]}',
     "controls": {"msa-mode": "upload"}, "msas": {"unpaired": [">q\nACDE\n"], "paired": [">q\nACDE\n", ">q\nACDE\n"]}},
    {"family": "af3", "job": '{"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}]}',
     "controls": {"msa-mode": "upload"}, "msas": {"merged": ">q\nACDE\n", "unpaired": [">q\nACDE\n"]}},
    {"family": "af3", "job": '{"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}, {"protein": {"id": "B", "sequence": "FGHI"}}]}',
     "controls": {"msa-mode": "upload"}, "msas": {"unpaired": [">q\nACDE\n", None]}},
    {"family": "af3", "job": '{"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}, {"protein": {"id": "B", "sequence": "FGHI"}}]}',
     "controls": {"msa-mode": "upload"}, "msas": {"unpaired": [">q\nACDE\n", ""]}},
    {"family": "af3", "job": '{"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}, {"protein": {"id": "B", "sequence": "FGHI"}}]}',
     "controls": {"msa-mode": "upload"}, "msas": {"unpaired": [">q\nACDE\n", "   "]}},
    {"family": "af3", "job": '{"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}, {"protein": {"id": "B", "sequence": "FGHI"}}]}',
     "controls": {"msa-mode": "upload"}, "msas": {"unpaired": [">q\nACDE\n", ">q\nFGHI\n"], "paired": [">q\nACDE\n", None]}},
    {"family": "af3", "job": '{"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}, {"protein": {"id": "B", "sequence": "FGHI"}}]}',
     "controls": {"msa-mode": "upload"}, "msas": {"unpaired": [">q\nACDE\n", ">q\nFGHI\n"], "paired": [">q\nACDE\n", ""]}},
    {"family": "af3", "job": '{"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}]}',
     "controls": {"msa-mode": "upload"}, "msas": {"unpaired": ["   "]}},
    {"family": "af3", "job": "{}", "controls": {"msa-mode": "paste", "msa-text": "   "}},
    {"family": "af3", "job": "{}", "entities": "not-a-list"},
    {"family": "af3", "job": "{}", "entities": None},
    {"family": "af3", "job": "{}", "entities": [{"type": "protein", "template": "bad"}]},
    {"family": "af3", "job": "{}", "entities": [{"type": "protein", "template": {"kind": 123}}]},
    {"family": "af3", "job": "{}", "entities": [{"type": "protein", "template": {"kind": "upload", "text": 99}}]},
    {"family": "af3", "job": "{}", "controls": {"msa-mode": "upload"}},
    {"family": "af3", "job": "{}", "controls": {"msa-mode": "upload"}, "msas": {}},
    {"family": "af3", "job": "{}", "controls": {"msa-mode": "upload"}, "msas": {"unpaired": []}},
    {"family": "af3", "job": "{}", "controls": {"msa-mode": "upload"}, "msas": "not-a-dict"},
    {"family": "af3", "job": "{}", "controls": {"msa-mode": "paste", "msa-text": ""}},
    {"family": "af3", "job": "{}", "controls": {"msa-mode": "bogus"}},
    {"family": "bioemu2", "job": "{}", "bioemu2Frame": "ATOM\n",
     "controls": {"bioemu2-mode": "propagate", "bioemu2-lag": 0}},
    {"family": "bioemu2", "job": "{}", "bioemu2Frame": "ATOM\n",
     "controls": {"bioemu2-mode": "propagate", "bioemu2-lag": -1}},
    {"family": "bioemu2", "job": "{}", "bioemu2Frame": "ATOM\n",
     "controls": {"bioemu2-mode": "propagate", "bioemu2-lag": "nan"}},
    {"family": "bioemu2", "job": "{}", "bioemu2Frame": "ATOM\n",
     "controls": {"bioemu2-mode": "propagate", "bioemu2-lag": True}},
    {"family": "bioemu2", "job": "{}", "controls": {"bioemu2-mode": "propagate", "bioemu2-lag": 1}},
    {"family": "ef2", "job": "{}",
     "entities": [{"type": "protein", "template": {"kind": "upload", "text": "ATOM\n"}}]},
    {"family": "monomer-3", "job": "{}",
     "entities": [{"type": "protein", "template": {"kind": "upload", "text": "ATOM\n"}}]},
    {"family": "af3", "job": "{}", "controls": {"msa-mode": "none"},
     "entities": [{"type": "protein", "template": {"kind": "search"}}]},
])
def test_worker_fold_validates_before_clearing_work(tmp_path, monkeypatch, bad_job):
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    sentinel = work_dir / "sentinel.txt"
    sentinel.write_text("do-not-delete")
    rmtree_calls = []
    monkeypatch.setattr(worker, "WORK", str(work_dir))
    monkeypatch.setattr(worker, "emit", lambda *_a, **_k: None)
    monkeypatch.setattr(worker.shutil, "rmtree", lambda *a, **k: rmtree_calls.append(a))

    wk = worker.Worker.__new__(worker.Worker)
    wk.device = "test"
    wk.sweep = None
    with pytest.raises(worker.Refused):
        wk.fold(bad_job)
    assert rmtree_calls == []
    assert sentinel.exists() and sentinel.read_text() == "do-not-delete"


def test_worker_validate_fold_request_accepts_valid_inline_templates_and_msas():
    valid_job = {
        "family": "af3",
        "job": json.dumps({
            "sequences": [{
                "protein": {
                    "id": "A",
                    "sequence": "ACDE",
                    "unpairedMsa": ">q\nACDE\n",
                    "pairedMsa": "",
                    "unpairedMsaPath": None,
                    "pairedMsaPath": None,
                    "templates": [
                        {"mmcif": "data_t\n", "mmcifPath": None, "queryIndices": [0, 1], "templateIndices": [0, 1]},
                        {"mmcif": "data_empty\n", "queryIndices": [], "templateIndices": None},
                    ],
                },
            }, {
                "protein": {"id": "B", "sequence": "FGHI"},
            }],
        }),
        "controls": {"msa-mode": "upload"},
        "msas": {"unpaired": [">q\nACDE\n", ">q\nFGHI\n"], "paired": ["", ""]},
    }
    parsed = worker._validate_fold_request(valid_job)
    assert parsed[1] == "af3"
    assert parsed[6] == "upload"


def test_server_delayed_stopped_worker_cannot_clear_active_worker(monkeypatch):
    monkeypatch.setattr(server, "EVENTS", [])
    monkeypatch.setattr(server, "EVENT_BASE", 0)
    monkeypatch.setattr(server, "FOLDING", {"on": False, "gen": 0})
    monkeypatch.setattr(server, "kill_group", lambda proc: None)
    assert not hasattr(server.Worker, "_next_seq")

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
        assert w.fold({"job": "A"}, expected_gen=gen_a) is True
        proc_a = procs[0]

        # Stop Fold 1 (Worker A's stdout stays open to simulate buffered delayed lines)
        assert w.stop(expected_gen=gen_a) is True
        assert server.FOLDING["on"] is False

        # Fold 2 starts on Worker B
        with server.MAIL_LOCK:
            server.FOLDING["gen"] += 1
            gen_b = server.FOLDING["gen"]
            server.FOLDING["on"] = True
        assert w.fold({"job": "B"}, expected_gen=gen_b) is True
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
        assert w.stop(expected_gen=gen_b) is False
        assert server.EVENTS[-1]["payload"] == {"pdb": "LIVE_B"}

        # Fold 3 reuses resident Worker B -> events still publish and complete cleanly
        with server.MAIL_LOCK:
            server.FOLDING["gen"] += 1
            gen_b2 = server.FOLDING["gen"]
            server.FOLDING["on"] = True
        assert w.fold({"job": "B2"}, expected_gen=gen_b2) is True
        proc_b.emit({"kind": "result", "payload": {"pdb": "LIVE_B2"}, "at": 5})
        assert _wait_until(lambda: not server.FOLDING["on"])
        assert server.EVENTS[-1]["payload"] == {"pdb": "LIVE_B2"}

        # Mid-fold crash on active Worker B emits exit error and lowers FOLDING["on"]
        with server.MAIL_LOCK:
            server.FOLDING["gen"] += 1
            gen_b3 = server.FOLDING["gen"]
            server.FOLDING["on"] = True
        assert w.fold({"job": "B3"}, expected_gen=gen_b3) is True
        proc_b.close_stdout()
        readers[1].join(timeout=2.0)
        assert server.FOLDING["on"] is False
        assert server.EVENTS[-1]["payload"] == {"error": "the native worker exited"}
    finally:
        for p in procs:
            p.cleanup()


def test_server_stale_admitted_fold_is_rejected_without_spawning_or_clearing_active_fold(monkeypatch):
    import http.client

    monkeypatch.setattr(server, "EVENTS", [])
    monkeypatch.setattr(server, "EVENT_BASE", 0)
    monkeypatch.setattr(server, "FOLDING", {"on": False, "gen": 0})
    monkeypatch.setattr(server, "kill_group", lambda proc: None)

    procs = [_PipeProc()]
    readers = []
    started_count = [0]
    fold_a_entered = threading.Event()
    release_fold_a = threading.Event()

    class PausedFirstFoldWorker(server.Worker):
        def _start(self):
            started_count[0] += 1
            self.proc_id += 1
            proc_id = self.proc_id
            proc = procs[started_count[0] - 1]
            self.proc = proc
            t = threading.Thread(target=self._read, args=(proc, proc_id), daemon=True)
            readers.append(t)
            t.start()

        def fold(self, payload, expected_gen=None):
            if payload.get("job") == "A":
                fold_a_entered.set()
                release_fold_a.wait(timeout=5.0)
            return super().fold(payload, expected_gen=expected_gen)

    w = PausedFirstFoldWorker()
    httpd = server.serve(0, "tok", "127.0.0.1", w, {}, local=False)
    port = httpd.server_address[1]
    srv = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv.start()

    def post(body):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/in", body=json.dumps(body),
                     headers={"X-LocalFold-Token": "tok", "Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read().decode())
        conn.close()
        return resp.status, data

    try:
        # 1. Start Fold A: admitted under MAIL_LOCK, then paused right before Worker.fold acquires worker.lock
        res_a = {}
        t_a = threading.Thread(target=lambda: res_a.update(out=post({"op": "fold", "payload": {"job": "A"}})))
        t_a.start()
        assert fold_a_entered.wait(timeout=2.0)
        assert server.FOLDING["on"] is True
        assert started_count[0] == 0

        # 2. Stop Fold A while it is paused after admission
        assert post({"op": "stop"})[0] == 200
        assert server.FOLDING["on"] is False
        assert started_count[0] == 0

        # 3. Start Fold B -> succeeds, spawns one worker, writes {"job": "B"}
        assert post({"op": "fold", "payload": {"job": "B"}})[0] == 200
        assert server.FOLDING["on"] is True
        assert started_count[0] == 1
        gen_b = server.FOLDING["gen"]

        # 4. Resume Fold A -> stale expected_gen is rejected (409), does NOT spawn, send, or clear B's FOLDING["on"]
        release_fold_a.set()
        t_a.join(timeout=2.0)
        assert not t_a.is_alive()
        assert res_a["out"][0] == 409
        assert started_count[0] == 1
        assert server.FOLDING["on"] is True
        assert server.FOLDING["gen"] == gen_b

        # Verify worker stdin received ONLY Fold B, never Fold A
        assert json.loads(procs[0]._in_r.readline()) == {"job": "B"}

        # Verify direct stale dispatch when idle also does not spawn
        procs[0].emit({"kind": "result", "payload": {"pdb": "LIVE_B"}, "at": 1})
        assert _wait_until(lambda: not server.FOLDING["on"])
        assert server.EVENTS[-1]["payload"] == {"pdb": "LIVE_B"}
        assert w.fold({"job": "STALE_IDLE"}, expected_gen=gen_b) is False
        assert started_count[0] == 1
    finally:
        release_fold_a.set()
        httpd.shutdown()
        httpd.server_close()
        procs[0].close_stdout()
        for t in readers:
            t.join(timeout=2.0)
        for p in procs:
            p.cleanup()


def test_server_concurrent_stops_cannot_admit_fold_during_kill_group(monkeypatch):
    import http.client

    monkeypatch.setattr(server, "EVENTS", [])
    monkeypatch.setattr(server, "EVENT_BASE", 0)
    monkeypatch.setattr(server, "FOLDING", {"on": False, "gen": 0, "stopping": False})

    kill_entered = threading.Event()
    release_kill = threading.Event()
    kill_calls = []

    def slow_kill(proc):
        kill_calls.append(proc)
        kill_entered.set()
        release_kill.wait(timeout=5.0)

    monkeypatch.setattr(server, "kill_group", slow_kill)

    procs = [_PipeProc(), _PipeProc()]
    readers = []
    started_count = [0]

    class ControlledWorker(server.Worker):
        def _start(self):
            started_count[0] += 1
            self.proc_id += 1
            proc_id = self.proc_id
            proc = procs[started_count[0] - 1]
            self.proc = proc
            t = threading.Thread(target=self._read, args=(proc, proc_id), daemon=True)
            readers.append(t)
            t.start()

    w = ControlledWorker()
    httpd = server.serve(0, "tok", "127.0.0.1", w, {}, local=False)
    port = httpd.server_address[1]
    srv = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv.start()

    def post(body):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/in", body=json.dumps(body),
                     headers={"X-LocalFold-Token": "tok", "Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read().decode())
        conn.close()
        return resp.status, data

    try:
        assert post({"op": "fold", "payload": {"job": "A"}})[0] == 200
        assert started_count[0] == 1
        assert server.FOLDING["on"] is True

        stop1_out, stop2_out = {}, {}
        t_stop1 = threading.Thread(target=lambda: stop1_out.update(res=post({"op": "stop"})))
        t_stop1.start()
        assert kill_entered.wait(timeout=2.0)

        # Second concurrent stop must serialize behind kill_group and never clear FOLDING["on"] early
        t_stop2 = threading.Thread(target=lambda: stop2_out.update(res=post({"op": "stop"})))
        t_stop2.start()
        time.sleep(0.05)
        assert server.FOLDING["on"] is True
        assert server.FOLDING["stopping"] is True
        assert t_stop2.is_alive()

        # Fold B must be refused (429) while Worker A's kill_group is still running
        status_b, _ = post({"op": "fold", "payload": {"job": "B"}})
        assert status_b == 429
        assert started_count[0] == 1

        # Releasing kill_group finishes both stops cleanly with exactly one "stopped" result
        release_kill.set()
        t_stop1.join(timeout=2.0)
        t_stop2.join(timeout=2.0)
        assert not t_stop1.is_alive() and not t_stop2.is_alive()
        assert stop1_out["res"][0] == 200 and stop2_out["res"][0] == 200
        assert server.FOLDING["on"] is False
        assert server.FOLDING["stopping"] is False
        assert len(kill_calls) == 1
        stopped_events = [ev for ev in server.EVENTS if ev.get("payload") == {"error": "stopped"}]
        assert len(stopped_events) == 1

        # Now Fold B is admitted cleanly
        assert post({"op": "fold", "payload": {"job": "B"}})[0] == 200
        assert started_count[0] == 2
        assert server.FOLDING["on"] is True
    finally:
        release_kill.set()
        httpd.shutdown()
        httpd.server_close()
        for p in procs:
            p.close_stdout()
        for t in readers:
            t.join(timeout=2.0)
        for p in procs:
            p.cleanup()


def test_server_stop_waits_for_process_exit_and_blocks_admission_on_teardown_failure(monkeypatch):
    import http.client

    def run_server_with(procs, kill_fn):
        monkeypatch.setattr(server, "EVENTS", [])
        monkeypatch.setattr(server, "EVENT_BASE", 0)
        monkeypatch.setattr(server, "FOLDING", {"on": False, "gen": 0, "stopping": False})
        monkeypatch.setattr(server, "kill_group", kill_fn)
        readers = []
        started = [0]

        class ControlledWorker(server.Worker):
            def _start(self):
                started[0] += 1
                self.proc_id += 1
                proc = procs[started[0] - 1]
                self.proc = proc
                t = threading.Thread(target=self._read, args=(proc, self.proc_id), daemon=True)
                readers.append(t)
                t.start()

        w = ControlledWorker()
        httpd = server.serve(0, "tok", "127.0.0.1", w, {}, local=False)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

        def post(body):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/in", body=json.dumps(body),
                         headers={"X-LocalFold-Token": "tok", "Content-Type": "application/json"})
            resp = conn.getresponse()
            data = json.loads(resp.read().decode())
            conn.close()
            return resp.status, data

        def close():
            httpd.shutdown()
            httpd.server_close()
            for p in procs:
                p.close_stdout()
            for t in readers:
                t.join(timeout=2.0)
            for p in procs:
                p.cleanup()

        return w, started, post, close

    # 1. stop() waits for proc.wait(timeout=5) AFTER kill_group returns before clearing FOLDING or admitting next fold
    wait_entered = threading.Event()
    release_wait = threading.Event()
    kill_done = threading.Event()

    def slow_wait(timeout):
        assert kill_done.is_set()
        wait_entered.set()
        release_wait.wait(timeout=5.0)
        return -9

    procs = [_PipeProc(wait_fn=slow_wait), _PipeProc()]
    w, started, post, close = run_server_with(procs, lambda _p: kill_done.set())
    try:
        assert post({"op": "fold", "payload": {"job": "A"}})[0] == 200
        stop_out = {}
        t_stop = threading.Thread(target=lambda: stop_out.update(res=post({"op": "stop"})))
        t_stop.start()
        assert wait_entered.wait(timeout=2.0)
        assert procs[0].wait_timeouts == [server.STOP_TIMEOUT]
        assert server.FOLDING["on"] is True
        assert server.FOLDING["stopping"] is True
        assert not any(ev.get("payload") == {"error": "stopped"} for ev in server.EVENTS)
        assert post({"op": "fold", "payload": {"job": "B"}})[0] == 429
        assert started[0] == 1

        release_wait.set()
        t_stop.join(timeout=2.0)
        assert stop_out["res"][0] == 200
        assert server.FOLDING["on"] is False
        assert server.FOLDING["stopping"] is False
        assert server.EVENTS[-1]["payload"] == {"error": "stopped"}
        assert post({"op": "fold", "payload": {"job": "B"}})[0] == 200
        assert started[0] == 2
    finally:
        release_wait.set()
        close()

    # 2. Failed kill_group does NOT publish "stopped" and does NOT reopen admission
    procs = [_PipeProc()]
    w, started, post, close = run_server_with(procs, lambda _p: (_ for _ in ()).throw(OSError("EPERM")))
    try:
        assert post({"op": "fold", "payload": {"job": "A"}})[0] == 200
        status, data = post({"op": "stop"})
        assert status == 500 and "EPERM" in data["error"]
        assert server.FOLDING["on"] is True
        assert server.FOLDING["stopping"] is True
        assert not any(ev.get("payload") == {"error": "stopped"} for ev in server.EVENTS)
        assert post({"op": "fold", "payload": {"job": "B"}})[0] == 429
        assert post({"op": "stop"})[0] == 500
        assert started[0] == 1
    finally:
        close()

    # 3. proc.wait(timeout=5) timeout does NOT publish "stopped" and does NOT reopen admission,
    #    and a retry stop recovers once the process actually exits
    should_timeout = [True]

    def flaky_wait(timeout):
        if should_timeout[0]:
            raise subprocess.TimeoutExpired(cmd=["worker"], timeout=timeout)
        return -9

    procs = [_PipeProc(wait_fn=flaky_wait), _PipeProc()]
    w, started, post, close = run_server_with(procs, lambda _p: None)
    try:
        assert post({"op": "fold", "payload": {"job": "A"}})[0] == 200
        status, data = post({"op": "stop"})
        assert status == 500 and "timed out" in data["error"]
        assert server.FOLDING["on"] is True
        assert server.FOLDING["stopping"] is True
        assert not any(ev.get("payload") == {"error": "stopped"} for ev in server.EVENTS)
        assert post({"op": "fold", "payload": {"job": "B"}})[0] == 429
        assert started[0] == 1

        should_timeout[0] = False
        assert post({"op": "stop"})[0] == 200
        assert server.FOLDING["on"] is False
        assert server.FOLDING["stopping"] is False
        assert server.EVENTS[-1]["payload"] == {"error": "stopped"}
        assert post({"op": "fold", "payload": {"job": "B"}})[0] == 200
        assert started[0] == 2
    finally:
        close()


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


def test_server_http_body_and_fold_failure_validation(monkeypatch):
    import http.client

    monkeypatch.setattr(server, "EVENTS", [])
    monkeypatch.setattr(server, "EVENT_BASE", 0)
    monkeypatch.setattr(server, "FOLDING", {"on": False, "gen": 0, "stopping": False})

    class FailingWorker(server.Worker):
        def fold(self, payload, expected_gen=None):
            raise OSError("broken")

    w = FailingWorker()
    assert w.stop() is True and w.seq == 1
    httpd = server.serve(0, "tok", "127.0.0.1", w, {}, local=False)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def post(raw, content_length=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        headers = {"X-LocalFold-Token": "tok", "Content-Type": "application/json"}
        if content_length is not None:
            headers["Content-Length"] = str(content_length)
            conn.putrequest("POST", "/in")
            for k, v in headers.items():
                conn.putheader(k, v)
            conn.endheaders()
        else:
            conn.request("POST", "/in", body=raw, headers=headers)
        resp = conn.getresponse()
        resp.read()
        conn.close()
        return resp.status

    try:
        for raw in ("[]", "null", "123", '"x"'):
            assert post(raw) == 400
        assert post("", content_length=-5) == 400
        assert post(json.dumps({"op": "fold", "payload": [1]})) == 400
        assert post(json.dumps({"op": "fold", "payload": {}})) == 500
        assert server.FOLDING["on"] is False
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.parametrize("bad_name", [
    "pass-bad.pdb", "pass-0-of-0.pdb", "contacts-bad.u8", "contacts-0-of-0.u8", "frame-bad.pdb", "frame-1-bad.pdb",
])
def test_worker_stream_ignores_malformed_filenames(bad_name):
    wk = worker.Worker.__new__(worker.Worker)
    wk.device = "test"
    wk.stream(bad_name, "/none", "af3", "af3", 10)


@pytest.mark.parametrize("chain", ["A", "AA", "long_chain"])
@pytest.mark.parametrize("port", ["af3", "ef2"])
@pytest.mark.parametrize("clash,score", [(True, -99.2), (False, 0)])
def test_worker_collect_numbering_chain_ids_and_scores(tmp_path, chain, port, clash, score):
    wk = worker.Worker.__new__(worker.Worker)
    wk.device = "test"
    job = dict(residueNumbering={chain: [101, 104]}, modelResidueNumbering={chain: [1, 4]})
    pdb = tmp_path / "fold.pdb"
    pdb.write_text("".join(f"ATOM      1  CA  GLY A{r:4d}    {0:8.3f}{0:8.3f}{0:8.3f}  1.00{b:6.2f}\n"
                           for r, b in [(101, 87), (104, 71), (104, 82)]))
    ids = [101, 104, 104]
    data = dict(token_chain_ids=[chain] * 3, token_res_ids=[1, 4, 4] if port == "ef2" else ids)
    if chain != "A":
        data["atom_chain_ids"] = [chain] * 3
    (tmp_path / "fold_confidences.json").write_text(json.dumps(data))
    (tmp_path / "fold_summary_confidences.json").write_text(json.dumps(
        dict(iptm=0.8, ptm=0.8, ranking_score=score, has_clash=clash)))
    result = wk.collect(str(pdb), port, port, {"job": json.dumps(job)}, 1)
    assert result["tokens"] == {"chainIds": [chain] * 3, "resIds": ids}
    confidence = result["confidence"]
    assert confidence["plddt"] == [87, 71, 82]
    assert confidence["rankingScore"] == confidence["multimerScore"] == score
    assert confidence["hasClash"] is clash


def test_worker_pdb_atoms_bad_atom_count():
    with pytest.raises(ValueError, match="atom_chain_ids"):
        worker.pdb_atoms("", ["AA"])


@pytest.mark.parametrize("positions", [[1], [1, 1], [1, 5]])
def test_worker_inconsistent_model_positions(positions):
    job = dict(modelResidueNumbering={"Q": positions}, residueNumbering={"Q": [101, 104]})
    with pytest.raises(ValueError, match="residue"):
        worker.author_ids(job, ["Q"], [4])


@pytest.mark.parametrize("key", ["residueNumbering", "modelResidueNumbering"])
@pytest.mark.parametrize("values", [None, 1, "12", {}, [True], [1.5], ["1"], [[]], [1, 1], [1, 2, 3]])
def test_worker_invalid_chain_numbering_refused(key, values):
    job = {"residueNumbering": {"Q": [101]}, "modelResidueNumbering": {"Q": [1]}}
    job[key]["Q"] = values
    with pytest.raises(worker.Refused, match="Q"):
        worker._validate_fold_request({"family": "ef2", "job": json.dumps(job)})


@pytest.mark.parametrize("family", ["ef2-fast-600m", "ef2-fast-300m"])
@pytest.mark.parametrize("steps", [None, 15, 64, 200])
@pytest.mark.parametrize("length,ligand", [(1, False), (1, True), (2048, False), (2049, False)])
def test_worker_ef2_schedule_and_aliases(family, steps, length, ligand):
    sequences = [{"protein": {"sequence": "A" * length}}] + [{"ligand": {}}] * ligand
    job = {"job": json.dumps(dict(sequences=sequences)), "schedule": {"steps": steps}}
    alias = "esmfold2_lm" + family.split("-")[-1]
    assert worker._validate_fold_request(dict(job, family=alias))[1] == family
    assert worker._ef2_steps(job, family) == max(steps or 200, 64 if ligand or length > 2048 else 0)


@pytest.mark.parametrize("sampler", ["edm", "edm_gd", "edm_fk", "edm_fkc"])
@pytest.mark.parametrize("steps", [1, 2])
def test_worker_bioemu2_propagation(sampler, steps):
    controls = {"bioemu2-mode": "propagate", "bioemu2-sampler": sampler, "bioemu2-propagation-steps": str(steps)}
    job = {"bioemu2Frame": "frame"}
    if steps > 1 and sampler.startswith("edm_fk"):
        with pytest.raises(worker.Refused, match=sampler):
            worker._validate_bioemu2(job, controls)
    else:
        assert worker._validate_bioemu2(job, controls) == ("propagate", sampler, "frame", 1, steps)


@pytest.mark.parametrize("sampler", ["edm", "edm_gd", "edm_fk", "edm_fkc"])
@pytest.mark.parametrize("steps", [True, False, None, "", "bad", [], {}, 1.5, 0, "-1"])
def test_worker_bioemu2_bad_propagation_count(sampler, steps):
    controls = {"bioemu2-mode": "propagate", "bioemu2-sampler": sampler, "bioemu2-propagation-steps": steps}
    with pytest.raises(worker.Refused, match="propagation-steps"):
        worker._validate_bioemu2({"bioemu2Frame": "frame"}, controls)


@pytest.mark.parametrize("name", ["protenix1", "protenix_v1", "protenix2", "protenix_v2"])
def test_worker_protenix_version(name):
    request = {"job": "{}", "family": name}
    if name in ("protenix2", "protenix_v2"):
        assert worker._validate_fold_request(request)[1:3] == ("protenix2", "af3")
    else:
        with pytest.raises(worker.Refused, match="protenix2"):
            worker._validate_fold_request(request)


@pytest.mark.parametrize("key", ["mapping", "queryIndices", "templateIndices"])
@pytest.mark.parametrize("kind,text,value", [("none", "data_x", []), ("upload", "", []), ("upload", "data_x", None)])
def test_worker_inactive_template_mapping(key, kind, text, value):
    template = {"kind": kind, "text": text, key: value}
    worker._validate_fold_request({"job": "{}", "entities": [dict(type="protein", template=template, templates=[template])]})


@pytest.mark.parametrize("plural", [False, True])
@pytest.mark.parametrize("mapping", [{"mapping": [[4, 0]]}, {"mapping": []}, {"queryIndices": [4]}, {"templateIndices": [0]}])
def test_worker_rejects_mapped_template(mapping, plural):
    template = dict(kind="upload", text="data_x", **mapping)
    entity = dict(type="protein", templates=[{}, template]) if plural else dict(type="protein", template=template)
    with pytest.raises(worker.Refused, match="mappings"):
        worker._validate_fold_request({"job": "{}", "entities": [entity]})


@pytest.mark.parametrize("templates", [{}, "bad", [None], [1], [{"kind": []}], [{"source": 1}], [{"text": False}]])
def test_worker_malformed_plural_templates(templates):
    with pytest.raises(worker.Refused, match="template"):
        worker._validate_fold_request({"job": "{}", "entities": [{"templates": templates}]})


@pytest.mark.parametrize("depth", [128, 512])
@pytest.mark.parametrize("template", [False, True])
def test_worker_af2_msa_budget(tmp_path, monkeypatch, depth, template):
    wk = worker.Worker.__new__(worker.Worker)
    wk.device, wk.sweep = "test", None
    monkeypatch.setattr(worker, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(worker, "model_weights", lambda *_: ["bundle"])
    monkeypatch.setattr(worker, "binary", str)
    monkeypatch.setattr(worker, "featuriser", str)
    monkeypatch.setattr(wk, "server_for", lambda *_: None)

    def capture(args, *_):
        if args[0] == "resolve-templates":
            return '[{"kind":"upload","chain":0,"file":"x","chainId":"A","source":"x"}]'
        assert f"--max-msa={508 if template and depth == 512 else depth}" in args
        raise StopIteration

    monkeypatch.setattr(worker, "featurise", capture)
    entities = [dict(type="protein", template=dict(kind="upload", text="data_x"))] if template else []
    with pytest.raises(StopIteration):
        wk.fold(dict(job="{}", family="monomer", entities=entities, controls={"max-msa": str(depth)}))
