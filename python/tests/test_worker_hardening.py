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
