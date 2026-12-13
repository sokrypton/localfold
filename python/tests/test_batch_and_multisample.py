"""Pipelined batching, eager startup, and native multi-sample/multi-seed support."""
import json
from pathlib import Path
import sys
import threading
import time

import pytest
from localfold import annotated_cif as bridge


def _make_stub_runner(tmp_path, monkeypatch, model="af3"):
    weights = tmp_path / "weights"
    weights.mkdir(exist_ok=True)
    for comp in ("esmc", "esmc_300m", "esmc_600m", "esm2"):
        (tmp_path / comp).mkdir(exist_ok=True)
    monkeypatch.setattr(bridge.runtime, "runtime_directory", lambda _: tmp_path)
    monkeypatch.setattr(bridge.runtime, "ccd_path", lambda _: tmp_path / "components.cif")
    monkeypatch.setattr(bridge.runtime, "featurisers", lambda *_: tmp_path)
    return bridge.ModelRunner(model, weights)


def test_fold_batch_overlaps_prepare_gpu_and_finalize(tmp_path, monkeypatch):
    with _make_stub_runner(tmp_path, monkeypatch) as runner:
        events = []
        gpu_active = threading.Event()
        overlap_seen = {"prepare_during_gpu": False, "finalize_during_gpu": False}

        def fake_prepare(source, output_dir, **kwargs):
            name = kwargs.get("name") or Path(source).stem
            events.append(("prepare_start", name))
            if gpu_active.is_set():
                overlap_seen["prepare_during_gpu"] = True
            time.sleep(0.03)
            events.append(("prepare_end", name))
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            return {"output": out, "data": out / "native_input", "job": out / "job.json",
                    "request_name": name, "destination": out / f"{name}_model.cif", "job_flags": []}

        def fake_gpu(prepared):
            name = prepared["request_name"]
            events.append(("gpu_start", name))
            gpu_active.set()
            time.sleep(0.05)
            gpu_active.clear()
            events.append(("gpu_end", name))

        def fake_finalize(prepared, *, save_full_outputs=True):
            name = prepared["request_name"]
            events.append(("finalize_start", name))
            if gpu_active.is_set():
                overlap_seen["finalize_during_gpu"] = True
            time.sleep(0.03)
            events.append(("finalize_end", name))

        monkeypatch.setattr(runner, "_prepare", fake_prepare)
        monkeypatch.setattr(runner, "_run_gpu", fake_gpu)
        monkeypatch.setattr(runner, "_finalize", fake_finalize)

        requests = [
            {"source": tmp_path / f"in_{i}.cif", "output_dir": tmp_path / f"out_{i}", "name": f"job{i}"}
            for i in range(4)
        ]
        t0 = time.monotonic()
        errors = runner.fold_batch(requests, prefetch=True)
        pipelined_s = time.monotonic() - t0
        assert errors == [None, None, None, None]
        assert sum(1 for ev, _ in events if ev == "finalize_end") == 4
        assert overlap_seen["prepare_during_gpu"]
        assert overlap_seen["finalize_during_gpu"]

        t1 = time.monotonic()
        errors_serial = runner.fold_batch(requests, prefetch=False)
        serial_s = time.monotonic() - t1
        assert errors_serial == [None, None, None, None]
        assert pipelined_s < serial_s


def test_fold_batch_continue_on_error_and_reused_dir(tmp_path, monkeypatch):
    with _make_stub_runner(tmp_path, monkeypatch) as runner:
        ran = []

        def fake_prepare(source, output_dir, **kwargs):
            name = kwargs["name"]
            if name == "bad_prep":
                raise RuntimeError("bad input")
            return {"output": Path(output_dir), "data": Path(output_dir), "job": Path(output_dir) / "job.json",
                    "request_name": name, "destination": Path(output_dir) / f"{name}_model.cif", "job_flags": []}

        def fake_gpu(prepared):
            if prepared["request_name"] == "bad_gpu":
                raise RuntimeError("oom")
            ran.append(prepared["request_name"])

        monkeypatch.setattr(runner, "_prepare", fake_prepare)
        monkeypatch.setattr(runner, "_run_gpu", fake_gpu)
        monkeypatch.setattr(runner, "_finalize", lambda *_a, **_k: None)

        requests = [
            {"source": tmp_path / "a.cif", "output_dir": tmp_path / "o0", "name": "ok0"},
            {"source": tmp_path / "b.cif", "output_dir": tmp_path / "o1", "name": "bad_prep"},
            {"source": tmp_path / "c.cif", "output_dir": tmp_path / "o2", "name": "bad_gpu"},
            {"source": tmp_path / "d.cif", "output_dir": tmp_path / "o3", "name": "ok3"},
        ]
        errors = runner.fold_batch(requests, prefetch=True, continue_on_error=True)
        assert errors[0] is None and errors[3] is None
        assert "bad input" in str(errors[1]) and "oom" in str(errors[2])
        assert ran == ["ok0", "ok3"]

        # Reused output_dir safely serializes without racing.
        ran.clear()
        reused = [
            {"source": tmp_path / "a.cif", "output_dir": tmp_path / "same", "name": "r0"},
            {"source": tmp_path / "b.cif", "output_dir": tmp_path / "same", "name": "r1"},
        ]
        assert runner.fold_batch(reused, prefetch=True) == [None, None]
        assert ran == ["r0", "r1"]


@pytest.mark.parametrize("save_full", [True, False])
def test_multisample_and_multiseed_flags_and_outputs(tmp_path, monkeypatch, save_full):
    with _make_stub_runner(tmp_path, monkeypatch, model="protenix_v2") as runner:
        assert runner.model == "protenix2"
        recorded_job_text = []
        finalized_targets = []

        def fake_native(command, _log):
            if command[1] == "prepare-input":
                data = Path(next(x.split("=", 1)[1] for x in command if x.startswith("--out=")))
                (data / "job.json").write_text(json.dumps({"name": "complex", "modelSeeds": [1, 2]}))
            elif command[1] == "finalize-output":
                finalized_targets.append(Path(next(x.split("=", 1)[1] for x in command if x.startswith("--out="))).name)

        def fake_gpu(prepared):
            lines = [str(prepared["data"]), f"--out={prepared['destination']}", *prepared["job_flags"]]
            recorded_job_text.append("\n".join(lines))
            dest = prepared["destination"]
            stem = dest.stem
            out = prepared["output"]
            dest.write_text("best")
            (out / f"{stem}_confidences.json").write_text("{}")
            (out / f"{stem}_summary_confidences.json").write_text("{}")
            (out / f"{stem}_ranking_scores.csv").write_text("seed,sample,ranking_score\n1,0,0.9\n")
            for tag in ("seed1_sample0", "seed1_sample1", "seed2_sample0", "seed2_sample1"):
                (out / f"{stem}_{tag}.cif").write_text(tag)
                (out / f"{stem}_{tag}_confidences.json").write_text("{}")
                (out / f"{stem}_{tag}_summary_confidences.json").write_text("{}")

        monkeypatch.setattr(runner, "_run_native", fake_native)
        monkeypatch.setattr(runner, "_run_gpu", fake_gpu)

        out = tmp_path / f"out_{save_full}"
        runner.fold(tmp_path / "in.cif", out, seeds=[1, 2], num_diffusion_samples=2,
                    num_recycles=4, num_sampling_steps=50, save_full_outputs=save_full)

        job_text = recorded_job_text[0]
        assert "--seeds=1,2" in job_text
        assert "--samples=2" in job_text
        assert "--recycles=4" in job_text
        assert "--steps=50" in job_text
        assert (out / "complex_model.cif").is_file()
        assert (out / "complex_summary_confidences.json").is_file()
        assert (out / "complex_ranking_scores.csv").is_file()
        if save_full:
            assert (out / "complex_confidences.json").is_file()
            assert (out / "complex_seed1_sample0.cif").is_file()
            assert (out / "complex_seed2_sample1_summary_confidences.json").is_file()
            assert len(finalized_targets) == 5
        else:
            assert not (out / "complex_confidences.json").exists()
            assert not list(out.glob("*_sample*.cif"))
            assert finalized_targets == ["complex_model.cif"]


def test_non_af3_refuses_multiseed_and_multisample(tmp_path, monkeypatch):
    with _make_stub_runner(tmp_path, monkeypatch, model="esmfold2") as runner:
        with pytest.raises(ValueError, match="one seed"):
            runner.fold(tmp_path / "in.cif", tmp_path / "out", seeds=[1, 2])
        with pytest.raises(ValueError, match="one sample"):
            runner.fold(tmp_path / "in.cif", tmp_path / "out", num_diffusion_samples=3)


def test_eager_start_and_graceful_quit_shutdown(tmp_path, monkeypatch):
    with _make_stub_runner(tmp_path, monkeypatch) as runner:
        quit_marker = tmp_path / "saw_quit"
        script = (
            "import pathlib, sys, time\n"
            f"d = pathlib.Path({str(runner.directory)!r})\n"
            f"m = pathlib.Path({str(quit_marker)!r})\n"
            "print('serving', flush=True)\n"
            "while True:\n"
            "    q = d / '~quit.job'\n"
            "    if q.exists():\n"
            "        m.write_text(q.read_text())\n"
            "        sys.exit(0)\n"
            "    time.sleep(0.01)\n"
        )
        runner.command = [sys.executable, "-u", "-c", script]
        runner.timeout = 5
        runner.start()
        assert runner.process is not None and runner.process.poll() is None
    assert quit_marker.read_text().strip() == "quit"


def test_fold_batch_redteam_producer_error_and_malformed_requests(tmp_path, monkeypatch):
    with _make_stub_runner(tmp_path, monkeypatch) as runner:
        gpu_started = threading.Event()
        prep_failed = threading.Event()

        def fake_prepare(source, output_dir, **kwargs):
            name = kwargs["name"]
            if name == "bad":
                gpu_started.wait(timeout=2)
                prep_failed.set()
                raise RuntimeError("boom in producer")
            return {"output": Path(output_dir), "data": Path(output_dir), "job": Path(output_dir) / "job.json",
                    "request_name": name, "destination": Path(output_dir) / f"{name}_model.cif", "job_flags": []}

        def fake_gpu(prepared):
            # Hold item 0 in GPU while item 1 fills prepared_q and producer fails on item 2.
            gpu_started.set()
            prep_failed.wait(timeout=2)

        monkeypatch.setattr(runner, "_prepare", fake_prepare)
        monkeypatch.setattr(runner, "_run_gpu", fake_gpu)
        monkeypatch.setattr(runner, "_finalize", lambda *_a, **_k: None)

        reqs = [
            {"source": tmp_path / "a.cif", "output_dir": tmp_path / "o0", "name": "ok0"},
            {"source": tmp_path / "b.cif", "output_dir": tmp_path / "o1", "name": "ok1"},
            {"source": tmp_path / "c.cif", "output_dir": tmp_path / "o2", "name": "bad"},
        ]
        with pytest.raises(RuntimeError, match="boom in producer"):
            runner.fold_batch(reqs, prefetch=True, continue_on_error=False)
        assert gpu_started.is_set() and prep_failed.is_set()

        # Malformed requests (missing source / output_dir) are captured per-item under continue_on_error=True.
        bad_reqs = [
            {"output_dir": tmp_path / "m0"},
            {"source": tmp_path / "m1.cif"},
            {"source": tmp_path / "m2.cif", "output_dir": tmp_path / "m2", "name": "ok"},
        ]
        errs = runner.fold_batch(bad_reqs, prefetch=True, continue_on_error=True)
        assert isinstance(errs[0], (KeyError, TypeError))
        assert isinstance(errs[1], (KeyError, TypeError))
        assert errs[2] is None


def test_seed_validation_and_glob_metachar_sidecars(tmp_path, monkeypatch):
    with _make_stub_runner(tmp_path, monkeypatch, model="af3") as runner:
        for bad in ({"seed": -1}, {"seeds": [-1, 2]}, {"seeds": [1, 1]}, {"seeds": "12"}, {"seed": 1, "seeds": [1]}):
            with pytest.raises(ValueError):
                runner.fold(tmp_path / "in.cif", tmp_path / "out", **bad)

        # Glob metacharacters in request_name (e.g. ligand[1]) must still finalize sidecars safely.
        out = tmp_path / "glob_out"
        out.mkdir()
        data = out / "native_input"
        data.mkdir()
        job = data / "job.json"
        job.write_text("{}")
        req_name = "ligand[1]"
        dest = out / f"{req_name}_model.cif"
        dest.write_text("best")
        (out / f"{dest.stem}_confidences.json").write_text("{}")
        (out / f"{dest.stem}_summary_confidences.json").write_text("{}")
        (out / f"{dest.stem}_sample0.cif").write_text("s0")
        (out / f"{dest.stem}_sample0_confidences.json").write_text("{}")
        (out / f"{dest.stem}_sample0_summary_confidences.json").write_text("{}")
        seen = []
        monkeypatch.setattr(runner, "_run_native", lambda cmd, _log: seen.append(Path(next(x.split("=", 1)[1] for x in cmd if x.startswith("--out="))).name))
        runner._finalize({"output": out, "data": data, "job": job, "request_name": req_name, "destination": dest}, save_full_outputs=True)
        assert seen == ["ligand[1]_model.cif", "ligand[1]_model_sample0.cif"]
        assert (out / "ligand[1]_sample0.cif").is_file()


def test_run_gpu_cleans_done_log_and_finds_early_error(tmp_path, monkeypatch):
    with _make_stub_runner(tmp_path, monkeypatch) as runner:
        script = (
            "import pathlib, sys, time\n"
            f"d = pathlib.Path({str(runner.directory)!r})\n"
            "print('serving', flush=True)\n"
            "while True:\n"
            "    for p in sorted(d.glob('*.job')):\n"
            "        if p.name == '~quit.job': sys.exit(0)\n"
            "        stem = p.with_suffix('')\n"
            "        p.unlink()\n"
            "        stem.with_suffix('.log').write_text('Error: out of GPU memory\\n' + ('x' * 6000))\n"
            "        stem.with_suffix('.done').write_text('1')\n"
            "    time.sleep(0.01)\n"
        )
        runner.command = [sys.executable, "-u", "-c", script]
        runner.timeout = 5
        prepared = {"data": tmp_path, "destination": tmp_path / "out.cif", "job_flags": []}
        with pytest.raises(RuntimeError, match="out of GPU memory"):
            runner._run_gpu(prepared)
        assert not list(runner.directory.glob("*.done"))
        assert not list(runner.directory.glob("0*.log"))
