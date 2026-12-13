"""JSON/CIF folding through the shared native CUDA and Metal input boundary."""
from __future__ import annotations

import errno
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
from datetime import date
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from localfold import annotated_runtime as runtime

_NATIVE_AF3 = {"alphafold3", "openbind0", "boltz2", "intellifold2", "rosettafold3",
               "chai1", "protenix2", "mol1", "opendde", "opendde_v2", "helico"}
_NATIVE_ESM = {"esmfold2", "esmfold2_fast", "esmfold2_1", "esmfold2_1_fast",
               "esmfold2_lm600m", "esmfold2_lm300m"}
_MODEL_ALIASES = {"af3": "alphafold3", "rf3": "rosettafold3", "chai": "chai1", "protenix_v2": "protenix2"}
_REFERENCE_RECYCLES = {"openbind0": 3, "boltz2": 3, "protenix2": 9, "mol1": 19,
                       "opendde": 9, "opendde_v2": 9, "helico": 9, "rosettafold3": 9, "chai1": 2,
                       "bioemu2": 3, "af2_ptm": 3, "af2_multimer": 3}
_REFERENCE_STEPS = {"rosettafold3": 49, "esmfold2_1": 68, "esmfold2_1_fast": 68,
                    "esmfold2_lm600m": 15, "esmfold2_lm300m": 15}


def supported_models() -> tuple[str, ...]:
    """Canonical folding models available in the four native ports."""
    return tuple(sorted(_NATIVE_AF3 | _NATIVE_ESM | {"bioemu2", "af2_ptm", "af2_multimer"}))


def _validate_counts(*, port=None, model=None, num_recycles=None, num_sampling_steps=None, num_diffusion_samples=None) -> None:
    for key, value, minimum in (("num_recycles", num_recycles, 0),
                                ("num_sampling_steps", num_sampling_steps, 1),
                                ("num_diffusion_samples", num_diffusion_samples, 1)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < minimum):
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if port in {"ef2", "af2", "bioemu2"} and num_diffusion_samples not in (None, 1):
        raise ValueError(f"The native {model} port accepts one sample per job")


def _count_flags(port: str, model: str, *, num_recycles=None, num_sampling_steps=None,
                 num_diffusion_samples=None) -> list[str]:
    flags: list[str] = []
    if num_sampling_steps is not None and port != "af2":
        flags.append(f"--steps={num_sampling_steps}")
    if num_recycles is not None:
        flags.append(f"--passes={num_recycles + 1}" if port in {"ef2", "bioemu2"}
                     else f"--recycles={num_recycles + int(model == 'chai1')}")
    if num_diffusion_samples is not None and port in {"af3", "bioemu2"}:
        flags.append(f"--samples={num_diffusion_samples}")
    return flags


def _validate_seeds(seed: int | None, seeds: Sequence[int] | None) -> list[int] | None:
    if seed is not None and seeds is not None:
        raise ValueError("Pass either seed or seeds, not both")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be an integer >= 0")
        return [seed]
    if seeds is None:
        return None
    if isinstance(seeds, (str, bytes)):
        raise ValueError("seeds must be a non-empty sequence of integers >= 0")
    parsed = list(seeds)
    if not parsed or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in parsed):
        raise ValueError("seeds must be a non-empty sequence of integers >= 0")
    if len(set(parsed)) != len(parsed):
        raise ValueError("seeds must not contain duplicates")
    return parsed


def _companion_path(weights: Path, name: str, explicit: str | Path | None) -> Path:
    candidates = [Path(explicit).resolve()] if explicit else [weights.parent / name, weights / name]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"{name} language-model weights are required; pass esm_dir/esmc_dir or place them beside {weights}")


class ModelRunner:
    """Keep native weights resident across successive path-based requests."""

    def __init__(self, model: str, model_dir: str | Path, *, bin_dir: str | Path | None = None,
                 featurise_dir: str | Path | None = None,
                 ccd: str | Path | None = None, esmc_dir: str | Path | None = None,
                 esm_dir: str | Path | None = None, model_name: str | None = None,
                 num_recycles: int | None = None, num_sampling_steps: int | None = None,
                 num_diffusion_samples: int | None = None, timeout: float = 1200,
                 reference_mode: bool = False, physicality: str = "high_quality"):
        self.model = _MODEL_ALIASES.get(model, model)
        if self.model not in supported_models():
            raise ValueError(f"{self.model} has no native folding port")
        self.bin_dir = runtime.runtime_directory(bin_dir)
        self.ccd = runtime.ccd_path(ccd)
        self.environment = None  # The wheel's CUDA 13 RPATH resolves its existing cuBLAS dependency.
        self.weights = Path(model_dir).resolve()
        self.timeout = timeout
        if physicality not in {"high_quality", "no_violations", "high_quality_per_residue", "no_filter"}:
            raise ValueError("Unsupported physicality mode: " + physicality)
        self.physicality = physicality
        self.esm = self.model in _NATIVE_ESM
        self.port = "ef2" if self.esm else "af2" if self.model in {"af2_ptm", "af2_multimer"} else "bioemu2" if self.model == "bioemu2" else "af3"
        self.family = "af3" if self.model == "alphafold3" else self.model
        # Explicit reference-mode budgets retain the original qualification setup.
        if reference_mode and num_diffusion_samples is None:
            num_diffusion_samples = 1
        if reference_mode and num_recycles is None:
            num_recycles = 19 if self.esm else _REFERENCE_RECYCLES.get(self.model, 10)
        if reference_mode and num_sampling_steps is None:
            num_sampling_steps = _REFERENCE_STEPS.get(self.model, 14 if self.esm else 200)
        _validate_counts(port=self.port, model=self.model, num_recycles=num_recycles,
                         num_sampling_steps=num_sampling_steps,
                         num_diffusion_samples=num_diffusion_samples)
        self.num_recycles = num_recycles
        self._lock = threading.Lock()
        if self.port == "af2":
            selected = model_name or ("model_1_multimer_v3" if self.model == "af2_multimer" else "model_1_ptm")
            permitted = {f"model_{i}_{'multimer_v3' if self.model == 'af2_multimer' else 'ptm'}" for i in range(1, 6)}
            if selected not in permitted:
                raise ValueError(f"{selected} is not a checkpoint of {self.model}")
            self.model_name = selected
            if not (self.weights / "model.idx").is_file():
                self.weights = next((self.weights / name for name in (selected, f"af2_{selected}")
                                     if (self.weights / name / "model.idx").is_file()), self.weights)
            bundles = [f"--weights={self.weights}"]
            flags = ["--exact", f"--recycles={num_recycles}"] if reference_mode else []
        elif self.port == "bioemu2":
            bundles = [f"--weights={self.weights}"]
            flags = ["--exact", f"--steps={num_sampling_steps}", f"--passes={num_recycles + 1}", "--samples=1"] if reference_mode else []
        else:
            if self.esm:
                tower = ("esmc_600m" if self.model.endswith("lm600m") else "esmc_300m" if self.model.endswith("lm300m") else "esmc")
                companion = _companion_path(self.weights, tower, esmc_dir)
                bundles = [f"--fold-bundle={self.weights}", f"--esmc-bundle={companion}"]
            else:
                bundles = [f"--bundle={self.weights}", f"--family={self.family}"]
                if self.model == "chai1":
                    bundles.append(f"--esm-bundle={_companion_path(self.weights, 'esm2', esm_dir)}")
            flags = (["--exact", "--no-fp8", "--update=euler", "--schedule=karras",
                     f"--steps={num_sampling_steps}",
                     f"--passes={num_recycles + 1}" if self.esm else f"--recycles={num_recycles + int(self.model == 'chai1')}",
                     "--msa-draw=native" if self.esm else "--msa-draw=pass"] if reference_mode else [])
            if reference_mode and self.model == "chai1":
                flags.append("--chai-second-order")
            if reference_mode and not self.esm:
                flags.append(f"--samples={num_diffusion_samples}")
        if not reference_mode:
            # Match the page/worker: the port owns its precision, sampler and defaults.
            flags = ["--fast", *_count_flags(self.port, self.model, num_recycles=num_recycles,
                                             num_sampling_steps=num_sampling_steps,
                                             num_diffusion_samples=num_diffusion_samples)]
        self._temporary = tempfile.TemporaryDirectory(prefix="localfold-annotated-")
        self.directory = Path(self._temporary.name)
        self.featurise_dir = runtime.featurisers(self.directory, self.bin_dir, featurise_dir)
        self.log_path = self.directory / "server.log"
        self.log = self.log_path.open("w")
        self.serial = 0
        self.process = None
        self.command = [str(self.bin_dir / f"cf-{self.port}"), "-", *bundles, *flags,
                        f"--serve={self.directory}"]

    def start(self) -> None:
        """Eagerly start the resident GPU server so weights load before the first fold."""
        with self._lock:
            self._start()

    def _stop_process(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process = None

    def _start(self):
        if self.process is not None and self.process.poll() is not None:
            self._reset_worker()
        if self.process is None:
            self.process = subprocess.Popen(self.command, stdout=self.log,
                                            stderr=subprocess.STDOUT, env=self.environment)
            self._wait(lambda: bool(re.search(r"(?:^|\s)serving(?:\s|$)",
                                              self.log_path.read_text(errors="replace"))))

    def _wait(self, completed: Callable[[], bool]) -> None:
        """Wait for the current request, surfacing crashes and bounded timeouts."""
        deadline = time.monotonic() + self.timeout
        delay = 0.001
        try:
            while not completed():
                if self.process.poll() is not None or time.monotonic() >= deadline:
                    detail = self.log_path.read_text(errors="replace")[-4000:]
                    self._reset_worker()
                    raise RuntimeError(f"Native worker stopped or timed out:\n{detail}")
                time.sleep(delay)
                if delay < 0.005:
                    delay = min(0.005, delay * 2)
        except BaseException:
            if self.process is not None:
                self._reset_worker()
            raise

    def _reset_worker(self):
        """Stop a failed request before admitting another one to the resident server."""
        self._stop_process()
        self.log.close()
        self.log = self.log_path.open("w")
        for pattern in ("*.job", "*.done", "*.tmp", "[0-9]*.log"):
            for path in self.directory.glob(pattern):
                path.unlink()

    def _run_native(self, command, log_path):
        with log_path.open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=self.timeout, check=False, env=self.environment)
        if result.returncode:
            raise RuntimeError(log_path.read_text(errors="replace")[-4000:])

    def _prepare(self, source: str | Path, output_dir: str | Path, *, seed: int | None = None,
                 seeds: Sequence[int] | None = None, name: str | None = None,
                 max_template_date: date | None = None, num_diffusion_samples: int | None = None,
                 num_recycles: int | None = None, num_sampling_steps: int | None = None) -> dict:
        """Run CPU prepare-input and native featurise outside the GPU lock."""
        port = getattr(self, "port", "af3")
        _validate_counts(port=port, model=self.model, num_recycles=num_recycles,
                         num_sampling_steps=num_sampling_steps,
                         num_diffusion_samples=num_diffusion_samples)
        requested_seeds = _validate_seeds(seed, seeds)
        if requested_seeds is not None and len(requested_seeds) > 1 and port != "af3":
            raise ValueError(f"The native {self.model} port accepts one seed per job")
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        data = output / "native_input"
        data.mkdir(exist_ok=True)
        fetch = self.bin_dir / "cf-fetch"
        prepare = [str(fetch), "prepare-input", f"--input={Path(source).resolve()}",
                   f"--out={data}", f"--family={self.model}", f"--ccd={self.ccd}",
                   f"--prepared={output / 'prepared_input.cif'}"]
        if max_template_date is not None:
            prepare.append(f"--max-template-date={max_template_date.isoformat()}")
        if requested_seeds is not None:
            if len(requested_seeds) > 1:
                prepare.append("--seeds=" + ",".join(str(s) for s in requested_seeds))
            else:
                prepare.append(f"--seed={requested_seeds[0]}")
        if name is not None:
            prepare.append(f"--name={name}")
        self._run_native(prepare, data / "prepare.log")
        job = data / "job.json"
        payload = json.loads(job.read_text())
        request_name = payload["name"]
        effective_seeds = requested_seeds if requested_seeds is not None else [int(s) for s in payload["modelSeeds"]]
        if len(effective_seeds) > 1 and port != "af3":
            raise ValueError(f"The native {self.model} port accepts one seed per job")
        request_seed = effective_seeds[0]
        command = [str(self.featurise_dir / f"{port}-featurise"), str(data),
                   f"--job={job}", f"--ccd={self.ccd}", f"--seed={request_seed}"]
        effective_recycles = num_recycles if num_recycles is not None else getattr(self, "num_recycles", None)
        if getattr(self, "esm", False):
            command += [f"--fold-bundle={self.weights}"]
        elif port == "af3":
            command += ["--no-weights", "--wide-tokens", f"--family={self.family}"]
        elif port == "af2":
            command += [f"--weights={self.weights}"]
            if effective_recycles is not None:
                command.append(f"--recycles={effective_recycles}")
        if port == "bioemu2":
            command.append("--physicality")
        flags = data / "featurise-flags.json"
        if flags.exists():
            command += json.loads(flags.read_text())
        self._run_native(command, data / "featurise.log")
        job_flags: list[str] = []
        if port == "af3" and len(effective_seeds) > 1:
            job_flags.append("--seeds=" + ",".join(str(s) for s in effective_seeds))
        elif port != "af2":
            job_flags.append(f"--seed={request_seed}")
        job_flags.extend(_count_flags(port, self.model, num_recycles=num_recycles,
                                      num_sampling_steps=num_sampling_steps,
                                      num_diffusion_samples=num_diffusion_samples))
        return {
            "output": output,
            "data": data,
            "job": job,
            "request_name": request_name,
            "destination": output / f"{request_name}_model.cif",
            "job_flags": job_flags,
        }

    def _run_gpu(self, prepared: dict) -> None:
        """Submit one prepared request to the resident GPU server under self._lock."""
        with self._lock:
            # Invalid input is refused before the resident GPU process starts.
            self._start()
            self.serial += 1
            request = self.directory / f"{self.serial:08}"
            lines = [str(prepared["data"]), f"--out={prepared['destination']}", *prepared["job_flags"]]
            request.with_suffix(".tmp").write_text("\n".join(lines) + "\n")
            request.with_suffix(".tmp").rename(request.with_suffix(".job"))
            done_path = request.with_suffix(".done")
            log_path = request.with_suffix(".log")
            try:
                self._wait(done_path.exists)
                if int(done_path.read_text()) != 0:
                    full_log = log_path.read_text(errors="replace") if log_path.exists() else ""
                    match = re.search(r"^Error: (.+)$", full_log, re.M)
                    raise RuntimeError(match.group(1) if match else full_log[-4000:])
            finally:
                for p in (done_path, log_path):
                    try:
                        p.unlink()
                    except OSError:
                        pass

    def _finalize(self, prepared: dict, *, save_full_outputs: bool = True) -> None:
        """Finalize native outputs outside the GPU lock."""
        fetch = self.bin_dir / "cf-fetch"
        output: Path = prepared["output"]
        data: Path = prepared["data"]
        job: Path = prepared["job"]
        request_name: str = prepared["request_name"]
        destination: Path = prepared["destination"]
        self._run_native([str(fetch), "finalize-output", f"--input={job}",
                          f"--out={destination}", f"--family={self.model}",
                          f"--physicality={self.physicality}"], data / "publish.log")
        for suffix in ("confidences", "summary_confidences"):
            src = destination.with_name(f"{destination.stem}_{suffix}.json")
            dst = output / f"{request_name}_{suffix}.json"
            src.rename(dst)
        if self.port == "bioemu2":
            destination.with_name(f"{destination.stem}_physicality.json").rename(
                output / f"{request_name}_physicality.json")
        ranking_src = destination.with_name(f"{destination.stem}_ranking_scores.csv")
        if ranking_src.exists():
            ranking_src.rename(output / f"{request_name}_ranking_scores.csv")
        sample_pattern = re.compile(re.escape(destination.stem) + r"_((?:seed\d+_)?sample\d+)\.cif$")
        sample_cifs = sorted(
            (p for p in output.iterdir() if p.is_file() and sample_pattern.fullmatch(p.name)),
            key=lambda p: p.name,
        )
        for sample_cif in sample_cifs:
            match = sample_pattern.fullmatch(sample_cif.name)
            tag = match.group(1)
            sample_stem = sample_cif.stem
            if save_full_outputs:
                self._run_native([str(fetch), "finalize-output", f"--input={job}",
                                  f"--out={sample_cif}", f"--family={self.model}",
                                  f"--physicality={self.physicality}"], data / f"publish_{tag}.log")
                sample_cif.rename(output / f"{request_name}_{tag}.cif")
                for suffix in ("confidences", "summary_confidences"):
                    src = output / f"{sample_stem}_{suffix}.json"
                    if src.exists():
                        src.rename(output / f"{request_name}_{tag}_{suffix}.json")
            else:
                sample_cif.unlink()
                for suffix in ("confidences", "summary_confidences"):
                    src = output / f"{sample_stem}_{suffix}.json"
                    if src.exists():
                        src.unlink()
        if not save_full_outputs:
            (output / f"{request_name}_confidences.json").unlink()

    def fold(self, source: str | Path, output_dir: str | Path, *, seed: int | None = None,
             seeds: Sequence[int] | None = None, name: str | None = None,
             save_full_outputs: bool = True, max_template_date: date | None = None,
             num_diffusion_samples: int | None = None, num_recycles: int | None = None,
             num_sampling_steps: int | None = None) -> None:
        """Fold one JSON or CIF file; the native boundary prepares and publishes it.

        File-backed MSAs/templates are relative to the input file. Searches must
        already be resolved; explicit null search requests produce a native error.
        """
        prepared = self._prepare(
            source, output_dir, seed=seed, seeds=seeds, name=name,
            max_template_date=max_template_date, num_diffusion_samples=num_diffusion_samples,
            num_recycles=num_recycles, num_sampling_steps=num_sampling_steps,
        )
        self._run_gpu(prepared)
        self._finalize(prepared, save_full_outputs=save_full_outputs)

    def fold_batch(self, requests: Iterable[Mapping[str, object]], *, prefetch: bool = True,
                   continue_on_error: bool = False) -> list[Exception | None]:
        """Fold a batch of requests with CPU prepare/finalize overlapped with GPU folding.

        Each request is a mapping with ``source`` and ``output_dir`` plus optional
        ``fold()`` keyword arguments. Returns one ``None`` or caught ``Exception`` per
        request when ``continue_on_error=True``; otherwise raises the first error.
        """
        items = [dict(req) for req in requests]
        if not items:
            return []
        errors: list[Exception | None] = [None] * len(items)
        # Reused output directories share native_input/, so serialize when paths collide or are malformed.
        try:
            out_dirs = [os.path.normcase(str(Path(item["output_dir"]).resolve())) for item in items]
            can_pipeline = prefetch and len(items) > 1 and len(set(out_dirs)) == len(out_dirs)
        except (KeyError, TypeError, ValueError):
            can_pipeline = False
        if not can_pipeline:
            for idx, item in enumerate(items):
                try:
                    self.fold(**item)
                except Exception as exc:
                    if not continue_on_error:
                        raise
                    errors[idx] = exc
            return errors

        sentinel = object()
        prepared_q: queue.Queue[object] = queue.Queue(maxsize=1)
        finalize_q: queue.Queue[object] = queue.Queue(maxsize=1)
        abort = threading.Event()
        cancelled = threading.Event()

        def put_cancellable(q: queue.Queue[object], item: object, stop_check: Callable[[], bool]) -> bool:
            while not stop_check():
                try:
                    q.put(item, timeout=0.05)
                    return True
                except queue.Full:
                    pass
            return False

        def producer() -> None:
            try:
                for idx, item in enumerate(items):
                    if cancelled.is_set() or (abort.is_set() and not continue_on_error):
                        break
                    opts = dict(item)
                    save_full = True
                    try:
                        save_full = bool(opts.pop("save_full_outputs", True))
                        source = opts.pop("source")
                        output_dir = opts.pop("output_dir")
                        prepared = self._prepare(source, output_dir, **opts)
                        put_cancellable(prepared_q, (idx, prepared, save_full, None),
                                        lambda: cancelled.is_set() or (abort.is_set() and not continue_on_error))
                    except Exception as exc:
                        # Record error BEFORE signaling abort so fast-fail can never drop it.
                        errors[idx] = exc
                        if not continue_on_error:
                            abort.set()
                            break
                        put_cancellable(prepared_q, (idx, None, save_full, exc), cancelled.is_set)
            finally:
                put_cancellable(prepared_q, sentinel, cancelled.is_set)

        def finalizer() -> None:
            while True:
                entry = finalize_q.get()
                if entry is sentinel:
                    return
                idx, prepared, save_full = entry
                if cancelled.is_set() or (abort.is_set() and not continue_on_error):
                    continue
                try:
                    self._finalize(prepared, save_full_outputs=save_full)
                except Exception as exc:
                    errors[idx] = exc
                    if not continue_on_error:
                        abort.set()

        prod_thread = threading.Thread(target=producer, name="localfold-prepare", daemon=True)
        fin_thread = threading.Thread(target=finalizer, name="localfold-finalize", daemon=True)
        prod_thread.start()
        fin_thread.start()
        try:
            while True:
                entry = prepared_q.get()
                if entry is sentinel:
                    break
                idx, prepared, save_full, prep_exc = entry
                if prep_exc is not None:
                    errors[idx] = prep_exc
                    if not continue_on_error:
                        abort.set()
                        break
                    continue
                if abort.is_set() and not continue_on_error:
                    break
                try:
                    self._run_gpu(prepared)
                except Exception as exc:
                    errors[idx] = exc
                    if not continue_on_error:
                        abort.set()
                        break
                    continue
                if not put_cancellable(finalize_q, (idx, prepared, save_full), lambda: not fin_thread.is_alive()):
                    break
        except BaseException:
            cancelled.set()
            abort.set()
            raise
        finally:
            if prod_thread.is_alive():
                abort.set()
                # Drain prepared_q while producer is alive so it never blocks on put().
                while prod_thread.is_alive():
                    try:
                        drained = prepared_q.get(timeout=0.05)
                        if drained is sentinel:
                            break
                    except queue.Empty:
                        pass
            put_cancellable(finalize_q, sentinel, lambda: not fin_thread.is_alive())
            prod_thread.join()
            fin_thread.join()

        if not continue_on_error:
            for exc in errors:
                if exc is not None:
                    raise exc
        return errors

    def close(self) -> None:
        """Release the resident GPU process and its private request directory."""
        with self._lock:
            if self.process is not None and self.process.poll() is None:
                try:
                    quit_tmp = self.directory / "quit.tmp"
                    quit_tmp.write_text("quit\n")
                    quit_tmp.rename(self.directory / "~quit.job")
                    self.process.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            self._stop_process()
            self.log.close()
        try:
            self._temporary.cleanup()
        except OSError as error:
            if error.errno != errno.ENOTEMPTY or error.filename != str(self.directory):
                raise
            # NFS can briefly retain .nfs files after every handle has closed.
            # Wait only for the root to become empty; never unlink these entries.
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                if any(not re.fullmatch(r"\.nfs[0-9a-f]+", p.name) for p in self.directory.iterdir()):
                    raise
                try:
                    self.directory.rmdir()
                except OSError as retry:
                    if retry.errno != errno.ENOTEMPTY:
                        raise
                    time.sleep(min(0.01, max(0, deadline - time.monotonic())))
                else:
                    return
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
