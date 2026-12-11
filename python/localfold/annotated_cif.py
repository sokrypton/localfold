"""JSON/CIF folding through the shared native CUDA and Metal input boundary."""
from __future__ import annotations

import errno
import json
import re
import subprocess
import tempfile
import threading
import time
from datetime import date
from pathlib import Path
from typing import Callable

from localfold import annotated_runtime as runtime

_NATIVE_AF3 = {"alphafold3", "openbind0", "boltz2", "intellifold2", "rosettafold3",
               "chai1", "protenix2", "mol1", "opendde", "opendde_v2", "helico"}
_NATIVE_ESM = {"esmfold2", "esmfold2_fast", "esmfold2_1", "esmfold2_1_fast",
               "esmfold2_lm600m", "esmfold2_lm300m"}


def supported_models() -> tuple[str, ...]:
    """Canonical folding models available in the four native ports."""
    return tuple(sorted(_NATIVE_AF3 | _NATIVE_ESM | {"bioemu2", "af2_ptm", "af2_multimer"}))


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
        aliases = {"af3": "alphafold3", "rf3": "rosettafold3", "chai": "chai1"}
        self.model = aliases.get(model, model)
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
        defaults = {"openbind0": 3, "boltz2": 3, "protenix2": 9, "mol1": 19,
                    "opendde": 9, "opendde_v2": 9, "helico": 9, "rosettafold3": 9, "chai1": 2,
                    "bioemu2": 3, "af2_ptm": 3, "af2_multimer": 3}
        steps = {"rosettafold3": 49, "esmfold2_1": 68, "esmfold2_1_fast": 68,
                 "esmfold2_lm600m": 15, "esmfold2_lm300m": 15}
        if reference_mode and num_diffusion_samples is None:
            num_diffusion_samples = 1
        if reference_mode and num_recycles is None:
            num_recycles = 19 if self.esm else defaults.get(self.model, 10)
        if reference_mode and num_sampling_steps is None:
            num_sampling_steps = steps.get(self.model, 14 if self.esm else 200)
        for key, value, minimum in (("num_recycles", num_recycles, 0),
                                    ("num_sampling_steps", num_sampling_steps, 1),
                                    ("num_diffusion_samples", num_diffusion_samples, 1)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < minimum):
                raise ValueError(f"{key} must be an integer >= {minimum}")
        self.num_recycles = num_recycles
        self._lock = threading.Lock()
        if self.port in {"ef2", "af2", "bioemu2"} and num_diffusion_samples not in (None, 1):
            raise ValueError(f"The CUDA {self.model} bridge accepts one sample per job")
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
            flags = ["--fast"]
            if num_sampling_steps is not None and self.port != "af2":
                flags.append(f"--steps={num_sampling_steps}")
            if num_recycles is not None:
                flags.append(f"--passes={num_recycles + 1}" if self.port in {"ef2", "bioemu2"}
                             else f"--recycles={num_recycles + int(self.model == 'chai1')}")
            if num_diffusion_samples is not None and self.port == "af3":
                flags.append(f"--samples={num_diffusion_samples}")
        self._temporary = tempfile.TemporaryDirectory(prefix="localfold-annotated-")
        self.directory = Path(self._temporary.name)
        self.featurise_dir = runtime.featurisers(self.directory, self.bin_dir, featurise_dir)
        self.log_path = self.directory / "server.log"
        self.log = self.log_path.open("w")
        self.serial = 0
        self.process = None
        self.command = [str(self.bin_dir / f"cf-{self.port}"), "-", *bundles, *flags,
                        f"--serve={self.directory}"]

    def _start(self):
        if self.process is not None and self.process.poll() is not None:
            self._reset_worker()
        if self.process is None:
            self.process = subprocess.Popen(self.command, stdout=self.log,
                                            stderr=subprocess.STDOUT, env=self.environment)
            self._wait(lambda: "serving" in self.log_path.read_text())

    def _wait(self, completed: Callable[[], bool]) -> None:
        """Wait for the current request, surfacing crashes and bounded timeouts."""
        deadline = time.monotonic() + self.timeout
        while not completed():
            if self.process.poll() is not None or time.monotonic() >= deadline:
                detail = self.log_path.read_text()[-4000:]
                self._reset_worker()
                raise RuntimeError(f"Native worker stopped or timed out:\n{detail}")
            time.sleep(0.01)

    def _reset_worker(self):
        """Stop a failed request before admitting another one to the resident server."""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process = None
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
            raise RuntimeError(log_path.read_text()[-4000:])

    def fold(self, source: str | Path, output_dir: str | Path, *, seed: int | None = None,
             name: str | None = None, save_full_outputs: bool = True,
             max_template_date: date | None = None) -> None:
        """Fold one JSON or CIF file; the native boundary prepares and publishes it.

        File-backed MSAs/templates are relative to the input file. Searches must
        already be resolved; explicit null search requests produce a native error.
        """
        with self._lock:
            self._fold(source, output_dir, seed=seed, name=name,
                       save_full_outputs=save_full_outputs, max_template_date=max_template_date)

    def _fold(self, source, output_dir, *, seed, name, save_full_outputs, max_template_date):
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
        if seed is not None:
            prepare.append(f"--seed={seed}")
        if name is not None:
            prepare.append(f"--name={name}")
        self._run_native(prepare, data / "prepare.log")
        job = data / "job.json"
        payload = json.loads(job.read_text())
        request_name, request_seed = payload["name"], payload["modelSeeds"][0]
        command = [str(self.featurise_dir / f"{self.port}-featurise"), str(data),
                   f"--job={job}", f"--ccd={self.ccd}", f"--seed={request_seed}"]
        if self.esm:
            command += [f"--fold-bundle={self.weights}"]
        elif self.port == "af3":
            command += ["--no-weights", "--wide-tokens", f"--family={self.family}"]
        elif self.port == "af2":
            command += [f"--weights={self.weights}"]
            if self.num_recycles is not None:
                command.append(f"--recycles={self.num_recycles}")
        if self.port == "bioemu2":
            command.append("--physicality")
        flags = data / "featurise-flags.json"
        if flags.exists():
            command += json.loads(flags.read_text())
        self._run_native(command, data / "featurise.log")
        # Invalid input is refused before the resident GPU process starts.
        self._start()
        destination = output / f"{request_name}_model.cif"
        self.serial += 1
        request = self.directory / f"{self.serial:08}"
        text = f"{data}\n--out={destination}\n"
        if self.port != "af2":
            text += f"--seed={request_seed}\n"
        request.with_suffix(".tmp").write_text(text)
        request.with_suffix(".tmp").rename(request.with_suffix(".job"))
        self._wait(lambda: request.with_suffix(".done").exists())
        if int(request.with_suffix(".done").read_text()) != 0:
            raise RuntimeError(request.with_suffix(".log").read_text()[-4000:])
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
        if not save_full_outputs:
            (output / f"{request_name}_confidences.json").unlink()

    def close(self) -> None:
        """Release the resident GPU process and its private request directory."""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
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
