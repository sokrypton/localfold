"""Actual per-request native feature isolation through one Helico runner, before GPU start."""
import json
import os
from pathlib import Path
import struct

import pytest

from localfold.annotated_cif import ModelRunner
from native_helpers import native_binary


def contact_state(directory):
    blob = (directory / "model.bin").read_bytes()
    for line in (directory / "model.idx").read_text().splitlines():
        kind, key, *values = line.split()
        if key == "batch.contactState":
            offset, count = map(int, values)
            assert kind == "t"
            return struct.unpack_from("<" + "f" * count, blob, offset * 4)
    return None


def test_helico_request_contact_isolation(tmp_path, monkeypatch):
    binary = native_binary()
    if not (ccd := os.environ.get("LOCALFOLD_TEST_CCD")):
        pytest.skip("Set LOCALFOLD_TEST_CCD to the complete components.cif")
    bins = tmp_path / "bin"; bins.mkdir()
    (bins / "cf-fetch").symlink_to(binary)
    monkeypatch.setenv("LOCALFOLD_FEATURISE_DIR", "")
    class PreparedBeforeGPU(Exception):
        pass
    def stop():
        raise PreparedBeforeGPU
    with ModelRunner("helico", tmp_path / "unused-weights", bin_dir=bins, ccd=ccd, reference_mode=True) as runner:
        monkeypatch.setattr(runner, "_start", stop)
        assert "--family=helico" in runner.command and "--recycles=9" in runner.command
        job = dict(name="contacts", modelSeeds=[7], dialect="alphafold3", version=4,
                   sequences=[{"protein": dict(id="SOURCE", sequence="AG", unpairedMsa="", pairedMsa="", templates=[])}])
        for index, state in enumerate(("present", None, "absent", "empty")):
            job.pop("helicoContacts", None)
            if state is not None:
                job["helicoContacts"] = dict(pairs=[] if state == "empty" else [
                    dict(residue1=["SOURCE", 1], residue2=["SOURCE", 2], state=state)],
                    sequencePositions={"SOURCE": [1, 10]})
            source = tmp_path / f"input{index}.json"
            source.write_text(json.dumps(job))
            output = tmp_path / f"out{index}"
            with pytest.raises(PreparedBeforeGPU):
                runner.fold(source, output)
            expected = None if state is None else (0, {"present": 2, "absent": 1, "empty": 0}[state],
                                                   {"present": 2, "absent": 1, "empty": 0}[state], 0)
            assert contact_state(output / "native_input") == expected
            assert runner.process is None
        # Neither contact data nor contact-file flags are resident constructor state.
        assert not any("contacts=" in flag for flag in runner.command)
        assert not list(runner.directory.glob("*.job"))


def test_helico_bad_contact_never_starts_gpu(tmp_path, monkeypatch):
    binary = native_binary()
    if not (ccd := os.environ.get("LOCALFOLD_TEST_CCD")):
        pytest.skip("Set LOCALFOLD_TEST_CCD to the complete components.cif")
    bins = tmp_path / "bin"; bins.mkdir(); (bins / "cf-fetch").symlink_to(binary)
    monkeypatch.setenv("LOCALFOLD_FEATURISE_DIR", "")
    source = tmp_path / "bad.json"
    source.write_text(json.dumps(dict(name="bad", modelSeeds=[0], sequences=[
        {"protein": dict(id="X", sequence="AG")}], helicoContacts=dict(pairs=[
            dict(residue1=["X", 1.5], residue2=["X", 2], state="present")]))))
    with ModelRunner("helico", tmp_path / "unused-weights", bin_dir=bins, ccd=ccd, reference_mode=True) as runner:
        monkeypatch.setattr(runner, "_start", lambda: pytest.fail("Invalid contacts started GPU worker"))
        with pytest.raises(RuntimeError, match="positions must be positive integers"):
            runner.fold(source, tmp_path / "out")
