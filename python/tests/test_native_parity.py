"""Residue numbering publication and ModelRunner input validation contracts."""
import json
import os

import pytest

from localfold import _numbering, folding


@pytest.mark.parametrize("positions", [[1], [1, 1], [1, 5]])
def test_inconsistent_model_positions(positions):
    job = dict(modelResidueNumbering={"Q": positions}, residueNumbering={"Q": [101, 104]})
    with pytest.raises(ValueError, match="residue"):
        _numbering.author_ids(job, ["Q"], [4])


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("samples", [1, 2])
@pytest.mark.parametrize("model,author", [(None, None), ([1, 4], None), (None, [2, 3]), ([1, 4], [101, 104])])
def test_client_publication(runtime, prepared, samples, model, author):
    source = runtime / "job.json"
    job = dict(modelResidueNumbering={"Q": model} if model else {},
               residueNumbering={"Q": author} if author else {})
    source.write_text(json.dumps(job))
    paths = [runtime / f"fold{s}_confidences.json" for s in [""] + [f"_sample-{i + 1}" for i in range(samples)]]
    expected = (author or [1, 2]) + [(author or [1, 2])[-1], 1]
    raw = (model or [1, 2]) + [(model or [1, 2])[-1], 1]
    scores = dict(token_chain_ids=["Q", "Q", "Q", "AA"], token_res_ids=expected if prepared else raw,
                  token_plddts=[90, 85, 82, 88])
    with (runtime / "client").open("a") as script:
        script.write(f"    for path in {list(map(str, paths))!r}: Path(path).write_text(json.dumps({scores!r}))\n")
    with folding.ModelRunner("esmfold2_lm600m", runtime, bin_dir=runtime) as runner:
        runner.fold(source, runtime / "fold.cif", samples=samples, prepared=runtime / "in.cif" if prepared else None)
    for path in paths:
        assert json.loads(path.read_text()) == dict(scores, token_res_ids=expected)


@pytest.mark.parametrize("suffix", ["", ".gz", ".xz", ".zst"])
def test_reused_same_tick_scores(runtime, suffix):
    source = runtime / "job.json"
    source.write_text('[{"residueNumbering":{"Q":[101]}}]')
    paths = [runtime / f"fold{s}_confidences.json" for s in ("", "_sample-1")]
    raw = '{"token_chain_ids":["Q"],"token_res_ids":[1]}'
    for path in paths:
        path.write_text(raw)
        os.utime(path, (1, 1))
    with (runtime / "client").open("a") as script:
        script.write(f"    for path in {list(map(str, paths))!r}:\n"
                     f"        Path(path).write_text({raw!r})\n        os.utime(path, (1, 1))\n")
    with folding.ModelRunner("esmfold2", runtime, bin_dir=runtime) as runner:
        runner.fold(source, runtime / ("fold.cif" + suffix))
    for path in paths:
        assert json.loads(path.read_text())["token_res_ids"] == [101]


@pytest.mark.parametrize("job", [[], [None], {"residueNumbering": []}, {"modelResidueNumbering": "Q"},
                                 {"residueNumbering": None}, {"modelResidueNumbering": False}])
def test_bad_numbering_job(runtime, job):
    source = runtime / "job.json"
    source.write_text(json.dumps(job))
    with pytest.raises(ValueError):
        _numbering.author_ids(job, ["Q"], [1])
    with folding.ModelRunner("esmfold2", runtime, bin_dir=runtime) as runner, pytest.raises(ValueError):
        runner.fold(source, runtime / "fold.cif")


@pytest.mark.parametrize("key", ["residueNumbering", "modelResidueNumbering"])
@pytest.mark.parametrize("values", [None, 1, "12", {}, [True], [1.5], ["1"], [[]], [1, 1], [1, 2, 3]])
def test_invalid_chain_numbering_before_launch(runtime, key, values):
    job = {"residueNumbering": {"Q": [101]}, "modelResidueNumbering": {"Q": [1]}}
    job[key]["Q"] = values
    source, scores = runtime / "job.json", runtime / "fold_confidences.json"
    source.write_text(json.dumps(job))
    scores.write_text("previous")
    with folding.ModelRunner("esmfold2", runtime, bin_dir=runtime) as runner:
        with pytest.raises(ValueError, match="Q"):
            runner.fold(source, runtime / "fold.cif")
        assert runner.process is None
    assert scores.read_text() == "previous"


@pytest.mark.parametrize("alias", [False, True])
def test_sidecar_directory_and_source_alias(runtime, alias):
    source, scores = runtime / "job.json", runtime / "fold_confidences.json"
    source.write_text('{"residueNumbering":{"Q":[101]}}')
    with folding.ModelRunner("esmfold2", runtime, bin_dir=runtime) as runner:
        if alias:
            scores.symlink_to(source)
            with pytest.raises(ValueError, match="conflicts"):
                runner.fold(source, runtime / "fold.cif")
            assert scores.is_symlink()
        else:
            scores.mkdir()
            runner.fold(source, runtime / "fold.cif")
            assert scores.is_dir()


@pytest.mark.parametrize("name", ["protenix1", "protenix_v1", "protenix2"])
def test_protenix_version_routing(runtime, name):
    if name == "protenix2":
        with folding.ModelRunner(name, runtime, bin_dir=runtime) as runner:
            assert "--model=protenix2" in runner.command
    else:
        with pytest.raises(ValueError, match="protenix2"):
            folding.ModelRunner(name, runtime)


@pytest.mark.parametrize("bad_seeds", [False, True, 1, "12", b"12", [], [1, 1], [-1], [True]])
def test_flags_rejects_invalid_seeds(bad_seeds):
    with pytest.raises(ValueError, match="seeds"):
        folding._flags({"seeds": bad_seeds})


@pytest.mark.parametrize("bad_timeout", [True, False, "10", 0, -1, float("nan"), float("inf")])
def test_runner_rejects_invalid_timeout(runtime, bad_timeout):
    with pytest.raises(ValueError, match="timeout"):
        folding.ModelRunner("af3", runtime, bin_dir=runtime, timeout=bad_timeout)
