"""Native request and publication contracts, with no model weights."""
import json
import os

import pytest

from localfold import folding, worker


@pytest.mark.parametrize("chain", ["A", "AA", "long_chain"])
@pytest.mark.parametrize("port", ["af3", "ef2"])
@pytest.mark.parametrize("clash,score", [(True, -99.2), (False, 0)])
def test_collect(tmp_path, chain, port, clash, score):
    wk = worker.Worker.__new__(worker.Worker)
    wk.device = "test"
    job = dict(residueNumbering={chain: [101, 104]}, modelResidueNumbering={chain: [1, 4]})
    pdb = tmp_path / "fold.pdb"
    pdb.write_text("".join(f"ATOM      1  CA  GLY A{r:4d}    {0:8.3f}{0:8.3f}{0:8.3f}  1.00{b:6.2f}\n"
                           for r, b in [(101, 87), (104, 71), (104, 82)]))
    ids = [101, 104, 104]
    data = dict(token_chain_ids=[chain]*3, token_res_ids=[1, 4, 4] if port == "ef2" else ids)
    if chain != "A":
        data["atom_chain_ids"] = [chain]*3
    (tmp_path / "fold_confidences.json").write_text(json.dumps(data))
    (tmp_path / "fold_summary_confidences.json").write_text(json.dumps(
        dict(iptm=.8, ptm=.8, ranking_score=score, has_clash=clash)))
    result = wk.collect(str(pdb), port, port, {"job": json.dumps(job)}, 1)
    assert result["tokens"] == {"chainIds": [chain]*3, "resIds": ids}
    confidence = result["confidence"]
    assert confidence["plddt"] == [87, 71, 82]
    assert confidence["rankingScore"] == confidence["multimerScore"] == score
    assert confidence["hasClash"] is clash


def test_bad_atom_count():
    with pytest.raises(ValueError, match="atom_chain_ids"):
        worker.pdb_atoms("", ["AA"])


@pytest.mark.parametrize("positions", [[1], [1, 1], [1, 5]])
def test_inconsistent_model_positions(positions):
    job = dict(modelResidueNumbering={"Q": positions}, residueNumbering={"Q": [101, 104]})
    with pytest.raises(ValueError, match="residue"):
        worker.author_ids(job, ["Q"], [4])


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("samples", [1, 2])
@pytest.mark.parametrize("model,author", [(None, None), ([1, 4], None), (None, [2, 3]), ([1, 4], [101, 104])])
def test_client_publication(runtime, prepared, samples, model, author):
    source = runtime / "job.json"
    job = dict(modelResidueNumbering={"Q": model} if model else {},
               residueNumbering={"Q": author} if author else {})
    source.write_text(json.dumps(job))
    paths = [runtime / f"fold{s}_confidences.json" for s in [""] + [f"_sample-{i+1}" for i in range(samples)]]
    expected = (author or [1, 2]) + [(author or [1, 2])[-1], 1]
    raw = (model or [1, 2]) + [(model or [1, 2])[-1], 1]
    scores = dict(token_chain_ids=["Q", "Q", "Q", "AA"], token_res_ids=expected if prepared else raw,
                  token_plddts=[90, 85, 82, 88])
    with (runtime / "client").open("a") as script:
        script.write(f"    for path in {list(map(str, paths))!r}: Path(path).write_text(json.dumps({scores!r}))\n")
    with folding.ModelRunner("esmfold2_lm600m", runtime, bin_dir=runtime) as runner:
        runner.fold(source, runtime / "fold.cif", samples=samples, prepared=runtime/"in.cif" if prepared else None)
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
        worker.author_ids(job, ["Q"], [1])
    with folding.ModelRunner("esmfold2", runtime, bin_dir=runtime) as runner, pytest.raises(ValueError):
        runner.fold(source, runtime / "fold.cif")


@pytest.mark.parametrize("key", ["residueNumbering", "modelResidueNumbering"])
@pytest.mark.parametrize("values", [None, 1, "12", {}, [True], [1.5], ["1"], [[]], [1, 1], [1, 2, 3]])
def test_invalid_chain_numbering_before_launch(runtime, key, values):
    job = {"residueNumbering": {"Q": [101]}, "modelResidueNumbering": {"Q": [1]}}
    job[key]["Q"] = values
    source, scores = runtime/"job.json", runtime/"fold_confidences.json"
    source.write_text(json.dumps(job))
    scores.write_text("previous")
    with pytest.raises(worker.Refused, match="Q"):
        worker._validate_fold_request({"family": "ef2", "job": source.read_text()})
    with folding.ModelRunner("esmfold2", runtime, bin_dir=runtime) as runner:
        with pytest.raises(ValueError, match="Q"):
            runner.fold(source, runtime/"fold.cif")
        assert runner.process is None
    assert scores.read_text() == "previous"


@pytest.mark.parametrize("alias", [False, True])
def test_sidecar_directory_and_source_alias(runtime, alias):
    source, scores = runtime/"job.json", runtime/"fold_confidences.json"
    source.write_text('{"residueNumbering":{"Q":[101]}}')
    with folding.ModelRunner("esmfold2", runtime, bin_dir=runtime) as runner:
        if alias:
            scores.symlink_to(source)
            with pytest.raises(ValueError, match="conflicts"):
                runner.fold(source, runtime/"fold.cif")
            assert scores.is_symlink()
        else:
            scores.mkdir()
            runner.fold(source, runtime/"fold.cif")
            assert scores.is_dir()


@pytest.mark.parametrize("family", ["ef2-fast-600m", "ef2-fast-300m"])
@pytest.mark.parametrize("steps", [None, 15, 64, 200])
@pytest.mark.parametrize("length,ligand", [(1, False), (1, True), (2048, False), (2049, False)])
def test_schedule(family, steps, length, ligand):
    sequences = [{"protein": {"sequence": "A"*length}}] + [{"ligand": {}}]*ligand
    job = {"job": json.dumps(dict(sequences=sequences)), "schedule": {"steps": steps}}
    alias = "esmfold2_lm" + family.split("-")[-1]
    assert worker._validate_fold_request(dict(job, family=alias))[1] == family
    assert worker._ef2_steps(job, family) == max(steps or 200, 64 if ligand or length > 2048 else 0)


@pytest.mark.parametrize("sampler", ["edm", "edm_gd", "edm_fk", "edm_fkc"])
@pytest.mark.parametrize("steps", [1, 2])
def test_propagation(sampler, steps):
    controls = {"bioemu2-mode": "propagate", "bioemu2-sampler": sampler, "bioemu2-propagation-steps": str(steps)}
    job = {"bioemu2Frame": "frame"}
    if steps > 1 and sampler.startswith("edm_fk"):
        with pytest.raises(worker.Refused, match=sampler):
            worker._validate_bioemu2(job, controls)
    else:
        assert worker._validate_bioemu2(job, controls) == ("propagate", sampler, "frame", 1, steps)


@pytest.mark.parametrize("name", ["protenix1", "protenix_v1", "protenix2"])
def test_version(runtime, name):
    request = {"job": "{}", "family": name}
    if name == "protenix2":
        assert worker._validate_fold_request(request)[1:3] == (name, "af3")
        with folding.ModelRunner(name, runtime, bin_dir=runtime) as runner:
            assert "--model=protenix2" in runner.command
    else:
        with pytest.raises(worker.Refused, match="protenix2"):
            worker._validate_fold_request(request)
        with pytest.raises(ValueError, match="protenix2"):
            folding.ModelRunner(name, runtime)


@pytest.mark.parametrize("sampler", ["edm", "edm_gd", "edm_fk", "edm_fkc"])
@pytest.mark.parametrize("steps", [True, False, None, "", "bad", [], {}, 1.5, 0, "-1"])
def test_bad_propagation_count(sampler, steps):
    controls = {"bioemu2-mode": "propagate", "bioemu2-sampler": sampler, "bioemu2-propagation-steps": steps}
    with pytest.raises(worker.Refused, match="propagation-steps"):
        worker._validate_bioemu2({"bioemu2Frame": "frame"}, controls)


@pytest.mark.parametrize("key", ["mapping", "queryIndices", "templateIndices"])
@pytest.mark.parametrize("kind,text,value", [("none", "data_x", []), ("upload", "", []), ("upload", "data_x", None)])
def test_inactive_template_mapping(key, kind, text, value):
    template = {"kind": kind, "text": text, key: value}
    worker._validate_fold_request({"job": "{}", "entities": [dict(type="protein", template=template, templates=[template])]})


@pytest.mark.parametrize("plural", [False, True])
@pytest.mark.parametrize("mapping", [{"mapping": [[4, 0]]}, {"mapping": []}, {"queryIndices": [4]}, {"templateIndices": [0]}])
def test_no_implicit_template(mapping, plural):
    template = dict(kind="upload", text="data_x", **mapping)
    entity = dict(type="protein", templates=[{}, template]) if plural else dict(type="protein", template=template)
    with pytest.raises(worker.Refused, match="mappings"):
        worker._validate_fold_request({"job": "{}", "entities": [entity]})


@pytest.mark.parametrize("templates", [{}, "bad", [None], [1], [{"kind": []}], [{"source": 1}], [{"text": False}]])
def test_malformed_plural_templates(templates):
    with pytest.raises(worker.Refused, match="template"):
        worker._validate_fold_request({"job": "{}", "entities": [{"templates": templates}]})


@pytest.mark.parametrize("depth", [128, 512])
@pytest.mark.parametrize("template", [False, True])
def test_af2_msa_budget(tmp_path, monkeypatch, depth, template):
    wk = worker.Worker.__new__(worker.Worker)
    wk.device, wk.sweep = "test", None
    monkeypatch.setattr(worker, "WORK", str(tmp_path/"work"))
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
