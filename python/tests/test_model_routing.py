"""The resident wrapper preserves each native port's command protocol."""
from datetime import date
from pathlib import Path
from types import SimpleNamespace
import json
import threading

import pytest
from localfold import annotated_cif as bridge


@pytest.mark.parametrize('model,port,companion,steps,recycles', [
    ('af3', 'af3', None, 200, 10), ('chai1', 'af3', 'esm2', 200, 2),
    ('helico', 'af3', None, 200, 9),
    ('esmfold2_1', 'ef2', 'esmc', 68, 19), ('esmfold2_lm600m', 'ef2', 'esmc_600m', 15, 19),
    ('esmfold2_lm300m', 'ef2', 'esmc_300m', 15, 19), ('bioemu2', 'bioemu2', None, 200, 3),
    ('af2_ptm', 'af2', None, None, 3), ('af2_multimer', 'af2', None, None, 3),
])
def test_native_port_protocol(tmp_path, monkeypatch, model, port, companion, steps, recycles):
    weights = tmp_path / model
    weights.mkdir(); (weights / 'model.idx').write_text('')
    if companion:
        (tmp_path / companion).mkdir()
    monkeypatch.setattr(bridge.runtime, 'runtime_directory', lambda _: tmp_path)
    monkeypatch.setattr(bridge.runtime, 'ccd_path', lambda _: tmp_path / 'components.cif')
    monkeypatch.setattr(bridge.runtime, 'featurisers', lambda *_: tmp_path)
    monkeypatch.setattr(bridge.subprocess, 'Popen', lambda *_a, **_k: pytest.fail('Worker started before validating input'))
    with bridge.ModelRunner(model, weights, reference_mode=True) as runner:
        command = runner.command
        assert Path(command[0]).name == f'cf-{port}'
        if companion:
            assert any(str(tmp_path / companion) in flag for flag in command)
        if port in {'af2', 'bioemu2'}:
            assert '--no-fp8' not in command
            assert not any(flag.startswith('--msa-draw=') for flag in command)
        if model == 'chai1':
            assert '--chai-second-order' in command
            assert '--recycles=3' in command
        assert runner.num_recycles == recycles
        if steps is not None:
            assert f'--steps={steps}' in command


def test_jax_only_model_refused_before_native_start(monkeypatch):
    monkeypatch.setattr(bridge.runtime, 'runtime_directory', lambda *_: pytest.fail('Runtime inspected'))
    with pytest.raises(ValueError, match='no native folding port'):
        bridge.ModelRunner('openfold3', '/unused')


def test_preparation_failure_never_starts_worker(tmp_path):
    runner = bridge.ModelRunner.__new__(bridge.ModelRunner)
    runner.model, runner.bin_dir, runner.ccd = 'alphafold3', tmp_path, tmp_path/'ccd'
    runner._lock = threading.Lock()
    runner._start = lambda: pytest.fail('GPU worker started for invalid request')
    runner._run_native = lambda *_: (_ for _ in ()).throw(RuntimeError('unpairedMsa: null requests a database search'))
    with pytest.raises(RuntimeError, match='requests a database search'):
        runner.fold(tmp_path/'input.cif', tmp_path/'out')


@pytest.mark.parametrize('cutoff', [None, date(2020, 1, 1)])
def test_fold_template_cutoff_and_explicit_overrides(tmp_path, cutoff):
    runner = bridge.ModelRunner.__new__(bridge.ModelRunner)
    runner.model, runner.bin_dir, runner.ccd = 'alphafold3', tmp_path, tmp_path/'ccd'
    runner._lock = threading.Lock()
    calls = []
    class Prepared(Exception): pass
    def prepare(command, _log):
        calls.append(command); raise Prepared
    runner._run_native = prepare
    with pytest.raises(Prepared):
        runner.fold(tmp_path/'input.cif', tmp_path/'out', seed=17, name='chosen',
                    **({} if cutoff is None else {'max_template_date': cutoff}))
    command, = calls
    assert command[1] == 'prepare-input'
    assert any(x.startswith("--max-template-date=") for x in command) == (cutoff is not None)
    if cutoff is not None:
        assert f"--max-template-date={cutoff.isoformat()}" in command
    assert '--seed=17' in command and '--name=chosen' in command


@pytest.mark.parametrize('port', ['af3', 'af2', 'ef2', 'bioemu2'])
def test_path_export_retains_all_atoms_before_gpu_start(tmp_path, port):
    runner = bridge.ModelRunner.__new__(bridge.ModelRunner)
    runner.model = runner.family = 'boltz2' if port == 'af3' else port
    runner.port, runner.esm, runner.num_recycles = port, port == 'ef2', 3
    runner.bin_dir = runner.featurise_dir = runner.weights = tmp_path
    runner.ccd = tmp_path / 'components.cif'
    runner._lock = threading.Lock()
    runner._start = lambda: pytest.fail('GPU worker started')
    calls = []
    class Exported(Exception): pass
    def native(command, _log):
        calls.append(command)
        if command[1] == 'prepare-input':
            data = Path(next(x.split('=', 1)[1] for x in command if x.startswith('--out=')))
            (data / 'job.json').write_text(json.dumps({'name': 'wide', 'modelSeeds': [7]}))
        else:
            raise Exported
    runner._run_native = native
    with pytest.raises(Exported):
        runner.fold(tmp_path / 'input.cif', tmp_path / 'out')
    assert ('--wide-tokens' in calls[-1]) == (port == 'af3')
    assert '--seed=7' in calls[-1]


@pytest.mark.parametrize('backend', ['cuda', 'metal'])
@pytest.mark.parametrize('family', ['boltz2', 'af3'])
def test_page_worker_export_retains_all_atoms(tmp_path, monkeypatch, backend, family):
    from localfold import worker
    monkeypatch.setattr(worker, 'NATIVE', backend)
    monkeypatch.setattr(worker, 'WORK', str(tmp_path / 'work'))
    monkeypatch.setattr(worker, 'emit', lambda *_a, **_k: None)
    monkeypatch.setattr(worker, 'dev', lambda *_a, **_k: None)
    monkeypatch.setattr(worker, 'model_weights', lambda *_: ['weights'])
    monkeypatch.setattr(worker, 'featuriser', lambda name: name)
    monkeypatch.setattr(worker, 'binary', lambda name: name)
    monkeypatch.setattr(worker, 'local_ccd', lambda: [])
    calls = []
    class Exported(Exception): pass
    def export(command, *_):
        calls.append(command)
        raise Exported
    monkeypatch.setattr(worker, 'featurise', export)
    runner = worker.Worker.__new__(worker.Worker)
    runner.device = 'test'
    runner.server_for = lambda *_: object()
    with pytest.raises(Exported):
        runner.fold({'family': family, 'job': json.dumps({'sequences': [
            {'protein': {'id': 'A', 'sequence': 'AG'}}]})})
    command, = calls
    assert command[0] == 'af3-featurise'
    assert '--wide-tokens' in command and f'--family={family}' in command
