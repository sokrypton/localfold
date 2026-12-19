import json
import pytest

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
