"""Public native-client contracts; chemistry is checked against the real C++ boundary."""
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest
from localfold import folding as bridge


@pytest.mark.parametrize('model', bridge.supported_models())
def test_native_defaults_and_explicit_options(runtime, model):
    with bridge.ModelRunner(model, runtime, bin_dir=runtime) as runner:
        assert len(runner.command) == 4  # executable, model, weights, serve
        assert Path(runner.command[0]).name == 'cf-' + runner.port
    with bridge.ModelRunner(model, runtime, bin_dir=runtime, exact=True, steps=17) as runner:
        assert '--exact' in runner.command and '--steps=17' in runner.command


@pytest.mark.parametrize('model,native', [('af3', 'af3'), ('model_5_multimer_v3', 'model_5_multimer_v3'),
                                         ('esmfold2_1_fast', 'ef2.1-fast')])
def test_request_flags_and_output_reuse(runtime, model, native):
    with bridge.ModelRunner(model, runtime, bin_dir=runtime) as runner:
        assert f'--model={native}' in runner.command
        for seed in (7, 9):
            output = runtime / 'result.cif'
            runner.fold(runtime / 'input.cif', output, seed=seed, max_template_date='2020-01-01')
            flags = json.loads(output.read_text())
            assert flags['seed'] == str(seed)
            assert flags['prepared'] == str(runtime / 'result_input.cif')
            assert flags['max-template-date'] == '2020-01-01'


def test_json_jobs_are_not_prepared_by_default(runtime):
    with bridge.ModelRunner('af3', runtime, bin_dir=runtime) as runner:
        output = runtime / 'result.cif'
        runner.fold(runtime / 'input.json', output, seed=7)
        assert 'prepared' not in json.loads(output.read_text())
        runner.fold(runtime / 'input.json', output, seed=7, prepared=runtime / 'p.cif')
        assert json.loads(output.read_text())['prepared'] == str(runtime / 'p.cif')


@pytest.mark.parametrize('options', [dict(samples=0), dict(recycles=-1), dict(seed=True), dict(steps=1.5),
    dict(seeds=[]), dict(seeds=[1, 1]), dict(seed=1, seeds=[2]), dict(prepared='a\nb'), dict(model='af3')])
def test_invalid_options_never_launch(runtime, monkeypatch, options):
    with bridge.ModelRunner('af3', runtime, bin_dir=runtime) as runner:
        monkeypatch.setattr(bridge.subprocess, 'Popen', lambda *a, **k: pytest.fail('invalid request launched'))
        with pytest.raises(ValueError):
            runner.fold(runtime / 'in.cif', runtime / 'out.cif', **options)


@pytest.mark.parametrize('timeout', [0, -1, float('nan'), float('inf'), 1e100])
def test_invalid_timeout(runtime, timeout):
    with pytest.raises(ValueError, match='timeout'):
        bridge.ModelRunner('af3', runtime, bin_dir=runtime, timeout=timeout)


@pytest.mark.parametrize('shared,prefetch', [(False, True), (True, True), (False, False)])
def test_batch_is_bounded_ordered_and_isolates_failures(runtime, monkeypatch, shared, prefetch):
    active, peak, seen = 0, 0, []
    lock = threading.Lock()
    overlap = threading.Barrier(2) if prefetch and not shared else None
    def fold(source, output):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            seen.append(source)
        if overlap and source < 2:
            overlap.wait(timeout=2)
        time.sleep(.01)
        with lock:
            active -= 1
        if source == 1:
            raise ValueError('bad input')
    with bridge.ModelRunner('af3', runtime, bin_dir=runtime) as runner:
        monkeypatch.setattr(runner, 'fold', fold)
        items = [dict(source=i, output=runtime / ('shared' if shared else str(i)) / 'model.cif') for i in range(4)]
        results = runner.fold_batch(items, prefetch=prefetch, continue_on_error=True)
        assert results[0] is results[2] is results[3] is None
        assert isinstance(results[1], ValueError)
        assert sorted(seen) == list(range(4)) and peak == (2 if overlap else 1)
        assert runner.fold_batch([]) == []


@pytest.mark.parametrize('failure', ['bad', 'crash', 'wait'])
def test_real_client_failure_and_restart(runtime, failure):
    with bridge.ModelRunner('af3', runtime, bin_dir=runtime, timeout=2) as runner:
        runner.start()
        original = runner.process
        if failure == 'wait':
            runner.timeout = .1
        with pytest.raises((RuntimeError, subprocess.TimeoutExpired)):
            runner.fold(runtime / failure, runtime / 'out.cif')
        runner.timeout = 2
        runner.fold(runtime / 'good', runtime / 'out.cif', seeds=[1, 2], samples=3)
        assert json.loads((runtime / 'out.cif').read_text())['seeds'] == '1,2'
        assert (runner.process is original) == (failure == 'bad')
        assert not runner._clients
    assert runner.process is None and not runner.directory.exists()
    with pytest.raises(RuntimeError, match='closed'):
        runner.start()


def test_missing_binary_leaves_no_temporary_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        bridge.ModelRunner('af3', tmp_path, bin_dir=tmp_path)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match='no native folding port'):
        bridge.ModelRunner('openfold3', tmp_path)


def test_help_and_client_need_only_stdlib():
    script = """
import sys
class RefuseOptional:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('alphafold3', 'numpy', 'biotite'):
            raise AssertionError('optional dependency imported: ' + fullname)
sys.meta_path.insert(0, RefuseOptional())
from localfold.folding import ModelRunner
from localfold.cli import main
main()
"""
    result = subprocess.run([sys.executable, '-c', script, '--help'], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert 'localfold af3' in result.stdout


@pytest.mark.parametrize('options', [
    {'tolerance': float('nan')},
    {'tolerance': float('inf')},
    {'tolerance': float('-inf')},
    {'extra': 'ok\x00bad'},
])
def test_flags_rejects_non_finite_and_nul(options):
    with pytest.raises(ValueError):
        bridge._flags(options)


@pytest.mark.parametrize('banner,should_match', [
    ("print('warning: serving directory not ready yet', flush=True)", False),
    ("print('serving', flush=True)", True),
    ("import sys; d = [a.split('=', 1)[1] for a in sys.argv if a.startswith('--serve=')][0]; print(f'cf-af3: serving {d}', flush=True)", True),
])
def test_start_ready_sentinel_matches_only_real_serving_line(tmp_path, banner, should_match):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    fake = bin_dir / 'cf-af3'
    fake.write_text(f"#!{sys.executable}\nimport time\n{banner}\ntime.sleep(2)\n")
    fake.chmod(0o755)
    weights = tmp_path / 'weights'
    weights.mkdir()
    runner = bridge.ModelRunner('af3', weights, bin_dir=bin_dir, timeout=0.25)
    try:
        if should_match:
            runner.start()
            assert runner.process is not None
        else:
            with pytest.raises(RuntimeError, match='stopped or timed out'):
                runner.start()
    finally:
        runner.close()


def test_fold_batch_abort_joins_running_worker_and_cancels_queued(runtime, monkeypatch):
    started_second = threading.Event()
    finished_second = threading.Event()
    seen = []

    def tracked_fold(source, output):
        seen.append(source)
        if source == 0:
            started_second.wait(timeout=2)
            raise RuntimeError('boom-first')
        if source == 1:
            started_second.set()
            time.sleep(0.05)
            finished_second.set()

    with bridge.ModelRunner('af3', runtime, bin_dir=runtime) as runner:
        monkeypatch.setattr(runner, 'fold', tracked_fold)
        items = [
            {'source': i, 'output': runtime / f'd{i}' / 'a.cif'}
            for i in range(4)
        ]
        with pytest.raises(RuntimeError, match='boom-first'):
            runner.fold_batch(items, prefetch=True, continue_on_error=False)
        assert finished_second.is_set(), 'fold_batch returned before joining running worker'
        assert 2 not in seen and 3 not in seen


def test_fold_batch_abort_terminates_inflight_native_client(runtime):
    with bridge.ModelRunner('af3', runtime, bin_dir=runtime, timeout=5) as runner:
        t0 = time.monotonic()
        with pytest.raises(RuntimeError):
            runner.fold_batch(
                [
                    {'source': runtime / 'bad', 'output': runtime / 'd0' / 'a.cif'},
                    {'source': runtime / 'wait', 'output': runtime / 'd1' / 'b.cif'},
                ],
                prefetch=True,
                continue_on_error=False,
            )
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0, f'in-flight native client was not terminated promptly ({elapsed:.2f}s)'
        assert not runner._clients
        out = runtime / 'after.cif'
        runner.fold(runtime / 'ok.cif', out, seed=3)
        assert json.loads(out.read_text())['seed'] == '3'


def test_stop_terminates_hung_client_without_10s_stall(tmp_path):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    fake = bin_dir / 'cf-af3'
    fake.write_text(
        f"#!{sys.executable}\n"
        "import sys, time\n"
        "if any(a.startswith('--serve=') for a in sys.argv[1:]):\n"
        "    print('serving', flush=True)\n"
        "    while True:\n"
        "        time.sleep(0.1)\n"
        "else:\n"
        "    time.sleep(15)\n"
    )
    fake.chmod(0o755)
    weights = tmp_path / 'weights'
    weights.mkdir()
    job = tmp_path / 'job.json'
    job.write_text('{}')
    with bridge.ModelRunner('af3', weights, bin_dir=bin_dir, timeout=0.2) as runner:
        t0 = time.monotonic()
        with pytest.raises(subprocess.TimeoutExpired):
            runner.fold(job, tmp_path / 'out.pdb')
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0, f'_stop() stalled on hung client ({elapsed:.2f}s)'
        assert not runner._clients


def test_fold_batch_keyboard_interrupt_terminates_clients_promptly(runtime, monkeypatch):
    from concurrent.futures import Future

    orig_result = Future.result

    def interrupt_first(self, timeout=None):
        time.sleep(0.15)
        raise KeyboardInterrupt('ctrl-c')

    with bridge.ModelRunner('af3', runtime, bin_dir=runtime, timeout=5) as runner:
        monkeypatch.setattr(Future, 'result', interrupt_first)
        t0 = time.monotonic()
        try:
            with pytest.raises(KeyboardInterrupt):
                runner.fold_batch(
                    [
                        {'source': runtime / 'wait', 'output': runtime / 'd0' / 'a.cif'},
                        {'source': runtime / 'wait', 'output': runtime / 'd1' / 'b.cif'},
                    ],
                    prefetch=True,
                    continue_on_error=True,
                )
        finally:
            monkeypatch.setattr(Future, 'result', orig_result)
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0, f'fold_batch stalled after KeyboardInterrupt ({elapsed:.2f}s)'
        assert not runner._clients
        assert runner._cancel is None


def test_w5l_02_fold_batch_continue_on_error_timeout_does_not_kill_healthy_sibling(tmp_path):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    fake = bin_dir / 'cf-af3'
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys, time\n"
        "args = dict(a[2:].split('=', 1) for a in sys.argv[1:] if a.startswith('--') and '=' in a)\n"
        "if 'serve' in args:\n"
        "    print('serving', flush=True)\n"
        "    while True:\n"
        "        time.sleep(0.05)\n"
        "job = pathlib.Path(args['job']).name\n"
        "if job.startswith('fast_ok'):\n"
        "    time.sleep(0.15)\n"
        "elif job.startswith('hang'):\n"
        "    time.sleep(10)\n"
        "elif job.startswith('slow_ok'):\n"
        "    for _ in range(7):\n"
        "        time.sleep(0.05)\n"
        "        if not os.path.exists(args['server']):\n"
        "            sys.exit(2)\n"
        "pathlib.Path(args['out']).parent.mkdir(parents=True, exist_ok=True)\n"
        "pathlib.Path(args['out']).write_text(json.dumps(args))\n"
    )
    fake.chmod(0o755)
    weights = tmp_path / 'weights'
    weights.mkdir()
    for name in ('fast_ok.json', 'hang.json', 'slow_ok.json'):
        (tmp_path / name).write_text('{}')

    with bridge.ModelRunner('af3', weights, bin_dir=bin_dir, timeout=0.45) as runner:
        results = runner.fold_batch(
            [
                {'source': tmp_path / 'fast_ok.json', 'output': tmp_path / 'd0' / 'out.cif'},
                {'source': tmp_path / 'hang.json', 'output': tmp_path / 'd1' / 'out.cif'},
                {'source': tmp_path / 'slow_ok.json', 'output': tmp_path / 'd2' / 'out.cif'},
            ],
            prefetch=True,
            continue_on_error=True,
        )
    assert results[0] is None
    assert isinstance(results[1], subprocess.TimeoutExpired)
    assert results[2] is None
    assert (tmp_path / 'd2' / 'out.cif').exists()


@pytest.mark.parametrize(
    'src_name,out_name,expected_prepared',
    [
        ('in.cif.gz', 'fold.cif.gz', 'fold_input.cif'),
        ('in.cif.zst', 'fold.cif.zst', 'fold_input.cif'),
        ('in.cif.xz', 'fold.mmcif.xz', 'fold_input.cif'),
        ('in.mmcif.gz', 'fold.cif', 'fold_input.cif'),
    ],
)
def test_w5l_02_compressed_cif_prepared_stem_strips_compression_suffix(
    runtime, tmp_path, src_name, out_name, expected_prepared
):
    src = tmp_path / src_name
    src.write_text('data_x\n')
    out = tmp_path / out_name
    with bridge.ModelRunner('af3', runtime, bin_dir=runtime) as runner:
        runner.fold(src, out)
    recorded = json.loads(out.read_text())
    assert Path(recorded['prepared']).name == expected_prepared
