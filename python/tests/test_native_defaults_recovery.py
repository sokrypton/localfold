"""Native defaults and recovery after an actual resident-process failure."""
import errno
import os
from pathlib import Path
import sys

import pytest
from localfold import annotated_cif as bridge


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    for name in ('esmc', 'esmc_300m', 'esmc_600m', 'esm2'):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(bridge.runtime, 'runtime_directory', lambda _: tmp_path)
    monkeypatch.setattr(bridge.runtime, 'ccd_path', lambda _: tmp_path / 'components.cif')
    monkeypatch.setattr(bridge.runtime, 'featurisers', lambda *_: tmp_path)
    return tmp_path


@pytest.mark.parametrize('model', bridge.supported_models())
def test_defaults_belong_to_native_port(runtime, model):
    with bridge.ModelRunner(model, runtime / 'weights') as runner:
        assert '--fast' in runner.command
        assert not any(flag.startswith(('--exact', '--no-fp8', '--update=', '--schedule=',
                                       '--steps=', '--passes=', '--recycles=', '--msa-draw=',
                                       '--samples=', '--chai-second-order')) for flag in runner.command)
        assert runner.num_recycles is None


@pytest.mark.parametrize('model,flag', [('af3', '--recycles=4'), ('chai1', '--recycles=5'),
                                     ('bioemu2', '--passes=5'), ('esmfold2', '--passes=5'),
                                     ('af2_ptm', '--recycles=4')])
def test_explicit_counts_override_port(runtime, model, flag):
    with bridge.ModelRunner(model, runtime / 'weights', num_recycles=4,
                            num_sampling_steps=17) as runner:
        assert flag in runner.command
        assert ('--steps=17' in runner.command) == (runner.port != 'af2')


@pytest.mark.parametrize('timeout', [0, -1, float('nan'), float('inf'), 1e100])
def test_invalid_timeout_is_rejected_before_start(runtime, timeout):
    with pytest.raises(ValueError, match='timeout'):
        bridge.ModelRunner('af3', runtime / 'weights', timeout=timeout)


@pytest.mark.parametrize('crash', [False, True])
def test_failed_server_is_stopped_before_next_job(runtime, crash):
    with bridge.ModelRunner('af3', runtime / 'weights', timeout=.1) as runner:
        script = "print('serving', flush=True); " + ('raise SystemExit(1)' if crash else 'import time; time.sleep(60)')
        runner.command = [sys.executable, '-u', '-c', script]
        try:
            runner._start()
            (runner.directory / '00000001.job').write_text('stale request')
            runner._wait(lambda: False)
        except RuntimeError as error:
            assert 'stopped or timed out' in str(error)
        else:
            pytest.fail('Failure was not surfaced')
        assert runner.process is None
        assert not list(runner.directory.glob('*.job'))
        assert runner.log_path.read_text() == ''
        runner.command = [sys.executable, '-u', '-c', "print('serving', flush=True); import time; time.sleep(60)"]
        runner.timeout = 2
        runner._start()
        assert runner.process.poll() is None


@pytest.mark.parametrize('case', ['vanished', 'empty', 'persistent', 'unknown',
                                 'malformed_nfs', 'retry_permission'])
def test_close_only_waits_for_transient_nfs_root(runtime, monkeypatch, case):
    monkeypatch.setattr(bridge.tempfile, 'tempdir', str(runtime))
    runner = bridge.ModelRunner('af3', runtime / 'weights')
    directory = runner.directory
    entry = directory / {'unknown': 'unrelated', 'malformed_nfs': '.nfs-not-hex'}.get(case, '.nfs123abc')
    original_rmdir = os.rmdir
    calls, clock = [], [0.0]

    def rmdir(path, *args, **kwargs):
        if str(path) != str(directory):
            return original_rmdir(path, *args, **kwargs)
        assert runner.log.closed
        calls.append(str(path))
        if len(calls) == 1:
            if case != 'empty':
                entry.write_text('retained until the filesystem releases it')
            raise OSError(errno.ENOTEMPTY, 'directory not empty', str(directory))
        if case == 'vanished':
            entry.unlink()
        if case == 'retry_permission':
            raise PermissionError(errno.EACCES, 'denied', str(directory))
        return original_rmdir(path, *args, **kwargs)

    def sleep(seconds):
        assert 0 <= seconds <= 0.01
        clock[0] += seconds

    with monkeypatch.context() as patch:
        patch.setattr(os, 'rmdir', rmdir)
        # Python 3.8 pathlib captures os.rmdir at import time.
        patch.setattr(bridge.Path, 'rmdir', lambda path: rmdir(path))
        patch.setattr(bridge.time, 'monotonic', lambda: clock[0])
        patch.setattr(bridge.time, 'sleep', sleep)
        if case in ('vanished', 'empty'):
            runner.close()
            assert not directory.exists()
        else:
            with pytest.raises(OSError) as caught:
                runner.close()
            expected = errno.EACCES if case == 'retry_permission' else errno.ENOTEMPTY
            assert caught.value.errno == expected
            assert directory.exists()
            assert entry.read_text() == 'retained until the filesystem releases it'
    assert clock[0] <= 1.0
    assert 1 <= len(calls) <= 101
    if case in ('unknown', 'malformed_nfs'):
        assert len(calls) == 1 and clock[0] == 0


@pytest.mark.parametrize('number,nested', [(errno.EACCES, False), (errno.EIO, False), (errno.ENOTEMPTY, True)])
def test_close_preserves_other_cleanup_errors(runtime, monkeypatch, number, nested):
    monkeypatch.setattr(bridge.tempfile, 'tempdir', str(runtime))
    runner = bridge.ModelRunner('af3', runtime / 'weights')
    error = OSError(number, 'original failure', str(runner.directory / 'nested' if nested else runner.directory))

    def fail_cleanup():
        assert runner.log.closed
        raise error

    monkeypatch.setattr(runner._temporary, 'cleanup', fail_cleanup)
    with pytest.raises(OSError) as caught:
        runner.close()
    assert caught.value is error


def test_output_directory_can_be_reused(runtime):
    with bridge.ModelRunner('af3', runtime / 'weights') as runner:
        class Prepared(Exception): pass
        calls = []
        def prepare(command, _log):
            calls.append(command)
            raise Prepared
        runner._run_native = prepare
        for _ in range(2):
            with pytest.raises(Prepared):
                runner.fold(runtime / 'input.json', runtime / 'result')
        assert len(calls) == 2


def test_environment_cannot_replace_explicit_settings(tmp_path, monkeypatch):
    from localfold import annotated_runtime
    monkeypatch.setenv('LOCALFOLD_CCD', str(tmp_path / 'ccd'))
    monkeypatch.setenv('LIBCIFPP_DATA_DIR', str(tmp_path))
    (tmp_path / 'ccd').write_text('')
    (tmp_path / 'components.cif').write_text('')
    with pytest.raises(FileNotFoundError, match='Pass ccd='):
        annotated_runtime.ccd_path()
    assert annotated_runtime.ccd_path(tmp_path / 'ccd') == tmp_path / 'ccd'
