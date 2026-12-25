"""Cleanup preserves failures and only waits for transient NFS handles."""
import errno
import os
import pytest
from localfold import folding as bridge

@pytest.mark.parametrize('case', ['vanished', 'empty', 'persistent', 'unknown',
                                 'malformed_nfs', 'retry_permission'])
def test_close_only_waits_for_transient_nfs_root(runtime, monkeypatch, case):
    monkeypatch.setattr(bridge.tempfile, 'tempdir', str(runtime))
    runner = bridge.ModelRunner('af3', runtime / 'weights', bin_dir=runtime)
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
def test_close_preserves_other_cleanup_errors(runtime, monkeypatch, number, nested, request):
    monkeypatch.setattr(bridge.tempfile, 'tempdir', str(runtime))
    runner = bridge.ModelRunner('af3', runtime / 'weights', bin_dir=runtime)
    error = OSError(number, 'original failure', str(runner.directory / 'nested' if nested else runner.directory))

    def fail_cleanup():
        assert runner.log.closed
        raise error

    # Run the real cleanup before another test can intercept the delayed GC finalizer.
    request.addfinalizer(runner._temporary.cleanup)
    monkeypatch.setattr(runner._temporary, 'cleanup', fail_cleanup)
    with pytest.raises(OSError) as caught:
        runner.close()
    assert caught.value is error
