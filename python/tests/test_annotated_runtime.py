"""Wheel reuse and standard-library imports, without any GPU or shared-directory writes."""
from pathlib import Path
import subprocess
import sys

import pytest
from localfold import annotated_runtime as runtime


def test_private_aliases_reuse_one_binary(tmp_path):
    binaries = tmp_path / 'bin'
    binaries.mkdir()
    target = binaries / 'cf-fetch'
    target.write_text('#!/bin/sh\nexit 0\n')
    target.chmod(0o755)
    for n in ('first', 'second'):
        directory = tmp_path / n
        directory.mkdir()
        aliases = runtime.featurisers(directory, binaries)
        assert {p.name for p in aliases.iterdir()} == {
            'af3-featurise', 'af2-featurise', 'ef2-featurise', 'bioemu2-featurise'}
        assert all(p.resolve() == target for p in aliases.iterdir())


def test_directory_is_not_an_executable(tmp_path):
    (tmp_path / 'cf-fetch').mkdir()
    with pytest.raises(FileNotFoundError, match='cf-fetch'):
        runtime.featurisers(tmp_path, tmp_path)


def test_failed_setup_releases_private_directory(tmp_path, monkeypatch):
    from localfold import annotated_cif

    monkeypatch.setattr(annotated_cif.tempfile, 'tempdir', str(tmp_path))
    ccd = tmp_path / 'components.cif'
    ccd.touch()
    with pytest.raises(FileNotFoundError, match='cf-fetch') as error:
        annotated_cif.ModelRunner('af3', tmp_path, bin_dir=tmp_path, ccd=ccd)
    # Keep the traceback alive so garbage collection cannot hide a leaked directory.
    assert error.traceback and list(tmp_path.iterdir()) == [ccd]


def test_help_does_not_import_optional_dependencies():
    script = """
import sys
class RefuseOptional:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('alphafold3', 'numpy', 'biotite'):
            raise AssertionError('optional dependency imported: ' + fullname)
sys.meta_path.insert(0, RefuseOptional())
sys.argv[0] = 'localfold'
from localfold.annotated_cif import ModelRunner
from localfold.cli import main
main()
"""
    for args in (['fold', '--help'], ['-h'], ['--help']):
        result = subprocess.run([sys.executable, '-c', script, *args], text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        assert ('--model-dir' if args[0] == 'fold' else 'localfold fold --help') in result.stdout


def test_no_cuda12_dependency():
    metadata = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    assert 'dependencies = [\'nvidia-cublas>=13,<14; sys_platform == "linux"\']' in metadata
    assert 'requires-python = ">=3.8"' in metadata


@pytest.mark.parametrize('platform', ['linux', 'darwin'])
def test_runtime_directory_uses_the_installed_platform(monkeypatch, tmp_path, platform):
    monkeypatch.setattr(sys, 'platform', platform)
    monkeypatch.setattr(runtime, 'BIN', str(tmp_path.parent))
    assert runtime.runtime_directory() == tmp_path.parent
    assert runtime.runtime_directory(tmp_path) == tmp_path
