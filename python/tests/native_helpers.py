"""CPU native-boundary fixtures; never start a neural worker."""
import os
from pathlib import Path
import shlex
import subprocess

import pytest


def native_binary():
    value = os.environ.get('LOCALFOLD_TEST_NATIVE')
    if not value:
        pytest.skip('Set LOCALFOLD_TEST_NATIVE to the built cf-fetch or featurise binary')
    return Path(value).absolute()


def run_native(*args):
    binary = native_binary()
    # The wheel's cf-fetch dispatches port tools by argv[0], like the runner's symlinks.
    argv = list(map(str, args))
    if not argv[0].endswith('-featurise'):
        argv.insert(0, str(binary))
    result = subprocess.run(argv, executable=binary, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def cif_text(fields):
    categories = {}
    for key, vals in fields.items():
        cat, _ = key.split('.', 1)
        categories.setdefault(cat, {})[key] = vals
    out = 'data_prediction\n'
    for columns in categories.values():
        if len({len(values) for values in columns.values()}) != 1:
            raise ValueError("fixture columns have different lengths")
        out += 'loop_\n' + '\n'.join(columns) + '\n'
        for row in zip(*columns.values()):
            out += ' '.join(str(v) for v in row) + '\n'
    return out


def cif_fields(path):
    # The synthetic output fixture has scalar tokens only; this test reader is
    # deliberately not an implementation of the production CIF grammar.
    tokens = shlex.split(Path(path).read_text(), comments=True)
    result = {}
    i = 1
    while i < len(tokens):
        assert tokens[i] == 'loop_'
        i += 1
        columns = []
        while i < len(tokens) and tokens[i].startswith('_'):
            if tokens[i] in result:
                raise ValueError(f"duplicate fixture column {tokens[i]}")
            columns.append(tokens[i]); result[tokens[i]] = []; i += 1
        if not columns:
            raise ValueError("fixture loop has no columns")
        while i < len(tokens) and tokens[i] != 'loop_':
            for key in columns:
                if i == len(tokens) or tokens[i] == 'loop_':
                    raise ValueError("incomplete fixture row")
                result[key].append(tokens[i]); i += 1
    return result
