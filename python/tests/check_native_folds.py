"""Replay saved native predictions with no GPU or model weights."""

import os
from pathlib import Path

import pytest
from check_atomworks_matrix import LINKS, refusal
from dev.atomworks_matrix import cif_paths, quality, replay
from localfold.folding import supported_models

MODEL = os.environ['FOLD_MATRIX_MODEL']
if MODEL not in supported_models():
    raise pytest.UsageError(f'Unknown LocalFold model {MODEL!r}')
CROPS = os.environ.get('FOLD_MATRIX_CROPS') == '1'
NAMES = ['context', 'bare'] if CROPS else [name for name in LINKS if not refusal(MODEL, name)]
SOURCES = Path(os.environ['ATOMWORKS_CASES'])
if CROPS:
    SOURCES = SOURCES / 'crops'


@pytest.fixture(scope='module')
def prediction():
    output = Path(os.environ['FOLD_MATRIX_OUTPUT'])

    def recorded(case):
        return replay.load(
            cif_paths.find(SOURCES, case), output, engine='cuda', model=MODEL,
            allow_unverified=os.environ.get('FOLD_MATRIX_ALLOW_UNVERIFIED') == '1')

    return recorded


@pytest.mark.parametrize('case', NAMES)
def test_native_prediction(prediction, case, record_property):
    source = cif_paths.find(SOURCES, case)
    quality.assess(source, prediction(case), MODEL, record_property)
