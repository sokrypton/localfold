"""Optional GPU test. Run one resident model per pytest invocation."""

import os
from pathlib import Path

import pytest
from check_atomworks_matrix import LINKS, refusal
from dev.atomworks_matrix import quality
from localfold.folding import ModelRunner, supported_models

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
    if os.environ.get('FOLD_MATRIX_REPLAY') == '1':
        def recorded(case):
            return (output / case / f'{case}_model.cif').resolve(strict=True)
        yield recorded
        return

    weights = Path(os.environ['FOLD_MATRIX_WEIGHTS']).resolve(strict=True)
    ccd = Path(os.environ['LOCALFOLD_TEST_CCD']).resolve(strict=True)
    options = {key: os.environ[key.upper()] for key in ('esm_weights', 'esmc_weights')
               if key.upper() in os.environ}
    with ModelRunner(MODEL, weights, bin_dir=os.environ.get('LOCALFOLD_BIN'), **options) as runner:
        def predict(case):
            folder = output / case
            folder.mkdir(parents=True, exist_ok=False)
            path = folder / f'{case}_model.cif'
            runner.fold(SOURCES / f'{case}.cif', path, ccd=ccd, seed=1)
            assert (folder / f'{case}_model_input.cif').is_file()
            return path.resolve(strict=True)

        yield predict


@pytest.mark.parametrize('case', NAMES)
def test_native_prediction(prediction, case, record_property):
    source = SOURCES / f'{case}.cif'
    quality.assess(source, prediction(case), MODEL, record_property)
