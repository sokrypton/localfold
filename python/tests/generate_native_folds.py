"""Generate native CIFs once. Pass --cases to select a subset."""
import argparse
import os
from pathlib import Path

from check_atomworks_matrix import LINKS, refusal
from localfold.folding import ModelRunner, supported_models

MODEL = os.environ['FOLD_MATRIX_MODEL']
if MODEL not in supported_models():
    raise ValueError(f'Unknown LocalFold model {MODEL!r}')
CROPS = os.environ.get('FOLD_MATRIX_CROPS') == '1'
NAMES = ['context', 'bare'] if CROPS else [name for name in LINKS if not refusal(MODEL, name)]
SOURCES = Path(os.environ['ATOMWORKS_CASES'])
if CROPS:
    SOURCES = SOURCES / 'crops'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=NAMES, default=NAMES)
    selected = parser.parse_args().cases
    output = Path(os.environ['FOLD_MATRIX_OUTPUT'])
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

        for case in selected:
            print(predict(case), flush=True)


if __name__ == '__main__':
    main()
