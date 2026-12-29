"""Generate native CIFs once. Pass --cases to select a subset."""
import argparse
import os
from pathlib import Path

from check_atomworks_matrix import LINKS, refusal
from localfold.folding import ModelRunner, supported_models


def generation_options(model, *, fastplms=False):
    options = {key: os.environ[key.upper()] for key in ('esm_weights', 'esmc_weights')
               if key.upper() in os.environ}
    if fastplms:
        if model not in ('esmfold2_lm300m', 'esmfold2_lm600m'):
            raise ValueError('FastPLMs reference settings require ESMFold2 300M or 600M')
        # The experimental FastPLMs checkpoints disable language-model
        # dropout. The standalone port follows Biohub by default.
        options['lm_dropout'] = 0.0
    return options


def main():
    from dev.atomworks_matrix import replay

    model = os.environ['FOLD_MATRIX_MODEL']
    if model not in supported_models():
        raise ValueError(f'Unknown LocalFold model {model!r}')
    sources = Path(os.environ['ATOMWORKS_CASES'])
    names = [name for name in LINKS if not refusal(model, name)]
    if os.environ.get('FOLD_MATRIX_CROPS') == '1':
        sources = sources / 'crops'
        names = ['context', 'bare']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=names, default=names)
    parser.add_argument('--fastplms-reference', action='store_true',
                        help='Disable LM dropout for 300M/600M comparisons to FastPLMs')
    args = parser.parse_args()
    options = generation_options(model, fastplms=args.fastplms_reference)
    output = Path(os.environ['FOLD_MATRIX_OUTPUT'])
    weights = Path(os.environ['FOLD_MATRIX_WEIGHTS']).resolve(strict=True)
    ccd = Path(os.environ['LOCALFOLD_TEST_CCD']).resolve(strict=True)
    with ModelRunner(model, weights, bin_dir=os.environ.get('LOCALFOLD_BIN'), **options) as runner:
        def predict(case):
            folder = output / case
            folder.mkdir(parents=True, exist_ok=False)
            path = folder / f'{case}_model.cif'
            runner.fold(sources / f'{case}.cif', path, ccd=ccd, seed=1)
            assert (folder / f'{case}_model_input.cif').is_file()
            replay.save(sources / f'{case}.cif', path, engine='cuda', model=model)
            return path.resolve(strict=True)

        for case in args.cases:
            print(predict(case), flush=True)


if __name__ == '__main__':
    main()
