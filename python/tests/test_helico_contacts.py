"""Actual per-request contact tensors; invalid controls are refused before inference."""
import json
import os
import struct
import pytest
from native_helpers import run_native


def contact_state(directory):
    blob = (directory / 'model.bin').read_bytes()
    for line in (directory / 'model.idx').read_text().splitlines():
        kind, key, *values = line.split()
        if key == 'batch.contactState':
            offset, count = map(int, values)
            assert kind == 't'
            return struct.unpack_from('<' + 'f' * count, blob, offset * 4)


def test_helico_request_contact_isolation(tmp_path):
    if not (ccd := os.environ.get('LOCALFOLD_TEST_CCD')):
        pytest.skip('Set LOCALFOLD_TEST_CCD to the complete components.cif')
    job = dict(name='contacts', modelSeeds=[7], dialect='alphafold3', version=4,
               sequences=[{'protein': dict(id='SOURCE', sequence='AG', unpairedMsa='', pairedMsa='', templates=[])}])
    for index, state in enumerate(('present', None, 'absent', 'empty', 'invalid')):
        job.pop('helicoContacts', None)
        if state is not None:
            job['helicoContacts'] = dict(pairs=[] if state == 'empty' else [
                dict(residue1=['SOURCE', 1.5 if state == 'invalid' else 1], residue2=['SOURCE', 2],
                     state='present' if state == 'invalid' else state)], sequencePositions={'SOURCE': [1, 10]})
        source = tmp_path / f'input{index}.json'
        source.write_text(json.dumps(job))
        data = tmp_path / f'out{index}'
        args = ('prepare-input', f'--input={source}', f'--out={data}', '--family=helico')
        if state == 'invalid':
            with pytest.raises(AssertionError, match='positions must be positive integers'):
                run_native(*args)
            continue
        run_native(*args)
        flags = json.loads((data / 'featurise-flags.json').read_text())
        run_native('af3-featurise', data, f'--job={data / "job.json"}', '--family=helico',
                   '--no-weights', '--wide-tokens', f'--ccd={ccd}', *flags)
        value = {'present': 2, 'absent': 1, 'empty': 0}.get(state)
        assert contact_state(data) == (None if state is None else (0, value, value, 0))
