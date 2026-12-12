"""Optional real native CPU exports through the public resident-runner bridge.

Set LOCALFOLD_TEST_FEATURISERS and LOCALFOLD_TEST_CCD to run. These compare
conditioning tensors, not GPU inference or cross-engine chemical policies.
"""
import json
import os
from pathlib import Path
import threading

import pytest
np = pytest.importorskip("numpy")
pytest.importorskip('alphafold3.common.annotated_cif')
from alphafold3.common import annotated_cif as ac, folding_input as fi
from alphafold3.constants import residue_names
from atomworks.io import CIFWriteConfig, atom_array_to_file
from biotite.structure import BondType, concatenate
from biotite.structure.info import residue
from localfold.annotated_cif import ModelRunner

SEQUENCE, HIT = 'AKGSKAAGSKGA', 'AKGSKAAGSKGG'


def _atoms(sequence=SEQUENCE, offset=0):
    parts = []
    for i, letter in enumerate(sequence, 1):
        atoms = residue(residue_names.PROTEIN_COMMON_ONE_TO_THREE[letter])
        atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
        atoms.chain_id[:] = 'A'
        atoms.res_id[:] = i + offset
        atoms.coord += [i * 4, 0, 0]
        atoms.set_annotation('occupancy', np.ones(len(atoms)))
        atoms.set_annotation('b_factor', np.zeros(len(atoms)))
        parts.append(atoms)
    atoms = concatenate(parts)
    for i in range(1, len(sequence)):
        left = np.flatnonzero((atoms.res_id == i + offset) & (atoms.atom_name == 'C'))[0]
        right = np.flatnonzero((atoms.res_id == i + 1 + offset) & (atoms.atom_name == 'N'))[0]
        atoms.bonds.add_bond(left, right, BondType.SINGLE)
    return atoms


def _entries(path):
    data = (path / 'model.bin').read_bytes()
    result = {}
    for line in (path / 'model.idx').read_text().splitlines():
        kind, name, *values = line.split()
        if kind == 'm':
            continue
        offset, count = map(int, values)
        result[name] = data[4 * offset:4 * (offset + count)]
    return result


@pytest.mark.skipif(not os.environ.get('LOCALFOLD_TEST_FEATURISERS'), reason='Needs built native featurisers and CCD')
@pytest.mark.parametrize('model', ['alphafold3', 'openbind0', 'boltz2', 'intellifold2', 'rosettafold3',
                                 'chai1', 'protenix2', 'mol1', 'opendde', 'opendde_v2'])
def test_native_json_cif_conditioning(tmp_path, model):
    template = tmp_path / 'template.cif'
    atom_array_to_file(_atoms(HIT), template, config=CIFWriteConfig(id='hit', include_entity_categories=True,
        extra_categories={'pdbx_audit_revision_history': {'revision_date': ['2020-01-01']}}))
    fields = dict(unpairedMsa=f'>query\n{SEQUENCE}\n>unpaired\n{HIT}\n',
        pairedMsa=f'>query\n{SEQUENCE}\n>UniRef100_X TaxID=42\n{HIT}\n', templates=[
            dict(mmcif=template.read_text(), queryIndices=list(range(12)), templateIndices=list(range(12)))])
    constraints = ([{'contact': dict(token1=['A', 2], token2=['A', 9], maxDistance=8)}]
                   if model in ('boltz2', 'chai1') else [])
    ordinary = fi.Input.from_json(json.dumps(dict(name='parity', dialect='alphafold3', version=4,
        modelSeeds=[7], sequences=[{'protein': dict(id='A', sequence=SEQUENCE, **fields)}], constraints=constraints)))
    source = tmp_path / 'input.cif'
    ac.write_annotated_cif(_atoms(offset=100), source,
        folding_controls=dict(chains={'A': fields}, constraints=constraints, modelSeeds=[7]))
    annotated = ac.annotated_cif_to_input(source, model=model)

    runner = ModelRunner.__new__(ModelRunner)
    runner.model, runner.port, runner.esm = model, 'af3', False
    runner.family = 'af3' if model == 'alphafold3' else model
    runner.bin_dir = runner.featurise_dir = Path(os.environ['LOCALFOLD_TEST_FEATURISERS'])
    runner.ccd = Path(os.environ['LOCALFOLD_TEST_CCD'])
    runner.timeout, runner.environment = 120, None
    runner.serial, runner._lock = 0, threading.Lock()
    runner.directory = tmp_path / 'worker'
    runner.directory.mkdir()
    class StopBeforeGPU(Exception):
        pass
    def stop(_):
        raise StopBeforeGPU
    runner._start = lambda: stop(None)
    for label, inp in [('json', ordinary), ('cif', annotated)]:
        with pytest.raises(StopBeforeGPU):
            source = tmp_path / f'{label}.json' if label == 'json' else tmp_path / 'input.cif'
            if label == 'json':
                source.write_text(inp.to_json())
            runner.fold(source, tmp_path / label)
        payload = json.loads((tmp_path / label / 'native_input/job.json').read_text())
        assert payload.get('_bondsAreTopology', False) is (label == 'cif')
        if inp.bonds_are_topology:
            assert payload['bondedAtomOrders'] == list(inp.bonded_atom_orders)
    a, b = [_entries(tmp_path / label / 'native_input') for label in ('json', 'cif')]
    keys = [k for k in a if any(word in k.lower() for word in ('msa', 'template', 'profile', 'deletion',
                                                             'contact', 'pocket', 'distancerestraint'))]
    assert keys
    assert all(a[k] == b[k] for k in keys), [k for k in keys if a[k] != b[k]]
