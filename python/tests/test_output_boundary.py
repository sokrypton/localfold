"""Exercise native publication using a completed worker response without a GPU."""

import json
import os
import threading
from types import SimpleNamespace

import pytest
from native_helpers import cif_text, cif_fields, run_native, native_binary
from localfold import annotated_cif as bridge


@pytest.mark.parametrize('model,port', [('alphafold3', 'af3'), ('af2_ptm', 'af2'), ('bioemu2', 'bioemu2')])
@pytest.mark.parametrize('full_outputs', [True, False])
@pytest.mark.parametrize('topology', [False, True])
def test_native_output_publication(tmp_path, monkeypatch, model, port, full_outputs, topology):
    source = tmp_path / 'input.json'
    payload = dict(name='prediction', modelSeeds=[7], dialect='alphafold3', version=4,
        sequences=[{'protein': dict(id=chain, sequence=sequence, unpairedMsa='', pairedMsa='', templates=[])}
                   for chain, sequence in [('X', 'A'), ('Y', 'G')]],
        residueNumbering={'X': [7], 'Y': [9]}, modelResidueNumbering={'X': [1], 'Y': [1]})
    if port != 'af2':
        payload.update(bondedAtomPairs=[[['X', 1, 'N'], ['Y', 1, 'C']]], bondedAtomOrders=['doub'])
    if topology:
        payload['_bondsAreTopology'] = True
    source.write_text(json.dumps(payload))
    executable = native_binary()
    runner = bridge.ModelRunner.__new__(bridge.ModelRunner)
    runner.model, runner.port, runner.esm, runner.family = model, port, False, 'af3'
    runner.bin_dir = runner.featurise_dir = runner.weights = tmp_path
    runner.ccd = tmp_path / 'components.cif'
    runner.timeout, runner.num_recycles, runner.environment = 1, 3, {}
    runner.directory = tmp_path / 'worker'
    runner.directory.mkdir()
    runner.serial, runner._lock = 0, threading.Lock()
    output = tmp_path / 'result'
    native = ['X', 'Y'] if port == 'bioemu2' else ['A', 'B']
    has_confidence = port != 'bioemu2'
    raw = {
        '_atom_site.id': ['1', '2'],
        '_atom_site.label_asym_id': native, '_atom_site.label_seq_id': ['1', '1'],
        '_atom_site.auth_seq_id': ['7', '9'], '_atom_site.label_comp_id': ['ALA', 'GLY'],
        '_atom_site.label_atom_id': ['N', 'C'], '_atom_site.Cartn_x': ['1', '4'],
        '_atom_site.Cartn_y': ['2', '5'], '_atom_site.Cartn_z': ['3', '6'],
        '_atom_site.B_iso_or_equiv': ['50', '90'] if has_confidence else ['?', '?'],
        '_struct_conn.id': ['link1'], '_struct_conn.conn_type_id': ['covale'],
        '_struct_conn.pdbx_value_order': ['?'],
    }
    for partner, chain, residue, atom in [(1, native[0], '7', 'N'), (2, native[1], '9', 'C')]:
        for field, value in [('label_asym_id', chain), ('label_seq_id', '1'), ('auth_seq_id', residue), ('label_atom_id', atom)]:
            raw[f'_struct_conn.ptnr{partner}_{field}'] = [value]
    full = dict(token_chain_ids=native, token_res_ids=[7, 9] if port in {'af2', 'bioemu2'} else [1, 1],
                atom_plddts=[12, 34] if has_confidence else [None, None],
                pae=[[1, 3], [5, 7]] if has_confidence else [[None, None], [None, None]])

    if port == 'af2':
        raw = {k: v for k, v in raw.items() if not k.startswith('_struct_conn.')}

    def complete(_predicate):
        (output / 'prediction_model.cif').write_text(cif_text(raw))
        (output / 'prediction_model_confidences.json').write_text(json.dumps(full))
        (output / 'prediction_model_summary_confidences.json').write_text(json.dumps(
            dict(chain_ids=native, ptm=.8 if has_confidence else None, chain_ptm=[0, 0])))
        (runner.directory / f'{runner.serial:08}.done').write_text('0')

    runner._wait = complete
    runner._start = lambda: None
    def run_boundary(command, _log):
        if command[1] in ('prepare-input', 'finalize-output'):
            run_native(*command[1:])
        elif port == 'bioemu2':
            # Independent consumed-topology fixture: each chain has one residue,
            # so the vendor checker correctly reports not_checked.
            expected = dict(names=['N', 'C'], labels=['ALA', 'GLY'],
                            residueIdx=[1, 2], atomAsym=[0, 1], element=[7, 6],
                            bonds=[], declared=[], atomKeys=[['X', 7, 'N'], ['Y', 9, 'C']])
            (output / 'native_input/confidence.template.json').write_text(
                json.dumps(dict(physicality=expected)))
        # Worker inference is represented by the independent completed output
        # above; real feature comparisons have their own CPU integration tests.
    runner._run_native = run_boundary
    runner.fold(source, output, save_full_outputs=full_outputs)

    payload = json.loads((output / 'native_input/job.json').read_text())
    assert payload.get('_bondsAreTopology', False) is topology
    if port != 'af2':
        assert payload['bondedAtomPairs'] == [[['X', 1, 'N'], ['Y', 1, 'C']]]
        assert payload['bondedAtomOrders'] == ['doub']

    published = cif_fields(output / 'prediction_model.cif')
    assert published['_atom_site.label_asym_id'] == ['X', 'Y']
    if port != 'af2':
        assert published['_struct_conn.ptnr1_label_asym_id'] == ['X']
        assert published['_struct_conn.pdbx_value_order'] == ['doub']
    for field in ('id', 'label_seq_id', 'label_atom_id', 'Cartn_x', 'Cartn_y', 'Cartn_z', 'B_iso_or_equiv'):
        assert published['_atom_site.' + field] == raw['_atom_site.' + field]
    summary = json.loads((output / 'prediction_summary_confidences.json').read_text())
    assert summary['chain_ids'] == ['X', 'Y']
    assert summary['overall_plddt'] == (.7 if has_confidence else None)
    assert summary['overall_pae'] == (4. if has_confidence else None)
    assert summary['chain_pair_pae'] == ([[1., 3.], [5., 7.]] if has_confidence else None)
    confidence_path = output / 'prediction_confidences.json'
    assert confidence_path.exists() == full_outputs
    assert not (output / 'prediction_model_confidences.json').exists()
    if full_outputs:
        confidence = json.loads(confidence_path.read_text())
        assert confidence['token_chain_ids'] == ['X', 'Y']
        assert confidence['atom_chain_ids'] == ['X', 'Y']
        assert confidence['token_res_ids'] == [7, 9]
        assert confidence['pae'] == full['pae']
        assert confidence['atom_plddts'] == ([50., 90.] if has_confidence else [None, None])
    if not has_confidence:
        assert all(summary[key] is None for key in ('chain_pair_pae_min', 'chain_pair_iptm', 'chain_ptm', 'chain_iptm'))
        report = json.loads((output / 'prediction_physicality.json').read_text())
        assert report == dict(status='not_checked', reason=None, mode='high_quality', stats={})


@pytest.mark.parametrize('variant,mode,status,reason', [
    ('valid', 'high_quality', 'passed', None),
    ('valid', 'no_violations', 'passed', None),
    ('valid', 'high_quality_per_residue', 'passed', None),
    ('missing', 'high_quality', 'rejected', 'non_finite_atoms'),
    ('collapsed', 'high_quality', 'rejected', 'bad_bonds_backbone'),
    ('collapsed', 'no_filter', 'not_checked', None),
])
def test_bioemu_native_physicality(tmp_path, monkeypatch, variant, mode, status, reason):
    """Real native preparation and export; only neural coordinates are supplied."""
    ccd = os.environ.get('LOCALFOLD_TEST_CCD')
    if not ccd:
        pytest.skip('Set LOCALFOLD_TEST_CCD to components.cif')
    source = tmp_path / 'input.json'
    source.write_text(json.dumps(dict(name='gly', modelSeeds=[7],
        sequences=[{'protein': dict(id='X', sequence='GG', unpairedMsa='', pairedMsa='', templates=[])}],
        residueNumbering={'X': [101, 109]})))
    data = tmp_path / 'native'
    run_native('prepare-input', f'--input={source}', f'--out={data}', '--family=bioemu2')
    run_native('bioemu2-featurise', data, f'--job={data / "job.json"}', f'--ccd={ccd}')
    expected = json.loads((data / 'confidence.template.json').read_text())['physicality']
    assert set(map(tuple, expected['atomKeys'])) == {
        ('X', res, atom) for res in [101, 109] for atom in ['N', 'CA', 'C', 'O']}
    geometry = {
        101: dict(N=[0, 0, 0], CA=[1.45, 0, 0], C=[2.8, .5, 0], O=[3, 1.7, 0]),
        109: dict(N=[3.85, -.1, 0], CA=[5.2, .3, 0], C=[6.6, 0, 0], O=[7, 1.2, 0]),
    }
    atoms = expected['atomKeys'][1:] if variant == 'missing' else expected['atomKeys']
    coords = [[0, 0, 0] if variant == 'collapsed' else geometry[r][a] for _, r, a in atoms]
    fields = {
        '_atom_site.id': list(range(1, len(atoms) + 1)),
        '_atom_site.label_asym_id': [c for c, _, _ in atoms],
        '_atom_site.label_seq_id': [1 if r == 101 else 2 for _, r, _ in atoms],
        '_atom_site.auth_seq_id': [r for _, r, _ in atoms],
        '_atom_site.label_atom_id': [a for _, _, a in atoms],
        '_atom_site.label_comp_id': ['GLY'] * len(atoms),
        '_atom_site.B_iso_or_equiv': ['?'] * len(atoms),
    }
    for k, axis in enumerate('xyz'):
        fields['_atom_site.Cartn_' + axis] = [xyz[k] for xyz in coords]
    output = tmp_path / 'gly_model.cif'
    output.write_text(cif_text(fields))
    before = cif_fields(output)
    (tmp_path / 'gly_model_confidences.json').write_text(json.dumps(
        dict(token_chain_ids=['X', 'X'], token_res_ids=[101, 109])))
    (tmp_path / 'gly_model_summary_confidences.json').write_text('{}')
    monkeypatch.setenv('BIOEMU2_PHYSICALITY', mode)
    run_native('finalize-output', f'--input={data / "job.json"}', f'--out={output}', '--family=bioemu2')
    report = json.loads((tmp_path / 'gly_model_physicality.json').read_text())
    assert (report['status'], report['reason'], report['mode']) == (status, reason, mode)
    assert cif_fields(output) == before
    if variant == 'valid':
        assert all(value == 0 for value in report['stats'].values())
    if variant == 'missing':
        assert report['stats']['non_finite_atoms'] == 1
