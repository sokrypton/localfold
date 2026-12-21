"""Explicit opt-in. Exercise both stages of the native input path without weights."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from biotite.structure.io.pdbx import CIFFile
from localfold.folding import supported_models

# Expected numbers of inter-residue links, including peptide connectivity.
LINKS = {
    '6lyz': 132, '5ocm': 576, '6wtf': 543, '3wbm': 386, '4kpy': 710,
    '6mtg': 578, '7rxs': 123, '1ivo': 1163, '5w40': 333, '3wrh': 409, '4ndz': 1613,
    '7psx': 94, '1y26': 72, '1y26_msa': 72, '2w3o': 108, '2w3o_msa': 108,
    '2w3o_single_sequence': 108, '1arx': 355, '1arx_custom_hem': 355,
    '1arx_single_sequence': 355, '1arx_custom_hem_single_sequence': 355,
    'cropped_2w3o': 57, 'split_2w3o_phosphates': 110, 'modified_1a1e': 214,
    'bonded_retinal': 7, 'hydrated_retinal': 7, 'crambin': 48, 'gapped_crambin': 48,
    'crambin_template': 48, 'internal_backbone': 48, 'mse_template': 140,
    'linear_protein': 19, 'numbered_linear_protein': 19, 'linear_protein_dimer': 38,
    'template_hit': 290,
}
METALS = {
    '6wtf', '4kpy', '3wrh', '1y26', '1y26_msa', '2w3o', '2w3o_msa',
    '2w3o_single_sequence', 'split_2w3o_phosphates', '1arx', '1arx_custom_hem',
    '1arx_single_sequence', '1arx_custom_hem_single_sequence',
}
RETINAL = {'bonded_retinal', 'hydrated_retinal'}
TEMPLATES = {
    '2w3o', '1arx', '1arx_custom_hem', 'cropped_2w3o', 'mse_template',
    'internal_backbone', 'crambin_template',
}
LINEAR = {'linear_protein', 'numbered_linear_protein', 'linear_protein_dimer'}


def refusal(model, case):
    # Check the first diagnostic even when the structure has multiple unsupported features.
    if case == 'template_hit':
        return 'template-hit search files'
    if model.startswith('esmfold2'):
        if case in METALS | RETINAL:
            return 'single inter-residue'
        if case in TEMPLATES:
            return 'coordinate template'
        return None
    if model == 'bioemu2' and case in TEMPLATES:
        return 'coordinate template'
    if case == '1y26_msa' and model not in {'alphafold3', 'rosettafold3'}:
        return 'RNA MSA'
    if case in METALS:
        return 'does not yet encode coordination bonds'
    if case == 'mse_template':
        return 'MSE is not supported'
    if model.startswith('af2_') and case not in LINEAR:
        return 'AlphaFold 2'
    if model == 'helico' and case in TEMPLATES:
        return 'takes no template'
    if model == 'rosettafold3' and case in {
        '6lyz', '1ivo', '4ndz', 'crambin', 'gapped_crambin', 'internal_backbone', 'crambin_template',
    }:
        return 'RoseTTAFold3 cannot encode annotated link'
    return None


def run(binary, *args):
    # The shared binary dispatches featurisers by argv[0].
    return subprocess.run(list(map(str, args)), executable=binary, capture_output=True,
                          text=True, timeout=360, check=False)


def export(binary, ccd, model, folder):
    flags = json.loads((folder / 'featurise-flags.json').read_text())
    if model.startswith('af2_'):
        port = 'af2'
        # AF2 reads only the architecture marker when exporting features.
        weights = folder / 'weights'
        weights.mkdir()
        (weights / 'model.idx').write_text(f'm meta/multimer {int(model == "af2_multimer")}\n')
        flags += [f'--weights={weights}', '--recycles=1', '--max-msa=4', '--max-extra=4']
    else:
        flags.append(f'--ccd={ccd}')
        if model.startswith('esmfold2'):
            port = 'ef2'
        elif model == 'bioemu2':
            port = 'bioemu2'
        else:
            port = 'af3'
            flags += [f'--family={model}', '--no-weights', '--wide-tokens']
    return run(binary, f'{port}-featurise', folder, f'--job={folder / "job.json"}', *flags)


def check_job(folder, case, source):
    job = json.loads((folder / 'job.json').read_text())
    assert job['_bondsAreTopology']
    for key in ('bondedAtomPairs', 'bondedAtomOrders', 'bondedAtomTypes'):
        assert len(job[key]) == LINKS[case]
    if case in RETINAL:
        pairs = [pair for pair, order in zip(job['bondedAtomPairs'], job['bondedAtomOrders'], strict=True)
                 if order == 'doub']
        assert pairs == [[['A', 4, 'NZ'], ['P', 1, 'C15']]]
    if case in ('numbered_linear_protein', 'gapped_crambin'):
        length = 20 if case == 'numbered_linear_protein' else 46
        assert job['residueNumbering']['A'] == list(range(3, 3 * length + 1, 3))
        assert job['modelResidueNumbering']['A'] == list(range(1, length + 1))
    if case == 'cropped_2w3o':
        assert job['modelResidueNumbering']['A'][:5] == [1, 2, 3, 4, 22]
    templates = [(chain['id'], template) for entry in job['sequences']
                 for chain in [entry.get('protein', {})] for template in chain.get('templates', [])]
    expected = {
        'cropped_2w3o': {'A': 56, 'C': 8}, 'crambin_template': {'A': 46},
        'internal_backbone': {'A': 46},
    }.get(case, {})
    assert sorted(chain for chain, _ in templates) == sorted(expected)
    for chain, template in templates:
        assert template['coordinateTarget']
        assert template['queryIndices'] == template['templateIndices'] == list(range(expected[chain]))
        sites = CIFFile.read(source).block['atom_site']
        target = CIFFile.deserialize(template['mmcif']).block['atom_site']
        atom_names = sites['label_atom_id'].as_array(str)
        keep = (sites['label_asym_id'].as_array(str) == chain) & (atom_names != 'OXT')
        if case == 'internal_backbone':
            keep &= np.isin(atom_names, ['N', 'CA', 'C', 'O'])
        np.testing.assert_array_equal(target['label_atom_id'].as_array(str), atom_names[keep])
        for axis in ('Cartn_x', 'Cartn_y', 'Cartn_z'):
            offset = 10 if case == 'internal_backbone' else 0
            np.testing.assert_allclose(target[axis].as_array(float),
                                       sites[axis].as_array(float)[keep] + offset,
                                       rtol=0, atol=0.00051)


def check_af3_tensors(binary, tensors, meta, source):
    def read(key, dtype='<i4'):
        offset, count = tensors[key]
        return np.fromfile(binary, dtype=dtype, count=count, offset=4 * offset)

    sites = CIFFile.read(source).block['atom_site']
    chains = sites['label_asym_id'].as_array(str)
    names = sites['label_atom_id'].as_array(str)
    n = int(meta['batch.tokens'])
    bonds = read('batch.bondMatrix', '<f4').reshape(n, n)
    if source.stem in RETINAL:
        # The CCD retains a terminal leaving O1 absent from the linked product.
        dense = int(meta['batch.dense'])
        chars = read('batch.refAtomNameChars').reshape(n, dense, 4)
        ligand = [''.join(chr(v + 32) for v in row).strip()
                  for row in chars[read('batch.asymId') == 2, 0]]
        assert sorted(ligand) == sorted(names[chains == 'P'])
        assert bonds[3, 7 + ligand.index('C15')] == 1
        return

    # Source rows are residue ordered, including the two modified residues
    # expanded into 10 and 11 atom tokens in the second chain.
    repeats = np.ones(64, dtype=int)
    repeats[59:61] = [10, 11]
    ids = sites['auth_seq_id'].as_array(int)[names == 'CA']
    ids[:56] -= ids[0] - 1
    np.testing.assert_array_equal(read('batch.features.residueIndex'), np.repeat(ids, repeats))
    np.testing.assert_array_equal(read('batch.features.tokenIndex'), np.arange(1, 84))
    asym = np.repeat([1, 2], [56, 27])
    for key in ('asymId', 'entityId'):
        np.testing.assert_array_equal(read('batch.features.' + key), asym)
    np.testing.assert_array_equal(read('batch.features.symId'), np.ones(83))
    assert bonds.sum() == 22 and bonds[58, 59] == bonds[63, 69] == bonds[78, 80] == 1

    # Reconstruct every distance bin independently from the authored atoms.
    # AlphaFold 3 uses CA for glycine and CB for the other residues here.
    gly = sites['label_comp_id'].as_array(str) == 'GLY'
    beta = np.where(gly, names == 'CA', names == 'CB')
    positions = np.stack([sites[f'Cartn_{a}'].as_array(float)[beta] for a in 'xyz'], axis=1)
    points = np.repeat(positions, repeats, axis=0)
    same = asym[:, None] == asym[None, :]
    distance = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    bins = np.searchsorted(np.linspace(3.25, 50.75, 39), distance) - 1
    np.testing.assert_array_equal(read('template.0.distogramBin').reshape(n, n), np.where(same, bins, -1))
    for key in ('backboneMask2d', 'pseudoBetaMask2d'):
        np.testing.assert_array_equal(read('template.0.' + key, '<f4').reshape(n, n), same)
    assert (meta['template.0.repeat'], meta['template.1.repeat']) == ('1', '3')
    np.testing.assert_array_equal(read('template.0.aatype'), read('batch.aatype'))
    np.testing.assert_array_equal(read('template.1.aatype'), np.zeros(n))


def check_tensors(folder, case, model, source):
    binary = folder / 'model.bin'
    tensors, meta = {}, {}
    end = 0
    for line in (folder / 'model.idx').read_text().splitlines():
        kind, key, *fields = line.split()
        if kind == 'm':
            meta[key], = fields
            continue
        assert kind in {'t', 'i'} and key not in tensors
        offset, count = map(int, fields)
        assert offset == end and count >= 0
        end += count
        tensors[key] = (offset, count)
    assert binary.stat().st_size == 4 * end > 0
    tokens = int(meta.get('batch.tokens', meta.get('meta/tokens', '0')))
    assert tokens > 0
    if model == 'alphafold3' and case in RETINAL | {'cropped_2w3o'}:
        check_af3_tensors(binary, tensors, meta, source)
    if case in LINEAR:
        assert tokens == (40 if case == 'linear_protein_dimer' else 20)
    if case in TEMPLATES:
        key = ('template.0.featuresVal' if 'template.0.featuresVal' in tensors
               else 'template.0.backboneMask2d')
        offset, count = tensors[key]
        values = np.fromfile(binary, dtype='<f4', count=count, offset=4 * offset)
        assert np.all(np.isfinite(values)) and np.any(values)


@pytest.mark.parametrize('case', LINKS)
@pytest.mark.parametrize('model', supported_models())
def test_native_model(model, case):
    binary = Path(os.environ['LOCALFOLD_TEST_NATIVE']).resolve(strict=True)
    ccd = Path(os.environ['LOCALFOLD_TEST_CCD']).resolve(strict=True)
    source = (Path(os.environ['ATOMWORKS_CASES']) / f'{case}.cif').resolve(strict=True)
    expected = refusal(model, case)
    # Large tensors need exist only until this individual test finishes.
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        result = run(binary, binary, 'prepare-input', f'--input={source}', f'--out={folder}',
                     f'--family={model}', f'--ccd={ccd}')
        if not result.returncode:
            result = export(binary, ccd, model, folder)
        if expected:
            assert result.returncode == 1 and expected in result.stderr, result.stderr
            return
        assert result.returncode == 0, result.stderr
        check_job(folder, case, source)
        check_tensors(folder, case, model, source)


@pytest.mark.parametrize('model', supported_models())
def test_crop_context(model, tmp_path):
    """A discontinuous crop of chain A followed by an untouched chain B."""
    binary = Path(os.environ['LOCALFOLD_TEST_NATIVE']).resolve(strict=True)
    ccd = Path(os.environ['LOCALFOLD_TEST_CCD']).resolve(strict=True)
    source = (Path(os.environ['ATOMWORKS_CASES']) / 'crops/context.cif').resolve(strict=True)
    result = run(binary, binary, 'prepare-input', f'--input={source}', f'--out={tmp_path}',
                 f'--family={model}', f'--ccd={ccd}')
    assert result.returncode == 0, result.stderr
    job = json.loads((tmp_path / 'job.json').read_text())
    residue_ids = [2, 3, 4, 5, 10, 11, 12, 13, 17, 18, 19]
    positions = [x - 1 for x in residue_ids]
    assert job['residueNumbering']['A'] == residue_ids
    assert job['modelResidueNumbering']['A'] == positions
    result = export(binary, ccd, model, tmp_path)
    assert result.returncode == 0, result.stderr
    arrays = {}
    for line in (tmp_path / 'model.idx').read_text().splitlines():
        kind, name, *fields = line.split()
        if kind == 'i':
            offset, count = map(int, fields)
            arrays[name] = np.fromfile(tmp_path / 'model.bin', dtype='<i4', count=count, offset=4 * offset)

    if model.startswith('esmfold2'):
        # Both 20-residue ESM-C sequences include a start and end marker.
        np.testing.assert_array_equal(arrays['lm/token_to_row'], residue_ids + list(range(23, 43)))
        np.testing.assert_array_equal(arrays['lm/sequence_id'], [0] * 22 + [1] * 22)
    elif model == 'chai1':
        np.testing.assert_array_equal(arrays['esm.tokenRow'], positions + list(range(20, 40)))
        np.testing.assert_array_equal(arrays['esm.chainLengths'], [20, 20])

    rows = positions + list(range(1, 21))
    if 'batch.residueIndex' in arrays:
        np.testing.assert_array_equal(arrays['batch.residueIndex'], rows)
    else:
        idx = arrays['residue_index']
        if model.startswith('af2_') or model == 'bioemu2':
            np.testing.assert_array_equal(np.diff(idx[:11]), np.diff(residue_ids))
            np.testing.assert_array_equal(np.diff(idx[11:]), np.ones(19))
        else:
            np.testing.assert_array_equal(idx, np.array(rows) - 1)


@pytest.mark.parametrize('model', supported_models())
def test_fastplms_reference_options(model, monkeypatch):
    """Check command construction only. No weights, binaries or worker."""
    from generate_native_folds import generation_options
    from localfold.folding import _flags

    monkeypatch.delenv('ESM_WEIGHTS', raising=False)
    monkeypatch.setenv('ESMC_WEIGHTS', '/fake/esmc')
    assert _flags(generation_options(model)) == ['--esmc-weights=/fake/esmc']
    if model in ('esmfold2_lm300m', 'esmfold2_lm600m'):
        assert _flags(generation_options(model, fastplms=True)) == [
            '--esmc-weights=/fake/esmc', '--lm-dropout=0.0']
    else:
        with pytest.raises(ValueError, match='FastPLMs'):
            generation_options(model, fastplms=True)
