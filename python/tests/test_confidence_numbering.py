"""Native confidence identities agree with authored CIF residue labels."""
import json

import pytest
from native_helpers import cif_text, run_native


def publish(tmp_path, sequences, token_chains, token_residues, authored, *, numbering=None, model_numbering=None):
    job = dict(name='test', sequences=sequences, modelSeeds=[1])
    if numbering is not None:
        job['residueNumbering'] = numbering
    if model_numbering is not None:
        job['modelResidueNumbering'] = model_numbering
    source = tmp_path/'job.json'; source.write_text(json.dumps(job))
    n = len(token_chains)
    fields = {
        '_atom_site.id': list(map(str, range(1,n+1))),
        '_atom_site.label_asym_id': token_chains,
        '_atom_site.label_seq_id': list(map(str,token_residues)),
        '_atom_site.auth_seq_id': list(map(str,authored)),
        '_atom_site.label_comp_id': ['ALA']*n,
        '_atom_site.label_atom_id': [f'C{i}' for i in range(n)],
        '_atom_site.Cartn_x': list(map(str,range(n))), '_atom_site.Cartn_y': ['0']*n,
        '_atom_site.Cartn_z': ['0']*n, '_atom_site.B_iso_or_equiv': ['80']*n,
    }
    output=tmp_path/'model.cif'; output.write_text(cif_text(fields))
    full=dict(token_chain_ids=token_chains,token_res_ids=token_residues,pae=[[1]*n for _ in range(n)])
    (tmp_path/'model_confidences.json').write_text(json.dumps(full))
    (tmp_path/'model_summary_confidences.json').write_text('{}')
    run_native('finalize-output',f'--input={source}',f'--out={output}','--family=alphafold3')
    return json.loads((tmp_path/'model_confidences.json').read_text())['token_res_ids']


def test_multichain_atomized_tokens_and_ligand(tmp_path):
    sequences=[{'protein':dict(id='long_chain',sequence='ASG')},
               {'protein':dict(id='B',sequence='AG')}, {'ligand':dict(id='ligand',ccdCodes=['EDO']*4)}]
    expected=[3,6,6,9,9,12,4]
    assert publish(tmp_path,sequences,['A','A','A','A','B','B','C'],[1,2,2,5,1,2,4],expected,
                   numbering={'long_chain':[3,6,9],'B':[9,12]},
                   model_numbering={'long_chain':[1,2,5],'B':[1,2]}) == expected


@pytest.mark.parametrize('numbering,model_numbering,tokens,expected',[
    (None,None,[1,2],[1,2]), (None,{'A':[1,5]},[1,5],[1,2]),
    ({'A':[9,12]},None,[1,2],[9,12]),
])
def test_dense_defaults_and_model_only_gaps(tmp_path,numbering,model_numbering,tokens,expected):
    assert publish(tmp_path,[{'protein':dict(id='A',sequence='AG')}],['A','A'],tokens,expected,
                   numbering=numbering,model_numbering=model_numbering) == expected
