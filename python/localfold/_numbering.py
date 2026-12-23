"""Translate raw ESMFold2 model positions before publishing scores."""
from __future__ import annotations


def author_ids(job: dict | list, chains: list[str], residues: list[int]) -> list[int]:
    job = job[0] if isinstance(job, list) else job
    author = job.get("residueNumbering") or {}
    model = job.get("modelResidueNumbering") or {}
    if not (author or model):
        return residues
    if len(chains) != len(residues):
        raise ValueError("token chain and residue counts differ")
    maps = {}
    for chain in author.keys() | model.keys():
        positions = model.get(chain)
        labels = author.get(chain)
        dense = range(1, len(labels if positions is None else positions) + 1)
        if positions is None:
            positions = dense
        if labels is None:
            labels = dense
        if len(positions) != len(labels) or len(set(positions)) != len(positions):
            raise ValueError(f"inconsistent residue numbering for {chain}")
        maps[chain] = dict(zip(positions, labels))
    try:
        return [maps[c][r] if c in maps else r for c, r in zip(chains, residues)]
    except KeyError as error:
        raise ValueError(f"unknown model residue {error.args[0]}") from error
