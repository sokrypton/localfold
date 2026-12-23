"""Translate raw ESMFold2 model positions before publishing scores."""
from __future__ import annotations


def numbering_job(job: dict | list) -> dict:
    if isinstance(job, list) and job:
        job = job[0]
    if not isinstance(job, dict):
        raise ValueError("expected a job object or a non-empty list of jobs")
    for key in ("residueNumbering", "modelResidueNumbering"):
        numbering = job.get(key, {})
        if not isinstance(numbering, dict):
            raise ValueError(f"{key} must be an object")
        for chain, values in numbering.items():
            if not isinstance(values, list) or any(not isinstance(v, int) or isinstance(v, bool) for v in values):
                raise ValueError(f"{key} for {chain} must be a list of integers")
            if len(set(values)) != len(values):
                raise ValueError(f"duplicate residue numbers in {key} for {chain}")
    author = job.get("residueNumbering", {})
    model = job.get("modelResidueNumbering", {})
    for chain in author.keys() & model.keys():
        if len(author[chain]) != len(model[chain]):
            raise ValueError(f"inconsistent residue numbering for {chain}")
    return job


def author_ids(job: dict | list, chains: list[str], residues: list[int]) -> list[int]:
    job = numbering_job(job)
    author = job.get("residueNumbering", {})
    model = job.get("modelResidueNumbering", {})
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
        maps[chain] = dict(zip(positions, labels))
    try:
        return [maps[c][r] if c in maps else r for c, r in zip(chains, residues)]
    except KeyError as error:
        raise ValueError(f"unknown model residue {error.args[0]}") from error
