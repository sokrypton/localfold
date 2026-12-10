"""Locate the existing wheel binaries without building or downloading another runtime."""
from pathlib import Path
import os
import sys

from . import BIN


def runtime_directory(explicit=None):
    directory = Path(explicit or os.environ.get("LOCALFOLD_BIN_DIR") or BIN).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"LocalFold binary directory is missing: {directory}")
    return directory


def ccd_path(explicit=None):
    value = explicit or os.environ.get("LOCALFOLD_CCD")
    if value is None and os.environ.get("LIBCIFPP_DATA_DIR"):
        value = Path(os.environ["LIBCIFPP_DATA_DIR"]) / "components.cif"
    if value is None or not Path(value).is_file():
        raise FileNotFoundError("Pass ccd= or --ccd with a full components.cif, or set LOCALFOLD_CCD")
    return Path(value).resolve()


def featurisers(private_directory, bin_dir, explicit=None):
    """Private argv[0] aliases for the wheel's one cf-fetch binary."""
    explicit = explicit or os.environ.get("LOCALFOLD_FEATURISE_DIR")
    if explicit:
        return Path(explicit).resolve()
    target = bin_dir / "cf-fetch"
    if not os.access(target, os.X_OK):
        raise FileNotFoundError(f"LocalFold's bundled featuriser is missing or not executable: {target}")
    directory = private_directory / "featurise"
    directory.mkdir()
    for port in ("af3", "af2", "ef2", "bioemu2"):
        (directory / f"{port}-featurise").symlink_to(target)
    return directory
