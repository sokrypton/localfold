"""Resident native folding: the ports own input preparation and publication."""
from __future__ import annotations

import errno
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque

from . import BIN

_AF3 = {'alphafold3', 'openbind0', 'boltz2', 'intellifold2', 'rosettafold3',
        'chai1', 'protenix2', 'mol1', 'opendde', 'opendde_v2', 'helico'}
_ESM = dict(zip(('esmfold2', 'esmfold2_fast', 'esmfold2_1', 'esmfold2_1_fast',
                'esmfold2_lm600m', 'esmfold2_lm300m'),
               ('ef2', 'ef2-fast', 'ef2.1', 'ef2.1-fast', 'ef2-fast-600m', 'ef2-fast-300m')))
_ALIASES = {'af3': 'alphafold3', 'rf3': 'rosettafold3', 'chai': 'chai1', 'protenix_v2': 'protenix2'}


def supported_models() -> tuple[str, ...]:
    return tuple(sorted(_AF3 | _ESM.keys() | {'bioemu2', 'af2_ptm', 'af2_multimer'}))


def _flags(options):
    """Python keyword spellings of native options; True is a bare switch."""
    flags = []
    for key, value in options.items():
        key = key.replace('_', '-')
        if not re.fullmatch('[a-z][a-z0-9-]*', key):
            raise ValueError(f'Invalid native option: {key}')
        if value is None:
            continue
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'{key} must be a finite number')
        if key in {'seed', 'recycles', 'steps', 'passes', 'samples'}:
            minimum = 0 if key in {'seed', 'recycles'} else 1
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'{key} must be an integer >= {minimum}')
        if value is False:
            continue
        if key == 'seeds':
            seeds = list(value)
            if not seeds or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in seeds):
                raise ValueError('seeds must be a non-empty sequence of integers >= 0')
            if len(set(seeds)) != len(seeds):
                raise ValueError('seeds must not contain duplicates')
            value = ','.join(map(str, seeds))
        flag = '--' + key + ('' if value is True else '=' + str(value))
        if '\n' in flag or '\r' in flag or '\x00' in flag:
            raise ValueError('Native arguments cannot contain newlines or NUL bytes')
        flags.append(flag)
    if options.get('seed') is not None and options.get('seeds') is not None:
        raise ValueError('Pass either seed or seeds, not both')
    return flags


def _is_cif(path):
    """The native ports' own test (folding_input.h isCifPath): .cif or .mmcif, optionally .gz/.zst/.xz."""
    name = str(path).lower()
    for ext in ('.gz', '.zst', '.xz'):
        if name.endswith(ext):
            name = name[:-len(ext)]
            break
    return name.endswith(('.cif', '.mmcif'))


def _output_stem(path: Path) -> str:
    """Output filename stem with optional compression suffix (.gz/.zst/.xz) stripped before the structure suffix."""
    name = path.name
    lower = name.lower()
    for ext in ('.gz', '.zst', '.xz'):
        if lower.endswith(ext):
            name = name[:-len(ext)]
            break
    return Path(name).stem


class ModelRunner:
    """One resident model, using the same options as ``cf-<port>``.

    ``fold(source, output, **options)`` passes a JSON/CIF path and output filename
    directly to the native client. ``fold_batch`` overlaps at most two clients
    with one resident GPU process. All paths and settings are explicit.
    """

    def __init__(self, model, model_dir, *, bin_dir=None, timeout=1200, **options):
        self.model = _ALIASES.get(model, model)
        checkpoint = re.fullmatch(r'model_[1-5]_(ptm|multimer_v3)', model)
        if checkpoint:
            self.model = 'af2_multimer' if checkpoint[1] == 'multimer_v3' else 'af2_ptm'
        if self.model not in supported_models():
            raise ValueError(f'{model} has no native folding port')
        self.port = ('af3' if self.model in _AF3 else 'ef2' if self.model in _ESM
                     else 'af2' if self.model.startswith('af2_') else 'bioemu2')
        native_model = _ESM.get(self.model, {'alphafold3': 'af3', 'af2_ptm': 'model_1_ptm',
                                           'af2_multimer': 'model_1_multimer_v3'}.get(self.model, self.model))
        if checkpoint:
            native_model = model
        self.binary = Path(bin_dir or BIN).resolve() / f'cf-{self.port}'
        if not self.binary.is_file() or not os.access(self.binary, os.X_OK):
            raise FileNotFoundError(f'Native executable is missing: {self.binary}')
        if not 0 < timeout <= threading.TIMEOUT_MAX:
            raise ValueError(f'timeout must be positive and at most {threading.TIMEOUT_MAX} seconds')
        self.timeout = timeout
        if {'serve', 'server', 'batch', 'job', 'out', 'weights', 'model'} & options.keys():
            raise ValueError('ModelRunner owns the native process, model, weights and input/output options')
        flags = _flags(options)
        self._lock = threading.RLock()
        self._temporary = tempfile.TemporaryDirectory(prefix='localfold-')
        self.directory = Path(self._temporary.name)
        self.log_path = self.directory / 'server.log'
        try:
            self.log = self.log_path.open('w')
        except BaseException:
            self._temporary.cleanup()
            raise
        self.process = None
        self._closed = False
        self._clients = set()
        self._collateral_reset = set()
        self._cancel = None
        self._continue_on_error = True
        self.command = [str(self.binary), f'--model={native_model}', f'--weights={Path(model_dir).resolve()}',
                        *flags, f'--serve={self.directory}']

    def _stop_process(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process = None

    def _stop(self):
        self._stop_process()
        for client in self._clients:
            if client.poll() is None:
                try:
                    client.terminate()
                except OSError:
                    pass
        for client in self._clients:
            try:
                client.wait(timeout=2)
            except subprocess.TimeoutExpired:
                client.kill()
                client.wait()
        self._clients.clear()

    def _reset_worker(self):
        self._stop()
        self.log.close()
        self.log = self.log_path.open('w')
        for pattern in ('*.job', '*.done', '*.tmp', '[0-9]*.log', 'pid', 'model', 'port', 'featurise'):
            for path in self.directory.glob(pattern):
                path.unlink()

    def start(self):
        """Load the model once; a later request can restart a failed server."""
        with self._lock:
            if self._closed:
                raise RuntimeError("ModelRunner is closed")
            if self.process is not None and self.process.poll() is not None:
                self._reset_worker()
            if self.process is not None:
                return
            self.process = subprocess.Popen(self.command, stdout=self.log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + self.timeout
            ready = re.compile(rf'(?m)^(?:serving|[a-z0-9._-]+: serving {re.escape(str(self.directory))})\s*$')
            while not ready.search(self.log_path.read_text(errors='replace')):
                if self.process.poll() is not None or time.monotonic() >= deadline:
                    detail = self.log_path.read_text(errors='replace')[-4000:]
                    self._reset_worker()
                    raise RuntimeError(f'Native worker stopped or timed out:\n{detail}')
                time.sleep(.005)

    def fold(self, source, output, **options):
        """Fold to an explicit output file; annotations and sidecars are native."""
        if {'serve', 'server', 'batch', 'job', 'out', 'weights', 'model'} & options.keys():
            raise ValueError('Pass source/output to fold(); model and weights belong to ModelRunner')
        output = Path(output).resolve()
        # A CIF job is always prepared (its annotations need it); a JSON job folds as `cf-<port> --job` does unless the
        # caller asks for prepared=, since preparing a JSON job is a separate, stricter path.
        if _is_cif(source):
            options.setdefault('prepared', output.with_name(_output_stem(output) + '_input.cif'))
        command = [str(self.binary), f'--server={self.directory}',
                   *_flags(dict(job=Path(source).resolve(), out=output, **options))]
        for attempt in range(3):
            with tempfile.TemporaryFile(mode='w+') as log:
                with self._lock:
                    if self._cancel is not None and self._cancel.is_set():
                        return
                    self.start()
                    server = self.process
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                    self._clients.add(process)
                try:
                    code = process.wait(timeout=self.timeout)
                except BaseException:
                    # Stop the consumer first so the native client can release its input safely.
                    with self._lock:
                        if not self._continue_on_error and self._cancel is not None:
                            self._cancel.set()
                        if self.process is server:
                            if (
                                self._continue_on_error
                                and not self._closed
                                and not (self._cancel is not None and self._cancel.is_set())
                            ):
                                for client in self._clients:
                                    if client is not process:
                                        self._collateral_reset.add(client)
                            self._reset_worker()
                    raise
                finally:
                    with self._lock:
                        self._clients.discard(process)
                        collateral = process in self._collateral_reset
                        self._collateral_reset.discard(process)
                if code:
                    if (
                        collateral
                        and attempt < 2
                        and not self._closed
                        and not (self._cancel is not None and self._cancel.is_set())
                    ):
                        continue
                    log.seek(0)
                    raise RuntimeError(log.read()[-4000:])
                return

    def fold_batch(self, requests, *, prefetch=True, continue_on_error=False):
        """Return ordered per-request outcomes, with bounded CPU/GPU overlap."""
        items = list(requests)
        try:
            outputs = [os.path.normcase(str(Path(item['output']).resolve().parent)) for item in items]
            parallel = prefetch and len(set(outputs)) == len(outputs)
        except (KeyError, TypeError, ValueError, OSError, RuntimeError):
            parallel = False
        workers = 2 if parallel else 1
        results = []
        aborted = threading.Event()
        with self._lock:
            self._cancel = aborted
            self._continue_on_error = continue_on_error

        def run(item):
            if aborted.is_set():
                return
            self.fold(**item)

        pool = ThreadPoolExecutor(max_workers=workers)
        pending = deque()
        completed = False
        try:
            pending.extend(pool.submit(run, item) for item in items[:workers])
            for index in range(len(items)):
                try:
                    pending.popleft().result()
                    results.append(None)
                except Exception as error:
                    if not continue_on_error:
                        raise
                    results.append(error)
                if index + workers < len(items):
                    pending.append(pool.submit(run, items[index + workers]))
            completed = True
            return results
        finally:
            if not completed:
                with self._lock:
                    aborted.set()
                    for client in list(self._clients):
                        try:
                            client.terminate()
                        except OSError:
                            pass
                for future in pending:
                    future.cancel()
            else:
                aborted.set()
            pool.shutdown(wait=True)
            with self._lock:
                if self._cancel is aborted:
                    self._cancel = None
                    self._continue_on_error = True

    def close(self) -> None:
        """Release the resident GPU process and its private request directory."""
        with self._lock:
            self._closed = True
            if self.process is not None and self.process.poll() is None:
                try:
                    quit_tmp = self.directory / "quit.tmp"
                    quit_tmp.write_text("quit\n")
                    quit_tmp.rename(self.directory / "~quit.job")
                    self.process.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            self._stop()
            self.log.close()
        try:
            self._temporary.cleanup()
        except OSError as error:
            if error.errno != errno.ENOTEMPTY or error.filename != str(self.directory):
                raise
            # NFS can briefly retain .nfs files after every handle has closed.
            # Wait only for the root to become empty; never unlink these entries.
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                if any(not re.fullmatch(r"\.nfs[0-9a-f]+", p.name) for p in self.directory.iterdir()):
                    raise
                try:
                    self.directory.rmdir()
                except OSError as retry:
                    if retry.errno != errno.ENOTEMPTY:
                        raise
                    time.sleep(min(0.01, max(0, deadline - time.monotonic())))
                else:
                    return
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
