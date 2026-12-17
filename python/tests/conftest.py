import sys
import pytest


@pytest.fixture
def runtime(tmp_path):
    """Small executable stand-in for process lifecycle tests, never GPU inference."""
    script = tmp_path / 'client'
    script.write_text(f'#!{sys.executable}\n' + '''
import json, os, signal, sys, time
from pathlib import Path
flags = dict(arg[2:].partition('=')[::2] for arg in sys.argv[1:])
if 'serve' in flags:
    directory = Path(flags['serve'])
    (directory / 'pid').write_text(str(os.getpid()))
    print('serving', flush=True)
    while not (directory / '~quit.job').exists():
        time.sleep(.005)
else:
    source = Path(flags['job']).name
    if source == 'bad':
        sys.exit('bad input')
    if source == 'crash':
        os.kill(int((Path(flags['server']) / 'pid').read_text()), signal.SIGTERM)
        sys.exit('server stopped')
    if source == 'wait':
        time.sleep(60)
    Path(flags['out']).write_text(json.dumps(flags))
''')
    script.chmod(0o755)
    for port in ('af3', 'af2', 'ef2', 'bioemu2'):
        (tmp_path / f'cf-{port}').symlink_to(script)
    return tmp_path
