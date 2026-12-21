"""codecfire.runlog in a real IPython shell: what a followed Colab run leaves in Drive."""
import json

import pytest

pytest.importorskip('IPython')
from IPython.core.interactiveshell import InteractiveShell  # noqa: E402

from codecfire import runlog  # noqa: E402


@pytest.fixture
def cell(tmp_path):              # start() is called inside each test, because pytest swaps sys.stdout after a fixture
    sh = InteractiveShell.instance()
    start = lambda: sh.run_cell(f"from codecfire import runlog\nRUN = runlog.start({str(tmp_path)!r}, 'nb', every_s=0.1)")
    status = lambda: json.loads((tmp_path / 'runs' / 'nb_status.json').read_text())
    yield start, sh.run_cell, status, tmp_path


def test_finished_run(cell):
    start, run, status, root = cell
    start()
    run("print('  FAILED a.ivf: x')\nprint('https://x-access-token:SECRET@github.com')")
    s = status()
    assert s['state'] == 'between_cells' and s['problem_lines'] == ['  FAILED a.ivf: x']
    run('6 * 7')
    run('RUN.finish()')
    s = status()
    assert s['state'] == 'finished' and '42' in s['last_lines']
    log = (root / 'runs' / s['log']).read_text()
    assert 'SECRET' not in log and 'FAILED a.ivf' in log


def test_error_and_interrupt(cell):
    start, run, status, _ = cell
    start()
    run("raise ValueError('boom')")
    assert status()['state'] == 'failed' and status()['error'] == 'ValueError: boom'
    run('raise KeyboardInterrupt')
    assert status()['state'] == 'stopped'
    run('x = 1')
    assert status()['state'] == 'between_cells' and status()['error'] == ''


def test_heartbeat_during_a_cell(cell):
    start, run, status, _ = cell
    start()
    seen = []
    import builtins
    builtins._peek = lambda: seen.append(status())
    run("import time\nprint('halfway')\ntime.sleep(0.5)\n_peek()")
    assert seen[0]['state'] == 'running' and 'halfway' in seen[0]['last_lines']


def test_unwritable_folder_does_not_stop_the_notebook(cell, monkeypatch):
    start, run, _, root = cell
    start()
    r = run(f"RUN.dir = __import__('pathlib').Path('/proc/nope')\nprint('ok')")
    assert r.success
