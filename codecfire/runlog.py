"""Save a Colab run's progress and output to Drive, so it can be followed without the browser that started it.

    RUN = runlog.start(DATA_ROOT, '03_encode')      # after the code has been loaded
    ...
    RUN.finish()                                    # last cell

Writes to <data_root>/runs/:
  <notebook>_status.json            state, current cell, start and update time, problem lines, last output lines
  <notebook>_<start time>.log       everything printed (and the value shown under each cell) since start()

States: running, between_cells, failed (a cell raised an error), stopped (interrupted by hand), finished.
Both files are also refreshed every few minutes while a cell runs. A 'running' file whose updated_utc is old
means that the runtime was disconnected. Problems with writing to Drive never stop the notebook.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from pathlib import Path

PROBLEM = re.compile(r'FAILED|CHECK |WARNING|not available:|no manifest for')
_SECRET = re.compile(r'x-access-token:[^@\s]+@')


def _utc() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


class _Tee:
    """Passes output on unchanged and keeps a copy."""

    def __init__(self, stream, keep):
        self._stream, self._keep = stream, keep

    def write(self, s):
        self._keep(s)
        return self._stream.write(s)

    def __getattr__(self, name):
        return getattr(self._stream, name)


class RunLog:
    def __init__(self, data_root, notebook: str, shell, every_s: float = 300):
        self.dir = Path(data_root) / 'runs'
        self.notebook, self.shell, self.every_s = notebook, shell, every_s
        self.started = _utc()
        self.log_name = f'{notebook}_{self.started.replace(":", "")}.log'
        self.state, self.cell, self.error, self.text = 'running', '', '', ''
        self.done = False
        self._lock, self._write_lock, self._end = threading.Lock(), threading.Lock(), threading.Event()

    def _keep(self, s):
        with self._lock:
            self.text += _SECRET.sub('x-access-token:***@', str(s))

    def _open(self):
        self._stdout = sys.stdout
        sys.stdout = self._tee = _Tee(sys.stdout, self._keep)
        self.shell.events.register('pre_run_cell', self._before)
        self.shell.events.register('post_run_cell', self._after)
        threading.Thread(target=self._heartbeat, daemon=True).start()
        self.save()

    def close(self):
        self._end.set()
        if sys.stdout is self._tee:
            sys.stdout = self._stdout
        for event, f in (('pre_run_cell', self._before), ('post_run_cell', self._after)):
            try:
                self.shell.events.unregister(event, f)
            except ValueError:
                pass

    def _heartbeat(self):
        while not self._end.wait(self.every_s):
            self.save()

    def _before(self, info=None):
        code = (getattr(info, 'raw_cell', '') or '').strip()
        self.state, self.done, self.error = 'running', False, ''
        self.cell = _SECRET.sub('***', code.splitlines()[0][:100]) if code else ''
        self.save()

    def _after(self, result=None):
        err = getattr(result, 'error_in_exec', None) or getattr(result, 'error_before_exec', None)
        if err is not None:
            self.state = 'stopped' if isinstance(err, KeyboardInterrupt) else 'failed'
            self.error = _SECRET.sub('x-access-token:***@', f'{type(err).__name__}: {err}')[:3000]
            self._keep(f'\n{self.state.upper()}: {self.error}\n')
        else:
            value = getattr(result, 'result', None)
            if value is not None:                       # what the notebook shows under the cell
                try:
                    self._keep((value.to_string() if hasattr(value, 'to_string') else repr(value)[:5000]) + '\n')
                except Exception:
                    pass
            self.state = 'finished' if self.done else 'between_cells'
        self.save()

    def finish(self):
        """Call in the last cell: the run counts as finished once that cell has ended without an error."""
        self.done = True
        print('run saved in', self.dir)

    def save(self):
        try:
            with self._write_lock:
                with self._lock:
                    text = self.text
                lines = [l for l in text.splitlines() if l.strip()]
                problems = [l for l in lines if PROBLEM.search(l)]
                status = {'notebook': self.notebook, 'state': self.state, 'started_utc': self.started,
                          'updated_utc': _utc(), 'current_cell': self.cell, 'error': self.error,
                          'n_problem_lines': len(problems), 'problem_lines': [l[:400] for l in problems[-40:]],
                          'log': self.log_name, 'last_lines': [l[:400] for l in lines[-60:]]}
                self.dir.mkdir(parents=True, exist_ok=True)
                (self.dir / self.log_name).write_text(text)
                (self.dir / f'{self.notebook}_status.json').write_text(json.dumps(status, indent=1))
        except Exception as ex:                         # e.g. Drive briefly unavailable; retried at the next save
            sys.__stderr__.write(f'runlog: could not save: {ex}\n')


def start(data_root, notebook: str, every_s: float = 300) -> RunLog:
    from IPython import get_ipython
    shell = get_ipython()
    old = getattr(shell, '_codecfire_runlog', None)
    if old is not None:
        old.close()
    run = RunLog(data_root, notebook, shell, every_s)
    shell._codecfire_runlog = run
    run._open()
    print(f'progress is saved to {run.dir}/{notebook}_status.json')
    return run
