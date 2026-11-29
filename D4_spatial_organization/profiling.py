"""Per-case execution diagnostics; timing logs are excluded from objective results, scores, and digests."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path

_SINK = ContextVar('d4_execution_timing_sink', default=None)


@contextmanager
def performance_log(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        def emit(row):
            stream.write(json.dumps(dict(schema='d4_execution_timing/1.0', **row),
                                    ensure_ascii=False, allow_nan=False)+'\n')
            stream.flush()
        token = _SINK.set(emit)
        try:
            yield
        finally:
            _SINK.reset(token)
