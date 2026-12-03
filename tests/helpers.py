"""Helpers shared by the test modules.

``known_bug`` marks a test that asserts the *correct* behaviour of code that is
currently broken. The test is an ``xfail(strict=True)``:

* while the bug exists the test fails as expected and the suite stays green;
* once the bug is fixed the test XPASSes, which strict mode reports as a
  failure. That tells you to remove the marker, so the test becomes an
  ordinary regression test.

Every bug ID refers to an entry in ``tests/KNOWN_ISSUES.md``.
"""
import signal
from contextlib import contextmanager

import pytest


def known_bug(bug_id: str, summary: str, raises=None):
    """Return an ``xfail`` marker for a bug documented in KNOWN_ISSUES.md."""
    kwargs = {"strict": True, "reason": f"{bug_id}: {summary} (see tests/KNOWN_ISSUES.md)"}
    if raises is not None:
        kwargs["raises"] = raises
    return pytest.mark.xfail(**kwargs)


def mse(predictions, targets):
    """Element-wise squared error, the loss signature LaNN trainers expect."""
    return (predictions - targets) ** 2


@contextmanager
def time_limit(seconds: int):
    """Raise ``TimeoutError`` if the body runs for longer than ``seconds``.

    Used to detect infinite loops without hanging the suite (POSIX only).
    """
    def _handler(signum, frame):
        raise TimeoutError(f"code did not finish within {seconds}s")

    previous = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
