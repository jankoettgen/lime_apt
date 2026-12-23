"""Import `fast_histogram` in a test, or skip the test where Windows blocks it.

Smart App Control (an Application Control policy) blocks compiled libraries such as
`fast_histogram._histogram_core` now and then on the Windows machine. A test
that needs the library itself, not LIME's own fallback (`core/uniform_histogram.py`), then skips with
that reason instead of failing or aborting the collection. Every other import error is a real error
and is raised unchanged: a library missing from the environment, a broken installation.
"""

from __future__ import annotations

import importlib

import pytest

from lime_apt.app._startup_errors import (
    blocked_by_policy,  # imports no Qt at module level
)


def import_fast_histogram(*, module_level: bool = False, importer=importlib.import_module):
    """The `fast_histogram` module; `pytest.skip` if an Application Control policy blocks it.

    `module_level=True` for a skip of the whole test module from its top level. `importer` is
    `importlib.import_module`, replaceable by a test of this function.
    """
    try:
        return importer("fast_histogram")
    except ImportError as exc:
        if blocked_by_policy(exc) is None:
            raise
        pytest.skip(
            f"fast_histogram is blocked by an Application Control policy (Smart App Control): {exc}",
            allow_module_level=module_level,
        )
