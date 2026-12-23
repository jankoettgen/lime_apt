"""`import_fast_histogram` skips for a file blocked by an Application Control policy, and only then."""

from __future__ import annotations

import pytest
from fast_histogram_helpers import import_fast_histogram

BLOCKED_ENGLISH = "DLL load failed while importing _histogram_core: An Application Control policy has blocked this file."


def _raising(exc: BaseException):
    def importer(name):
        raise exc

    return importer


def test_a_file_blocked_by_a_policy_skips_with_the_reason():
    with pytest.raises(pytest.skip.Exception, match="Application Control policy"):
        import_fast_histogram(importer=_raising(ImportError(BLOCKED_ENGLISH)))


def test_the_block_is_found_in_the_chain_of_a_re_raised_error():
    try:
        try:
            raise ImportError(BLOCKED_ENGLISH)
        except ImportError as inner:
            raise ImportError("could not import the compiled core") from inner
    except ImportError as outer:
        error = outer
    with pytest.raises(pytest.skip.Exception):
        import_fast_histogram(importer=_raising(error))


def test_a_blocked_library_skips_a_whole_module_when_asked():
    with pytest.raises(pytest.skip.Exception) as info:
        import_fast_histogram(module_level=True, importer=_raising(ImportError(BLOCKED_ENGLISH)))
    assert info.value.allow_module_level


@pytest.mark.parametrize(
    "error",
    [
        ModuleNotFoundError("No module named 'fast_histogram'", name="fast_histogram"),
        ImportError("DLL load failed while importing _histogram_core: The specified module could not be found."),
        ImportError("cannot import name 'histogram2d' from 'fast_histogram'"),
    ],
)
def test_every_other_import_error_stays_an_error(error):
    with pytest.raises(ImportError) as info:
        import_fast_histogram(importer=_raising(error))
    assert info.value is error


def test_an_importable_library_is_returned():
    sentinel = object()
    assert import_fast_histogram(importer=lambda name: sentinel) is sentinel
