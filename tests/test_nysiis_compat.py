"""Behavioural tests for the NYSIIS compatibility shim.

The shim resolves the NYSIIS function once, preferring the original `fuzzy`
package and falling back to the pure-Python `abydos`. These tests cover the
case that neither is installed, because that is the case in which the module
used to fail in a way that said nothing about the cause.

Run with::

    python -m pytest tests/test_nysiis_compat.py -v

or, without pytest installed::

    python tests/test_nysiis_compat.py
"""

from __future__ import annotations

import builtins
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import nysiis_compat  # noqa: E402

BLOCKED_BACKENDS = {"fuzzy", "abydos", "abydos.phonetic"}


class TestNysiisCompat:
    """The shim resolves a backend, or says clearly that it cannot."""

    def test_backend_is_reported(self):
        """``BACKEND`` names the implementation in use, or is ``None``."""
        assert nysiis_compat.BACKEND in {"fuzzy", "abydos", None}

    def test_nysiis_is_callable(self):
        """The exported name must be callable, whatever the environment."""
        assert callable(nysiis_compat.nysiis)

    def test_missing_backend_raises_an_actionable_import_error(self):
        """Regression test: the name used to be bound to ``None``.

        With neither `fuzzy` nor `abydos` importable, every call failed with
        ``TypeError: 'NoneType' object is not callable``, which names neither
        the missing dependency nor the way to install it.
        """
        module = _reload_without_backends()
        try:
            assert module.BACKEND is None
            assert callable(module.nysiis), "the fallback must still be callable"
            try:
                module.nysiis("Pfister")
            except ImportError as exc:
                message = str(exc)
                assert "abydos" in message, (
                    f"the error should name the package to install, got {message!r}"
                )
                assert "fuzzy" in message, (
                    f"the error should name both options, got {message!r}"
                )
            else:
                raise AssertionError("expected ImportError with no backend")
        finally:
            _reload_with_backends()


def _reload_without_backends():
    """Reimport `nysiis_compat` with both backends made unimportable.

    Returns:
        module: The freshly reimported `nysiis_compat`.
    """
    return _reload_with({"fuzzy", "abydos", "abydos.phonetic"})


def _reload_with_backends():
    """Reimport `nysiis_compat` with the normal import machinery.

    Returns:
        module: The freshly reimported `nysiis_compat`.
    """
    return _reload_with(set())


def _reload_with(blocked: set) -> object:
    """Reimport `nysiis_compat`, optionally blocking some module names.

    The reimported module is returned in whatever state the blocking left it,
    so the caller reads the state it asked for before restoring anything.

    Args:
        blocked: Module names that must fail to import.

    Returns:
        module: The freshly reimported `nysiis_compat`.
    """
    real_import = builtins.__import__
    saved = {name: sys.modules.get(name) for name in blocked}

    def guarded(name, *args, **kwargs):
        """Fail the import of a blocked name, delegate everything else.

        Args:
            name: Module being imported.
            *args: Positional arguments of the real import.
            **kwargs: Keyword arguments of the real import.

        Returns:
            object: Whatever the real import returned.

        Raises:
            ImportError: If the module name is blocked.
        """
        if name in blocked:
            raise ImportError(f"blocked for the test: {name}")
        return real_import(name, *args, **kwargs)

    for name in blocked:
        sys.modules.pop(name, None)
    builtins.__import__ = guarded
    try:
        importlib.reload(nysiis_compat)
    finally:
        builtins.__import__ = real_import
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return nysiis_compat


def _main() -> int:
    """Run every ``test_*`` method in this module without pytest.

    Returns:
        int: ``0`` when all tests pass, ``1`` otherwise.
    """
    failures = []
    total = 0
    for name, obj in sorted(globals().items()):
        if not name.startswith("Test") or not isinstance(obj, type):
            continue
        instance = obj()
        for method_name in sorted(dir(instance)):
            if not method_name.startswith("test_"):
                continue
            total += 1
            try:
                getattr(instance, method_name)()
                print(f"  PASS  {name}.{method_name}")
            except Exception as exc:  # noqa: BLE001
                failures.append((name, method_name, exc))
                print(f"  FAIL  {name}.{method_name}: {exc}")
    print(f"\n{total - len(failures)}/{total} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
