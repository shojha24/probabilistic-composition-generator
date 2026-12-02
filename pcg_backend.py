"""Central backend resolution for native C++ acceleration (pcg_native)."""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any

try:
    import pcg_native  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - fallback when native module is absent
    pcg_native = None  # type: ignore[assignment]

_VALID_BACKENDS = ("auto", "native", "python")
_OVERRIDE_STACK: list[str] = []


def resolve_backend(backend: str | None = None) -> str:
    """Return 'native' or 'python' according to explicit arg, override stack, or PCG_BACKEND."""
    choice = backend
    if choice is None and _OVERRIDE_STACK:
        choice = _OVERRIDE_STACK[-1]
    if choice is None:
        choice = os.environ.get("PCG_BACKEND", "auto")
    choice = choice.strip().lower()
    if choice not in _VALID_BACKENDS:
        raise ValueError(
            f"invalid backend {choice!r}; expected one of {_VALID_BACKENDS}"
        )
    if choice == "python":
        return "python"
    if choice == "native":
        if pcg_native is None:
            raise RuntimeError(
                "PCG_BACKEND=native requested, but pcg_native is not importable"
            )
        return "native"
    return "native" if pcg_native is not None else "python"


def use_native(backend: str | None = None) -> bool:
    return resolve_backend(backend) == "native"


@contextmanager
def backend_override(backend: str | None):
    if backend is None:
        yield
        return
    resolved = resolve_backend(backend)
    _OVERRIDE_STACK.append(resolved)
    try:
        yield resolved
    finally:
        _OVERRIDE_STACK.pop()


def native_backend_manifest(stages: list[str]) -> dict[str, Any] | None:
    if not use_native():
        return None
    return {
        "module": "pcg_native",
        "version": getattr(pcg_native, "__version__", "0.1.0"),
        "stages": list(stages),
    }
