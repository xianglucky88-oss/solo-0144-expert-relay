"""Compatibility entry point for gradient APIs; see :mod:`expertrelay.backward`."""

from expertrelay.backward import *  # noqa: F401,F403
from expertrelay.backward import __all__ as _backward_all

__all__ = list(_backward_all)
