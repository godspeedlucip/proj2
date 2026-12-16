"""Pairing rules for the two-view Li experiment (Tables 2 and 3)."""

import math
from numbers import Real

from torch import Tensor


def _identity(key) -> tuple:
    if not isinstance(key, (tuple, list)) or len(key) != 2:
        raise ValueError("expected a (subject, motion state) key")
    for value in key:
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError("cannot verify missing subject or motion state")
        if isinstance(value, Tensor) and (value.numel() != 1 or not value.isfinite().item()):
            raise ValueError("expected a finite scalar identifier")
        if isinstance(value, Real) and not math.isfinite(value):
            raise ValueError("cannot verify nonfinite subject or motion state")
    return tuple(key)


def check_pair(views, keys, subject, field_key) -> None:
    """Check supplied identities. Acquisition angles require separate metadata."""
    if views is None or len(views) != 2:
        raise ValueError("expected two projection views")
    for view in views:
        if not isinstance(view, Tensor) or view.shape != (128, 128):
            raise ValueError("each projection must be a (128, 128) tensor")
    if keys is None or len(keys) != 2:
        raise ValueError("each view requires a subject and motion state")
    pair = _identity(keys[0])
    if pair != _identity(keys[1]):
        raise ValueError("views must share a subject and motion state")
    if pair[0] != subject:
        raise ValueError("model subject does not match the views")
    if field_key is not None and _identity(field_key) != pair:
        raise ValueError("DVF must match the subject and motion state of the views")
