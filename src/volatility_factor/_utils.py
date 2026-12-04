"""Small internal helpers shared across modules."""

from __future__ import annotations

import datetime as _dt
import functools
import re
from typing import Any

import pandas as pd

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def validate_date(value: Any, name: str, *, optional: bool = False) -> str | None:
    """Return ``value`` as a ``YYYY-MM-DD`` string, or raise ``ValueError``.

    Strings must already be ``YYYY-MM-DD``. ``datetime``/``date``/``Timestamp`` values are
    formatted to that string.
    """
    if value is None:
        if optional:
            return None
        raise ValueError(f"{name} is required (YYYY-MM-DD)")
    if isinstance(value, _dt.date) and value is not pd.NaT:
        return value.isoformat()[:10]
    if isinstance(value, str) and _DATE_RE.fullmatch(value):
        try:
            return _dt.date.fromisoformat(value).isoformat()
        except ValueError:
            pass
    suffix = "None or " if optional else ""
    raise ValueError(f"{name} must be {suffix}a date string formatted as YYYY-MM-DD; got {value!r}")


def date_window(window: tuple[str, str]) -> tuple[str, str]:
    """Normalize an explicit, inclusive date range."""
    start, end = (pd.Timestamp(date) for date in window)
    if pd.isna(start) or pd.isna(end) or start > end:
        raise ValueError("The date window requires a start on or before its end")
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def clear_cached_properties(obj: object) -> None:
    """Drop every ``functools.cached_property`` value cached on ``obj``."""
    for klass in type(obj).__mro__:
        for name, attr in vars(klass).items():
            if isinstance(attr, functools.cached_property):
                obj.__dict__.pop(name, None)
