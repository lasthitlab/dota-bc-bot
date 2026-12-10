"""Shared helpers: the one logging function and the dataclass <-> argparse / JSON config plumbing."""
from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import os
import re
import sys
import types
import typing
from pathlib import Path
from typing import Any, Sequence


def print0(*args: Any, **kwargs: Any) -> None:
    """Print on the first process only, flushed (every log line of the package goes through here).

    Args:
        *args: what print() takes.
        **kwargs: print()'s keywords (e.g. file=sys.stderr).
    """
    if int(os.environ.get("RANK", "0")) == 0:
        print(*args, **kwargs, flush=True)


def field_docs(cls: type) -> dict[str, str]:
    """The `Attributes:` section of a dataclass's docstring as {field: text} (the flags' help).

    Args:
        cls: a class whose docstring has a Google-style `Attributes:` section.

    Returns:
        Each documented field's description, continuation lines joined.
    """
    doc = inspect.cleandoc(cls.__doc__ or "").split("Attributes:", 1)
    out: dict[str, str] = {}
    if len(doc) < 2:
        return out
    key = None
    for line in doc[1].splitlines():
        m = re.match(r"^ {4}(\w+)(?: \([^)]*\))?: (.*)$", line)
        if m:
            key, out[m[1]] = m[1], m[2].strip()
        elif key and line.startswith(" " * 8):
            out[key] += " " + line.strip()
        elif line.strip():
            key = None
    return out


def _base_type(tp: Any) -> tuple[type, bool]:
    """(the scalar type, optional) of a field annotation such as `int`, `float | None` or `Path | None`."""
    if isinstance(tp, types.UnionType) or typing.get_origin(tp) is typing.Union:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return args[0], True
    return tp, False


def _parse_bool(s: str) -> bool:
    v = s.strip().lower()
    if v in ("1", "true", "t", "yes", "y"):
        return True
    if v in ("0", "false", "f", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected bool (true/false), got {s!r}")


def add_dataclass_args(ap: argparse.ArgumentParser, cls: type, choices: dict[str, Sequence[str]] | None = None) -> None:
    """One `--flag-name` per field of the dataclass `cls` (nested dataclass fields are flattened in place).

    Args:
        ap: the parser to add to.
        cls: the dataclass; each field's help is its `Attributes:` entry.
        choices: allowed values per field name.
    """
    docs = field_docs(cls)
    hints = typing.get_type_hints(cls)
    for f in dataclasses.fields(cls):
        tp = hints[f.name]
        if dataclasses.is_dataclass(tp):
            add_dataclass_args(ap, tp, choices)
            continue
        base, _ = _base_type(tp)
        kw: dict[str, Any] = {"type": (_parse_bool if base is bool else base), "default": None, "help": docs.get(f.name, "")}
        if choices and f.name in choices:
            kw["choices"] = choices[f.name]
        ap.add_argument("--" + f.name.replace("_", "-"), dest=f.name, **kw)


def flat_fields(cls: type) -> list[str]:
    """The field names of a dataclass in order, nested dataclasses flattened in place.

    Args:
        cls: the dataclass.

    Returns:
        The leaf field names.
    """
    hints = typing.get_type_hints(cls)
    out: list[str] = []
    for f in dataclasses.fields(cls):
        out += flat_fields(hints[f.name]) if dataclasses.is_dataclass(hints[f.name]) else [f.name]
    return out


def build_dataclass(cls: type, values: dict[str, Any]) -> Any:
    """An instance of `cls` from flat values (missing leaves keep their defaults; nested dataclasses built in place).

    Args:
        cls: the dataclass.
        values: leaf field name -> value; None means "not given".

    Returns:
        The instance.
    """
    hints = typing.get_type_hints(cls)
    kw: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        tp = hints[f.name]
        if dataclasses.is_dataclass(tp):
            kw[f.name] = build_dataclass(tp, values)
        elif values.get(f.name) is not None:
            base, _ = _base_type(tp)
            v = values[f.name]
            kw[f.name] = base(v) if base in (int, float, str, Path) else v
    return cls(**kw)


def parse_config(cls: type, argv: Sequence[str] | None, prog: str, description: str,
                 choices: dict[str, Sequence[str]] | None = None, required: Sequence[str] = ()) -> Any:
    """Fill the dataclass `cls` from `--config FILE.json` and flags: the JSON sets the values, flags given override it.

    Args:
        cls: the dataclass to fill.
        argv: the arguments (default sys.argv[1:]).
        prog: the program name in the usage line.
        description: the help text.
        choices: allowed values per field name.
        required: fields that must end up set (by the config or a flag).

    Returns:
        The filled instance.
    """
    ap = argparse.ArgumentParser(prog=prog, description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="a JSON object of field values (the flags' names with underscores)")
    add_dataclass_args(ap, cls, choices)
    ns = ap.parse_args(sys.argv[1:] if argv is None else list(argv))
    values: dict[str, Any] = {}
    if ns.config is not None:
        values = json.loads(Path(ns.config).read_text())
        unknown = sorted(set(values) - set(flat_fields(cls)))
        if unknown:
            ap.error(f"{ns.config}: unknown fields {unknown}")
        for k, v in values.items():
            if choices and k in choices and v not in choices[k]:
                ap.error(f"{ns.config}: {k} {v!r} not in {list(choices[k])}")
    values.update({k: v for k, v in vars(ns).items() if k != "config" and v is not None})
    missing = [k for k in required if values.get(k) is None]
    if missing:
        ap.error("required: " + ", ".join("--" + k.replace("_", "-") for k in missing))
    return build_dataclass(cls, values)
