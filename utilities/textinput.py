"""Plain-text input files for the book's codes.

Every code reads its inputs from plain-text files instead of values typed into
the source. There are two kinds of file.

1. Parameter file: one ``name = value`` per line.

       # Pot aquifer inputs
       p_i   = 3192.0     # initial pressure, psia
       phi   = 0.192      # porosity, fraction

   ``#`` starts a comment, anywhere on a line. Blank lines are ignored. A value
   is a number, or text such as a file name. Names are case-sensitive. An
   optional value can be left blank (``Pb_meas =``), which means "not given".

2. Table file: the first line that is not a comment holds the column names,
   and each following line is one row. Columns are separated by spaces, tabs
   or commas, so a block copied from Excel works.

       # pressure history
       t_days   p_psia
       0        3107.2
       182      3050.1

Each code lists the names it accepts. A missing name, a misspelled name, a
repeated name or a value that is not a number stops the run with a message
that gives the file, the line and, for a misspelling, the likely intended name.

Use from a script one folder below the repository top level:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
    from textinput import Param, read_parameters, read_table
"""
from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REQUIRED = object()


class InputError(ValueError):
    """A problem in an input file. The message says where and what."""


@dataclass
class Param:
    """One accepted name in a parameter file.

    desc     what it is, with units (shown in error messages)
    default  value used when the name is absent; REQUIRED means it must appear
    kind     float, int or str
    min, max allowed range (inclusive) for numbers
    """
    desc: str
    default: object = REQUIRED
    kind: type = float
    min: float | None = None
    max: float | None = None


def _strip_comment(line: str) -> str:
    return line.split('#', 1)[0].strip()


def _suggest(name: str, choices) -> str:
    lower = {c.lower(): c for c in choices}
    if name.lower() in lower:
        return f" Did you mean '{lower[name.lower()]}'? Names are case-sensitive."
    close = difflib.get_close_matches(name, list(choices), n=1, cutoff=0.6)
    return f" Did you mean '{close[0]}'?" if close else ""


def read_parameters(path, spec: dict[str, Param]) -> dict:
    """Read a ``name = value`` file and return {name: value} for every name in spec."""
    path = Path(path)
    if not path.exists():
        raise InputError(f"{path}: file not found")
    found: dict[str, tuple[str, int]] = {}
    for n, raw in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), start=1):
        line = _strip_comment(raw)
        if not line:
            continue
        if '=' not in line:
            raise InputError(f"{path.name}, line {n}: expected 'name = value', found '{raw.strip()}'")
        name, value = (s.strip() for s in line.split('=', 1))
        if not name:
            raise InputError(f"{path.name}, line {n}: expected 'name = value', found '{raw.strip()}'")
        if name not in spec:
            raise InputError(f"{path.name}, line {n}: unknown name '{name}'.{_suggest(name, spec)}"
                             f" Accepted names: {', '.join(spec)}")
        if name in found:
            raise InputError(f"{path.name}, line {n}: '{name}' already given on line {found[name][1]}")
        found[name] = (value, n)

    out = {}
    for name, p in spec.items():
        if name in found and found[name][0] == '':
            if p.default is REQUIRED:
                raise InputError(f"{path.name}, line {found[name][1]}: '{name}' needs a value ({p.desc})")
            del found[name]
        if name not in found:
            if p.default is REQUIRED:
                raise InputError(f"{path.name}: missing '{name}' ({p.desc})")
            out[name] = p.default
            continue
        text, n = found[name]
        if p.kind is str:
            out[name] = text
            continue
        try:
            value = float(text)
        except ValueError:
            raise InputError(f"{path.name}, line {n}: '{name}' must be a number ({p.desc}), found '{text}'") from None
        if not math.isfinite(value):
            raise InputError(f"{path.name}, line {n}: '{name}' must be a finite number")
        if p.kind is int:
            if value != int(value):
                raise InputError(f"{path.name}, line {n}: '{name}' must be a whole number, found '{text}'")
            value = int(value)
        if p.min is not None and value < p.min:
            raise InputError(f"{path.name}, line {n}: '{name}' = {text} is below the minimum {p.min} ({p.desc})")
        if p.max is not None and value > p.max:
            raise InputError(f"{path.name}, line {n}: '{name}' = {text} is above the maximum {p.max} ({p.desc})")
        out[name] = value
    return out


def read_table(path, required, optional=(), text=()) -> dict:
    """Read a table with a header row. Returns {column name: array}.

    required  column names that must be present (matched ignoring case)
    optional  column names that may be present
    text      names (among the above) of columns that hold words, such as
              well names; they come back as lists of strings
    Columns not named in any list are ignored.
    """
    path = Path(path)
    if not path.exists():
        raise InputError(f"{path}: file not found")
    header = None
    rows = []
    for n, raw in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), start=1):
        line = _strip_comment(raw)
        if not line:
            continue
        parts = [s for s in re.split(r'[,\s]+', line) if s]
        if header is None:
            header = parts
            continue
        if len(parts) != len(header):
            raise InputError(f"{path.name}, line {n}: {len(parts)} values but the header has "
                             f"{len(header)} columns ({' '.join(header)})")
        rows.append((n, raw.strip(), parts))
    if header is None or not rows:
        raise InputError(f"{path.name}: no header row and data found")
    index = {h.lower(): i for i, h in enumerate(header)}
    text_lower = {t.lower() for t in text}
    out = {}
    for name in list(required) + list(optional):
        i = index.get(name.lower())
        if i is None:
            if name in required:
                raise InputError(f"{path.name}: missing column '{name}'.{_suggest(name, header)}"
                                 f" Columns found: {' '.join(header)}")
            continue
        if name.lower() in text_lower:
            out[name] = [parts[i] for _, _, parts in rows]
            continue
        values = []
        for n, raw, parts in rows:
            try:
                values.append(float(parts[i]))
            except ValueError:
                raise InputError(f"{path.name}, line {n}: column '{header[i]}' must be a number, "
                                 f"found '{parts[i]}'") from None
        out[name] = np.array(values)
    return out


def read_table_all(path) -> tuple[list[str], dict[str, np.ndarray]]:
    """Read every column of a table. Returns (column names in file order, {name: array})."""
    path = Path(path)
    if not path.exists():
        raise InputError(f"{path}: file not found")
    header = None
    for raw in path.read_text(encoding='utf-8-sig').splitlines():
        line = _strip_comment(raw)
        if line:
            header = [s for s in re.split(r'[,\s]+', line) if s]
            break
    if header is None:
        raise InputError(f"{path.name}: no header row found")
    return header, read_table(path, header)


def write_table(path, columns: dict, fmt: dict | None = None, comment: str | None = None) -> None:
    """Write {name: values} as an aligned table that read_table can read back."""
    fmt = fmt or {}
    names = list(columns)
    cells = [[(fmt.get(k, '{:.6g}')).format(v) for v in columns[k]] for k in names]
    widths = [max(len(k), *(len(c) for c in col)) for k, col in zip(names, cells)]
    lines = []
    if comment:
        lines += [f"# {c}" for c in comment.splitlines()]
    lines.append('  '.join(k.ljust(w) for k, w in zip(names, widths)).rstrip())
    for r in range(len(cells[0])):
        lines.append('  '.join(col[r].ljust(w) for col, w in zip(cells, widths)).rstrip())
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')
