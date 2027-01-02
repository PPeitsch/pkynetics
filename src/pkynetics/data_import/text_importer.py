"""Importer for any delimited text export, described by its columns."""

import csv
import logging
import re
import warnings
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import NDArray

from ._encoding import detect_encoding

logger = logging.getLogger(__name__)

#: Separators tried, in order, when none is given. ``None`` is any whitespace.
_SEPARATORS: Tuple[Optional[str], ...] = ("\t", ";", "|", ",", None)
_DECIMAL_COMMA = re.compile(r"[+-]?\d*,\d+([eE][+-]?\d+)?")


def generic_txt_importer(
    file_path: str,
    columns: Mapping[str, Union[str, int]],
    separator: Optional[str] = None,
    decimal: Optional[str] = None,
    encoding: Optional[str] = None,
    skiprows: int = 0,
) -> Dict[str, NDArray[np.float64]]:
    """
    Import the columns you name from a delimited text file.

    For the exports that the other importers do not cover. Only ``columns`` is needed:
    the encoding, the separator, the decimal mark and the line where the data starts
    are found from the file. Header lines, and a line of units below the names, are
    skipped.

    Parameters
    ----------
    file_path : str
        Path to the file.
    columns : mapping of str to str or int
        What to read: the name you want for each signal, and the column it is in.
        The column is its name in the file, or its position counted from 0.
    separator : str, optional
        Column separator. Use ``" "`` for any run of spaces or tabs.
    decimal : str, optional
        Decimal mark, ``"."`` or ``","``.
    encoding : str, optional
        Text encoding of the file.
    skiprows : int, optional
        Lines to ignore at the top of the file, if the header confuses the detection.

    Returns
    -------
    dict of str to numpy.ndarray
        One array per entry of ``columns``, in the units of the file.

    Raises
    ------
    ValueError
        If the columns are not found, or one of them holds no valid number.
    FileNotFoundError
        If the file does not exist.

    Warns
    -----
    UserWarning
        If some values are not numbers. They are returned as ``NaN``.

    Examples
    --------
    >>> data = generic_txt_importer(
    ...     "run.txt",
    ...     columns={"time": "t/s", "temperature": "Ts/degC", "heat_flow": 5},
    ... )  # doctest: +SKIP
    """
    if not columns:
        raise ValueError("columns is empty: name at least one column to read")
    if decimal not in (None, ".", ","):
        raise ValueError(f"decimal must be '.' or ',', not {decimal!r}")
    for column in columns.values():
        if isinstance(column, int) and column < 0:
            raise ValueError("column positions are counted from 0")

    with open(
        file_path, "r", encoding=encoding or detect_encoding(file_path), newline=None
    ) as file:
        lines = file.read().splitlines()[skiprows:]

    if separator is None:
        candidates = _SEPARATORS
    else:
        candidates = (None if separator.isspace() and separator != "\t" else separator,)

    for candidate in candidates:
        rows = _split(lines, candidate)
        found = _locate(rows, list(columns.values()), decimal, candidate)
        if found is not None:
            start, positions, mark = found
            logger.info(
                f"Reading {file_path}: separator {candidate!r}, decimal {mark!r}, "
                f"data from line {start + skiprows + 1}"
            )
            return _read(rows[start:], dict(zip(columns, positions)), mark)

    raise ValueError(
        f"Unable to find the columns {list(columns.values())} followed by numbers in "
        f"{file_path}. Check the names, or give separator, decimal or skiprows."
    )


def _split(lines: Sequence[str], separator: Optional[str]) -> List[List[str]]:
    """Cells of each line, without the spaces around them."""
    if separator is None:
        return [line.split() for line in lines]
    return [
        [cell.strip() for cell in next(csv.reader([line], delimiter=separator), [])]
        for line in lines
    ]


def _locate(
    rows: Sequence[List[str]],
    columns: Sequence[Union[str, int]],
    decimal: Optional[str],
    separator: Optional[str],
) -> Optional[Tuple[int, List[int], str]]:
    """First line of data, position of each column and decimal mark, if they fit."""
    names = [column for column in columns if isinstance(column, str)]
    first = 0
    header: List[str] = []
    if names:
        for i, row in enumerate(rows):
            if all(name.strip() in row for name in names):
                header, first = row, i + 1
                break
        else:
            return None
    positions = [
        header.index(column.strip()) if isinstance(column, str) else column
        for column in columns
    ]

    marks = [decimal] if decimal else [".", ","]
    for i in range(first, len(rows)):
        cells = _cells(rows[i], positions)
        for mark in marks:
            if mark == separator or any(np.isnan(_number(c, mark)) for c in cells):
                continue
            # An integer reads the same with both marks: look further down
            return i, positions, decimal or _decimal_mark(rows[i:], positions)
    return None


def _cells(row: Sequence[str], positions: Sequence[int]) -> List[str]:
    """Text in each position; empty where the line is shorter."""
    return [row[p] if p < len(row) else "" for p in positions]


def _decimal_mark(rows: Sequence[List[str]], positions: Sequence[int]) -> str:
    """Comma if any value is written with it, point otherwise."""
    for row in rows:
        if any(_DECIMAL_COMMA.fullmatch(cell) for cell in _cells(row, positions)):
            return ","
    return "."


def _number(text: str, decimal: str) -> float:
    """The value of a cell, or NaN when it is not a number with that decimal mark."""
    if decimal == ",":
        if "." in text:  # "1.234" would be a thousand and something
            return float("nan")
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _read(
    rows: Sequence[List[str]], positions: Mapping[str, int], decimal: str
) -> Dict[str, NDArray[np.float64]]:
    """The arrays, without the lines that have no number at all (blank, footer)."""
    values = np.array(
        [
            [_number(cell, decimal) for cell in _cells(row, list(positions.values()))]
            for row in rows
        ],
        dtype=np.float64,
    )
    values = values[~np.isnan(values).all(axis=1)]
    data = {name: values[:, i] for i, name in enumerate(positions)}
    for name, array in data.items():
        missing = int(np.isnan(array).sum())
        if missing == len(array):
            raise ValueError(f"The column for '{name}' has no valid number")
        if missing:
            warnings.warn(
                f"{missing} of {len(array)} values of '{name}' are not numbers and "
                f"were read as NaN",
                UserWarning,
                stacklevel=3,
            )
    return data
