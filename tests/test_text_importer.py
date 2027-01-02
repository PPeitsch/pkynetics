"""Tests for generic_txt_importer."""

import numpy as np
import pytest

from pkynetics.data import fetch
from pkynetics.data_import import dsc_importer, generic_txt_importer

COLUMNS = {"time": "t (s)", "temperature": "T (C)"}


def _write(path, text, encoding="utf-8"):
    path.write_text(text, encoding=encoding)
    return str(path)


@pytest.mark.parametrize(
    "separator, decimal",
    [(";", ","), (";", "."), ("\t", ","), ("\t", "."), ("|", ","), (",", ".")],
)
@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "latin-1"])
def test_the_format_is_detected(tmp_path, separator, decimal, encoding):
    rows = [["t (s)", "Signal °", "T (C)"], ["0", "7", "25.5"], ["1.5", "8", "26"]]
    text = "Sample: x\nMass: 3 mg\n\n" + "\n".join(
        separator.join(cells) if i == 0 else separator.join(cells).replace(".", decimal)
        for i, cells in enumerate(rows)
    )
    data = generic_txt_importer(_write(tmp_path / "r.txt", text, encoding), COLUMNS)
    assert list(data) == ["time", "temperature"]
    np.testing.assert_array_equal(data["time"], [0, 1.5])
    np.testing.assert_array_equal(data["temperature"], [25.5, 26])


def test_columns_by_position_with_whitespace(tmp_path):
    text = "My instrument 2000\nrun 1\n  0   25.5  -3e-2\n  1   26.0  -4e-2\n"
    path = _write(tmp_path / "r.txt", text)
    data = generic_txt_importer(path, {"temperature": 1, "heat_flow": 2})
    np.testing.assert_allclose(data["temperature"], [25.5, 26.0])
    np.testing.assert_allclose(data["heat_flow"], [-0.03, -0.04])


def test_a_decimal_comma_that_appears_late(tmp_path):
    path = _write(tmp_path / "r.txt", "t (s);T (C)\n0;25\n1;26\n2;27,5\n")
    data = generic_txt_importer(path, COLUMNS)
    np.testing.assert_array_equal(data["temperature"], [25, 26, 27.5])


def test_units_line_trailing_separator_and_footer(tmp_path):
    text = "t (s);T (C);\nsec;degC;\n0;25,0;\n1;26,0;\n\nEnd of data\n"
    data = generic_txt_importer(_write(tmp_path / "r.txt", text), COLUMNS)
    np.testing.assert_array_equal(data["time"], [0, 1])


def test_a_value_that_is_not_a_number_warns(tmp_path):
    path = _write(tmp_path / "r.txt", "t (s);T (C)\n0;25\n1;---\n2;27\n")
    with pytest.warns(UserWarning, match="1 of 3 values of 'temperature'"):
        data = generic_txt_importer(path, COLUMNS)
    np.testing.assert_array_equal(data["temperature"], [25, np.nan, 27])


@pytest.mark.parametrize(
    "text",
    [
        "time;temperature\n0;25\n",  # other names
        "t (s);T (C)\n",  # no data
        "t (s);T (C)\n0;50.026.184\n1;50.022.881\n",  # damaged by a spreadsheet
    ],
)
def test_a_file_that_does_not_fit_is_an_error(tmp_path, text):
    with pytest.raises(ValueError, match="Unable to find the columns"):
        generic_txt_importer(_write(tmp_path / "r.txt", text), COLUMNS)


def test_thousands_are_not_read_as_decimals(tmp_path):
    path = _write(tmp_path / "r.txt", "t (s);T (C)\n0,5;1.234\n1,5;1.235\n")
    with pytest.raises(ValueError):
        generic_txt_importer(path, COLUMNS, decimal=",")


def test_wrong_arguments(tmp_path):
    path = _write(tmp_path / "r.txt", "t (s);T (C)\n0;25\n")
    for kwargs in ({"columns": {}}, {"columns": {"time": -1}}):
        with pytest.raises(ValueError):
            generic_txt_importer(path, **kwargs)
    with pytest.raises(ValueError, match="decimal"):
        generic_txt_importer(path, COLUMNS, decimal="x")
    with pytest.raises(FileNotFoundError):
        generic_txt_importer(str(tmp_path / "no.txt"), COLUMNS)


@pytest.mark.network
@pytest.mark.parametrize(
    "name, columns",
    [
        (
            "cp_setaram_sample.txt",
            {
                "time": "Time (s)",
                "temperature": "Furnace Temperature (°C)",
                "heat_flow": "HeatFlow (mW)",
            },
        ),
        (
            "dsc_setaram_duran.txt",
            {"time": "Time", "temperature": "Furnace", "heat_flow": "HeatFlow"},
        ),
    ],
)
def test_it_agrees_with_the_setaram_importer(name, columns):
    path = fetch(name)
    expected = dsc_importer(path)
    data = generic_txt_importer(path, columns)
    for key in columns:
        np.testing.assert_allclose(data[key], expected[key], rtol=0, atol=0)
