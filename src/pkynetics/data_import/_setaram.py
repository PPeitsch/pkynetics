"""Reader of the Setaram exports, shared by the DSC and TGA importers."""

import logging
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd
from pandas.core.arrays import ExtensionArray

from ._encoding import detect_encoding

logger = logging.getLogger(__name__)

# Type aliases
DataArray = Union[np.ndarray, ExtensionArray]
ReturnDict = Dict[str, Optional[DataArray]]


def read_setaram(file_path: str) -> ReturnDict:
    """
    Read a Setaram DSC, TGA or simultaneous DSC-TGA export.
    Handles both old and new Setaram file formats.

    Args:
        file_path (str): Path to the Setaram data file.

    Returns:
        Dict[str, Optional[np.ndarray]]: Dictionary containing time, temperature,
        sample_temperature, heat_flow, and weight; None for the ones the
        export does not have.

    Raises:
        ValueError: If no column is recognized, or if one of them holds no valid
            number.
        FileNotFoundError: If the file does not exist.
    """
    logger.info(f"Importing Setaram data from {file_path}")

    try:
        encoding = detect_encoding(file_path)
        header_row = _find_setaram_header_row(file_path, encoding)

        # Try to read file in new format first
        try:
            df = pd.read_csv(
                file_path,
                sep=";",
                decimal=",",
                encoding=encoding,
                dtype=str,
                skiprows=header_row,
            )
            # Verify if it's really the new format by checking column names
            if "Time (s)" in df.columns:
                logger.info("Detected new Setaram format")
                column_mapping = {
                    "Time (s)": "time",
                    "Furnace Temperature (°C)": "temperature",
                    "Sample Temperature (°C)": "sample_temperature",
                    "TG (mg)": "weight",
                    "HeatFlow (mW)": "heat_flow",
                }
            else:
                raise ValueError("Not new format")

        except (pd.errors.ParserError, ValueError):
            # If new format fails, try old format
            logger.info("Trying old Setaram format")
            df = pd.read_csv(
                file_path,
                sep=r"\s+",
                decimal=".",
                encoding=encoding,
                dtype=str,
                skiprows=header_row,
            )
            column_mapping = {
                "Index": "index",
                "Time": "time",
                "Furnace": "temperature",
                "Sample": "sample_temperature",
                "TG": "weight",
                "HeatFlow": "heat_flow",
            }

        # Clean column names and rename
        df.columns = df.columns.str.strip()
        df = df.rename(columns=column_mapping)

        # Convert string values to float, handling both decimal separators
        for col in df.columns:
            if col in column_mapping.values():
                text = df[col].str.strip()
                text = text[text.notna() & (text != "")]
                if text.empty:  # the column is there, but the signal is not
                    continue
                df[col] = pd.to_numeric(
                    df[col].str.replace(",", ".").str.strip(), errors="coerce"
                )
                if df[col].isna().all():
                    raise ValueError(
                        f"column '{col}' has no valid number "
                        f"(its first value is {text.iloc[0]!r})"
                    )

        # Initialize data dictionary
        data: ReturnDict = {
            "time": None,
            "temperature": None,
            "sample_temperature": None,
            "heat_flow": None,
            "weight": None,
        }

        # Fill available data
        for key in data.keys():
            if key in df.columns and df[key].notna().any():
                data[key] = df[key].values

        if all(values is None for values in data.values()):
            raise ValueError("no known column (time, temperature, heat flow or TG)")

        return data

    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error reading Setaram file: {str(e)}")
        raise ValueError(f"Unable to read Setaram file. Error: {str(e)}")


def _find_setaram_header_row(file_path: str, encoding: str) -> int:
    """
    Index of the column header line of a Setaram export.

    The number of header lines before it varies (sample description, TG and
    heat flow blocks), so it is located by content: the first line starting
    with "Index" or containing "Time (s)". Returns 0 if not found (plain
    CSV with the column names in the first line).
    """
    with open(file_path, "r", encoding=encoding) as f:
        for i, line in enumerate(f):
            stripped = line.strip()
            if stripped.startswith("Index") or "Time (s)" in stripped:
                return i
            if i > 100:
                break
    return 0
