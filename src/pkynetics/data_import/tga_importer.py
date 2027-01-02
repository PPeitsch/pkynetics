"""Import functions for TGA data."""

import logging
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd
from pandas.core.arrays import ExtensionArray

from ._manufacturer import detect_manufacturer
from ._setaram import read_setaram

logger = logging.getLogger(__name__)

# Type aliases
DataArray = Union[np.ndarray, ExtensionArray]
ReturnDict = Dict[str, Optional[DataArray]]


def tga_importer(file_path: str, manufacturer: str = "auto") -> ReturnDict:
    """
    Import TGA data from common file formats.

    Args:
        file_path (str): Path to the TGA data file.
        manufacturer (str): Instrument manufacturer. Options: "auto", "TA", "Mettler", "Netzsch", "Setaram".
            Default is "auto" for automatic detection.

    Returns:
        Dict[str, Optional[np.ndarray]]: Dictionary containing temperature, time, weight, and weight_percent data.
        Values are returned in the units of the instrument export: temperature in
        °C; time in s (Setaram) or min (TA, Mettler, Netzsch); weight in mg.

    Raises:
        ValueError: If the file format is not recognized or supported, or if the
            file holds no valid data.
        FileNotFoundError: If the specified file does not exist.
    """
    logger.info(f"Importing TGA data from {file_path}")

    try:
        if manufacturer == "auto":
            manufacturer = detect_manufacturer(file_path)
            logger.info(f"Detected manufacturer: {manufacturer}")
            if manufacturer == "TA":
                data = _import_ta_instruments(file_path)
            elif manufacturer == "Mettler":
                data = _import_mettler_toledo(file_path)
            elif manufacturer == "Netzsch":
                data = _import_netzsch(file_path)
            else:  # Setaram
                return import_setaram(file_path)
        elif manufacturer == "TA":
            data = _import_ta_instruments(file_path)
        elif manufacturer == "Mettler":
            data = _import_mettler_toledo(file_path)
        elif manufacturer == "Netzsch":
            data = _import_netzsch(file_path)
        elif manufacturer == "Setaram":
            return import_setaram(file_path)
        else:
            raise ValueError(f"Unsupported manufacturer: {manufacturer}")

        return data
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error importing TGA data: {str(e)}")
        raise


def import_setaram(file_path: str) -> ReturnDict:
    """
    Import Setaram TGA or simultaneous DSC-TGA data.

    Args:
        file_path (str): Path to the Setaram data file.

    Returns:
        Dict[str, Optional[np.ndarray]]: Dictionary containing time (s),
        temperature (°C), sample_temperature (°C), heat_flow (mW), weight (mg) and
        weight_percent (relative to the initial weight) data; None for the ones the
        export does not have.

    Raises:
        ValueError: If the file holds no known column or no valid number.
        FileNotFoundError: If the specified file does not exist.
    """
    data = read_setaram(file_path)
    data["weight_percent"] = None
    if data["weight"] is not None:
        weight = np.asarray(data["weight"], dtype=np.float64)
        if weight[0] != 0:
            data["weight_percent"] = weight / weight[0] * 100
    return data


def _import_ta_instruments(file_path: str) -> ReturnDict:
    """
    Import TGA data from TA Instruments format.

    Args:
        file_path (str): Path to the TA Instruments data file.

    Returns:
        Dict[str, np.ndarray]: Dictionary containing temperature, time, weight, and weight_percent data.

    Raises:
        ValueError: If the file format is not recognized as a valid TA Instruments format.
        FileNotFoundError: If the specified file does not exist.
    """
    try:
        df = pd.read_csv(file_path, skiprows=1, encoding="iso-8859-1")
        return {
            "temperature": df["Temperature (°C)"].values,
            "time": df["Time (min)"].values,
            "weight": df["Weight (mg)"].values,
            "weight_percent": df["Weight (%)"].values,
            "sample_temperature": None,
            "heat_flow": None,
        }
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error reading TA Instruments file: {str(e)}")
        raise ValueError(f"Unable to read TA Instruments file. Error: {str(e)}")


def _import_mettler_toledo(file_path: str) -> ReturnDict:
    """
    Import TGA data from Mettler Toledo format.

    Args:
        file_path (str): Path to the Mettler Toledo data file.

    Returns:
        Dict[str, np.ndarray]: Dictionary containing temperature, time, weight, and weight_percent data.

    Raises:
        ValueError: If the file format is not recognized as a valid Mettler Toledo format.
        FileNotFoundError: If the specified file does not exist.
    """
    try:
        df = pd.read_csv(file_path, skiprows=2, delimiter="\t", encoding="iso-8859-1")
        return {
            "temperature": df["Temperature [°C]"].values,
            "time": df["Time [min]"].values,
            "weight": df["Weight [mg]"].values,
            "weight_percent": df["Weight [%]"].values,
            "sample_temperature": None,
            "heat_flow": None,
        }
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error reading Mettler Toledo file: {str(e)}")
        raise ValueError(f"Unable to read Mettler Toledo file. Error: {str(e)}")


def _import_netzsch(file_path: str) -> ReturnDict:
    """
    Import TGA data from Netzsch format.

    Args:
        file_path (str): Path to the Netzsch data file.

    Returns:
        Dict[str, np.ndarray]: Dictionary containing temperature, time, weight, and weight_percent data.

    Raises:
        ValueError: If the file format is not recognized as a valid Netzsch format.
        FileNotFoundError: If the specified file does not exist.
    """
    try:
        df = pd.read_csv(file_path, skiprows=10, delimiter="\t", encoding="iso-8859-1")
        return {
            "temperature": df["Temperature/°C"].values,
            "time": df["Time/min"].values,
            "weight": df["Mass/mg"].values,
            "weight_percent": df["Mass/%"].values,
            "sample_temperature": None,
            "heat_flow": None,
        }
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error reading Netzsch file: {str(e)}")
        raise ValueError(f"Unable to read Netzsch file. Error: {str(e)}")
