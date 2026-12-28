"""Friedman method for model-free kinetic analysis."""

import logging
import warnings
from typing import List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.constants import R
from scipy.stats import linregress

logger = logging.getLogger(__name__)

#: Order of the local polynomial the reaction rate is taken from.
_ORDER = 2
#: Fewest points that polynomial is fitted to, however sparse the curve.
_MIN_POINTS = _ORDER + 3
#: Largest share of the distance from a conversion level to either end of the
#: curve its window may take. Past the ends the curve is flat, and a window
#: reaching there spans the whole plateau.
_END_SHARE = 0.75


def _local_rate(
    temperature: NDArray[np.float64],
    conversion: NDArray[np.float64],
    ordered: NDArray[np.float64],
    alpha: float,
    window: float,
) -> Optional[Tuple[float, float]]:
    """Temperature and slope ``dalpha/dT`` where a curve crosses ``alpha``.

    A parabola is fitted to every point between the temperatures where the
    curve goes through ``alpha - window`` and ``alpha + window``, and both the
    crossing and the slope are read off it. The window is chosen in
    temperature and its width follows the reaction, so it does not depend on
    the sampling rate nor on how much of the run lies outside the reaction.

    Args:
        temperature: Temperatures in ascending order.
        conversion: Conversion at each temperature.
        ordered: ``conversion`` sorted. Against ``temperature`` it is the
            rising curve nearest to the measured one: noise does not make it
            cross a level twice, and a curve that already rises is unchanged.
        alpha: Conversion level.
        window: Half-width of the window, in conversion.

    Returns:
        The temperature and the slope, or None if the curve does not reach
        ``alpha`` or the fit does not rise through it.
    """
    n_points = len(temperature)
    if n_points < _MIN_POINTS or not ordered[0] <= alpha <= ordered[-1]:
        return None

    to_end = min(alpha - float(ordered[0]), float(ordered[-1]) - alpha)
    half_width = min(window, _END_SHARE * to_end)
    low, centre, high = np.interp(
        [alpha - half_width, alpha, alpha + half_width], ordered, temperature
    )
    first = int(np.searchsorted(temperature, low, side="left"))
    last = int(np.searchsorted(temperature, high, side="right"))
    if last - first < _MIN_POINTS:
        middle = int(np.searchsorted(temperature, centre))
        first = min(max(0, middle - _MIN_POINTS // 2), n_points - _MIN_POINTS)
        last = first + _MIN_POINTS

    x = temperature[first:last] - centre
    scale = float(np.max(np.abs(x)))
    if scale == 0.0:
        return None
    x = x / scale
    if len(np.unique(x)) <= _ORDER:
        return None
    a, b, c = (float(v) for v in np.polyfit(x, conversion[first:last], _ORDER))

    # The rising crossing of a*x**2 + b*x + (c - alpha) = 0, written so that it
    # stays finite as the parabola turns into a line. Its slope is the root of
    # the discriminant.
    discriminant = b * b - 4.0 * a * (c - alpha)
    if discriminant <= 0.0:
        return None
    slope = float(np.sqrt(discriminant))
    if b + slope <= 0.0:
        return None
    crossing = -2.0 * (c - alpha) / (b + slope)
    if not x[0] <= crossing <= x[-1]:
        return None
    return centre + crossing * scale, slope / scale


def _levels_text(levels: NDArray[np.float64]) -> str:
    """``levels`` as a count and a range, for a warning."""
    return f"{len(levels)} (alpha {levels.min():.2f}-{levels.max():.2f})"


def friedman_method(
    temperature: List[np.ndarray],
    conversion: List[np.ndarray],
    heating_rate: List[float],
    conversion_window: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform Friedman analysis for model-free kinetics.

    The reaction rate at each conversion level comes from a parabola fitted to
    the curve around that level, not from the difference between neighbouring
    points: the noise of a difference grows as the points get closer, and on a
    finely sampled curve it is larger than the rate itself (issue #123).

    Args:
        temperature (List[np.ndarray]): List of temperature data arrays for each heating rate.
        conversion (List[np.ndarray]): List of conversion data arrays for each heating rate.
        heating_rate (List[float]): List of heating rates.
        conversion_window (float): Half-width, in conversion, of the stretch
            fitted around each level: 0.1 fits from ``alpha - 0.1`` to
            ``alpha + 0.1``. It narrows on its own near the ends of a
            curve. A wider one lets less noise through and blurs a change of
            activation energy between two steps over that much conversion on
            either side.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            - activation_energy for each conversion level
            - pre_exp_factor for each conversion level
            - conv_levels
            - r_squared values for each linear regression

        A level with fewer than three usable rates is nan in all but
        ``conv_levels``.

    Raises:
        ValueError: If input data is inconsistent or invalid, or if
            ``conversion_window`` is not between 0 and 0.5.

    Warns:
        UserWarning: If a curve gives no rate at some levels, or a level is
            left with fewer than three rates.

    Example:
        temperature = [temp_data1, temp_data2, ...]
        conversion = [conv_data1, conv_data2, ...]
        heating_rate = [5, 10, 15, ...]
        activation_energy, pre_exp_factor, conv_levels, r_squared = friedman_method(temperature, conversion, heating_rate)
    """
    logger.info("Performing Friedman analysis")

    if not (len(temperature) == len(conversion) == len(heating_rate)):
        raise ValueError("Inconsistent number of datasets")
    if not 0.0 < conversion_window <= 0.5:
        raise ValueError("conversion_window must be between 0 and 0.5")

    # Validate input data
    for temp, conv in zip(temperature, conversion):
        if len(temp) != len(conv):
            raise ValueError(
                "Temperature and conversion arrays must have the same length"
            )
        if np.any(temp <= 0):
            raise ValueError("Temperature values must be positive")
        if np.any((conv < 0) | (conv > 1)):
            raise ValueError("Conversion values must be between 0 and 1")

    # Find common conversion levels
    conv_levels = np.linspace(0.1, 0.9, 50)

    activation_energy = np.zeros_like(conv_levels)
    pre_exp_factor = np.zeros_like(conv_levels)
    r_squared = np.zeros_like(conv_levels)

    # Rate and temperature of each curve at each level; nan where there is none
    log_rate = np.full((len(heating_rate), len(conv_levels)), np.nan)
    inverse_rt = np.full_like(log_rate, np.nan)
    for j, (temp, conv, beta) in enumerate(zip(temperature, conversion, heating_rate)):
        order = np.argsort(temp, kind="stable")
        temp_sorted = np.asarray(temp, dtype=np.float64)[order]
        conv_sorted = np.asarray(conv, dtype=np.float64)[order]
        ordered = np.sort(conv_sorted)
        for i, alpha in enumerate(conv_levels):
            point = _local_rate(
                temp_sorted, conv_sorted, ordered, float(alpha), conversion_window
            )
            if point is not None:
                inverse_rt[j, i] = 1 / (R * point[0])
                log_rate[j, i] = np.log(point[1] * beta)

        missing = np.isnan(log_rate[j])
        if missing.any():
            warnings.warn(
                f"The curve at heating rate {beta:g} gives no reaction rate at "
                f"{_levels_text(conv_levels[missing])} of {len(conv_levels)} "
                f"conversion levels: it does not reach them, or it does not rise "
                f"through them. They are left out of the fit.",
                UserWarning,
                stacklevel=2,
            )

    for i in range(len(conv_levels)):
        usable = np.isfinite(log_rate[:, i])
        if np.count_nonzero(usable) > 2:  # Enough points for a regression
            slope, intercept, r_value, _, _ = linregress(
                inverse_rt[usable, i], log_rate[usable, i]
            )
            activation_energy[i] = -slope
            pre_exp_factor[i] = np.exp(intercept)
            r_squared[i] = r_value**2
        else:
            activation_energy[i] = pre_exp_factor[i] = r_squared[i] = np.nan

    dropped = np.isnan(activation_energy)
    if dropped.any():
        warnings.warn(
            f"No activation energy at {_levels_text(conv_levels[dropped])} of "
            f"{len(conv_levels)} conversion levels: fewer than three heating "
            f"rates give a reaction rate there.",
            UserWarning,
            stacklevel=2,
        )

    logger.info("Friedman analysis completed")
    return activation_energy, pre_exp_factor, conv_levels, r_squared
