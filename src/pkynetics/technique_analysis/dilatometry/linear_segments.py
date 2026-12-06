"""The linear baselines on either side of a transformation: which points
they are fitted on, the fits themselves, and how well they hold."""

import warnings as py_warnings
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray

from pkynetics.technique_analysis.utilities import detect_segment_direction

from .types import FitQuality, ReturnDict
from .utilities import calculate_r2


def get_linear_segment_masks(
    temperature: NDArray[np.float64], margin_percent: float, is_cooling: bool = False
) -> Tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Get boolean masks for linear segments at start and end based on margin percentage."""
    temp_min, temp_max = min(temperature), max(temperature)
    temp_range = temp_max - temp_min

    if temp_range < 1e-6:  # Avoid issues with isothermal data
        raise ValueError("Temperature range is too small to define margins.")

    margin_value = temp_range * margin_percent

    if is_cooling:
        # For cooling: initial segment at high temps, final at low temps
        # Use >= and <= to be inclusive of boundaries if margin is large
        start_mask = temperature >= (temp_max - margin_value)
        end_mask = temperature <= (temp_min + margin_value)
    else:
        # For heating: initial segment at low temps, final at high temps
        start_mask = temperature <= (temp_min + margin_value)
        end_mask = temperature >= (temp_max - margin_value)

    return start_mask, end_mask


def fit_linear_segments(
    temperature: NDArray[np.float64],
    strain: NDArray[np.float64],
    start_mask: NDArray[np.bool_],
    end_mask: NDArray[np.bool_],
    min_points_fit: int = 5,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit linear functions (degree 1 polynomials) to start and end segments.

    Args:
        temperature: Array of temperature values.
        strain: Array of strain values.
        start_mask: Boolean mask for the starting linear segment.
        end_mask: Boolean mask for the ending linear segment.
        min_points_fit: Minimum number of points required in each segment for fitting.

    Returns:
        Tuple containing polynomial coefficients for start and end fits.

    Raises:
        ValueError: If insufficient points are available in either segment.
        np.linalg.LinAlgError: If the linear fit fails mathematically.
    """
    n_start: int = int(np.sum(start_mask))
    n_end: int = int(np.sum(end_mask))

    if n_start < min_points_fit:
        raise ValueError(
            f"Insufficient points in start segment ({n_start}) for linear fit. Need at least {min_points_fit}."
        )
    if n_end < min_points_fit:
        raise ValueError(
            f"Insufficient points in end segment ({n_end}) for linear fit. Need at least {min_points_fit}."
        )

    try:
        p_start = np.polyfit(temperature[start_mask], strain[start_mask], 1)
        p_end = np.polyfit(temperature[end_mask], strain[end_mask], 1)
        return p_start, p_end
    except (np.linalg.LinAlgError, ValueError) as e:
        # Reraise with more context if needed, or let the original error propagate
        raise ValueError(f"Linear fitting failed: {e}")


def get_extrapolated_values(
    temperature: NDArray[np.float64],
    p_start: NDArray[np.float64],
    p_end: NDArray[np.float64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calculate extrapolated strain values across the full temperature range using linear fit coefficients."""
    pred_start = np.asarray(np.polyval(p_start, temperature), dtype=np.float64)
    pred_end = np.asarray(np.polyval(p_end, temperature), dtype=np.float64)
    return pred_start, pred_end


def extrapolate_linear_segments(
    temperature: NDArray[np.float64],
    strain: NDArray[np.float64],
    start_temp: float,
    end_temp: float,
    min_points_fit: int = 5,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], np.poly1d, np.poly1d]:
    """
    Extrapolate linear segments before and after the transformation range.
    Note: This function is less used now, as fitting happens within lever/tangent methods.

    Args:
        temperature: Array of temperature values
        strain: Array of strain values
        start_temp: Start temperature of the transformation (higher for cooling)
        end_temp: End temperature of the transformation (lower for cooling)
        min_points_fit: Minimum points required for linear fitting.

    Returns:
        Tuple containing:
        - Extrapolated strain values before transformation
        - Extrapolated strain values after transformation
        - Polynomial function for before extrapolation
        - Polynomial function for after extrapolation

    Raises:
        ValueError: If temperatures are invalid, incorrectly ordered, or if insufficient data for fitting
    """
    # Basic validation of temperature range relative to data
    temp_min_data, temp_max_data = temperature.min(), temperature.max()
    if not (temp_min_data <= start_temp <= temp_max_data):
        raise ValueError(
            f"Start temperature {start_temp} outside data range [{temp_min_data}, {temp_max_data}]"
        )
    if not (temp_min_data <= end_temp <= temp_max_data):
        raise ValueError(
            f"End temperature {end_temp} outside data range [{temp_min_data}, {temp_max_data}]"
        )

    is_cooling = detect_segment_direction(temperature, strain)

    # Define masks based on direction and transformation temps
    if is_cooling:
        if start_temp <= end_temp:
            raise ValueError("For cooling, start_temp must be > end_temp")
        before_mask = temperature > start_temp  # High temp region
        after_mask = temperature < end_temp  # Low temp region
    else:
        if start_temp >= end_temp:
            raise ValueError("For heating, start_temp must be < end_temp")
        before_mask = temperature < start_temp  # Low temp region
        after_mask = temperature > end_temp  # High temp region

    # Check for sufficient points
    if np.sum(before_mask) < min_points_fit:
        raise ValueError(
            f"Insufficient points ({np.sum(before_mask)}) for fitting 'before' segment. Need at least {min_points_fit}."
        )
    if np.sum(after_mask) < min_points_fit:
        raise ValueError(
            f"Insufficient points ({np.sum(after_mask)}) for fitting 'after' segment. Need at least {min_points_fit}."
        )

    # Perform linear fits
    try:
        before_fit = np.polyfit(temperature[before_mask], strain[before_mask], 1)
        after_fit = np.polyfit(temperature[after_mask], strain[after_mask], 1)

        before_extrapolation = np.poly1d(before_fit)
        after_extrapolation = np.poly1d(after_fit)

    except (np.linalg.LinAlgError, ValueError) as e:
        raise ValueError(f"Unable to perform linear fit on the data segments: {e}")

    before_values = before_extrapolation(temperature)
    after_values = after_extrapolation(temperature)

    return before_values, after_values, before_extrapolation, after_extrapolation


def find_optimal_margin(
    temperature: NDArray[np.float64],
    strain: NDArray[np.float64],
    is_cooling: bool,
    min_r2: float = 0.99,
    min_points_fit: int = 10,
) -> float:
    """
    Determine the optimal margin percentage for linear segment fitting based on R².

    Returns the widest margin whose linear fits both reach ``min_r2``, so that
    the baselines use as much of the linear regions as they can without
    reaching into the transformation.

    Args:
        temperature: Temperature data array
        strain: Strain data array
        is_cooling: Boolean indicating if it's a cooling segment.
        min_r2: Minimum average R² value for acceptable linear fit (default: 0.99)
        min_points_fit: Minimum number of points required for fitting each segment (default: 10)

    Returns:
        float: Optimal margin percentage (between 0.1 and 0.4)

    Raises:
        ValueError: If no acceptable margin is found or if data is insufficient
                     even with the largest margin.
    """
    if len(temperature) < min_points_fit * 2:
        raise ValueError(
            f"Insufficient data points ({len(temperature)}). Need at least {min_points_fit * 2} points for optimal margin search."
        )

    margins = np.linspace(0.1, 0.4, 7)  # Test margins from 10% to 40%
    best_margin: Optional[float] = None
    highest_avg_r2: float = (
        -1.0
    )  # Keep track of the highest R2 found, even if below min_r2

    candidate_margins = []

    for margin in margins:
        try:
            start_mask, end_mask = get_linear_segment_masks(
                temperature, margin, is_cooling
            )

            # Check if enough points are selected by this margin
            n_start: int = int(np.sum(start_mask))
            n_end: int = int(np.sum(end_mask))

            if n_start < min_points_fit or n_end < min_points_fit:
                # py_warnings.warn(f"Margin {margin:.1%} yields insufficient points ({n_start}, {n_end} vs min {min_points_fit}). Skipping.", UserWarning)
                continue  # Skip this margin if it doesn't provide enough points

            # Attempt fitting
            p_start, p_end = fit_linear_segments(
                temperature, strain, start_mask, end_mask, min_points_fit
            )  # fit_linear_segments now checks points

            # Calculate R² for both fits
            r2_start = calculate_r2(
                temperature[start_mask], strain[start_mask], p_start
            )
            r2_end = calculate_r2(temperature[end_mask], strain[end_mask], p_end)

            avg_r2 = (r2_start + r2_end) / 2

            if avg_r2 > highest_avg_r2:
                highest_avg_r2 = avg_r2
                best_margin = margin

            # Store margins that meet the R² criteria
            if avg_r2 >= min_r2:
                candidate_margins.append({"margin": margin, "avg_r2": avg_r2})

        except (np.linalg.LinAlgError, ValueError) as e:
            # Ignore margins that cause fitting errors (e.g., due to singular matrix)
            # py_warnings.warn(f"Fitting failed for margin {margin:.1%}: {e}. Skipping.", UserWarning)
            continue

    if candidate_margins:
        # Among the margins that meet the R² criterion, take the widest: a
        # smaller window always fits a straight line better, so picking the
        # highest R² would systematically use the least baseline available,
        # which is the opposite of what makes the limits robust.
        best_candidate = max(candidate_margins, key=lambda x: x["margin"])
        return float(best_candidate["margin"])
    elif best_margin is not None:
        # If no margin met min_r2, but at least one fit was possible, return the one with highest R² found
        py_warnings.warn(
            f"No margin found meeting the minimum R² requirement ({min_r2:.3f}). "
            f"Using margin {best_margin:.1%} with the highest found average R² ({highest_avg_r2:.3f}). "
            f"Consider adjusting 'min_r2' or checking data quality.",
            UserWarning,
        )
        return float(best_margin)
    else:
        # If no margin allowed fitting (e.g., always insufficient points even at 40%)
        raise ValueError(
            f"Could not find a suitable margin ({margins.min():.1%} to {margins.max():.1%}) "
            f"providing at least {min_points_fit} points for linear fitting in both segments. "
            f"Check data length and quality."
        )


def calculate_fit_quality(
    temperature: NDArray[np.float64],
    strain: NDArray[np.float64],
    p_start: NDArray[np.float64],  # Coefficients for start fit
    p_end: NDArray[np.float64],  # Coefficients for end fit
    start_mask: NDArray[np.bool_],  # Mask used for start fit
    end_mask: NDArray[np.bool_],  # Mask used for end fit
    margin_percent: float,
    deviation_fraction: float,
    existing_warnings: Optional[List[str]] = None,
    r2_warn_threshold: float = 0.98,
) -> FitQuality:
    """
    Calculate quality metrics for the tangent method analysis, including R² values
    and checks for potential issues.

    Args:
        temperature: Array of temperature values.
        strain: Array of strain values.
        p_start: Coefficients of the linear fit for the start segment.
        p_end: Coefficients of the linear fit for the end segment.
        start_mask: Boolean mask for the start segment data points.
        end_mask: Boolean mask for the end segment data points.
        margin_percent: The margin percentage used for fitting.
        deviation_fraction: The fraction of the peak derivative excursion used
            to locate the transformation limits.
        existing_warnings: List of warnings generated earlier in the process.
        r2_warn_threshold: R² value below which a warning is generated.

    Returns:
        :class:`FitQuality` with the R² values, the margin, the deviation
        fraction and the warnings raised along the way.
    """
    warnings_list = list(existing_warnings) if existing_warnings is not None else []

    # Calculate R² for the start segment fit
    r2_start = np.nan
    if np.sum(start_mask) > 1:  # Need at least 2 points for R²
        try:
            r2_start = calculate_r2(
                temperature[start_mask], strain[start_mask], p_start
            )
            if r2_start < r2_warn_threshold:
                warnings_list.append(
                    f"R² for start segment fit ({r2_start:.3f}) is below threshold ({r2_warn_threshold}). Fit may be poor."
                )
        except (
            ValueError
        ):  # Handle potential issues in calculate_r2 (e.g., constant data)
            warnings_list.append("Could not calculate R² for the start segment fit.")

    # Calculate R² for the end segment fit
    r2_end = np.nan
    if np.sum(end_mask) > 1:  # Need at least 2 points for R²
        try:
            r2_end = calculate_r2(temperature[end_mask], strain[end_mask], p_end)
            if r2_end < r2_warn_threshold:
                warnings_list.append(
                    f"R² for end segment fit ({r2_end:.3f}) is below threshold ({r2_warn_threshold}). Fit may be poor."
                )
        except ValueError:  # Handle potential issues in calculate_r2
            warnings_list.append("Could not calculate R² for the end segment fit.")

    return FitQuality(
        r2_start=float(r2_start),
        r2_end=float(r2_end),
        margin_used=float(margin_percent),
        deviation_fraction=float(deviation_fraction),
        warnings=warnings_list,
    )


#: How ``baseline=`` picks the points each straight line is fitted on.
#: ``"margin"`` is the fixed window at each end of the run; ``"adjacent"`` is
#: the straight stretch right next to the transformation
#: (:func:`adjacent_segment_masks`).
BASELINE_CHOICES = ("margin", "adjacent")


def _measurement_noise(strain: NDArray[np.float64]) -> float:
    """Standard deviation of the measurement noise, from second differences.

    A straight line and a gentle curve both vanish under a second difference,
    so what is left is the noise: for white noise of standard deviation
    sigma, the second difference has standard deviation sigma * sqrt(6). The
    median absolute value keeps the transformation itself, a few points where
    the second difference is large, from inflating it.
    """
    second = np.diff(strain, 2)
    return float(np.median(np.abs(second)) / 0.6745 / np.sqrt(6.0))


def _straight_segments(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    penalty: float,
    min_points: int,
) -> List[Tuple[int, int]]:
    """Split ``y(x)`` into straight segments, by penalised least squares.

    Optimal partitioning: the segmentation minimises the sum of the residual
    sums of squares of a line fitted to each segment, plus ``penalty`` per
    segment. The residual sum of any stretch comes from cumulative sums in
    constant time, so the whole search is quadratic in the number of points.

    Returns:
        ``(i, j)`` index ranges, ``x[i:j]``, in array order, covering the
        whole input.
    """
    n = len(x)

    def cumulative(values: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.concatenate([[0.0], np.cumsum(values)])

    c_n = cumulative(np.ones(n))
    c_x, c_y = cumulative(x), cumulative(y)
    c_xx, c_xy, c_yy = cumulative(x * x), cumulative(x * y), cumulative(y * y)

    best = np.full(n + 1, np.inf)
    best[0] = -penalty
    previous = np.zeros(n + 1, dtype=int)
    for j in range(min_points, n + 1):
        i = np.arange(0, j - min_points + 1)
        count = c_n[j] - c_n[i]
        sx, sy = c_x[j] - c_x[i], c_y[j] - c_y[i]
        var_x = c_xx[j] - c_xx[i] - sx * sx / count
        cov_xy = c_xy[j] - c_xy[i] - sx * sy / count
        var_y = c_yy[j] - c_yy[i] - sy * sy / count
        safe_var_x = np.where(var_x > 0, var_x, np.inf)
        residual = np.maximum(var_y - cov_xy * cov_xy / safe_var_x, 0.0)
        total = best[i] + residual + penalty
        k = int(np.argmin(total))
        best[j], previous[j] = total[k], int(i[k])

    segments: List[Tuple[int, int]] = []
    j = n
    while j > 0:
        segments.append((int(previous[j]), j))
        j = int(previous[j])
    return segments[::-1]


def adjacent_segment_masks(
    temperature: NDArray[np.float64],
    strain: NDArray[np.float64],
    is_cooling: bool = False,
    margin_percent: float = 0.2,
    window_length: Optional[int] = None,
    polyorder: int = 2,
    penalty: float = 3.0,
    slope_tolerance: float = 0.5,
    min_width_fraction: float = 0.05,
) -> Tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """The straight stretch right next to the transformation, on each side.

    The baselines of a dilatometry run are not always one straight line from
    the end of the run to the transformation. The Zry-4 heating run changes
    slope near 710 degC (from about 375 to 290 x1e-6/K) and the
    transformation starts above 840: a line fitted on the fixed window at the
    start of the run (630-705 degC) belongs to the regime before the change,
    and extrapolating it to the transformation misplaces everything read off
    it. The line that matters is the tangent to the curve just before the
    transformation, and just after it.

    The curve is split into straight segments by penalised least squares
    (:func:`_straight_segments`), with a penalty of
    ``penalty * sigma**2 * ln(n)`` per segment, ``sigma`` being the
    measurement noise -- the Bayesian information criterion for a straight
    line. The middle of the transformation is the steepest point of the
    curve relative to the baselines. Walking outwards from it on each side,
    the first segment that looks like thermal expansion is taken: its slope
    has the sign of the slope in the fixed ``margin_percent`` window at that
    end and differs from it by at most ``slope_tolerance`` of it, and it spans
    at least ``min_width_fraction`` of the temperature range. The steep part
    of the transformation is straight too, and the slope test is what keeps it
    out.

    On the shipped runs the answer holds for ``penalty`` from 2 to 5: Zry-4
    heating 793-835 / 935-963 degC, cooling 968-940 / 749-700 degC; synthetic
    runs whose transformation starts at 830 degC end their initial segment at
    832-833. From 8 up, the initial heating segment reaches into the bend of
    the transformation.

    The search is quadratic in the number of points: about a second for a few
    thousand.

    Args:
        temperature: Array of temperature values.
        strain: Array of strain values.
        is_cooling: Whether this is a cooling segment.
        margin_percent: The fixed window at each end, used only for the slope
            the segments are compared against and as the fallback.
        window_length: Savitzky-Golay window for the derivative that locates
            the steepest point. Defaults to 5 % of the points.
        polyorder: Polynomial order for that derivative.
        penalty: Cost of one more segment, in units of
            ``sigma**2 * ln(n)``.
        slope_tolerance: Largest relative difference between a segment's
            slope and the end window's for the segment to count as baseline.
        min_width_fraction: Shortest segment taken, as a fraction of the
            temperature range.

    Returns:
        Boolean masks for the initial and final baseline segments, in the
        same sense as :func:`get_linear_segment_masks`. A side with no
        segment that qualifies falls back to the fixed window, with a
        warning.

    Raises:
        ValueError: If an argument is out of range or there are too few points.
    """
    from .curve_features import _strain_derivative
    from .utilities import _smoothing_window

    if penalty <= 0:
        raise ValueError("penalty must be positive")
    if slope_tolerance <= 0:
        raise ValueError("slope_tolerance must be positive")
    if not 0.0 < min_width_fraction < 1.0:
        raise ValueError("min_width_fraction must be between 0 and 1 (exclusive)")

    temperature = np.asarray(temperature, dtype=np.float64)
    strain = np.asarray(strain, dtype=np.float64)
    n_total = len(temperature)
    if n_total < 20:
        raise ValueError(f"Insufficient data points ({n_total}) to find baselines.")

    margin_start, margin_end = get_linear_segment_masks(
        temperature, margin_percent, is_cooling
    )
    if np.sum(margin_start) < 2 or np.sum(margin_end) < 2:
        raise ValueError(
            f"Margin {margin_percent:.1%} leaves fewer than 2 points in a "
            f"baseline segment."
        )
    slope_start = float(
        np.polyfit(temperature[margin_start], strain[margin_start], 1)[0]
    )
    slope_end = float(np.polyfit(temperature[margin_end], strain[margin_end], 1)[0])

    if window_length is None:
        window_length = _smoothing_window(n_total, 0.05, 5)
    derivative = _strain_derivative(temperature, strain, window_length, polyorder)
    reference = float(np.median(derivative[margin_start | margin_end]))
    steepest = int(np.argmax(np.abs(derivative - reference)))

    sigma = _measurement_noise(strain)
    floor = float(np.finfo(float).eps) * max(1.0, float(np.max(np.abs(strain))))
    scale = max(sigma, floor)
    segments = _straight_segments(
        temperature, strain, penalty * scale**2 * np.log(n_total), min_points=5
    )

    span = float(np.max(temperature) - np.min(temperature))
    indices = np.arange(n_total)

    def looks_like_baseline(i: int, j: int, slope_ref: float) -> bool:
        if abs(temperature[j - 1] - temperature[i]) < min_width_fraction * span:
            return False
        slope = float(np.polyfit(temperature[i:j], strain[i:j], 1)[0])
        if np.sign(slope) != np.sign(slope_ref):
            return False
        return abs(slope - slope_ref) <= slope_tolerance * abs(slope_ref)

    # Which side of the steepest point each end window lies on, in array
    # order: a run need not be stored in ramp order.
    start_first = float(np.mean(indices[margin_start])) < steepest

    def nearest(before: bool, slope_ref: float) -> Optional[Tuple[int, int]]:
        if before:
            candidates = [s for s in reversed(segments) if s[1] <= steepest]
        else:
            candidates = [s for s in segments if s[0] >= steepest]
        return next((s for s in candidates if looks_like_baseline(*s, slope_ref)), None)

    masks = []
    for side, before, slope_ref, fallback in (
        ("initial", start_first, slope_start, margin_start),
        ("final", not start_first, slope_end, margin_end),
    ):
        found = nearest(before, slope_ref)
        if found is None:
            py_warnings.warn(
                f"No straight segment next to the transformation looks like the "
                f"{side} baseline. Using the fixed {margin_percent:.0%} window "
                f"instead.",
                UserWarning,
            )
            masks.append(fallback)
        else:
            masks.append((indices >= found[0]) & (indices < found[1]))
    return masks[0], masks[1]
