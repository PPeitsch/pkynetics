"""The lever method."""

import inspect
from typing import Any, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from ..detection import DEFAULT_DETECTION, get_detector
from ..linear_segments import (
    BASELINE_CHOICES,
    adjacent_segment_masks,
    extrapolate_linear_segments,
    fit_linear_segments,
    get_linear_segment_masks,
)
from ..transformation_points import find_inflection_points, find_midpoint_temperature
from ..transformed_fraction import (
    calculate_transformed_fraction,
    calculate_transformed_fraction_lever,
    max_backward_step,
)
from ..types import ReturnDict


def lever_method(
    temperature: NDArray[np.float64],
    strain: NDArray[np.float64],
    is_cooling: bool,
    margin_percent_fraction: float = 0.2,
    find_inflection_margin: float = 0.2,
    min_points_fit: int = 5,  # Min points for fraction calculation fit
    detection: str = DEFAULT_DETECTION,
    baseline: Optional[str] = None,
    **detection_options: Any,
) -> ReturnDict:
    """
    Analyze dilatometry curve using the lever rule method.
    Locates the transformation limits on the derivative of the strain, using
    'find_inflection_margin' to define the baseline segments.
    Calculates transformed fraction using tangents fitted using 'margin_percent_fraction'.

    Args:
        temperature: Array of temperature values.
        strain: Array of strain values.
        is_cooling: Boolean indicating direction.
        margin_percent_fraction: Margin percentage for fitting baselines for fraction calculation (0.1-0.4).
        find_inflection_margin: Margin percentage for finding inflection points (0.1-0.4).
        min_points_fit: Minimum points for the linear fits used in fraction calculation.
        detection: Which detector locates the transformation limits.
        baseline: Where the two baselines of the lever rule are fitted.
            ``"adjacent"``, the default since 0.8.0, is the straight stretch
            right next to the transformation; ``"margin"`` is the fixed window
            of ``margin_percent_fraction`` at each end, the behaviour before
            0.8.0 (see
            :func:`~pkynetics.technique_analysis.dilatometry.adjacent_segment_masks`).
            When given, it is passed on to the detector too, if the detector
            takes one, so both read the same baselines. When left out, the
            detector keeps its own default: also ``"adjacent"`` for
            ``double_tangent`` and ``offset_method``, ``"margin"`` for
            ``derivative``.
        **detection_options: Passed through to the chosen detector.

    Returns:
        Dictionary containing analysis results.
    """
    lines = "adjacent" if baseline is None else baseline.lower()
    if lines not in BASELINE_CHOICES:
        raise ValueError(
            f"Unknown baseline: '{baseline}'. "
            f"Available: {', '.join(BASELINE_CHOICES)}."
        )
    if (
        baseline is not None
        and "baseline" in inspect.signature(get_detector(detection)).parameters
    ):
        detection_options.setdefault("baseline", baseline)

    # 1. Find transformation start and end points using the specified inflection margin
    start_temp, end_temp = find_inflection_points(
        temperature,
        strain,
        is_cooling,
        margin=find_inflection_margin,
        detection=detection,
        **detection_options,
    )

    # 2. Calculate transformed fraction using baselines fitted with margin_percent_fraction
    transformed_fraction, before_extrap, after_extrap = (
        calculate_transformed_fraction_lever(
            temperature,
            strain,
            start_temp,
            end_temp,
            margin_percent=margin_percent_fraction,
            min_points_fit=min_points_fit,
            baseline_masks=(
                adjacent_segment_masks(
                    temperature,
                    strain,
                    is_cooling,
                    margin_percent=margin_percent_fraction,
                )
                if lines == "adjacent"
                else None
            ),
        )
    )

    # 3. Find midpoint temperature (T50%)
    mid_temp = find_midpoint_temperature(
        temperature, transformed_fraction, start_temp, end_temp, is_cooling
    )

    return {
        "method": "lever",
        "start_temperature": float(start_temp),
        "end_temperature": float(end_temp),
        "mid_temperature": float(mid_temp),
        "transformed_fraction": transformed_fraction,
        # The fraction is a raw reading of the curve; this says how far noise
        # pushes it backwards. See `max_backward_step`.
        "max_backward_step": max_backward_step(transformed_fraction),
        "temperature": temperature,  # Include temperature for context
        "strain": strain,  # Include strain for context
        "before_extrapolation": before_extrap,
        "after_extrapolation": after_extrap,
        "is_cooling": is_cooling,
        "parameters": {  # Store parameters used
            "margin_percent_fraction": margin_percent_fraction,
            "find_inflection_margin": find_inflection_margin,
            "min_points_fit": min_points_fit,
            "detection": detection,
            "baseline": lines,
        },
    }
