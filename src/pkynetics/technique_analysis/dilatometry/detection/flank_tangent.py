"""The flank-tangent detector: onset and endset of the ``dS/dT`` peak.

The construction thermal analysis reads a DSC peak with, drawn on the
derivative of the strain. On ``dS/dT`` a transformation is a peak; a tangent
to its leading flank, extended outwards, meets the baseline before it at the
onset, and a tangent to its trailing flank meets the baseline after it at the
endset.
"""

import warnings as py_warnings
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from ..curve_features import _strain_derivative
from ..types import TransformationLimits
from .base import DetectionContext, baseline_masks


def _local_lines(
    x: NDArray[np.float64], y: NDArray[np.float64], half_window: int
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The least-squares line through the points around each one.

    Args:
        x: Abscissa.
        y: Ordinate.
        half_window: Points taken on either side; fewer near the ends.

    Returns:
        The slope of each line, and the mean ``x`` and ``y`` of its points,
        which it goes through. The slope is 0 where ``x`` does not change.
    """
    n_total = len(x)
    index = np.arange(n_total)
    lo = np.maximum(0, index - half_window)
    hi = np.minimum(n_total, index + half_window + 1)
    count = (hi - lo).astype(np.float64)

    # Sums over sliding windows, from data centred to keep the digits
    x_offset, y_offset = float(np.mean(x)), float(np.mean(y))
    u, v = x - x_offset, y - y_offset

    def window_mean(values: NDArray[np.float64]) -> NDArray[np.float64]:
        total = np.concatenate(([0.0], np.cumsum(values)))
        return np.asarray((total[hi] - total[lo]) / count, dtype=np.float64)

    mean_u, mean_v = window_mean(u), window_mean(v)
    variance = window_mean(u * u) - mean_u**2
    covariance = window_mean(u * v) - mean_u * mean_v
    usable = variance > 1e-12 * float(np.var(x))
    slope = np.zeros(n_total, dtype=np.float64)
    slope[usable] = covariance[usable] / variance[usable]
    return slope, mean_u + x_offset, mean_v + y_offset


def flank_tangent_limits(
    context: DetectionContext,
    flank_window_fraction: float = 0.05,
    baseline: str = "adjacent",
) -> TransformationLimits:
    """Locate the transformation where the flanks of its peak meet the baselines.

    On ``dS/dT`` each baseline is a level and the transformation is a peak
    between them. Each flank is described by the line through its steepest
    part -- its inflection -- and the limit on that side is where the line
    reaches the level of the baseline.

    It differs from ``double_tangent`` in what it draws the tangents to. That
    one draws a single tangent to the *strain*, through the middle of the
    transformation, so it describes both ends with one slope and its limits
    sit inside the transformation. Here each end has a tangent of its own, so
    an asymmetric transformation is not a problem, and the limits sit near the
    feet. Like it, this needs no threshold: the limit is an extrapolation of
    where the curve separates from the baseline, not the point where the
    separation has become large enough to detect, which is what ``derivative``
    reports.

    For the same reason it describes the main peak and nothing else: a foot
    much gentler than the flank, or a second peak next to it, is left out. On
    the Zry-4 cooling run the end comes out at 803 degC, and the slow tail
    after it, with a smaller peak of its own near 778, goes on to about 760.
    ``derivative`` or ``offset_method`` are the reading for the full extent.

    Args:
        context: The curve and the shared detection settings.
        flank_window_fraction: Width of the window each tangent is fitted
            over, as a fraction of the run. From 0.02 to 0.08 the limits on
            the Zry-4 runs move by 3 degC at most; a wider one reaches past the
            straight part of the flank and pushes both limits outwards.
        baseline: Where the level of each baseline is measured.
            ``"adjacent"``, the default, is the straight stretch right next to
            the transformation; ``"margin"`` is the fixed window at each end
            of the run. See
            :func:`~pkynetics.technique_analysis.dilatometry.adjacent_segment_masks`.

    Returns:
        :class:`TransformationLimits`, in array order.

    Raises:
        ValueError: If ``flank_window_fraction`` is not between 0 and 1, or a
            baseline window is too short.
    """
    if not (0.0 < flank_window_fraction < 1.0):
        raise ValueError("flank_window_fraction must be between 0 and 1 (exclusive)")

    temperature = context.temperature
    strain = context.strain
    n_total = len(temperature)
    fallback = TransformationLimits(int(n_total * 0.15), int(n_total * 0.85))

    start_mask, end_mask = baseline_masks(context, baseline)
    if np.sum(start_mask) < 2 or np.sum(end_mask) < 2:
        raise ValueError(
            f"Margin {context.margin:.1%} leaves fewer than 2 points in a "
            f"baseline segment."
        )

    derivative = _strain_derivative(
        temperature, strain, context.window_length, context.polyorder
    )
    levels = [float(np.median(derivative[mask])) for mask in (start_mask, end_mask)]
    reference = float(np.median(derivative[start_mask | end_mask]))
    peak = int(np.argmax(np.abs(derivative - reference)))

    # Against the scale of the strain, not against zero: on a straight run the
    # peak is floating-point residue
    span = float(np.ptp(temperature))
    residue = 1e-9 * float(np.max(np.abs(strain))) / span if span > 0 else np.inf
    if abs(float(derivative[peak]) - reference) <= residue:
        py_warnings.warn(
            "The derivative of the strain has no peak above numerical noise: "
            "there is no transformation in this range. Falling back to the "
            "search interval.",
            UserWarning,
        )
        return fallback

    half_window = max(2, int(n_total * flank_window_fraction / 2))
    slopes, centres_x, centres_y = _local_lines(temperature, derivative, half_window)
    ramp = 1.0 if temperature[-1] >= temperature[0] else -1.0
    indices = np.arange(n_total)
    lowest, highest = float(np.min(temperature)), float(np.max(temperature))

    limits = []
    for mask, level, side in zip((start_mask, end_mask), levels, ("initial", "final")):
        before = float(np.mean(indices[mask])) < peak
        height = float(derivative[peak]) - level
        # The flank ends where the derivative first gets back to the level of
        # the baseline. Beyond that a steep stretch is noise, or something else
        back = np.flatnonzero((derivative - level) * np.sign(height) <= 0.0)
        if before:
            reached = back[back < peak]
            flank = slice(int(reached[-1]) if reached.size else 0, peak + 1)
        else:
            reached = back[back > peak]
            flank = slice(peak, int(reached[0]) + 1 if reached.size else n_total)
        # Steepest in the direction of the peak: towards it before, away after
        towards_peak = np.sign(height) * ramp * (1.0 if before else -1.0)
        steepness = towards_peak * slopes[flank]
        inflection = flank.start + int(np.argmax(steepness))
        slope = float(slopes[inflection])
        if towards_peak * slope <= 0.0:
            py_warnings.warn(
                f"The peak of dS/dT has no flank on the {side} side, so there is "
                f"no tangent to draw. There may be no transformation in this "
                f"range. Falling back to the search interval.",
                UserWarning,
            )
            return fallback

        crossing = float(
            centres_x[inflection] + (level - centres_y[inflection]) / slope
        )
        if not lowest <= crossing <= highest:
            py_warnings.warn(
                f"The tangent to the flank crosses the {side} baseline at "
                f"{crossing:.1f} °C, outside the measured range "
                f"({lowest:.1f}-{highest:.1f} °C). The limit on this side is the "
                f"nearest measured point, not the crossing.",
                UserWarning,
            )
        limits.append(int(np.argmin(np.abs(temperature - crossing))))

    start_idx, end_idx = min(limits), max(limits)
    if start_idx == end_idx:
        py_warnings.warn(
            "The two crossings fall on the same point, so they cannot bracket a "
            "transformation. Falling back to the search interval.",
            UserWarning,
        )
        return fallback
    return TransformationLimits(start_idx, end_idx)
