"""The offset method: the transformation starts where a set fraction has
transformed.

This is the offset method of the dilatometry literature (Yang and Bhadeshia,
2007): the start is where the strain has left the baseline of the parent
phase by the amount that corresponds to a small transformed fraction,
typically 1 %. The transformed fraction comes from the lever rule between the
two baselines, so the threshold is a fraction *of the transformation* at each
temperature, not of the largest departure anywhere in the run, and it does not
grow with the distance between two baselines that are not parallel.

It replaces the ``offset`` detector, which measured the departure from one
baseline as a fraction of its largest excursion and drifted on a curved
baseline; see :mod:`~pkynetics.technique_analysis.dilatometry.detection.offset`.
"""

import warnings as py_warnings

import numpy as np
from numpy.typing import NDArray
from scipy.signal import savgol_filter

from ..types import TransformationLimits
from .base import DetectionContext, baseline_masks


def offset_method_limits(
    context: DetectionContext,
    offset_fraction: float = 0.01,
    baseline: str = "adjacent",
) -> TransformationLimits:
    """Locate the transformation where ``offset_fraction`` of it has happened.

    The two baselines are fitted and extrapolated, the strain is smoothed with
    the shared Savitzky-Golay window, and the transformed fraction is the lever
    rule between them. From the middle of the transformation (where the
    fraction is one half) the start is found walking back to the first point
    above ``offset_fraction``, and the end walking forward to the first point
    at ``1 - offset_fraction``.

    The answer is only as good as the baselines. With the fixed window at each
    end of the run, a baseline that changes slope before the transformation
    (the Zry-4 heating run near 710 degC) tilts the fraction and the start
    comes out a hundred kelvin early. That is why ``baseline`` defaults to
    ``"adjacent"``, the straight stretch right next to the transformation.

    Args:
        context: The curve and the shared detection settings.
        offset_fraction: Transformed fraction taken as the start; the end is
            ``1 - offset_fraction``. 0.01 is the usual choice in the
            literature.
        baseline: Where the two baselines are fitted: ``"adjacent"`` (the
            default) or ``"margin"``, the fixed window at each end. See
            :func:`~pkynetics.technique_analysis.dilatometry.adjacent_segment_masks`.

    Returns:
        :class:`TransformationLimits`, in array order.

    Raises:
        ValueError: If ``offset_fraction`` is not between 0 and 0.5, the
            baseline choice is unknown, or a baseline has fewer than 2 points.
    """
    if not (0.0 < offset_fraction < 0.5):
        raise ValueError("offset_fraction must be between 0 and 0.5 (exclusive)")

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

    before = np.polyval(
        np.polyfit(temperature[start_mask], strain[start_mask], 1), temperature
    )
    after = np.polyval(
        np.polyfit(temperature[end_mask], strain[end_mask], 1), temperature
    )
    smoothed = _smooth(strain, context.window_length, context.polyorder)

    # Between the two baselines, in array order: a run need not be stored in
    # ramp order, so the side of each baseline is read off the masks.
    indices = np.arange(n_total)
    start_first = float(np.mean(indices[start_mask])) < float(
        np.mean(indices[end_mask])
    )
    if start_first:
        lo, hi = int(indices[start_mask].max()), int(indices[end_mask].min())
    else:
        lo, hi = int(indices[end_mask].max()), int(indices[start_mask].min())

    gap = after - before
    scale = float(np.max(np.abs(strain))) or 1.0
    if hi <= lo + 1 or np.max(np.abs(gap[lo : hi + 1])) <= 1e-9 * scale:
        py_warnings.warn(
            "The two baselines coincide, so there is no transformation to "
            "bracket. Falling back to the search interval.",
            UserWarning,
        )
        return fallback

    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = (smoothed - before) / gap
    # Read in the direction of the ramp: from the initial baseline (0) to the
    # final one (1).
    progress = fraction if start_first else fraction[::-1]
    a, b = (lo, hi) if start_first else (n_total - 1 - hi, n_total - 1 - lo)

    above = np.flatnonzero(progress[a : b + 1] >= 0.5)
    if above.size == 0:
        py_warnings.warn(
            "The transformed fraction never reaches one half between the "
            "baselines, so there is no transformation to bracket. Falling "
            "back to the search interval.",
            UserWarning,
        )
        return fallback
    middle = a + int(above[0])

    start = middle
    while start > 0 and progress[start - 1] > offset_fraction:
        start -= 1
    end = middle
    while end < n_total - 1 and progress[end] < 1.0 - offset_fraction:
        end += 1

    if start == 0 or end == n_total - 1:
        py_warnings.warn(
            f"The transformed fraction does not reach "
            f"{offset_fraction:.0%} / {1 - offset_fraction:.0%} inside the run; "
            f"the limit on that side is the end of the data.",
            UserWarning,
        )

    if not start_first:
        start, end = n_total - 1 - end, n_total - 1 - start
    return TransformationLimits(int(start), int(end))


def _smooth(
    strain: NDArray[np.float64], window_length: int, polyorder: int
) -> NDArray[np.float64]:
    """The strain through the shared Savitzky-Golay window, if there is one."""
    if window_length >= 3 and window_length > polyorder:
        return np.asarray(
            savgol_filter(strain, window_length, polyorder), dtype=np.float64
        )
    return np.asarray(strain, dtype=np.float64)
