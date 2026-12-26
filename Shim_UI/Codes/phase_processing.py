"""Phase-domain operations that do not depend on FSL."""

import numpy as np
from scipy.ndimage import gaussian_filter


def complex_smooth_wrapped_phase(phase_rad, mask, sigma=0.5):
    """Smooth wrapped phase on the unit circle within a mask.

    Directly filtering angles corrupts the -pi/pi boundary. Filtering the real
    and imaginary components of exp(i*phase) respects circular phase. Values
    outside ``mask`` are retained because PRELUDE applies its own mask.
    """
    phase = np.asarray(phase_rad, dtype=np.float64)
    valid_mask = np.asarray(mask, dtype=bool)
    if phase.shape != valid_mask.shape:
        raise ValueError(
            f"Phase/mask shape mismatch: {phase.shape} vs {valid_mask.shape}"
        )
    sigma = float(sigma)
    if sigma < 0:
        raise ValueError("Complex phase smoothing sigma must be non-negative.")
    if sigma == 0 or not np.any(valid_mask):
        return phase.copy()

    weights = valid_mask.astype(np.float64)
    denominator = gaussian_filter(weights, sigma=sigma, mode="constant", cval=0.0)
    real = gaussian_filter(
        np.cos(phase) * weights,
        sigma=sigma,
        mode="constant",
        cval=0.0,
    )
    imaginary = gaussian_filter(
        np.sin(phase) * weights,
        sigma=sigma,
        mode="constant",
        cval=0.0,
    )

    output = phase.copy()
    usable = valid_mask & (denominator > 1e-8)
    output[usable] = np.arctan2(imaginary[usable], real[usable])
    return output
