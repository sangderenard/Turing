"""Cross-guided reconstruction in the three linear sensor channels."""

import numpy as np


VERSION = "cross-guided-sensor-v1"


def _shift(padded, shape, dy, dx, radius):
    height, width = shape[:2]
    y, x = radius + dy, radius + dx
    return padded[y:y + height, x:x + width]


def _bright_core(image, variance):
    signal = np.max(image, axis=-1)
    padded = np.pad(signal, 2, mode="edge")
    neighbors = np.stack([
        _shift(padded, signal.shape, dy, dx, 2)
        for dy in (-2, 0, 2) for dx in (-2, 0, 2) if dy or dx
    ])
    local = np.median(neighbors, axis=0)
    uncertainty = np.sqrt(np.max(variance, axis=-1))
    return (signal > 1.65 * local) & (signal - local > 1.5 * uncertainty)


def _filter(values, guide, variance, protected):
    radius = 2
    border = ((radius, radius), (radius, radius), (0, 0))
    data = np.pad(values, border, mode="edge")
    guides = np.pad(guide, border, mode="edge")
    uncertainties = np.pad(variance, border, mode="edge")
    masks = np.pad(protected, radius, mode="edge")
    total = np.ones(values.shape[:2], dtype=np.float64)
    accum = values.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == dy == 0:
                continue
            neighbor = _shift(guides, values.shape, dy, dx, radius)
            noise = variance + _shift(uncertainties, values.shape, dy, dx, radius)
            # Each guide is one half of the final mean, so its variance is doubled.
            scale = 2.0 * noise + np.square(0.09 * np.maximum(guide, neighbor)) + 1e-24
            distance = np.mean(np.square(guide - neighbor) / scale, axis=-1)
            weight = np.exp(-0.5 * distance - (dx * dx + dy * dy) / 4.0)
            weight *= ~_shift(masks, values.shape, dy, dx, radius)
            accum += _shift(data, values.shape, dy, dx, radius) * weight[..., None]
            total += weight
    return np.where(protected[..., None], values, accum / total[..., None])


def reconstruct_sensor(raw, replicates, variance):
    """Reconstruct equal-weight fresh replicates using an independent pilot variance.

    The noise array is in the units of the variance of the combined mean.
    The two replicate arrays each estimate the same complete exposure.
    """
    raw, replicates, variance = (np.asarray(array, dtype=np.float64) for array in (raw, replicates, variance))
    if (raw.ndim != 3 or raw.shape[-1] != 3 or not all(raw.shape)
            or replicates.shape != (2, *raw.shape) or variance.shape != raw.shape
            or any(not np.isfinite(array).all() or np.any(array < 0) for array in (raw, replicates, variance))):
        raise ValueError("Invalid linear HDR uncertainty evidence")
    left, right = replicates
    if not np.allclose((left + right) * 0.5, raw, rtol=2e-6, atol=1e-12):
        raise ValueError("HDR sensor replicates do not reproduce the completed exposure")
    # Protect highlights supported by both fresh estimates, and exclude those
    # centers from neighboring estimates so filtering does not grow a glint.
    protected = _bright_core(left, variance) & _bright_core(right, variance)
    filtered = (_filter(left, right, variance, protected)
                + _filter(right, left, variance, protected)) * 0.5
    return np.where(protected[..., None], raw, filtered), protected


def reconstruct_exposure(exposure, profile):
    """Use the versioned evidence on a completed camera packet, if present."""
    if "linear_denoise_version" not in exposure:
        return None
    if str(exposure["linear_denoise_version"].item()) != VERSION:
        raise ValueError("Unknown linear HDR uncertainty evidence version")
    raw = exposure["linear_rgb_exposure"]
    sensor, protected = reconstruct_sensor(raw, exposure["linear_denoise_replicates"],
                                          exposure["linear_denoise_variance"])
    matrix = np.asarray(profile["sensor_to_linear_srgb"], dtype=np.float64)
    stored = exposure["linear_srgb_exposure"]
    if stored.shape != raw.shape:
        raise ValueError("Stored linear sRGB frame shape differs from the sensor frame")
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.allclose(raw @ matrix.T, stored, rtol=2e-6, atol=1e-10)):
        raise ValueError("HDR sensor uncertainty uses a different color profile")
    return sensor @ matrix.T, {"version": VERSION, "protected_highlights": int(protected.sum())}
