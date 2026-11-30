"""Windowed sinc weights for pixel-centred separable image resampling."""

from .compiled_score import _compile_shaped


def lanczos3(distance, at_center):
    radians = distance * 3.141592653589793
    window = radians / 3.0
    sinc = (radians.sin() + at_center) / (radians + at_center)
    taper = (window.sin() + at_center) / (window + at_center)
    return sinc * taper


def compile_lanczos3():
    # Each lane is a supported tap in input-pixel units scaled by min(1, dst/src).
    # at_center is one precisely at zero, giving both sinc factors their limit.
    batch = (1, 64)
    return _compile_shaped(lanczos3, ("distance", "at_center"), [batch, batch], batch)
