"""Projection families of the Studio camera, kept apart from any lens prescription.

A projection says where on the film a direction lands: the image radius r of a
ray that makes the field angle theta with the optical axis, for focal length f.
It says nothing about glass, coverage, focus or light falloff. Each family has
its own domain, and a family is never extended past the angle at which its
mapping stops being one-to-one. 180 degrees of full field is the limit of the
rectilinear family only.

    rectilinear    r = f tan(theta)        theta below 90 degrees
    equidistant    r = f theta             theta up to 180 degrees
    equisolid      r = 2 f sin(theta / 2)  theta up to 180 degrees
    stereographic  r = 2 f tan(theta / 2)  theta below 180 degrees
    orthographic   r = f sin(theta)        theta up to 90 degrees

web/marble_projection.js states the same law for the page; the two are held
together by one table of cases in tests/meowdoku_projection_cases.json.
"""
import math

# name -> (r/f as a function of theta, theta as a function of r/f,
#          largest theta in radians, whether that theta itself belongs to the domain)
_FAMILIES = {
    "rectilinear": (math.tan, math.atan, math.pi / 2, False),
    "equidistant": (lambda t: t, lambda p: p, math.pi, True),
    "equisolid": (lambda t: 2 * math.sin(t / 2), lambda p: 2 * math.asin(p / 2), math.pi, True),
    "stereographic": (lambda t: 2 * math.tan(t / 2), lambda p: 2 * math.atan(p / 2), math.pi, False),
    "orthographic": (math.sin, math.asin, math.pi / 2, True),
}
PROJECTIONS = tuple(_FAMILIES)


def _family(projection):
    if projection not in _FAMILIES:
        raise ValueError(f"unknown projection {projection!r}; the families are {', '.join(PROJECTIONS)}")
    return _FAMILIES[projection]


def _positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def half_field_limit(projection):
    """(largest field angle from the axis in radians, whether it is itself reachable)."""
    return _family(projection)[2:]


def image_circle_radius(projection, focal_length_m):
    """Radius on the film beyond which the family has no direction; infinite where it has none."""
    forward, _, limit, closed = _family(projection)
    f = _positive(focal_length_m, "focal length (m)")
    return f * forward(limit) if closed else math.inf


def image_radius(projection, theta, focal_length_m):
    """Film radius in metres of a ray at field angle theta (radians) from the axis."""
    forward, _, limit, closed = _family(projection)
    f = _positive(focal_length_m, "focal length (m)")
    if type(theta) not in (int, float) or not math.isfinite(theta) or theta < 0 or theta > limit or (theta == limit and not closed):
        raise ValueError(f"the {projection} projection has no image point at a field angle of "
                         f"{math.degrees(theta) if isinstance(theta, (int, float)) and math.isfinite(theta) else theta} degrees; "
                         f"its domain ends {'at' if closed else 'below'} {math.degrees(limit):g} degrees from the axis")
    return f * forward(theta)


def field_angle(projection, radius_m, focal_length_m):
    """Field angle in radians of the ray that lands at a film radius; the inverse of image_radius."""
    _, inverse, _, _ = _family(projection)
    f = _positive(focal_length_m, "focal length (m)")
    if type(radius_m) not in (int, float) or not math.isfinite(radius_m) or radius_m < 0:
        raise ValueError("film radius (m) must be finite and not negative")
    circle = image_circle_radius(projection, f)
    if radius_m > circle:
        raise ValueError(f"a film radius of {radius_m * 1000:g} mm lies outside the {projection} image circle "
                         f"of {circle * 1000:g} mm at this focal length")
    return inverse(radius_m / f)


def gate_fields(projection, gate_width_m, gate_height_m, focal_length_m):
    """Horizontal, vertical and diagonal full fields of a film gate, in degrees.

    These are three different numbers and none stands for another. A field is
    None where that extent of the gate lies outside the family's image circle:
    the film there receives no direction at all.
    """
    width = _positive(gate_width_m, "gate width (m)")
    height = _positive(gate_height_m, "gate height (m)")
    circle = image_circle_radius(projection, focal_length_m)
    result = {"projection": projection, "image_circle_radius_m": None if circle == math.inf else circle}
    for name, extent in (("horizontal", width), ("vertical", height), ("diagonal", math.hypot(width, height))):
        half = extent / 2
        result[name + "_degrees"] = (None if half > circle else
                                     math.degrees(2 * field_angle(projection, half, focal_length_m)))
    return result
