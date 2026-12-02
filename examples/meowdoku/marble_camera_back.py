"""Physical back geometry and thin-lens conjugates for the rectilinear analytical camera.

The back is center-cropped to the complete output aspect, never stretched.
Pixel count and tile layout are deliberately not inputs to this contract.

The camera is a tripod camera: a lens of focal length f focused on a plane at
axial distance u stands v = f u / (u - f) in front of the film. The field
(gate / 2v), the magnification (v / f - 1) and the film irradiance per unit
scene radiance (pi a^2 / v^2 for entrance pupil radius a) all follow v at every
focus. Extension tubes or bellows add lens-to-film distance and so move the
reachable focus range. web/marble_camera_back.js states the same law.

The analytical lens may name a projection family other than rectilinear
(``lens_projection``, marble_projection.py). The film point is then turned into
a field angle by that family's law at the lens-to-film distance v, and the lens
focuses on the sphere of radius focus_distance_m about the pupil, not on a
plane. ``fov_degrees`` stays the film's slope angle, 2 atan(gate / 2v), which
the shader turns back into film coordinates; the family's own horizontal,
vertical and diagonal fields are reported in ``projection_fields``.
"""
import math

from .marble_projection import PROJECTIONS, gate_fields

REFERENCE_GATE_HEIGHT_M = .024
# Fields this resolver derives; a camera passed in again is resolved from its inputs, never from these.
_DERIVED = ("camera_back", "sensor_gate", "back_reference_fov_degrees", "focal_length_m", "image_distance_m",
            "working_f_number", "film_irradiance_ratio", "lens_magnification", "projection_fields")

BACK_SCHEMA = "studio-camera-back-v1"
BACK_PRESETS = {
    "micro_four_thirds": (.0173, .013),
    "aps_c": (.0236, .0157),
    "full_frame": (.036, .024),
    "medium_44x33": (.044, .033),
    "film_6x6": (.056, .056),
    "large_4x5": (.120, .095),
}


def _number(value, name, low, high):
    if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
        raise ValueError(f"{name} must be finite in [{low}, {high}]")
    return float(value)


def rectilinear_field(value, name):
    """A full field angle, in degrees, that the rectilinear analytical camera can form.

    Its ray slope is tan(field / 2) = gate / (2 * focal length), finite for
    every positive finite focal length and divergent at 180 degrees. The
    housing sits behind the pupil and clips no ray, so the camera's geometry
    gives no narrower limit.
    """
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 180:
        raise ValueError(f"{name} must be above 0 and below 180 degrees, the range of a rectilinear projection")
    return float(value)


def image_distance(focal, focus):
    """Lens-to-film distance of a thin lens focused at axial distance focus; nothing nearer than f focuses."""
    if type(focal) not in (int, float) or not math.isfinite(focal) or not focal > 0:
        raise ValueError("this lens has no image: the focal length must be positive and finite")
    if type(focus) not in (int, float) or not math.isfinite(focus) or not focus > focal:
        shown = f"{focus * 1000:.2f} mm" if type(focus) in (int, float) and math.isfinite(focus) else repr(focus)
        raise ValueError(f"a {focal * 1000:.2f} mm lens cannot focus at {shown}: a thin lens forms an image only "
                         "of planes farther than its focal length")
    return focal * focus / (focus - focal)


def lens_extension(camera):
    """The camera's extension (tubes or bellows) between lens and film, in metres; zero when absent."""
    return _number(camera.get("lens_extension_m", 0), "lens extension (m)", 0., math.inf) if "lens_extension_m" in camera else 0.


def ring_focus(focal, focus, extension):
    """Where the lens's own focusing travel stands when an extension carries the rest of v.

    Returns infinity when the travel is at its infinity stop. Refuses focus the
    extended lens cannot reach: with extension e it focuses no farther than f (f + e) / e.
    """
    v = image_distance(focal, focus)
    if not extension:
        return float(focus)  # The lens alone: its travel stands exactly at the focus, not via two conjugates.
    ring = v - extension
    if ring < focal * (1 - 1e-12):
        raise ValueError(f"with {extension * 1000:.2f} mm of extension this lens cannot focus farther than "
                         f"{focal * (focal + extension) / extension * 1000:.2f} mm")
    return math.inf if ring <= focal * (1 + 1e-12) else focal * ring / (ring - focal)


def lens_projection(camera):
    """The analytical lens's projection family; rectilinear when the camera names none."""
    projection = camera.get("lens_projection", "rectilinear")
    if projection not in PROJECTIONS:
        raise ValueError(f"unknown lens projection {projection!r}; the families are {', '.join(PROJECTIONS)}")
    if projection != "rectilinear" and any(camera.get("lens_tilt") or ()):
        # Tilt moves a focus plane; these families focus on a sphere about the pupil.
        raise ValueError(f"a {projection} lens focuses on a sphere about its pupil and takes no lens tilt")
    return projection


def camera_back(value):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"schema", "key", "width_m", "height_m", "fit"}:
        raise ValueError("camera_back must contain schema, key, width_m, height_m and fit")
    if value["schema"] != BACK_SCHEMA or value["fit"] != "center_crop":
        raise ValueError("unsupported camera back schema or fit")
    key = value["key"]
    if not isinstance(key, str) or key not in (*BACK_PRESETS, "custom"):
        raise ValueError("unknown camera back")
    width = _number(value["width_m"], "back width (m)", .001, .3)
    height = _number(value["height_m"], "back height (m)", .001, .3)
    if key != "custom" and (width, height) != BACK_PRESETS[key]:
        raise ValueError("camera back dimensions disagree with its preset")
    return dict(schema=BACK_SCHEMA, key=key, width_m=width, height_m=height, fit="center_crop")


def sensor_gate(back, aspect=1.):
    aspect = _number(aspect, "output aspect", .01, 100.)
    back = camera_back(back)
    if back is None:
        return dict(width_m=.024 * aspect, height_m=.024, output_aspect=aspect, fit="reference_height")
    height = min(back["height_m"], back["width_m"] / aspect)
    return dict(width_m=height * aspect, height_m=height, output_aspect=aspect, fit="center_crop")


def apply_camera_back(camera, back, aspect=1., reference_fov=None):
    """Resolve only optics. Call with the full image aspect, never a tile's."""
    result = dict(camera)
    back = camera_back(back)
    reference = reference_fov if reference_fov is not None else camera.get("back_reference_fov_degrees", camera.get("fov_degrees"))
    for key in _DERIVED:
        result.pop(key, None)
    projection = lens_projection(camera)
    if camera.get("optical_mode", "analytical") != "analytical":
        # A traced compound lens moves its own film and forms its own image; no back applies.
        if projection != "rectilinear":
            raise ValueError("a compound lens forms its own projection through its glass; it takes no lens_projection")
        if back is not None:
            raise ValueError("a compound lens uses its own physical film; it takes no camera back")
        return result
    selection = camera.get("lens_selection")
    if selection is not None:
        focal = selection["focal_length_m"]  # Validated by apply_lens_selection first.
    else:
        reference = rectilinear_field(reference, "reference field of view")
        focal = REFERENCE_GATE_HEIGHT_M / (2 * math.tan(math.radians(reference) / 2))
    gate = sensor_gate(back, aspect) if back is not None else None
    film = gate if gate is not None else sensor_gate(None, aspect)
    height = film["height_m"]
    extension = lens_extension(camera)
    ring_focus(focal, camera.get("focus_distance_m"), extension)
    v = image_distance(focal, camera["focus_distance_m"])
    fov = rectilinear_field(math.degrees(2 * math.atan(height / (2 * v))), "field of view")
    a = float(camera.get("aperture_radius_m") or 0.)
    result.update(back_reference_fov_degrees=math.degrees(2 * math.atan(REFERENCE_GATE_HEIGHT_M / (2 * focal))),
                  fov_degrees=fov, focal_length_m=focal, image_distance_m=v, lens_magnification=v / focal - 1,
                  working_f_number=v / (2 * a) if a > 0 else None, film_irradiance_ratio=math.pi * a * a / (v * v))
    if projection != "rectilinear":
        result["projection_fields"] = gate_fields(projection, film["width_m"], film["height_m"], v)
    if gate is not None:
        result.update(camera_back=back, sensor_gate=gate)
    return result
