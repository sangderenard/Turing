"""Pure native camera-housing export for support geometry. No service endpoint.

Uses the same preset, rigid frame and complete geometry builder as photo
preflight. It neither launches an exposure nor changes a camera or material.
"""
from __future__ import annotations
import hashlib
import sys
from pathlib import Path
import numpy as np
from .marble_lens_contract import SPECTRAL_ROOT


def camera_mount_source(camera: dict, spectral_root: Path = SPECTRAL_ROOT) -> dict:
    if not isinstance(camera, dict):
        raise ValueError("Camera mount export requires an explicit camera pose")
    checked = {}
    for key in ("eye_m", "target_m"):
        value = np.asarray(camera.get(key), dtype=np.float64)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError(f"Camera mount export needs finite {key}")
        checked[key] = value.tolist()
    if checked["eye_m"] == checked["target_m"]:
        raise ValueError("Camera mount eye and target must differ")
    for key, default in (("aperture_radius_m", .005), ("aperture_rotation_radians", 0)):
        checked[key] = float(camera.get(key, default))
        if not np.isfinite(checked[key]):
            raise ValueError(f"Camera mount export needs finite {key}")
    blades = camera.get("aperture_blades", 0)
    if type(blades) is not int or blades < 0 or checked["aperture_radius_m"] < 0:
        raise ValueError("Invalid native pupil settings")
    checked["aperture_blades"] = blades
    root = str(Path(spectral_root))
    if root not in sys.path:
        sys.path.insert(0, root)
    from camera_designer.camera_preset import thin_lens_housing_preset
    from camera_designer.camera_frame import thin_lens_housing_frame
    from camera_designer.scene_builder import build_gpu_scene
    from camera_designer.studio_photo_geometry import CAMERA_GEOMETRY_VERSION
    mode = camera.get("optical_mode", "analytical")
    if mode == "compound-manifest-four-group":
        from dataclasses import replace
        from camera_software.camera_manifest import default_camera_manifest
        from camera_software.camera_preparation import apply_camera_manifest_to_lab_scene
        from camera_software.camera_body import camera_body_from_assembly, build_camera_body_mesh
        from camera_designer.camera_frame import sensor_camera_basis
        from camera_designer.camera_preset import GLASS_CATALOG
        from camera_designer.studio_compound_sensor import manifest_four_group_camera
        from thick_lens_focus_lab import SceneConfig, _scene_lenses, _build_lens_mesh

        zoom = float(camera["compound_zoom"])
        glass = camera["compound_glass"]
        manifest = default_camera_manifest()
        manifest["lens"].update(zoom=zoom, glass=glass,
                                default_ior=float(GLASS_CATALOG[glass].n_d))
        optical = manifest_four_group_camera([.450, .550, .650],
                                              float(camera["focus_distance_m"]),
                                              checked["aperture_radius_m"], zoom, glass)
        lab = SceneConfig()
        apply_camera_manifest_to_lab_scene(lab, manifest)
        lab.focus_distance_m = 1.0
        stack = _scene_lenses(lab)
        if len(stack) != 4:
            raise ValueError("The original four-group lens did not solve")
        shift = optical["front_x"] - min(lens.x_front for lens in stack)
        stack = [replace(lens, center_x=lens.center_x + shift, glass=glass) for lens in stack]
        mesh_surfaces = [x for lens in stack for x in (lens.x_front, lens.x_back)]
        sensor_surfaces = [float(optical["payload"][8 + 8 * i])
                           for i in range(int(optical["payload"][1]))
                           if abs(float(optical["payload"][8 + 8 * i]) - optical["stop_x"]) > 1e-5]
        if not np.allclose(mesh_surfaces, sensor_surfaces, rtol=0, atol=1e-6):
            raise ValueError("The visible lens surfaces differ from the ray camera")
        triangles, material_ids = [], []
        for lens in stack:
            _build_lens_mesh(lens, triangles, material_ids, 1, n_theta=32, n_radial=10)
        glass_count = len(triangles)
        mount_x = optical["front_x"] - .008
        clear_radius = max(lens.aperture_radius for lens in stack)
        body = camera_body_from_assembly(
            lens_mount_x=mount_x, sensor_x=optical["film_x"],
            mount_r_inner=clear_radius, mount_r_flange=clear_radius + .006,
            outer_r=max(clear_radius + .01, .05), sensor_r=.5 * .0336,
            has_mirror_box=False, has_focal_plane_shutter=False, n_theta=48)
        for mesh_vertices, mesh_triangles in build_camera_body_mesh(body).values():
            triangles.extend(mesh_vertices[mesh_triangles, :3])
        local = np.asarray(triangles, np.float64).reshape(-1, 3)
        eye, right, up, forward = sensor_camera_basis(checked["eye_m"], checked["target_m"])
        vertices = (eye + (optical["front_x"] - local[:, 0:1]) * forward
                    + local[:, 1:2] * right + local[:, 2:3] * up).astype(np.float32)
        source = "thick_lens_focus_lab._scene_lenses + _build_lens_mesh + camera_body"
        checked.update(optical_mode=mode, compound_zoom=zoom, compound_glass=glass,
                       focus_distance_m=float(camera["focus_distance_m"]))
    else:
        preset = thin_lens_housing_preset(checked)
        frame = thin_lens_housing_frame(preset, checked["eye_m"], checked["target_m"])
        scene = build_gpu_scene(preset, [], scene_object=None,
                                wavelengths_um=[.450, .550, .650], camera_frame=frame)
        vertices = np.asarray(scene[3], dtype=np.float32).reshape(-1, 3)
        glass_count = 0
        source = "thin_lens_housing_preset + thin_lens_housing_frame + build_gpu_scene"
    if not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("Native camera housing has no finite geometry")
    return {"schema": "native-camera-housing-mount.v1", "camera": checked,
            "geometry_version": CAMERA_GEOMETRY_VERSION,
            "geometry_sha256": hashlib.sha256(vertices.astype('<f4').tobytes()).hexdigest(),
            "triangle_count": len(vertices) // 3, "glass_triangle_count": glass_count,
            "housingVerticesM": vertices.tolist(), "source": source}
