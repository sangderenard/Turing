"""Package the original Marble Studio designer with its already-exported material and shader assets."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.compiler.site_bundle import publish_prebuilt_program_bundle


WEB = Path(__file__).resolve().parents[1] / "examples" / "meowdoku" / "web"
# The designer's authored modules, including transitive imports used by the local controls.
MODULES = """
case_motion.js case_vibration.js client_ray_controls.js client_ray_kernel.js client_ray_participation.js
client_ray_settings.js client_triangle_kernel.js compute.js compute_state.js dice_mesh.js emoji_tumble.js
gem_cutter.js gravity.js marble_autofocus.js marble_autosave.js marble_backdrop.js
marble_backdrop_fabric.js marble_backdrop_supports.js marble_bubbles.js marble_calibration.js
marble_calibration_map.js marble_camera_back.js marble_camera_binding.js marble_camera_movements.js
marble_camera_toolbox.js marble_camera_toolbox_mount.js marble_chase_camera.js marble_downloads.js
marble_drive_input.js marble_field_categories.js marble_film_response.js marble_film_science.js
marble_fixture_sizes.js marble_geometry_policy.js marble_glass_preview.js marble_imported_object.js
marble_kicker_guide.js marble_kicker_guide_controls.js marble_lens_controls.js
marble_light_ceiling_support.js marble_light_field.js marble_light_placement.js
marble_light_stand_settings.js marble_light_stands.js marble_light_strengths.js marble_light_tools.js
marble_lighting.js marble_lighting_profiles.js marble_lighting_rack_controls.js
marble_lighting_rack_override.js marble_lighting_racks.js marble_live.js marble_live_participation.js
marble_mass.js marble_materials.js marble_mesh.js marble_object.js marble_object_snapshot.js
marble_optical_authoring.js marble_optical_diagnostic.js marble_phong_capture.js marble_phong_id_pass.js
marble_phong_visibility.js marble_photo.js marble_photo_participation.js marble_preview_motion.js
marble_projection.js viewer_eye.js marble_rangefinder.js marble_rangefinder_panel.js marble_response_application.js marble_response_lineage.js
marble_roll.js marble_room.js marble_rotation.js marble_scene_materials.js marble_scene_responses.js
marble_secondary_field.js marble_shop_light_controls.js marble_shop_lights.js marble_sim_preview.js
marble_spot_sample.js marble_stage_programmer.js marble_studio.js marble_studio_dof.js
marble_studio_gobos.js marble_studio_grid.js marble_studio_lighting.js marble_studio_optical.js
marble_studio_phong.js marble_studio_scale.js marble_studio_scene.js marble_studio_subject_renderer.js
marble_studio_surfaces.js marble_studio_table.js marble_studio_transition.js marble_table_lights.js
marble_trigger_grid.js marble_wide_light_supports.js mobroad.js noise_filter.js npz.js particle_styles.js
qr_wall.js recording.js studio_bvh_compute.js studio_compiled_law_batch.js studio_lighting_fields.js
studio_scene_builder.js studio_slab_compute.js studio_triangle_compute.js tipjar.js world_curve.js
world_zoom.js access.js ascii-motion-pass.js colour_encoding.js living_map_walk_controls.js
living_map_world_physics.js loading_anim.js loading_panel.js marble_calibration_line_chart.js
marble_calibration_modes.js marble_calibration_per_light.js marble_camera_mount.js marble_frame_encoder.js
marble_imported_scene.js marble_laser_ribbons.js marble_line_chart_probes.js marble_material_labels.js
marble_optics_station.js marble_relief.js marble_scene_archive.js marble_sheet_thickness.js
marble_studio_checkpoint.js marble_studio_dynamic.js marble_studio_electrical.js marble_studio_inventory.js
marble_studio_native.js marble_studio_physics.js marble_studio_shadow.js marble_studio_uv_footprints.js
marble_studio_walk.js marble_table_setup_view.js marble_three_laser_preset.js marble_vision_probe_panel.js
marble_vision_probes.js mediabunny.js octet_codec.js studio_phong_draw.js studio_phong_gl.js
studio_phong_lights.js
""".split()
# Licence texts that must travel with a vendored module above (mediabunny.js), as web_export.py ships them.
NOTICES = ("MEDIABUNNY_LICENSE.txt",)
# Generated program bytes are read from the explicitly selected existing Meowdoku web export.
EXPORTED = """
assets.json turing-wasm-shell.js shaders/base_material.webgl.vert.glsl shaders/base_material.webgl.shadow.frag.glsl
client-ray-plain/studio_bvh_query.json client-ray-plain/studio_hit_tri_batch.json client-ray-plain/studio_hit_tri_batch.wasm
client-ray-plain/studio_hit_tri.json client-ray-plain/studio_hit_tri.wasm client-ray-plain/studio_hit_tri.wgsl
client-ray-plain/studio_slab_axis.json client-ray-plain/studio_slab_axis.wasm client-ray-plain/studio_slab_axis.wgsl
""".split()


def publish(web_export, destination):
    html = (WEB / "marble_studio.html").read_text(encoding="utf-8")
    for before, after in (
        ('<html lang="en">', '<html lang="en" data-meowdoku-static="studio">'),
        ('<script type="module" src="marble_jobs.js"></script>', ''),
        ('<script type="module" src="/site-nav.js" data-site-nav="allow"></script>', ''),
    ):
        if html.count(before) != 1:
            raise ValueError("Marble Studio entry changed; verify its public product boundary")
        html = html.replace(before, after)
    artifacts = {name: (WEB / name).read_bytes() for name in MODULES + list(NOTICES)}
    artifacts.update({name: (Path(web_export) / name).read_bytes() for name in EXPORTED})
    return publish_prebuilt_program_bundle(
        destination=destination, slug="marble-studio", title="Marble Studio", entrypoint="marble_studio.js",
        html=html, source_filename="marble_studio.js", source=artifacts["marble_studio.js"], artifacts=artifacts,
        page_contract={"schema": "meowdoku.page.v1", "presentation": {"title": "Marble Studio",
                       "summary": "Design a marble with the Studio's local shape and material controls.",
                       "poster": None, "surface": "webgl"},
                       "execution": {"standalone": "unknown", "network": "none", "compute": ["webgl2", "wasm"],
                                     "site_endpoints": []},
                       "access": {"required_capabilities": []}, "controls": {"local": None, "server": None}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web-export", type=Path, required=True, help="already-exported Meowdoku web directory")
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(publish(args.web_export, args.destination).directory)
