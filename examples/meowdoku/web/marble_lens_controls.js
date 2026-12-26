import {cameraMovements} from './marble_camera_movements.js';
import {CAMERA_BACK_PRESETS, cameraBack, cameraWithBack, sensorGate, focusRange, REFERENCE_GATE_HEIGHT_M} from "./marble_camera_back.js";
import {gateFields} from "./marble_projection.js";
// The exact four-group mode uses Spectral's solved conic prescription.
export const FOCUS_MIN_M = .001;
export const FOCUS_MAX_M = 10;
export const SENSOR_HEIGHT_M = .024;
export const FOCAL_MAX_M = .5;
export const PUPIL_RADIUS_MAX_M = .03125;
export const SELECTION_SCHEMA = "studio-analytical-lens-selection-v1";
const finite = (x, lo, hi, name) => {
  if (typeof x !== "number" || !Number.isFinite(x) || x < lo || x > hi)
    throw new RangeError(`${name} must be between ${lo} and ${hi}.`);
  return x;
};
export const focalFromFov = degrees => SENSOR_HEIGHT_M / (2 * Math.tan(degrees * Math.PI / 360));
export const fovFromFocal = metres => (2 * Math.atan(SENSOR_HEIGHT_M / (2 * metres))) * (180 / Math.PI);
// The analytical camera is the rectilinear family. Its horizontal, vertical and diagonal
// fields are three numbers; fov_degrees on the request is the vertical one.
export function rectilinearFieldText(camera, aspect = 1) {
  const gate = sensorGate(camera.camera_back ?? null, aspect);
  const fields = gateFields("rectilinear", gate.width_m, gate.height_m, gate.height_m / (2 * Math.tan(camera.fov_degrees * Math.PI / 360)));
  return `Rectilinear field ${fields.horizontal_degrees.toFixed(2)}° horizontal, ${fields.vertical_degrees.toFixed(2)}° vertical, ${fields.diagonal_degrees.toFixed(2)}° diagonal`;
}
// The selected projection family's three fields at the lens-to-film distance, with its image circle.
export function projectionFieldText(camera, aspect = 1) {
  const projection = camera.lens_projection ?? "rectilinear";
  if (projection === "rectilinear") return rectilinearFieldText(camera, aspect);
  const gate = sensorGate(camera.camera_back ?? null, aspect);
  const fields = gateFields(projection, gate.width_m, gate.height_m, camera.image_distance_m);
  const shown = d => d == null ? "beyond the image circle" : `${d.toFixed(2)}°`;
  return `${projection[0].toUpperCase()}${projection.slice(1)} field ${shown(fields.horizontal_degrees)} horizontal, ` +
    `${shown(fields.vertical_degrees)} vertical, ${shown(fields.diagonal_degrees)} diagonal` +
    (fields.image_circle_radius_m ? ` (image circle ${(fields.image_circle_radius_m * 2000).toFixed(2)} mm across; film outside it stays dark)` : "");
}
// The focus number field steps by one hundredth of its decade, so close focus
// moves in 0.01 mm and 10 m focus in 10 mm. Typed values are not rounded to it.
export const focusStepMm = mm => !(mm >= 10) ? .01 : mm < 100 ? .1 : mm < 1000 ? 1 : 10;

// This compares the selected focal plane with the camera's aim point, not a
// measured surface or the apparent image of an object behind refracting glass.
export function cameraFocusDiagnostic(camera) {
  if (!camera?.eye_m?.every(Number.isFinite) || !camera?.target_m?.every(Number.isFinite)) return null;
  const distanceM = Math.hypot(...camera.eye_m.map((v,i)=>v-camera.target_m[i]));
  const focusM = camera.focus_distance_m, pupilM = camera.aperture_radius_m;
  if (!(distanceM > 0 && focusM > 0 && Number.isFinite(focusM))) return null;
  const mismatch = Math.abs(focusM-distanceM) / distanceM;
  const blurFraction = pupilM * Math.abs(1-distanceM/focusM) /
    (distanceM * Math.tan(camera.fov_degrees*Math.PI/360));
  return {distanceM, focusM, mismatch, blurFraction:Number.isFinite(blurFraction)?blurFraction:null,
    warning:mismatch > .25 && pupilM > 0};
}

export function cameraWithLens(camera, settings, profiles = [], aspect = 1) {
  const back = settings?.back ?? null;
  const extension = finite((settings?.extensionMm ?? 0) / 1000, 0, Infinity, "Lens extension (m)");
  const projection = settings?.projection ?? "rectilinear";
  // Both are always stated: a live update changes only the fields it names, so a zero
  // extension or a return to rectilinear must be sent, not left out.
  const withExtension = c => ({...c, lens_extension_m: extension, lens_projection: projection});
  if (!settings || settings.key === "unchanged") return cameraWithBack(withExtension({...camera, lens_selection: null}), back, aspect);
  const contract = settings.key === "custom" ? null : profiles.find(p => p.key === settings.key);
  if (settings.key !== "custom" && !contract) throw new Error("Lens collection unavailable; reload it or choose Custom analytical.");
  const f = finite(settings.focalMm / 1000, focalFromFov(100), FOCAL_MAX_M, "Focal length (m)");
  const n = finite(settings.fNumber, 1, 64, "F-number");
  const focus = finite(settings.focusMm / 1000, FOCUS_MIN_M, FOCUS_MAX_M, "Axial focus (m)");
  if (contract) {
    const c = contract.controls;
    finite(f, c.focal_length.minimum, c.focal_length.maximum, "Profile focal length (m)");
    // The profile's own focusing travel ends at its minimum focus; an extension moves the whole range closer.
    const range = focusRange(f, extension, c.focus_distance.minimum ?? null);
    if (c.focus_distance.minimum != null || extension > 0)
      finite(focus, range.nearest_m, Math.min(FOCUS_MAX_M, range.farthest_m), extension > 0 ? "Focus with this extension (m)" : "Profile focus (m)");
    finite(n, c.aperture.minimum, c.aperture.maximum ?? 64, "Profile f-number");
  }
  const radius = f / (2 * n);
  finite(radius, .00001, PUPIL_RADIUS_MAX_M, "Pupil radius (m); increase f-number to reduce opening");
  return cameraWithBack(withExtension({...camera, fov_degrees: fovFromFocal(f), aperture_radius_m: radius,
    focus_distance_m: focus,
    lens_selection: {schema: SELECTION_SCHEMA, key: contract?.key ?? null,
      source_sha256: contract?.source_sha256 ?? null, focal_length_m: f,
      f_number: n, sensor_height_m: SENSOR_HEIGHT_M}}), back, aspect);
}
// The lens-to-film distance and its consequences, in words, for the lens status line.
export function conjugateText(camera) {
  if (!(camera?.image_distance_m > 0)) return "";
  const stops = Math.log2((camera.image_distance_m / camera.focal_length_m) ** 2);
  return `Lens ${(camera.image_distance_m * 1000).toFixed(2)} mm from the film (magnification ${camera.lens_magnification.toFixed(3)}×${camera.lens_extension_m ? `, ${(camera.lens_extension_m * 1000).toFixed(1)} mm extension` : ""}); ` +
    `working aperture f/${camera.working_f_number.toFixed(2)}, ${stops.toFixed(2)} stops less light on the film than at infinity focus. `;
}

export function createStudioLensControls(doc, {fetcher = (...args) => fetch(...args)} = {}) {
  const $ = id => doc.getElementById(id), panel = $("photo-lens-controls");
  if (!panel) return {applyCamera: camera => camera, fov: value => value, minimumFocus:()=>FOCUS_MIN_M, projection:()=>"rectilinear",
    focalLength: value => SENSOR_HEIGHT_M / (2 * Math.tan(value * Math.PI / 360)), focusAt:()=>{}, ready: Promise.resolve()};
  const select = $("photo-lens"), status = $("photo-lens-status");
  const opticalSelect = $("photo-optical-mode");
  const compoundGlass = $("photo-compound-glass");
  const focus = $("photo-focus-mm"), focal = $("photo-focal-mm"), aperture = $("photo-f-number");
  const focusSlider = $("photo-focus-slider"), focalSlider = $("photo-focal-slider"), apertureSlider = $("photo-aperture-slider");
  const backMm = metres => Number((metres*1000).toFixed(3));
  const backSelect=$("photo-camera-back"), backWidth=$("photo-back-width-mm"), backHeight=$("photo-back-height-mm");
  if(backSelect)for(const p of CAMERA_BACK_PRESETS){const option=doc.createElement("option");option.value=p.key;
    option.textContent=`${p.label} (${backMm(p.width_m)} × ${backMm(p.height_m)} mm)`;backSelect.append(option);}
  const selectedBack=()=>cameraBack(backSelect?.value??"reference",+backWidth?.value,+backHeight?.value);
  let profiles = [], failure = "", lastFocal = null, lastGateHeight = null;
  const extensionMm = () => +($("photo-extension-mm")?.value || 0);
  const projectionChoice = () => $("photo-lens-projection")?.value ?? "rectilinear";
  const settings = () => ({key: select.value, focusMm: +focus.value, focalMm: +focal.value, fNumber: +aperture.value, back:selectedBack(), extensionMm: extensionMm(), projection: projectionChoice()});
  const compound = () => opticalSelect?.value?.startsWith("compound-") ?? false;
  const manifestCompound = () => opticalSelect?.value === "compound-manifest-four-group";
  // A family other than rectilinear focuses on a sphere about the pupil and takes no tilt.
  const projected = () => !compound() && projectionChoice() !== "rectilinear";
  // Nearest focus of the selected lens: its own focusing travel, moved closer by any extension.
  // A thin lens focuses nothing nearer than its focal length, so a custom lens stops just beyond f.
  const minimumFocus = () => {
    if (compound()) return .1;
    if (select.value === "unchanged") return FOCUS_MIN_M;
    const f = +focal.value / 1000, profile = profiles.find(p=>p.key===select.value)?.controls.focus_distance.minimum ?? null;
    if (!(f > 0)) return FOCUS_MIN_M;
    const range = focusRange(f, Math.max(0, extensionMm() / 1000 || 0), profile);
    return Math.max(FOCUS_MIN_M, range.nearest_reachable ? range.nearest_m : range.nearest_m * (1 + 1e-9));
  };
  const applyCamera = (camera, aspect=1) => {
    const selected = compound() ? {...camera, lens_selection:null, camera_back:null,
      back_reference_fov_degrees:null} : cameraWithLens(camera, settings(), profiles, aspect);
    if (compound()) {
      const f = manifestCompound() ? finite(+focal.value / 1000, .0825, .11, "Original four-group nominal focal length") :
        finite(+focal.value / 1000, .035, .085, "Scaled four-group effective focal length");
      const n = finite(+aperture.value, 4.01, 64, "Four-group f-number");
      selected.lens_selection = null;
      selected.optical_mode = opticalSelect.value;
      selected.compound_focal_length_m = f;
      if(manifestCompound()){
        selected.compound_zoom = (f*1000-55)/55;
        selected.compound_glass = compoundGlass?.value??"BK7";
      } else { delete selected.compound_zoom; delete selected.compound_glass; }
      selected.focus_distance_m = finite(+focus.value / 1000, .1, FOCUS_MAX_M, "Compound axial focus");
      selected.aperture_radius_m = f / (2*n);
      selected.fov_degrees = 2*Math.atan(.0336/(2*f))*180/Math.PI;
    } else { selected.optical_mode = "analytical"; delete selected.compound_focal_length_m;
      delete selected.compound_zoom; delete selected.compound_glass; }
    const result = cameraMovements(selected, {shift:['x','y'].map(a=>Number($(`photo-shift-${a}`)?.value??0)),
      tiltDegrees:compound()||projected()?[0,0]:['x','y'].map(a=>Number($(`photo-tilt-${a}`)?.value??0))}), diagnostic = $("photo-focus-diagnostic");
    const d = cameraFocusDiagnostic(result);
    if (diagnostic && d) {
      const text = `Camera target ${(d.distanceM*1000).toFixed(2)} mm away; axial focus ${(d.focusM*1000).toFixed(2)} mm. ` +
        (d.warning ? (compound() ? "Focus differs substantially from the camera target. " : "Focus differs substantially from the camera target. A source lens may not focus this close: use Custom analytical explicitly for a mathematical close-up. ") : "") +
        "Target distance is not a surface measurement or a refractive autofocus result. Glass interiors may need a different focus.";
      if (diagnostic.textContent !== text) diagnostic.textContent = text;
      if (diagnostic.dataset.warning !== String(d.warning)) diagnostic.dataset.warning = String(d.warning);
      if (panel.dataset.focusWarning !== String(d.warning)) panel.dataset.focusWarning = String(d.warning);
    }
    return result;
  };
  const sync = () => {
    const thick = compound(), off = select.value === "unchanged" && !thick, contract = profiles.find(p => p.key === select.value);
    for(const id of ["photo-analytical-lens-label","photo-back-label","photo-back-width-label",
      "photo-back-height-label","photo-back-status","photo-lens-inventory"]){const el=$(id);if(el)el.hidden=thick;}
    const glassLabel=$("photo-compound-glass-label");if(glassLabel)glassLabel.hidden=!manifestCompound();
    const opticalInfo=$("photo-optical-control-info");if(opticalInfo)opticalInfo.textContent=thick?
      (manifestCompound()?"Original Spectral camera manifest: zoom solves the four group positions and curvatures; glass changes the physical refractive material; focus moves the film; aperture changes the internal stop. The Studio film is a 33.6 mm center crop of the original 56 mm camera back.":
      "Legacy scaled four-group conics: effective focal length scales every surface and gap; focus moves the film; aperture changes the internal stop."):
      "Analytical profiles change the ray-camera approximation; their source prescriptions are not traversed.";
    const focusTarget=$("photo-focus-target");if(focusTarget)focusTarget.textContent=thick?"Focus camera target with physical lens":"Focus camera target (Custom analytical)";
    const transport=$("photo-transport");if(transport){if(thick)transport.value="fixed:3";transport.disabled=thick;}
    const estimator = $("photo-camera-estimator");
    if (estimator) {
      if (thick) estimator.value = "gpu-caustic";
      estimator.disabled = thick;
      estimator.title = thick ? "The compound lens uses the Studio GPU photo path." : "";
    }
    if(backSelect)backSelect.disabled=thick;
    for(const id of ['photo-tilt-x','photo-tilt-y']){const control=$(id);if(control)control.disabled=thick||projected();}
    const projectionControl=$("photo-lens-projection");if(projectionControl)projectionControl.disabled=thick;
    const fMin = contract?.controls.focal_length.minimum * 1000 || focalFromFov(100) * 1000;
    const fMax = contract?.controls.focal_length.maximum * 1000 || FOCAL_MAX_M * 1000;
    const focusMin = thick ? 100 : minimumFocus() * 1000;
    const nMin = thick ? 4.01 : Math.max(contract?.controls.aperture.minimum || 1, +focal.value / (2 * PUPIL_RADIUS_MAX_M * 1000));
    select.disabled = thick;
    for (const el of [focus, focal, aperture, focusSlider, focalSlider, apertureSlider]) el.disabled = off;
    focal.disabled = focalSlider.disabled = off || (!thick && fMin === fMax);
    const nMax = thick ? 64 : contract?.controls.aperture.maximum ?? 64;
    aperture.disabled = apertureSlider.disabled = off || nMin === nMax;
    aperture.max = String(nMax); apertureSlider.max = String(Math.log2(nMax));
    focal.min = focalSlider.min = String(thick ? manifestCompound()?82.5:35 : fMin);
    focal.max = focalSlider.max = String(thick ? manifestCompound()?110:85 : fMax);
    focus.min = String(focusMin); focusSlider.min = String(Math.log10(focusMin));
    focus.step = String(focusStepMm(+focus.value));
    const advancedState = $("photo-lens-advanced-state");
    if (advancedState) {
      const moved = (ids, unit) => {const v = ids.map(id => Number($(id)?.value ?? 0));
        return v.some(x => x !== 0) ? v.map(x => `${x}${unit}`).join(" × ") : null;};
      const shift = moved(["photo-shift-x", "photo-shift-y"], ""), tilt = thick || projected() ? null : moved(["photo-tilt-x", "photo-tilt-y"], "°");
      const extended = !thick && extensionMm() > 0 ? `${extensionMm()} mm extension` : null;
      const family = !thick && projected() ? `${projectionChoice()} projection` : null;
      const text = [thick ? "thick lens" : "thin lens", family, extended, shift ? `shift ${shift}` : null, tilt ? `tilt ${tilt}` : null,
        shift || tilt ? null : "no shift or tilt"].filter(Boolean).join(", ");
      if (advancedState.textContent !== text) advancedState.textContent = text;
    }
    aperture.min = String(nMin); apertureSlider.min = String(Math.log2(nMin));
    focusSlider.value = String(Math.log10(+focus.value)); focalSlider.value = focal.value;
    apertureSlider.value = String(Math.log2(+aperture.value));
    try {
      const result = applyCamera({focus_distance_m: .11, fov_degrees: 18});
      // Framing needs the lens at infinity focus; the field at the current focus is narrower.
      lastFocal = off ? null : result.focal_length_m;
      lastGateHeight = result.sensor_gate?.height_m ?? null;
      if(backSelect){
        backWidth.disabled=backHeight.disabled=backSelect.value!=="custom";
        const back=result.camera_back, gate=sensorGate(back);
        if(back && back.key!=="custom"){backWidth.value=String(backMm(back.width_m));backHeight.value=String(backMm(back.height_m));}
        $("photo-back-status").textContent=back ?
          `${(back.width_m*1000).toFixed(2)} × ${(back.height_m*1000).toFixed(2)} mm back. Square output uses a centered ${(gate.width_m*1000).toFixed(2)} × ${(gate.height_m*1000).toFixed(2)} mm crop; other output aspects crop to fit without stretching. Pixel sizes, oversampling and tiling are independent.` :
          "Original 24 mm reference height; width follows output aspect. Pixel sizes and render quality are unchanged.";
      }
      status.textContent = thick ? `Exact spectral conic traversal through the ${manifestCompound()?"original manifest":"scaled legacy"} four-group lens at nominal ${(+focal.value).toFixed(1)} mm. ${manifestCompound()?`Glass: ${compoundGlass?.value??"BK7"}. `:""}Physical film plane focuses at ${(+focus.value).toFixed(1)} mm each frame; internal stop radius ${(result.aperture_radius_m*1000).toFixed(2)} mm (f/${(+aperture.value).toFixed(2)}). RGB camera rays carry per-band refraction and Fresnel transmission. The analytical camera housing is excluded from this photo because its front pupil would block the physical lens.` : off ? (result.camera_back ? "Original lens focus and pupil; framing uses the selected back. Choose Custom analytical or a source profile to change lens settings." : "Original framing, focus and pupil; field and film light follow its focus as on any tripod camera. Choose Custom analytical or a source profile to enable controls.") :
        `${contract ? "Authored profile approximation" : "Custom analytical camera"}: ${(+focal.value).toFixed(2)} mm, f/${(+aperture.value).toFixed(2)}, axial focus ${(+focus.value).toFixed(2)} mm. ${projectionFieldText(result)} for square output; entrance-pupil radius ${(result.aperture_radius_m * 1000).toFixed(2)} mm. ` +
        conjugateText(result) + `Nearest focus ${focusMin.toFixed(2)} mm${contract?.controls.focus_distance.minimum != null ? " (source minimum, its distance datum unspecified" + (extensionMm() > 0 ? ", moved by the extension)" : ")") : extensionMm() > 0 ? " with this extension" : ", just beyond the focal length"}. ` +
        (result.camera_back ? "Selected physical back is center-cropped to the output aspect. " : "24 mm reference sensor height; width follows image aspect. ") + "No calibrated distortion, vignetting or lens spectral transmission is applied. " +
        (contract && nMin > contract.controls.aperture.minimum ? `The source opens to f/${contract.controls.aperture.minimum}; this renderer's 31.25 mm pupil-radius limit requires f/${nMin.toFixed(2)} or higher. ` : "") +
        (contract?.source_profile?.specs_only ? "Specs-only mirror lens: minimum focus is unknown; central obstruction and annular bokeh are not modeled. " : "") +
        "10 m focus and f/64 are application travel limits; a source fixed aperture remains fixed.";
      status.dataset.valid = "true";
    } catch (error) { status.textContent = error.message; status.dataset.valid = "false"; }
    if (failure) status.textContent += " " + failure;
    doc.dispatchEvent?.(new (doc.defaultView?.Event ?? Event)("studio-lens-change"));
  };
  for(const id of ['photo-shift-x','photo-shift-y','photo-tilt-x','photo-tilt-y','photo-extension-mm'])$(id)?.addEventListener('input',sync);
  $("photo-lens-projection")?.addEventListener('change',sync);
  opticalSelect?.addEventListener('change', () => {if(compound()){
    select.value="unchanged";if(backSelect)backSelect.value="reference";
    focal.value=manifestCompound()?"82.5":"49.3781064";aperture.value="4.94";focus.value=String(Math.max(230,+focus.value||0));
  }sync();});
  compoundGlass?.addEventListener('change',sync);
  for(const el of [backSelect,backWidth,backHeight])el?.addEventListener(el===backSelect?"change":"input",sync);
  select.addEventListener("change", () => {
    const c = profiles.find(p => p.key === select.value);
    if (c) {
      focal.value = String(c.controls.focal_length.default * 1000);
      // A newly mounted lens cannot be set nearer than it focuses: its own minimum, or beyond its focal length.
      focus.value = String(Math.max(+focus.value, minimumFocus() * 1000));
      aperture.value = String(Math.min(c.controls.aperture.maximum ?? 64, Math.max(+aperture.value, c.controls.aperture.minimum, +focal.value / (2 * PUPIL_RADIUS_MAX_M * 1000))));
    }
    sync();
  });
  for (const input of [focus, focal, aperture]) input.addEventListener("input", sync);
  focusSlider.addEventListener("input", () => {focus.value = String(10 ** +focusSlider.value); sync();});
  focalSlider.addEventListener("input", () => {focal.value = focalSlider.value; aperture.value = String(Math.max(+aperture.value, +focal.value / (2 * PUPIL_RADIUS_MAX_M * 1000))); sync();});
  apertureSlider.addEventListener("input", () => {aperture.value = String(2 ** +apertureSlider.value); sync();});
  $("photo-frame-focus")?.addEventListener("click", () => $("frame-marble")?.click());
  sync();
  const ready = (async () => {
    if (doc.documentElement?.dataset?.meowdokuStatic === "studio") return;
    try {
      const response = await fetcher("/api/marble_photo/lenses");
      let catalog;
      try { catalog = await response.json(); } catch { if (response.ok) throw new Error("Lens collection answer was not JSON."); catalog = {}; }
      if (!response.ok) throw new Error(catalog?.error || `Lens collection HTTP ${response.status}.`);
      if (!catalog || typeof catalog !== "object" || catalog.schema !== "studio-lens-catalog-v1") throw new Error(catalog?.error || "Lens collection could not load.");
      profiles = catalog.profiles;
      for (const p of profiles) { const option = doc.createElement("option"); option.value = p.key; option.textContent = `${p.key} (authored approximation)`; select.append(option); }
      for (const p of catalog.references ?? []) {const option = doc.createElement("option"); option.disabled = true; option.value = p.key; option.textContent = `${p.key.split(":").at(-1)} (reference only)`; select.append(option);}
      $("photo-lens-inventory").textContent = `${profiles.length} source profiles available; ${(catalog.references ?? []).length} compound reference states await their shader adapter and calibration. The original compound prescriptions remain untouched.`;
    } catch (error) { failure = `${error.message} Custom analytical controls remain available.`; }
    sync();
  })();
  // An incomplete number edit must not stop the animation loop. Exposures and
  // live camera writes still fail explicitly through applyCamera.
  // fov(value) and focalLength(value): the lens at infinity focus, for framing. In original-camera
  // mode the Studio's own field defines the lens on the 24 mm reference height.
  const studioFocal = value => REFERENCE_GATE_HEIGHT_M / (2 * Math.tan(value * Math.PI / 360));
  const focalLength = value => lastFocal ?? studioFocal(value);
  return {applyCamera, ready, minimumFocus, focalLength,
    // The projection family the analytical camera draws with; a traced compound lens forms its own.
    projection: () => compound() ? "rectilinear" : projectionChoice(),
    fov: value => 2 * Math.atan((lastGateHeight ?? REFERENCE_GATE_HEIGHT_M) / (2 * focalLength(value))) * 180 / Math.PI,
    focusAt(distanceM, {camera, custom = false} = {}) {
      if (compound()) {
        finite(distanceM, .1, FOCUS_MAX_M, "Compound axial focus (m)");
        focus.value=String(distanceM*1000);sync();return;
      }
      if (custom) {
        finite(distanceM, FOCUS_MIN_M, FOCUS_MAX_M, "Axial focus (m)");
        if (!camera) throw new Error("The actual camera is required to preserve framing and pupil.");
        const f = camera.focal_length_m ?? camera.lens_selection?.focal_length_m ?? focalFromFov(camera.back_reference_fov_degrees ?? camera.fov_degrees), n = f/(2*camera.aperture_radius_m);
        const next = {key:"custom",focusMm:distanceM*1000,focalMm:f*1000,fNumber:n,back:selectedBack(),extensionMm:extensionMm()};
        cameraWithLens(camera,next,profiles); // Validate before changing any UI state.
        select.value="custom";focal.value=String(next.focalMm);aperture.value=String(n);
        focus.value=String(next.focusMm);sync();return;
      }
      finite(distanceM, minimumFocus(), FOCUS_MAX_M, "Axial focus (m)");
      if(select.value!=="unchanged"){
        cameraWithLens({}, {...settings(),focusMm:distanceM*1000}, profiles);
        focus.value=String(distanceM*1000);sync();
      }
    }};
}
