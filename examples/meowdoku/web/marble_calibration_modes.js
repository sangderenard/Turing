// Calibration modes panel (calibration round-up, 2026-12-02). One row per mode of Spectral's
// registry (camera_software/calibration_modes.py, surface "marble-studio"), served at
// /api/marble_photo/calibration_modes: the card(s) it needs, what it is for, the renderers it
// exposes, the gate a run must pass, and Run. Cards are added with the existing gobo controls;
// routines are the existing drivers, passed in by key. A mode whose routine is not wired says so.
export const CARD_ACTIONS = Object.freeze({
  'exposure': {button: 'studio-gobo-add-exposure', label: 'Add exposure target'},
  'eye-chart': {button: 'studio-gobo-add-eye-chart', label: 'Add eye chart'},
  'line-chart': {button: 'studio-gobo-add-line-chart', label: 'Add line chart'},
  'graph-paper': {button: 'studio-gobo-add-reference', label: 'Add graph paper'},
  'colour-chart-backdrop': {select: 'backdrop-material', value: 'calibration', label: 'Use colour-chart backdrop'},
});

export async function loadCalibrationModes(fetcher = fetch) {
  const response = await fetcher('/api/marble_photo/calibration_modes', {cache: 'no-store'});
  // A JSON null body is no manifest: read it as an empty object so the status or contract error shows.
  const value = (await response.json().catch(() => null)) ?? {};
  if (!response.ok) throw Error(value.error || `calibration modes HTTP ${response.status}`);
  if (value.schema !== 'studio-calibration-modes-v1' || !Array.isArray(value.modes)) throw Error('Unknown calibration modes contract');
  return value.modes;
}

function applyCard(doc, card) {
  const action = CARD_ACTIONS[card];
  if (!action) throw Error(`No Studio control places the ${card} card`);
  const element = doc.getElementById(action.button ?? action.select);
  if (!element) throw Error(`The ${action.label.toLowerCase()} control is missing`);
  if (action.button) element.click();
  else { element.value = action.value; element.dispatchEvent(new Event('change', {bubbles: true})); }
}

// routines: {[routineKey]: async (mode, report) => summaryText}. report(text) shows progress.
export function mountCalibrationModes(doc, container, modes, routines) {
  container.replaceChildren();
  const rows = [];
  for (const mode of modes) {
    const scene = mode.scene ?? {}, row = doc.createElement('section');
    row.className = 'calibration-mode wide'; row.dataset.mode = mode.calibration_mode;
    const title = doc.createElement('h3'); title.textContent = mode.display_name;
    const purpose = doc.createElement('p'); purpose.textContent = mode.description;
    const gate = doc.createElement('p');
    gate.textContent = `Gate: ${scene.acceptance_gate}. Renderers: ${(scene.renderers ?? []).join(', ')}.`;
    const actions = doc.createElement('div'); actions.className = 'calibration-mode-actions';
    for (const card of scene.cards ?? []) {
      const button = doc.createElement('button'); button.type = 'button';
      button.textContent = CARD_ACTIONS[card]?.label ?? `Card ${card}`;
      button.disabled = !CARD_ACTIONS[card];
      button.addEventListener('click', () => { try { applyCard(doc, card); } catch (error) { status.textContent = String(error.message || error); } });
      actions.append(button);
    }
    const run = doc.createElement('button'); run.type = 'button'; run.className = 'calibration-mode-run';
    const routine = routines[scene.routine];
    run.textContent = routine ? 'Run' : 'Run (not wired yet)'; run.disabled = !routine;
    const status = doc.createElement('output'); status.setAttribute('role', 'status');
    status.textContent = routine ? 'Not run in this session.' : `The ${scene.routine} routine has no Studio driver yet.`;
    run.addEventListener('click', async () => {
      for (const other of rows) other.run.disabled = true;
      status.textContent = 'Running…';
      try { status.textContent = await routine(mode, text => { status.textContent = text; }) ?? 'Done.'; }
      catch (error) { status.textContent = `Failed: ${error.message || error}`; console.error('[calibration mode]', mode.calibration_mode, error); }
      finally { for (const other of rows) other.run.disabled = !other.routine; }
    });
    actions.append(run);
    row.append(title, purpose, gate, actions, status);
    container.append(row);
    rows.push({run, routine});
  }
  return rows;
}
