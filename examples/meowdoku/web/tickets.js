const list = document.getElementById("list"), detail = document.getElementById("detail"), message = document.getElementById("message");
// selected: the ticket last asked for. rendered: the ticket whose detail is on screen now.
// showGeneration counts detail requests; only the latest one may render (see show()).
let selected = null, rendered = null, canEdit = false, showGeneration = 0;
// Mark the row whose detail is on screen, so sighted and screen-reader users can see which ticket the detail shows.
// It follows `rendered`, never `selected`: while B is still loading, the detail (and the mark) stay on A.
function markCurrent() { for (const row of list.querySelectorAll(".row")) { if (row.dataset.id === rendered) row.setAttribute("aria-current", "true"); else row.removeAttribute("aria-current"); } }
const el = (tag, text, className) => { const node = document.createElement(tag); node.textContent = text; if (className) node.className = className; return node; };
// Refresh or reselection can replace the form while its save is still pending.
// Keep the draft until POST succeeds, then keep the ticket locked through reload.
const pendingSaves = new Map();
// Keep unsaved edits across in-page refreshes and ticket switches.
const drafts = new Map();
let renderedForm;
function updateForm({ id, status, note, save, discard, warning }) {
  warning.textContent = drafts.get(id)?.failure || "";
  save.disabled = status.disabled = note.readOnly = !canEdit || pendingSaves.has(id);
  discard.hidden = !canEdit || !drafts.has(id);
}
const detailMessage = el("span", "");
detailMessage.setAttribute("role", "status");
const saveMessage = el("span", "");
saveMessage.setAttribute("role", "status");
message.after(detailMessage, saveMessage);
// A save can fail while the next detail is loading. Keep failures visible
// outside their own forms regardless of which response arrives first.
function updateSaveMessage() {
  const failures = [];
  for (const [id, draft] of drafts) {
    if (id !== rendered && draft.failure) failures.push(draft.failure);
  }
  saveMessage.textContent = failures.join(" ");
}
async function request(url, options) {
  const response = await fetch(url, { cache: "no-store", ...options });
  // A proxy error page (502/504 from Apache) or a login redirect is HTML, not JSON.
  // Report the HTTP status instead of the JSON parser's "Unexpected token <".
  let body = null; try { body = await response.json(); } catch { body = null; }
  if (!response.ok) throw new Error(body?.error || `HTTP ${response.status} ${response.statusText}`.trim());
  if (body === null) throw new Error(`HTTP ${response.status}: the server did not answer with JSON`);
  return body;
}
function setEditPermission(editable) {
  if (canEdit === editable) return;
  canEdit = editable;
  if (!canEdit) {
    drafts.clear();
    saveMessage.textContent = "";
    // Forget submitted values, but keep each ticket locked until its POST settles.
    for (const id of pendingSaves.keys()) pendingSaves.set(id, null);
  }
  // A failed detail reload must never leave controls from the previous permission.
  clearRenderedForm();
}
function clearRenderedForm() {
  if (renderedForm) {
    renderedForm = null;
    rendered = null;
    detail.replaceChildren();
    markCurrent();
  }
}
let loadGeneration = 0;
async function load() {
  // Refresh and post-save reloads can overlap. Only the latest may rebuild the list.
  const generation = ++loadGeneration;
  try {
    // A failed list must not hide a revocation, even when whoami arrives last.
    // Keep grants behind the successful paired refresh below.
    const identity = request("/api/whoami").then(who => {
      if (generation === loadGeneration && !who.edit) setEditPermission(false);
      return who;
    });
    const [who, result] = await Promise.all([identity, request("/api/tickets")]);
    if (generation !== loadGeneration) return;
    setEditPermission(!!who.edit);
    if (renderedForm) updateForm(renderedForm);
    list.replaceChildren();
    for (const ticket of result.tickets) {
      const row = el("button", "", "row");
      row.append(el("span", ticket.status.toUpperCase(), "ticket-status"), ` · ${ticket.id}\n${(ticket.note || "(no note)").slice(0, 85)}`);
      row.append(el("small", new Date(ticket.created * 1000).toLocaleString() + ` · ${ticket.peer}`));
      row.type = "button"; row.dataset.id = ticket.id;
      row.onclick = () => show(ticket.id); list.append(row);
    }
    // The rows were just rebuilt: put the mark back on the ticket still on screen (A),
    // even if another one (B) is pending; show() moves it when B's detail renders.
    markCurrent();
    if (!result.tickets.length) list.append(el("p", "No tickets yet."));
    message.textContent = `${result.tickets.length} tickets`;
    if (selected) await show(selected);
  } catch (error) { if (generation === loadGeneration) message.textContent = error.message; }
}
function ticketMeta(ticket) {
  return `${ticket.status} · ${new Date(ticket.created * 1000).toLocaleString()} · ${ticket.peer} · log sequence ${ticket.log_seq}`;
}
async function show(id) {
  const generation = ++showGeneration;
  detailMessage.textContent = `Loading ticket ${id}…`;
  try {
    selected = id; const { ticket } = await request(`/api/tickets?id=${encodeURIComponent(id)}`);
    // A later request was made while this one was in flight (A then B, A then B then A, or a Refresh):
    // drop this answer, so a late response cannot replace the detail or move the mark back.
    if (generation !== showGeneration) return;
    const heading = el("h2", `Ticket ${ticket.id}`), meta = el("p", ticketMeta(ticket));
    const logLink = el("a", "Open server log near this report"); logLink.href = `log.html?since=${Math.max(0, ticket.log_seq - 100)}`; logLink.style.color = "#9bd";
    const note = el("textarea", ticket.handling_note || ""); note.placeholder = "Investigation notes";
    const status = document.createElement("select"); for (const value of ["open", "investigating", "resolved"]) { const opt = el("option", value); opt.value = value; status.append(opt); } status.value = ticket.status;
    note.setAttribute("aria-label", "Investigation notes"); status.setAttribute("aria-label", "Ticket status");
    const save = el("button", "Save status and note"); save.type = "button";
    const discard = el("button", "Discard unsaved changes");
    discard.type = "button";
    const warning = el("div", "");
    warning.setAttribute("role", "status");
    discard.onclick = () => {
      if (renderedForm?.discard !== discard || discard.hidden) return;
      drafts.delete(id);
      status.value = ticket.status;
      note.value = ticket.handling_note || "";
      updateForm(renderedForm);
    };
    const draft = canEdit && (pendingSaves.get(id) || drafts.get(id));
    if (draft) { status.value = draft.status; note.value = draft.note; }
    // Only the current editable form may change the draft.
    function reviseDraft() {
      if (!canEdit || renderedForm?.note !== note || pendingSaves.has(id)) return;
      if (note.value === (ticket.handling_note || "") && status.value === ticket.status) {
        drafts.delete(id);
      } else {
        drafts.set(id, { note: note.value, status: status.value, failure: drafts.get(id)?.failure });
      }
      if (!drafts.has(id)) warning.textContent = "";
      discard.hidden = !drafts.has(id);
    }
    note.oninput = status.onchange = reviseDraft;
    // A disabled button alone does not say why; name the missing permission.
    if (!canEdit) { save.title = "Your account may read tickets but not change them (it lacks edit)."; }
    save.onclick = async () => {
      if (renderedForm?.save !== save || save.disabled || !canEdit || pendingSaves.has(id)) return;
      const payload = { id, status: status.value, note: note.value };
      drafts.delete(id);
      pendingSaves.set(id, payload);
      updateForm(renderedForm);
      try {
        await request("/api/tickets/status", { method: "POST", headers: { "Content-Type": "application/json", "X-Meowdoku-Ticket": "1" }, body: JSON.stringify(payload) });
        // A permission change forgot this payload. A form loaded during the
        // POST still has the old values. Require fresh detail before reuse.
        if (rendered === id && pendingSaves.get(id) !== payload) clearRenderedForm();
        // The list may have been rebuilt or another ticket selected during POST.
        if (pendingSaves.get(id) === payload) {
          for (const row of list.querySelectorAll(".row")) {
            if (row.dataset.id === id) row.querySelector(".ticket-status").textContent = payload.status.toUpperCase();
          }
        }
        // If reload fails, Discard and draft comparisons still need the saved values.
        // Reselection may have replaced the form while the POST was in flight.
        if (renderedForm?.id === id && pendingSaves.get(id) === payload) {
          renderedForm.ticket.handling_note = payload.note;
          renderedForm.ticket.status = payload.status;
          renderedForm.meta.textContent = ticketMeta(renderedForm.ticket);
        }
        // A detail request started before this save can still return the old values
        // if the list reload fails. Leave requests for other tickets alone.
        let invalidatedGeneration;
        if (selected === id) {
          invalidatedGeneration = ++showGeneration;
          detailMessage.textContent = "";
        }
        pendingSaves.set(id, null);
        message.textContent = "Saved";
        await load();
        // A failed list reload may leave another ticket on screen after we
        // canceled the return to this one. Never supersede a newer show().
        if (invalidatedGeneration === showGeneration && rendered !== id) await show(id);
      } catch (error) {
        const failure = `Could not save ticket ${id}. ${error.message}`;
        if (canEdit && pendingSaves.get(id) === payload) {
          drafts.set(id, { ...payload, failure });
          updateSaveMessage();
        } else {
          message.textContent = failure;
        }
      } finally {
        pendingSaves.delete(id);
        if (rendered === id) updateForm(renderedForm);
      }
    };
    const actions = el("div", "", "actions"); actions.id = "actions"; actions.append(status, save);
    if (!canEdit) actions.append(el("small", "Read only: your account may not change tickets.", "muted"));
    const r = ticket.report || {}, c = r.compute || {}, p = r.particles || {}, phone = r.phone || {}, d = c.diag || {};
    const facts = el("div", "", "facts");
    for (const [name, value] of [
      ["Report", r.note || "(no description)"], ["Game", `${r.game?.game || ticket.server_state?.game || "unknown"} · ${c.manifest || "no compute"}`],
      ["Compute", `${c.ready ? "ready" : "not ready"} · step ${d.step ?? c.steps ?? "?"} · ${c.rec?.n ?? p.n ?? "?"} ids`],
      ["Particles", `${p.live ?? "?"} live · ${p.nonfinite ?? "?"} nonfinite · ${p.sample?.length ?? 0} sampled`],
      ["Phone", `${phone.state || "unknown"} · ${phone.rawLast?.source || "no sensor event"}`],
      ["Law gravity", JSON.stringify(c.gravity ?? (c.lawInputs ? [c.lawInputs.grav_x, c.lawInputs.grav_y, c.lawInputs.grav_z] : null))],
      ["Energy / speed", `${d.ke ?? "?"} / ${d.vmax2 == null ? "?" : Math.sqrt(d.vmax2).toFixed(3)}`],
      ["Logs", `${r.local_log?.length ?? 0} client · ${ticket.server_log?.length ?? 0} server · seq ${ticket.log_seq}`],
    ]) { const box = el("div", ""); box.append(el("strong", name), el("span", value)); facts.append(box); }
    const raw = el("pre", JSON.stringify({ report: ticket.report, server_state: ticket.server_state, server_log: ticket.server_log }, null, 2));
    const rawDetails = document.createElement("details"); rawDetails.append(el("summary", "Full state and logs"), raw);
    detail.replaceChildren(heading, meta, facts, logLink, actions, note, discard, warning, rawDetails);
    renderedForm = { id, ticket, meta, status, note, save, discard, warning };
    updateForm(renderedForm);
    rendered = id; markCurrent(); updateSaveMessage();
    detailMessage.textContent = "";
    // On failure the detail and the mark stay on the ticket already on screen; only the latest request reports.
  } catch (error) { if (generation === showGeneration) detailMessage.textContent = `Could not load ticket ${id}. ${error.message}`; }
}
document.getElementById("refresh").onclick = load;
load();
