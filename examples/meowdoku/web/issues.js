const byId = id => document.getElementById(id);
const el = (tag, text) => Object.assign(document.createElement(tag), { textContent: text });
let selected = null, nextOffset = null, listGeneration = 0, detailGeneration = 0;
// A lost reply can still mean the ticket was created. Keep each retry key until confirmation.
const pendingSubmissions = new Map();
let sending = false, submissionGeneration = 0;
const params = new URLSearchParams(location.search);
const source = params.get("source");
const sourcePath = source && source.startsWith("/") && !/[?#\r\n]/.test(source) ? source.slice(0, 2000) : location.pathname;
const attachPath = byId("attach-path");
if (attachPath) attachPath.textContent = sourcePath;
const userAgent = navigator.userAgent;
const attachUA = byId("attach-ua");
if (attachUA) attachUA.textContent = userAgent;

async function request(path, body, readRetry = "Refresh and try again.") {
  const response = await fetch(path, { credentials: "same-origin", cache: "no-store",
    ...(body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json", "X-Meowdoku-Issue": "1" }, body: JSON.stringify(body) }) });
  // A proxy or gateway error (502/504) answers with an HTML page: report its HTTP status, not a JSON SyntaxError.
  let result;
  try { result = await response.json(); }
  catch {
    if (response.ok) {
      if (body === undefined) {
        const message = "The server sent an unreadable answer";
        throw new Error(readRetry ? `${message}. ${readRetry}` : message);
      }
      if (path === "/api/issues") throw new Error("Could not read the submission result");
      throw new Error("Could not read the save result");
    }
    result = {};
  }
  if (!response.ok) {
    if (response.status === 401) showSignIn();
    const message = result?.error;
    throw new Error(typeof message === "string" && message.trim() ? message : `HTTP ${response.status}`);
  }
  return result;
}
function status(message) { byId("message").textContent = message; }
function hasReportDraft() { return byId("title").value !== "" || byId("description").value !== ""; }
function openForm() {
  byId("create-panel").hidden = false;
  byId("new-ticket").textContent = "Report issue";
  syncLeaveWarning();
  // While sending, Title is disabled and Send ticket remains focusable.
  byId(sending ? "send" : "title").focus();
}

const validPeople = people => Array.isArray(people) &&
  people.every(person => Number.isSafeInteger(person?.id) && person.id > 0 &&
    typeof person.username === "string" && person.username.trim()) &&
  new Set(people.map(person => person.id)).size === people.length;

const statuses = ["open", "investigating", "resolved"];
const displayStatus = value => statuses.includes(value) ? value : "status unavailable";
const listedRows = new Map();

async function load(append = false) {
  const generation = ++listGeneration;
  const more = byId("more");
  // Native disabled can drop keyboard focus while the page loads.
  more.setAttribute("aria-disabled", "true");
  try {
    const offset = append ? nextOffset ?? 0 : 0;
    const query = new URLSearchParams({ scope: byId("scope").value, status: byId("filter").value, offset: String(offset) });
    const result = await request(`/api/issues?${query}`, undefined,
      append ? "Select Load more to try again." : undefined);
    if (generation !== listGeneration) return;
    if (!Array.isArray(result?.tickets) ||
        result.tickets.some(ticket => typeof ticket?.id !== "string" || !/^[a-f0-9]{32}$/.test(ticket.id)) ||
        (result.next_offset !== null &&
        (!Number.isSafeInteger(result.next_offset) || result.next_offset <= offset))) {
      throw new Error(append ? "Incomplete ticket page. Try Load more again." : "Incomplete ticket page. Try Refresh again.");
    }
    // Stage the whole page so a failed render leaves the retry offset and rows together.
    const rows = new Map();
    for (const ticket of result.tickets) {
      const title = typeof ticket.title === "string" && ticket.title.trim() ? ticket.title : `Ticket ${ticket.id}`;
      const state = displayStatus(ticket.status);
      const updated = Number.isFinite(ticket.updated_at) ? new Date(ticket.updated_at * 1000) : null;
      const when = Number.isFinite(updated?.getTime()) ? updated.toLocaleString() : "update time unavailable";
      const row = el("button", title); row.type = "button"; row.className = "row";
      const team = validPeople(ticket.assignees)
        ? ticket.assignees.map(person => person.username).join(", ") || "unassigned"
        : "team unavailable";
      if (!title.includes(ticket.id)) row.append(el("small", `Ticket ${ticket.id}`));
      row.append(el("small", `${state} · ${team} · ${when}`));
      row.onclick = () => {
        if (activeEditor?.saving()) {
          status("Wait for the ticket save to finish before switching tickets.");
          return;
        }
        // Cancel older reads without disabling the visible form's save handlers.
        activeEditor?.beginSwitch();
        // Even a clean editor can acquire a draft while a redundant read is pending.
        if (selected === ticket.id && activeEditor?.id === ticket.id) {
          status("This ticket is already open. Use Refresh to check for updates or Open latest ticket to compare in a new tab.");
          return;
        }
        return show(ticket.id, null, null, { switching: !!activeEditor });
      };
      rows.set(ticket.id, row);
    }
    byId("all-option").hidden = result.can_review_all !== true;
    byId("assigned-option").hidden = result.can_view_assigned !== true;
    let focusedId;
    if (!append) {
      // A visitor may have tabbed into the old list while Refresh was pending.
      for (const [id, button] of listedRows) {
        if (button === document.activeElement) { focusedId = id; break; }
      }
      listedRows.clear();
      byId("list").replaceChildren();
    }
    // Inserts ahead of an offset can repeat a ticket on the next page.
    const previousCount = listedRows.size;
    let firstAdded;
    for (const [id, row] of rows) {
      const previous = listedRows.get(id);
      if (previous) {
        // Keep the button focused if the visitor moved to it during the request.
        previous.replaceChildren(...row.childNodes);
        previous.onclick = row.onclick;
        continue;
      }
      byId("list").append(row);
      firstAdded ??= row;
      listedRows.set(id, row);
    }
    nextOffset = result.next_offset;
    if (focusedId) {
      (listedRows.get(focusedId) ?? firstAdded ?? byId("filter")).focus();
    } else if (document.activeElement === more) {
      if (append && firstAdded) firstAdded.focus();
      // An empty or overlapping final page can hide Load more without adding a row.
      else if (nextOffset === null) (byId("list").lastElementChild ?? byId("filter")).focus();
    }
    more.hidden = nextOffset === null;
    if (!listedRows.size && nextOffset === null) byId("list").append(el("p", "No matching tickets."));
    const count = listedRows.size;
    if (!count) {
      status(nextOffset === null ? "No matching tickets." : "No tickets on this page. Select Load more to keep looking.");
    } else {
      const unchanged = append && count === previousCount ? "No additional tickets on this page. " : "";
      const paging = nextOffset !== null ? " Select Load more to continue." : append ? " End of list." : "";
      status(`${unchanged}${count} ${count === 1 ? "ticket" : "tickets"} shown.${paging}`);
    }
    return generation;
  } catch (error) { if (generation === listGeneration) status(error.message); }
  finally { if (generation === listGeneration) more.removeAttribute("aria-disabled"); }
}

function latestTicketLink(id) {
  const latest = el("a", "Open latest ticket (new tab)");
  latest.href = "?id=" + encodeURIComponent(id);
  latest.target = "_blank"; latest.rel = "noopener";
  return latest;
}

const reopenAdvice = 'Use “Open latest ticket” above to check History and Ticket team. Apply only missing changes in the new tab.';
let activeEditor = null;
function hasUnsavedChanges() {
  return sending || activeEditor?.hasChanges() ||
    (!byId("create-panel").hidden && hasReportDraft());
}
function warnBeforeLeaving(event) {
  if (!hasUnsavedChanges()) return;
  event.preventDefault();
  event.returnValue = true;
}
function syncLeaveWarning() {
  if (hasUnsavedChanges()) window.addEventListener("beforeunload", warnBeforeLeaving);
  else window.removeEventListener("beforeunload", warnBeforeLeaving);
}
byId("create-form").addEventListener("input", syncLeaveWarning);
byId("detail").addEventListener("input", syncLeaveWarning);
byId("detail").addEventListener("change", syncLeaveWarning);

function keepEditor(id) {
  if (activeEditor?.id !== id || !activeEditor.hasChanges()) return false;
  status("List refreshed. Ticket details kept to protect your edits. Use “Open latest ticket” above the description to check the saved version in a new tab.");
  return true;
}

async function show(id, statusDraft = null, statusSave = null, { refresh, submission, switching } = {}) {
  // Background reads leave the visible editor and its save handlers current until replacement.
  const automatic = submission !== undefined;
  const background = switching || automatic || refresh !== undefined;
  const protectDraft = () => automatic ? activeEditor?.hasChanges() : refresh !== undefined && keepEditor(id);
  if (protectDraft()) return;
  if (!background) selected = id;
  let generation = background ? detailGeneration : ++detailGeneration;
  const superseded = () => generation !== detailGeneration ||
    (refresh !== undefined && refresh !== listGeneration) ||
    (automatic && submission !== submissionGeneration);
  try {
    const { ticket, can_assign, max_assignees } = (await request(`/api/issues/${encodeURIComponent(id)}`, undefined,
      switching ? "Try selecting that ticket again in the list." : (automatic || statusDraft || statusSave) ? null : undefined)) ?? {};
    if (superseded()) return;
    if (ticket?.id !== id) throw new Error("The reply did not match the requested ticket. Try opening the ticket again.");
    if (!Number.isSafeInteger(ticket.version) || ticket.version < 1) {
      throw new Error("The ticket version is missing or invalid. Try opening the ticket again.");
    }
    if (!statuses.includes(ticket.status)) {
      throw new Error("The ticket status is missing or invalid. Try opening the ticket again.");
    }
    if (typeof ticket.title !== "string" || !ticket.title.trim() ||
        typeof ticket.description !== "string" || !ticket.description.trim()) {
      throw new Error("The ticket title or description is missing or invalid. Try opening the ticket again.");
    }
    const heading = el("h2", ticket.title), description = el("p", ticket.description);
    const meta = el("p", `${ticket.status} · Ticket ${ticket.id} · version ${ticket.version}`); meta.className = "muted";
    const latest = latestTicketLink(ticket.id);
    const details = document.createElement("details"); details.append(el("summary", "Submitted diagnostics"), el("pre", JSON.stringify(ticket.diagnostics, null, 2)));
    const form = document.createElement("form"), label = el("label", "Status"), select = document.createElement("select");
    label.htmlFor = "ticket-status"; select.id = "ticket-status";
    for (const value of statuses) { const option = el("option", value); option.value = value; select.append(option); }
    select.value = ticket.status;
    const noteHelp = el("p", "Saved notes are part of the ticket history. The ticket owner, site administrators and assigned operators can read them. Leave out passwords, session tokens and other secrets.");
    noteHelp.id = "update-note-help"; noteHelp.className = "muted";
    const noteLabel = el("label", "Investigation or resolution note"), note = document.createElement("textarea");
    noteLabel.htmlFor = "update-note"; note.id = "update-note"; note.maxLength = 4000; note.rows = 4; note.required = true;
    note.setAttribute("aria-describedby", noteHelp.id);
    const save = el("button", "Save status and note"); save.type = "submit";
    const feedback = el("p", "Resolving preserves the report and its history; it does not delete the ticket."); feedback.setAttribute("role", "status");
    form.append(label, select, noteHelp, noteLabel, note, save, feedback);
    const checkboxes = [];
    let updating = false, assigning = false, currentTeamDraft = null;
    form.onsubmit = async event => {
      event.preventDefault(); if (updating) return;
      if (assigning) { feedback.textContent = "Wait for the team save to finish, then save your status and note."; return; }
      // `required` accepts a note of only spaces; say why nothing is sent instead of doing nothing.
      if (!note.value.trim()) { feedback.textContent = "Write a note before saving: it says what you found or changed."; note.focus(); return; }
      updating = true;
      feedback.textContent = "Saving status and note…";
      syncLeaveWarning();
      // Keep both Save buttons focusable for retry. The submit guards prevent concurrent saves.
      save.setAttribute("aria-disabled", "true"); select.disabled = true; note.disabled = true;
      try {
        await request(`/api/issues/${id}/status`, { status: select.value, note: note.value, version: ticket.version });
        feedback.textContent = "Status and note saved.";
        if (generation === detailGeneration) await show(id, null, { checkboxes, readTeamDraft: currentTeamDraft });
        await load();
      } catch (error) { feedback.textContent = `${error.message}. Your note is kept. ${reopenAdvice}`; }
      finally { updating = false; save.removeAttribute("aria-disabled"); select.disabled = false; note.disabled = false; syncLeaveWarning(); }
    };
    const team = document.createElement("section"); team.className = "team";
    team.append(el("h3", "Ticket team"));
    const hasTeam = validPeople(ticket.assignees);
    const incompleteTeam = "Team information is incomplete. Use Open latest ticket to reload it in a new tab.";
    const names = hasTeam ? ticket.assignees.map(person => person.username) : [];
    team.append(el("p", hasTeam ? (names.join(", ") || "No operators assigned.") : incompleteTeam));
    let restoreTeam = null;
    if (can_assign === true && hasTeam) {
      try {
        const roster = await request("/api/issues/operators");
        if (superseded()) return;
        // Saving replaces the entire team. Every current member needs a checkbox.
        if (!validPeople(roster?.operators)) throw new Error(incompleteTeam);
        const available = new Set(roster.operators.map(person => person.id));
        if (ticket.assignees.some(person => !available.has(person.id))) throw new Error(incompleteTeam);
        const teamForm = document.createElement("form");
        const assigned = new Set(ticket.assignees.map(person => person.id));
        const limit = max_assignees ?? roster.max_assignees;
        if (!Number.isSafeInteger(limit) || limit < 1 || limit < assigned.size ||
            (roster.max_assignees != null && roster.max_assignees !== limit)) {
          throw new Error(incompleteTeam);
        }
        const slotLabel = `${limit} operator ${limit === 1 ? "slot" : "slots"}`;
        const count = el("p", `${assigned.size} of ${slotLabel} used`);
        const teamHelp = el("p", "Saving replaces the ticket team with the checked operators. Unchecked operators leave the team. Assigned operators can read the report and its history and update the ticket.");
        teamHelp.id = "team-access-help";
        teamForm.append(teamHelp);
        const teamPrompt = "Check every operator who should work this ticket.";
        const restoredWarning = "Team changes are still unsaved. Choose Save ticket team to apply them.";
        const teamFeedback = el("p", roster.operators.length === 0
          ? "No operators are available to assign. Use Open latest ticket to check again in a new tab."
          : teamPrompt);
        teamFeedback.setAttribute("role", "status");
        for (const person of roster.operators) {
          const label = document.createElement("label"), checkbox = document.createElement("input");
          checkbox.type = "checkbox"; checkbox.value = String(person.id); checkbox.checked = assigned.has(person.id);
          checkbox.onchange = () => {
            const chosen = checkboxes.filter(item => item.checked).length;
            if (chosen > limit) { checkbox.checked = false; teamFeedback.textContent = `A ticket has at most ${slotLabel}.`; }
            else if (teamFeedback.textContent === restoredWarning && !currentTeamDraft()) {
              teamFeedback.textContent = teamPrompt;
            }
            count.textContent = `${checkboxes.filter(item => item.checked).length} of ${slotLabel} used`;
          };
          label.append(checkbox, document.createTextNode(person.username));
          teamForm.append(label); checkboxes.push(checkbox);
        }
        // Read the previous form only after both requests, including edits made while waiting.
        currentTeamDraft = () => {
          if (!checkboxes.some(box => box.checked !== assigned.has(Number(box.value)))) return null;
          return { assigned, feedback, chosen: new Set(checkboxes.filter(box => box.checked).map(box => Number(box.value))) };
        };
        restoreTeam = draft => {
          if (draft.assigned.size !== assigned.size || [...assigned].some(id => !draft.assigned.has(id))) return false;
          const chosen = draft.chosen;
          if (chosen.size > limit || checkboxes.filter(box => chosen.has(Number(box.value))).length !== chosen.size) return false;
          for (const box of checkboxes) box.checked = chosen.has(Number(box.value));
          count.textContent = `${chosen.size} of ${slotLabel} used`;
          teamFeedback.textContent = restoredWarning;
          return true;
        };
        const saveTeam = el("button", "Save ticket team"); saveTeam.type = "submit";
        saveTeam.setAttribute("aria-describedby", teamHelp.id);
        saveTeam.disabled = roster.operators.length === 0;
        teamForm.append(count, saveTeam, teamFeedback);
        teamForm.onsubmit = async event => {
          event.preventDefault(); if (assigning || saveTeam.disabled) return;
          if (updating) { teamFeedback.textContent = "Wait for the status save to finish, then save your ticket team."; return; }
          assigning = true;
          teamFeedback.textContent = "Saving ticket team…";
          syncLeaveWarning();
          saveTeam.setAttribute("aria-disabled", "true");
          for (const checkbox of checkboxes) checkbox.disabled = true;
          try {
            await request(`/api/issues/${id}/assignments`, {
              operator_ids: checkboxes.filter(item => item.checked).map(item => Number(item.value)),
              version: ticket.version,
            });
            teamFeedback.textContent = "Ticket team saved.";
            if (generation === detailGeneration) await show(id, { note, select, original: ticket.status, teamFeedback });
            await load();
          } catch (error) { teamFeedback.textContent = `${error.message}. Your selections are kept. ${reopenAdvice}`; }
          finally { assigning = false; saveTeam.removeAttribute("aria-disabled"); for (const checkbox of checkboxes) checkbox.disabled = false; syncLeaveWarning(); }
        };
        team.append(teamForm);
      } catch (error) { team.append(el("p", error.message)); }
    }
    const history = document.createElement("div"), entries = document.createElement("div"), older = el("button", "Load older history");
    const validCursor = value => Number.isSafeInteger(value) && value > 0;
    let before = ticket.next_before_version;
    older.type = "button"; older.hidden = !validCursor(before);
    const actorName = event => {
      const name = event.actor_username;
      if (name && typeof name !== "string") return null;
      if (name && name.trim()) return name;
      return Number.isSafeInteger(event.actor_id) ? `account ${event.actor_id}` : null;
    };
    const validHistoryEvent = event => event && Number.isFinite(event.created_at) &&
      Number.isFinite(new Date(event.created_at * 1000).getTime()) &&
      typeof event.status === "string" && event.status.trim() !== "" && typeof event.note === "string" &&
      actorName(event) !== null;
    const historyEntry = event => { const entry = el("div", `${new Date(event.created_at * 1000).toLocaleString()} · ${displayStatus(event.status)} · ${actorName(event)}\n${event.note}`); entry.className = "history"; return entry; };
    // Older-history errors belong beside their button, not in the status form's feedback (case d601f835).
    const historyFeedback = el("p", ""); historyFeedback.setAttribute("role", "status");
    const events = Array.isArray(ticket.events) ? ticket.events.filter(validHistoryEvent) : [];
    if (!Array.isArray(ticket.events) || events.length !== ticket.events.length || (before !== null && older.hidden)) {
      older.hidden = true;
      historyFeedback.textContent = "History may be incomplete. Use Open latest ticket to reload it in a new tab.";
    }
    const historyHeading = el("h3", "History");
    history.append(historyHeading, older, historyFeedback, entries);
    for (const event of events) entries.append(historyEntry(event));
    older.onclick = async () => {
      if (older.hidden || older.getAttribute("aria-disabled") === "true") return;
      older.setAttribute("aria-disabled", "true"); historyFeedback.textContent = "Loading older history…";
      try {
        // The local catch supplies the retry action for every history error.
        const previous = (await request(`/api/issues/${id}?before_version=${before}`, undefined, null))?.ticket;
        const next = previous?.next_before_version;
        if (previous?.id !== id || !Array.isArray(previous.events) || !previous.events.every(validHistoryEvent) ||
            (next !== null && (!validCursor(next) || next >= before))) {
          throw new Error("Incomplete history page");
        }
        // Render the whole page before changing the history or its retry cursor.
        const page = previous.events.map(historyEntry);
        entries.prepend(...page);
        const count = page.length === 1 ? "1 older entry" : `${page.length} older entries`;
        historyFeedback.textContent = `Loaded ${count}. ` +
          (next === null ? "End of history." : "More history is available.");
        if (next === null && document.activeElement === older) {
          const target = page[0] ?? historyHeading;
          target.tabIndex = -1;
          target.focus();
        }
        before = next; older.hidden = before === null;
      } catch (error) { historyFeedback.textContent = `${error.message}. Try Load older history again.`; }
      finally { older.removeAttribute("aria-disabled"); }
    };
    if (superseded()) return;
    // Read the other form after both requests so typing during the refresh survives.
    const pendingTeam = statusSave?.readTeamDraft?.();
    if (pendingTeam && !restoreTeam?.(pendingTeam)) {
      team.append(el("p", "Status saved. Your unsaved team changes could not be restored. Review the current team before editing."));
    }
    if (statusDraft) {
      note.value = statusDraft.note.value;
      if (statusDraft.select.value !== statusDraft.original) select.value = statusDraft.select.value;
    }
    if (switching) {
      // A save or a new draft may have started during either read.
      if (activeEditor.saving()) {
        status("Wait for the ticket save to finish before switching tickets.");
        return;
      }
      if (activeEditor.hasChanges() && !window.confirm("Discard unsaved ticket changes and open the selected ticket?")) return;
    }
    if (background) {
      if (protectDraft()) return;
      selected = id;
      generation = ++detailGeneration;
    }
    activeEditor = {
      id,
      beginSwitch() { generation = ++detailGeneration; },
      saving: () => updating || assigning,
      hasChanges: () => updating || assigning || note.value !== "" ||
        select.value !== ticket.status || currentTeamDraft?.(),
    };
    syncLeaveWarning();
    // Check after the ticket and roster reads so moving away during a save wins.
    const active = document.activeElement;
    const focusedBox = statusSave?.checkboxes.includes(active)
      ? checkboxes.find(box => box.value === active.value) : null;
    const selection = statusDraft && active === statusDraft.note
      ? [active.selectionStart, active.selectionEnd, active.selectionDirection] : null;
    const detail = byId("detail");
    const replacingFocus = active !== detail && detail.contains(active);
    detail.replaceChildren(heading, meta, latest, description, details, team, form, history);
    if (selection) {
      note.focus();
      note.setSelectionRange(...selection);
    } else if (statusDraft && active === statusDraft.select) {
      select.focus();
    } else if (focusedBox) {
      focusedBox.focus();
    } else if (replacingFocus) {
      heading.tabIndex = -1;
      heading.focus();
    }
    const url = new URL(location.href);
    if (url.searchParams.get("id") !== ticket.id) {
      url.searchParams.set("id", ticket.id);
      try { window.history.replaceState(window.history.state, "", url); }
      catch { byId("detail").append(el("p", "The address bar did not update. Use Open latest ticket for a link to this ticket.")); }
    }
  } catch (error) {
    if (superseded()) return;
    if (switching) {
      status(`Could not open the selected ticket. ${error.message}`);
      return;
    }
    if (automatic) return { openError: error.message };
    if (refresh !== undefined) {
      status(`Ticket details could not refresh. ${error.message}`);
      return;
    }
    if (statusDraft) {
      statusDraft.teamFeedback.textContent = `Team saved, but the ticket could not reload (${error.message}). ${reopenAdvice}`;
      return;
    }
    const draft = statusSave?.readTeamDraft?.();
    if (draft) {
      draft.feedback.textContent = `Status saved, but the ticket could not reload (${error.message}). ${reopenAdvice}`;
      return;
    }
    activeEditor = null;
    syncLeaveWarning();
    if (statusSave) {
      const message = el("p", `Status and note saved, but the ticket could not reload. ${error.message}`);
      const detail = byId("detail"), active = document.activeElement;
      const focusMessage = active !== detail && detail.contains(active);
      detail.replaceChildren(message, latestTicketLink(id));
      if (focusMessage) {
        message.tabIndex = -1;
        message.focus();
      }
      return;
    }
    byId("detail").replaceChildren(el("p", error.message));
    status(error.message);
  }
}

// ?new=1 asks the page to open the form once. Leaving the form (submit or Cancel)
// drops it, so a reload does not reopen the form; other parameters such as id stay.
function consumeNewFlag() {
  const url = new URL(location.href);
  if (url.searchParams.get("new") === "1") {
    url.searchParams.delete("new");
    try { window.history.replaceState(window.history.state, "", url); }
    catch { return " The address bar did not update. Reloading may reopen the report form."; }
  }
  return "";
}

function submissionKey() {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID().replaceAll("-", "");
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  // Keep the UUID v4 format on browsers without randomUUID.
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  return Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
}

byId("create-form").onsubmit = async event => {
  event.preventDefault(); if (sending) return;
  const content = { title: byId("title").value, description: byId("description").value,
    diagnostics: byId("attach-details").checked ? { url: sourcePath, ua: userAgent } : {} };
  // Native required fields accept whitespace. Keep valid text intact for retries.
  const missingTitle = !content.title.trim();
  if (missingTitle || !content.description.trim()) {
    byId("create-status").textContent = missingTitle
      ? "Enter a title with more than just spaces."
      : "Describe what happened using more than just spaces.";
    byId(missingTitle ? "title" : "description").focus();
    return;
  }
  const fingerprint = JSON.stringify(content);
  if (!pendingSubmissions.has(fingerprint)) {
    try { pendingSubmissions.set(fingerprint, submissionKey()); }
    catch {
      byId("create-status").textContent = "Your browser could not create a secure submission key. Nothing was sent. Copy your draft before trying another browser.";
      return;
    }
  }
  // Retire older refreshes before they can change the selection during this POST.
  const submission = ++submissionGeneration;
  const detailAtSubmit = detailGeneration;
  let result, addressWarning, focusReceipt;
  sending = true; syncLeaveWarning();
  // Keep Send focusable for retry. The sending guard blocks repeat submissions.
  byId("send").setAttribute("aria-disabled", "true");
  // Enter in Title can submit without moving focus to Send.
  const lockedControls = ["cancel", "title", "description", "attach-details"].map(byId);
  if (lockedControls.includes(document.activeElement)) byId("send").focus();
  for (const control of lockedControls) control.disabled = true;
  byId("create-status").textContent = "Sending…";
  try {
    result = await request("/api/issues", { ...content, client_key: pendingSubmissions.get(fingerprint) });
    if (typeof result?.id !== "string" || !/^[a-f0-9]{32}$/.test(result.id)) {
      throw new Error("The server did not confirm a ticket ID");
    }
    focusReceipt = byId("create-panel").contains(document.activeElement);
    pendingSubmissions.delete(fingerprint);
    // Reset the report text without opting the visitor back into diagnostics.
    const attachment = byId("attach-details");
    const checked = attachment.checked;
    byId("create-form").reset();
    attachment.checked = checked;
    byId("create-panel").hidden = true;
    byId("create-status").textContent = "";
    addressWarning = consumeNewFlag();
  } catch (error) { byId("create-status").textContent = `${error.message}. Your draft is kept. To reuse the same submission key, select Send ticket again without changing the report or reloading this page. Resubmitting after a reload could create a duplicate.`; return; }
  finally {
    sending = false; syncLeaveWarning();
    byId("send").removeAttribute("aria-disabled");
    for (const control of lockedControls) control.disabled = false;
  }
  // A new report can start while the submitted ticket is still loading.
  const receipt = byId("receipt");
  const confirmation = `Ticket ${result.id} submitted.` + addressWarning;
  // List and detail reads can stall or overwrite the shared status.
  if (receipt) {
    const link = latestTicketLink(result.id);
    link.textContent = "Open submitted ticket (new tab)";
    receipt.replaceChildren(confirmation + " ", link);
  }
  status(receipt ? "Refreshing tickets…" : confirmation);
  // Move focus out of the hidden form before the list request can stall.
  if (focusReceipt) {
    if (receipt) receipt.tabIndex = -1;
    (receipt ?? byId("new-ticket")).focus();
  }
  const previousList = listGeneration;
  const refreshedList = await load();
  if (submission !== submissionGeneration) return;
  // A later ticket selection may already contain an unsaved note.
  const opened = detailGeneration === detailAtSubmit && await show(result.id, null, null, { submission });
  if (submission !== submissionGeneration) return;
  // A superseded load also returns undefined. Only warn for our own failed read.
  const stale = listGeneration === previousList + 1 && refreshedList === undefined;
  const retry = receipt ? " Use the “Open submitted ticket” link in your receipt." : "";
  const warning = opened?.openError ? ` Could not open the submitted ticket.${retry} ${opened.openError}` : "";
  const warnings = warning + (stale ? " The ticket list could not reload. Use Refresh to update it." : "");
  if (!receipt) status(confirmation + warnings);
  else if (warnings) status(warnings.trim());
};
// Cancel and ticket selection change the URL before a session can expire.
function showSignIn() {
  byId("signin-link").href = "/login.html?next=" + encodeURIComponent(location.pathname + location.search + location.hash);
  byId("signin").hidden = false;
  const account = byId("account-content");
  // Expiry hides Resume draft. Warn without revealing whether a draft exists.
  if (!account.hidden) {
    const warning = el("span", " Leaving this page to sign in will discard any unsaved changes.");
    warning.id = "signin-warning";
    byId("signin").append(warning);
    byId("signin-link").setAttribute("aria-describedby", warning.id);
  }
  const moveFocus = account.contains(document.activeElement);
  account.hidden = true;
  if (moveFocus) byId("signin-link").focus();
}
byId("new-ticket").onclick = openForm;
byId("cancel").onclick = () => {
  if (sending) return;
  byId("create-panel").hidden = true;
  syncLeaveWarning();
  byId("new-ticket").textContent = hasReportDraft() ? "Resume draft" : "Report issue";
  const warning = consumeNewFlag();
  if (warning) status(warning.trim());
  byId("new-ticket").focus();
};
byId("refresh").onclick = async () => {
  status("Refreshing tickets…");
  const detailAtRefresh = detailGeneration;
  const refreshedList = await load();
  if (refreshedList !== listGeneration) return;
  // A later selection may already have an unsaved note, even for the same ID.
  if (selected && detailGeneration === detailAtRefresh) await show(selected, null, null, { refresh: refreshedList });
};
byId("scope").onchange = byId("filter").onchange = () => {
  // A failed first page must not leave another filter's rows or offset available.
  listedRows.clear();
  nextOffset = null;
  byId("more").hidden = true;
  byId("list").replaceChildren();
  status("Loading tickets…");
  return load();
};
byId("more").onclick = event => {
  if (event.currentTarget.hasAttribute("aria-disabled")) return;
  status("Loading more tickets…");
  return load(true);
};
try {
  const who = await request("/api/whoami", undefined, "Select Reload to check your account again.");
  if (typeof who?.signed_in !== "boolean") {
    throw new Error("Could not confirm your sign-in status. Reload the page to try again.");
  }
  if (!who.signed_in) { showSignIn(); status("Sign in to use issue tickets."); }
  else {
    byId("account-content").hidden = false;
    byId("ticket-team-room").hidden = !["operator", "admin"].includes(who.role);
    const detailAtStartup = detailGeneration, submissionAtStartup = submissionGeneration;
    // Apply the one-time request before the visitor can cancel or move focus.
    if (params.get("new") === "1") openForm();
    status("Loading tickets…");
    await load();
    // A later selection or submission takes priority over the initial link.
    const id = params.get("id");
    if (detailGeneration === detailAtStartup && submissionGeneration === submissionAtStartup && id !== null) {
      if (/^[a-f0-9]{32}$/.test(id)) await show(id);
      else byId("detail").replaceChildren(el("p", "This ticket link is invalid. Check the link or select a ticket from the list."));
    }
  }
} catch (error) {
  status(error.message);
  if (byId("account-content").hidden && byId("signin").hidden) {
    const retry = el("button", "Reload to check your account again");
    retry.type = "button";
    retry.onclick = () => location.reload();
    byId("message").after(retry);
  }
}
