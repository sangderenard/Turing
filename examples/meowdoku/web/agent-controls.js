const $ = id => document.getElementById(id);
const path = suffix => `/api/hosted-agents/${encodeURIComponent($("agent").value.trim())}/${suffix}`;

async function api(url, body) {
  const response = await fetch(url, {method: body ? "POST" : "GET", credentials: "same-origin", cache: "no-store",
    headers: body ? {"Content-Type": "application/json"} : {}, body: body ? JSON.stringify(body) : undefined});
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(error?.error || `HTTP ${response.status}`);
  }
  return response.json();
}

let statusRequest = 0;
async function action(current, work) {
  const request = ++statusRequest;
  $("status").textContent = "";
  try {
    await work();
    if (current() && request === statusRequest) $("status").textContent = "Saved or loaded successfully.";
  } catch (error) {
    if (current() && request === statusRequest) $("status").textContent = error.message;
  }
}

function bindForm(loadId, saveId, target, show, read, selectors, showSaved = () => {}) {
  const save = $(saveId);
  let loading = null;
  let loaded = null;
  function invalidate() {
    loading = null;
    loaded = null;
    save.disabled = true;
  }
  for (const id of selectors) {
    $(id).addEventListener("input", invalidate);
    $(id).addEventListener("change", invalidate);
  }
  invalidate();

  $(loadId).onclick = () => {
    invalidate();
    const selected = target();
    loading = selected;
    const current = () => loading === selected && target().loadUrl === selected.loadUrl;
    return action(current, async () => {
      const value = await api(selected.loadUrl);
      if (!current()) return;
      show(value, selected);
      loaded = selected;
      save.disabled = false;
    });
  };
  save.onclick = () => {
    const selected = loaded;
    if (!selected || target().loadUrl !== selected.loadUrl) return;
    const current = () => loaded === selected && target().loadUrl === selected.loadUrl;
    return action(current, async () => {
      const value = await api(selected.saveUrl, read(selected));
      if (current()) showSaved(value);
    });
  };
}

function scope() {
  const global = $("scope").value === "global";
  $("key").disabled = global;
  $("mode").querySelector('[value="inherit"]').disabled = global;
  if (global) {
    $("key").value = "";
    if ($("mode").value === "inherit") $("mode").value = "off";
  }
}

function modeTarget() {
  const saveUrl = path("last-word");
  const selection = {scope: $("scope").value, key: $("key").value.trim()};
  return {saveUrl, loadUrl: saveUrl + "?" + new URLSearchParams(selection), ...selection};
}

function showEffective(value) {
  $("effective").textContent = `Effective: ${value.effective ? "on" : "off"} (server-wide: ${value.global_mode})`;
}

bindForm("load", "save", () => {
  const url = path("controls");
  return {loadUrl: url, saveUrl: url};
}, value => {
  $("enabled").checked = value.enabled;
  $("goal").value = value.goal;
}, () => ({enabled: $("enabled").checked, goal: $("goal").value}), ["agent"]);

bindForm("load-mode", "save-mode", modeTarget, (value, selected) => {
  $("mode").value = value.mode === "inherit" && selected.scope === "global" ? "off" : value.mode;
  showEffective(value);
}, selected => ({scope: selected.scope, key: selected.key, mode: $("mode").value}),
["agent", "scope", "key"], showEffective);

$("scope").onchange = scope;
scope();
$("load").click();
