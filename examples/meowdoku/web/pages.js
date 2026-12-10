const $ = (id) => document.getElementById(id);
const note = (value) => { $("notice").textContent = value; };

async function request(path, options = {}) {
  const response = await fetch(path, { credentials: "same-origin", cache: "no-store", ...options });
  // A proxy or gateway error (502/504) answers with an HTML page: report its HTTP status, not a JSON SyntaxError.
  let data;
  try { data = await response.json(); }
  catch { if (response.ok) throw new Error("The server sent an unreadable answer. Refresh and try again."); data = {}; }
  if (!response.ok) throw new Error(data?.error || `Request failed (${response.status})`);
  return data;
}
const post = (path, body) => request(path, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});
const element = (tag, text) => { const out = document.createElement(tag); out.textContent = text; return out; };
let signedIn = false;

// Two views of the feed: icons (a grid of tiles) or a thread (one column, each page with its comments). A per-viewer
// convenience kept in this browser; the server keeps nothing of it.
function viewMode() { try { return localStorage.getItem("feed-view") === "thread" ? "thread" : "icons"; } catch { return "icons"; } }
function setView(mode) {
  try { localStorage.setItem("feed-view", mode); } catch { /* private window: the choice lasts this visit */ }
  $("view-icons").setAttribute("aria-pressed", String(mode === "icons"));
  $("view-thread").setAttribute("aria-pressed", String(mode === "thread"));
  for (const id of ["feed", "dev-feed"]) $(id).classList.toggle("thread", mode === "thread");
  if (mode === "thread") for (const box of document.querySelectorAll("#feed .card, #dev-feed .card")) loadThread(box);
}

// A page's comment thread (comments.py, kind "page"): its last 20 comments and, signed in, a reply box.
async function loadThread(box) {
  const pageId = box.dataset.page;
  if (!pageId || box.querySelector(".card-thread")) return;
  const thread = element("section", ""); thread.className = "card-thread"; thread.setAttribute("aria-label", "Comments");
  box.querySelector(".card-body").append(thread);
  if (!signedIn) { thread.append(element("p", "Sign in to read and write comments.")); return; }
  const list = document.createElement("ul");
  const draw = async () => {
    try {
      const { comments } = await request(`/api/comments?kind=page&ref=${encodeURIComponent(pageId)}&tail=20`);
      list.replaceChildren(...comments.map((c) => {
        const item = document.createElement("li");
        item.append(element("span", c.username), document.createTextNode(c.removed ? "(removed by an admin)" : c.body));
        item.firstChild.className = "who";
        return item;
      }));
      if (!comments.length) list.append(element("li", "No comments yet."));
    } catch (error) { list.replaceChildren(element("li", error.message)); }
  };
  const form = document.createElement("form");
  const text = document.createElement("textarea"); text.rows = 2; text.maxLength = 4000;
  text.setAttribute("aria-label", "Comment on this page");
  const send = element("button", "Comment"); send.type = "submit";
  form.append(text, send);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!text.value.trim()) return;
    try { await post("/api/comments", { kind: "page", ref: pageId, body: text.value }); text.value = ""; await draw(); }
    catch (error) { note(error.message); }
  });
  thread.append(list, form);
  await draw();
}

function audienceEditor(path, label) {
  const details = element("details", "");
  details.append(element("summary", label));
  let loaded = false;
  details.addEventListener("toggle", async () => {
    if (!details.open || loaded) return;
    loaded = true;
    try {
      let policy = await request(path);
      const groups = await request("/api/account/groups");
      const select = document.createElement("select");
      select.setAttribute("aria-label", label);
      const choices = [["personal", "Only me"], ["friends", "All friends"], ["developers", "All dev members"],
                       ...groups.groups.map(group => ["group:" + group.id, group.name])];
      for (const [value, name] of choices) {
        const option = element("option", name);
        option.value = value;
        select.append(option);
      }
      select.value = policy.visibility === "group" ? "group:" + policy.group_id : policy.visibility;
      const save = element("button", "Save audience");
      save.type = "button";
      save.onclick = async () => {
        const [visibility, group] = select.value.split(":");
        save.disabled = true;
        try {
          policy = await post(path, {visibility, group_id: group || null, expected_revision: policy.revision, sign_off: false});
          note("Audience saved.");
        } catch (error) {
          note(error.message);
          select.remove(); save.remove(); loaded = false; details.open = false;
        } finally { save.disabled = false; }
      };
      details.append(select, save);
    } catch (error) { loaded = false; details.open = false; note(error.message); }
  });
  return details;
}


function projectEditor(pageId) {
  const details = element("details", "");
  const summary = element("summary", "Project contracts");
  details.append(summary);
  const path = "/api/pages/" + pageId + "/project";
  let loading = false;
  details.ontoggle = async () => {
    if (!details.open || loading) return;
    loading = true;
    try {
      let state = await request(path);
      const selector = (label, empty, values, selected) => {
        const wrap = element("label", label + " ");
        const select = document.createElement("select");
        for (const value of ["", ...values]) {
          const option = element("option", value || empty);
          option.value = value; select.append(option);
        }
        select.value = selected || ""; wrap.append(select); details.append(wrap);
        return select;
      };
      const project = selector("Opened project", "No project", state.projects, state.project);
      const input = selector("Input bindings", "No input contract", state.input_names, state.input_name);
      const save = element("button", "Save contracts to this post");
      save.type = "button";
      save.onclick = async () => {
        save.disabled = true;
        try {
          state = await post(path, {project: project.value || null, input_name: input.value || null, revision: state.revision});
          note("Contracts saved for the post audience.");
        } catch (error) {
          note(error.message); details.replaceChildren(summary); loading = false; details.open = false;
        } finally { save.disabled = false; }
      };
      details.append(save);
    } catch (error) { note(error.message); loading = false; details.open = false; }
  };
  return details;
}

function releaseWriters(state, change) {
  const section = element("details", "");
  section.className = "release-writers";
  section.append(element("summary", "Release sources"));
  const reference = element("code", state.source_ref);
  section.append(element("p", "This page’s source reference"), reference);
  for (const source of state.writers) {
    const row = element("p", "");
    const writer = element("code", source.writer);
    row.append(document.createTextNode("Writer "), writer);
    if (source.peer_source_ref !== state.source_ref) {
      row.append(document.createTextNode(" · Source "), element("code", source.peer_source_ref));
    }
    const button = element("button", source.linked ? "Unlink writer" : "Link writer");
    button.type = "button";
    button.onclick = () => change(button, source.writer, source.peer_source_ref, !source.linked);
    row.append(button);
    section.append(row);
  }
  const add = element("details", "");
  add.append(element("summary", "Link a writer by reference"));
  const form = element("form", "");
  function referenceInput(label, value) {
    const field = element("label", label);
    const input = document.createElement("input");
    input.type = "text"; input.required = true; input.pattern = "[a-f0-9]{64}";
    input.value = value; input.spellcheck = false;
    field.append(input); form.append(field);
    return input;
  }
  const writer = referenceInput("Peer writer lineage", "");
  const source = referenceInput("Peer page source reference", state.source_ref);
  const link = element("button", "Link source"); link.type = "submit";
  form.append(link);
  form.onsubmit = event => {
    event.preventDefault();
    change(link, writer.value, source.value, true);
  };
  add.append(form); section.append(add);
  return section;
}

function releaseSelector(sourceId) {
  const details = element("details", "");
  details.className = "release-selector";
  const summary = element("summary", "Default release");
  details.append(summary);
  const base = "/api/pages/" + sourceId;
  let revision = 0;
  function render(state, writersOpen = false) {
    const choices = document.createElement("select");
    choices.setAttribute("aria-label", "Default release");
    const newest = element("option", "Use the newest release");
    newest.value = ""; choices.append(newest);
    for (const version of state.releases) {
      const date = new Date(version.published_at * 1000).toLocaleString();
      const option = element("option", date + " · " + version.id);
      option.value = version.id;
      choices.append(option);
    }
    choices.value = state.strategy === "selected" ? state.default : "";
    const save = element("button", "Save default"); save.type = "button";
    let pending = null;
    save.onclick = async () => {
      save.disabled = true;
      if (!pending || pending.release_id !== (choices.value || null)) {
        pending = {strategy: choices.value ? "selected" : "newest", release_id: choices.value || null,
                   request_id: crypto.randomUUID()};
      }
      try { await post(base + "/default", pending); pending = null; note("Default release saved."); }
      catch (error) { note(error.message); }
      finally { save.disabled = false; }
    };
    details.replaceChildren(summary, choices, save);
    if (!Array.isArray(state.writers)) return;
    const sources = releaseWriters(state, async (button, writer, peerSource, allow) => {
      button.disabled = true;
      try {
        const updated = await post(base + "/writer", {writer, peer_source_ref: peerSource, allow});
        render(updated, true);
        note(allow ? "Release source linked." : "Release source unlinked.");
      } catch (error) { note(error.message); }
      finally { button.disabled = false; }
    });
    sources.open = writersOpen;
    details.append(sources);
  }
  details.addEventListener("toggle", async event => {
    if (event.target !== details) return;
    const current = ++revision;
    if (!details.open) return;
    try {
      const state = await request(base + "/releases");
      if (details.open && revision === current) render(state);
    } catch (error) { note(error.message); }
  });
  return details;
}

function card(page, mine = false) {
  const box = element("article", ""); box.className = "card"; box.dataset.page = page.id;
  const assetRoot = "/p/" + page.id + "/";
  const href = page.development_view || page.current_view || page.product_view || assetRoot;
  const poster = element("a", ""); poster.className = "poster"; poster.href = href;
  poster.dataset.kind = page.kind;
  poster.setAttribute("aria-label", "Open " + page.title);
  const contract = page.page_contract;
  const posterPath = contract?.presentation?.poster;
  if (posterPath && page.stage === "release") {
    poster.style.backgroundImage = `linear-gradient(0deg, #10172288, transparent 60%), url("${assetRoot + posterPath.split("/").map(encodeURIComponent).join("/")}")`;
    poster.style.backgroundSize = "cover";
    poster.style.backgroundPosition = "center";
  }
  const mark = element("span", page.title.trim().slice(0, 1).toUpperCase());
  mark.className = "poster-mark"; poster.append(mark);
  const body = element("div", ""); body.className = "card-body";
  const badges = element("div", ""); badges.className = "badges";
  const stage = element("span", page.stage === "dev" ? "In development" : "Released");
  stage.className = "badge " + page.stage;
  const kind = element("span", page.kind === "bundle" ? "Compiled page" : "Uploaded page");
  kind.className = "badge"; badges.append(stage, kind);
  const badge = (label, title) => {
    const item = element("span", label); item.className = "badge";
    if (title) item.title = title;
    badges.append(item);
  };
  if (!contract) badge("Requirements unknown");
  else {
    badge(contract.presentation.surface.toUpperCase());
    const compute = contract.execution.compute;
    if (compute.length) badge("Compute · " + compute[0] + (compute.length > 1 ? ` +${compute.length - 1}` : ""), compute.join(", "));
    const caps = contract.access.required_capabilities;
    if (caps.length) badge("Access · " + caps[0] + (caps.length > 1 ? ` +${caps.length - 1}` : ""), caps.join(", "));
    badge(contract.execution.standalone === "requires-site" ? "Needs Meowdoku" : "Offline unverified");
  }
  const title = element("h3", "");
  const link = element("a", page.title); link.href = href; title.append(link);
  const author = element("a", "@" + page.author);
  author.href = "/?author=" + encodeURIComponent(page.author);
  const meta = element("p", ""); meta.className = "byline";
  meta.append(author, document.createTextNode(" · " + new Date(page.updated_at * 1000).toLocaleDateString()));
  if (page.writer) {
    const region = element("span", " · " + page.writer.slice(0, 12));
    region.title = "Publishing region " + page.writer;
    meta.append(region);
  }
  if (page.current_view) {
    const version = element("a", "This release");
    version.href = page.product_view || assetRoot;
    meta.append(document.createTextNode(" · "), version);
  }
  body.append(badges, title, meta);
  if (page.description) { const description = element("p", page.description); description.className = "description"; body.append(description); }
  if (mine) {
    const actions = element("div", ""); actions.className = "row";
    const preview = element("button", page.stage === "dev" ? "Preview on dev" : "Open page");
    preview.type = "button";
    preview.onclick = async () => {
      try {
        if (page.stage === "dev") await post("/api/route", { site: "dev" });
        location.assign(page.stage === "dev" ? assetRoot : href);
      } catch (error) { note(error.message); }
    };
    actions.append(preview);
    if (page.stage === "dev") {
      const bake = element("button", "Bake public release"); bake.type = "button";
      bake.onclick = async () => {
        if (!confirm("Create a separate public release of this dev page?")) return;
        try {
          const result = await post("/api/pages/" + page.id + "/bake", {});
          note("Public release baked. Your dev page remains available.");
          await refresh();
          $("mine").querySelector(`[data-page="${result.id}"] .poster`)?.focus();
        } catch (error) { note(error.message); }
      };
      actions.append(bake, projectEditor(page.id), releaseSelector(page.id), audienceEditor("/api/pages/" + page.id + "/access", "Post audience"));
    }
    body.append(actions);
  }
  box.append(poster, body);
  return box;
}

async function refresh() {
  const author = new URLSearchParams(location.search).get("author");
  if (author) {
    $("author-heading").hidden = false;
    $("author-title").textContent = "Pages by @" + author;
  }
  const query = author ? "?author=" + encodeURIComponent(author) : "";
  const feed = await request("/api/pages" + query);
  const released = feed.pages.filter((page) => page.stage === "release");
  $("feed").replaceChildren(...released.map((page) => card(page)));
  $("release-count").textContent = released.length + " shown";
  if (!released.length) { const empty = element("p", "No released pages here yet."); empty.className = "empty"; $("feed").append(empty); }
  const who = await request("/api/whoami");
  signedIn = Boolean(who.signed_in);
  setView(viewMode());
  $("games-link").hidden = !who.signed_in && who.tier === "shader";
  $("files-link").hidden = !who.signed_in;
  if (!who.signed_in) return;
  const route = await request("/api/route");
  if (route.dev_route && route.route === route.dev_route && !(who.capabilities || []).includes("dev_ui")) {
    $("games-link").onclick = async (event) => {
      event.preventDefault();
      try { await post("/api/route", { site: "stable" }); location.assign("/games.html"); }
      catch (error) { note(error.message); }
    };
  }
  $("publish").hidden = false;
  $("default-audience").replaceChildren(audienceEditor("/api/pages/access-default", "Default audience for new posts"));
  const [mine, shared] = await Promise.all([request("/api/pages?mine=1"), request("/api/pages?shared=1" +
    (author ? "&author=" + encodeURIComponent(author) : ""))]);
  $("mine").replaceChildren(...mine.pages.map((page) => card(page, true)));
  if (!mine.pages.length) $("mine").append(element("p", "You have not published a page."));
  const drafts = [...mine.pages.filter(page => page.stage === "dev" && (!author || page.author === author)), ...shared.pages];
  $("dev-section").hidden = !drafts.length;
  $("dev-feed").replaceChildren(...drafts.map((page) => card(page)));
  $("dev-count").textContent = drafts.length + " shown";
  setView(viewMode());
}

$("publish-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("page-file").files[0];
  if (!file || file.size < 1 || file.size > 512 * 1024) { note("Choose a page no larger than 512 KiB."); return; }
  const name = file.name.toLowerCase();
  const contentType = name.endsWith(".html") || name.endsWith(".htm") ? "text/html" :
    name.endsWith(".txt") ? "text/plain" : null;
  if (!contentType) { note("Choose an HTML or text file."); return; }
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    let binary = "";
    for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
    const result = await post("/api/pages", {
      title: $("page-title").value, description: $("page-description").value,
      content_type: contentType, content_base64: btoa(binary), confirmed_public_copy: $("public-copy").checked,
    });
    $("publish-form").reset();
    note("Dev page created. Preview it before release.");
    await refresh();
    $("mine").querySelector(`[data-page="${result.id}"] .poster`)?.focus();
  } catch (error) { note(error.message); }
});

$("view-icons").addEventListener("click", () => setView("icons"));
$("view-thread").addEventListener("click", () => setView("thread"));
refresh().catch((error) => note(error.message));
