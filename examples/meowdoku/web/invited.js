// "You've been invited" (server: invitations.py): /invited.html#code=CODE. The code is read from the fragment (never sent
// to a server by the browser), taken out of the address bar at once, checked, and used once to register and sign in.
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  function say(text, cls) { $("status").textContent = text || ""; $("status").className = cls || "mut"; }
  // A dead end (no code, a code no longer valid) says why and links the Register page's invitation form, where a
  // whole link or a bare code can be pasted again.
  function deadEnd(text) {
    var lead = $("lead"), link = document.createElement("a");
    lead.textContent = text + " ";
    lead.className = "bad";
    link.href = "/register.html#code-form";
    link.textContent = "Paste an invitation link or code";
    lead.appendChild(link);
    lead.appendChild(document.createTextNode("."));
    return link;
  }
  function post(path, body) {
    return fetch(path, { method: "POST", credentials: "same-origin", cache: "no-store",
                         headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
      .then(function (r) { return r.json().catch(function () { return {}; }).then(function (b) { b.status = r.status; return b; }); });
  }

  var hash = new URLSearchParams(location.hash.slice(1)), query = new URLSearchParams(location.search);
  var code = (hash.get("code") || query.get("code") || "").trim();
  if (hash.has("code") || query.has("code")) history.replaceState(null, "", location.pathname);   // the code leaves the address bar

  if (!code) {
    deadEnd("This link has no invitation code. Ask the person who invited you for the whole link.");
    return;
  }
  post("/api/invitations/check", { code: code }).then(function (answer) {
    if (answer.status === 404) return deadEnd(answer.error || "This invitation is not valid.");
    if (answer.status !== 200) { $("lead").textContent = answer.error || "This invitation could not be checked."; $("lead").className = "bad"; return; }
    $("lead").textContent = answer.inviter + " invited you. Choose a username and password to finish registering.";
    $("chain").textContent = "Invitation chain: " + answer.chain.slice().reverse().join(" → ") + " → you. " +
      "The link works until " + new Date(answer.expires * 1000).toLocaleString() + ".";
    $("finish").hidden = false;
    $("username").focus();
  }, function () { $("lead").textContent = "The server could not be reached. Try the link again in a moment."; });

  $("form").addEventListener("submit", function (event) {
    event.preventDefault();
    if ($("password").value !== $("password2").value) return say("The two passwords differ.", "bad");
    $("submit").disabled = true;
    say("Registering...");
    post("/api/invitations/redeem", { code: code, username: $("username").value.trim(), password: $("password").value })
      .then(function (answer) {
        $("submit").disabled = false;
        if (answer.status === 404) {
          $("password").value = ""; $("password2").value = ""; $("finish").hidden = true; say("");
          // The hidden form held keyboard focus: move it to the recovery link so it stays reachable.
          deadEnd(answer.error || "This invitation is no longer valid.").focus();
          return;
        }
        if (answer.status !== 201) return say(answer.error || "Not registered.", "bad");
        $("password").value = ""; $("password2").value = "";
        $("finish").hidden = true;
        $("lead").textContent = "Welcome, " + answer.account.username + ". You are registered and signed in.";
        say("Next: your profile, or the home page.", "ok");
        var links = document.createElement("p");
        links.innerHTML = '<a href="/profile.html">Your profile</a> · <a href="/">Home</a>';
        $("status").after(links);
      }, function () { $("submit").disabled = false; say("The server could not be reached. Try again.", "bad"); });
  });
})();
