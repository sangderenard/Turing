"""Keep the declared static export complete for the existing Studio module graph."""
from pathlib import Path
import ast
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "examples/meowdoku/web"
IMPORT = re.compile(r"""(?:\bfrom\s*|\bimport\s*\(\s*|\bimport\s*)["'](\.[^"']+)["']""")
# compute.js loads this generated compiler product only for the selected WASM lane.
GENERATED = {"turing-wasm-shell.js"}


def declared_exports():
    tree = ast.parse((WEB.parent / "web_export.py").read_text(encoding="utf-8"))
    return {item.value for node in ast.walk(tree)
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name)
            and node.target.id in {"name", "asset"} and isinstance(node.iter, ast.Tuple)
            for item in node.iter.elts if isinstance(item, ast.Constant)
            and isinstance(item.value, str)}


def studio_module_graph():
    pending = [WEB / "marble_studio.js"]
    seen = set()
    while pending:
        path = pending.pop().resolve()
        name = path.relative_to(WEB.resolve()).as_posix()
        if name in seen or name in GENERATED:
            continue
        seen.add(name)
        assert path.is_file(), name
        for spec in IMPORT.findall(path.read_text(encoding="utf-8")):
            dependency = path.parent / spec.split("?", 1)[0]
            if dependency.suffix == ".js":
                pending.append(dependency)
    return seen


def published_product_files():
    tree = ast.parse((ROOT / "tools/publish_marble_studio_product.py").read_text(encoding="utf-8"))
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "MODULES":
                names.update(node.value.func.value.value.split())
            elif node.targets[0].id == "NOTICES":
                names.update(item.value for item in node.value.elts)
    return names


class StudioWebExports(unittest.TestCase):
    def test_studio_module_graph_is_exported(self):
        seen = studio_module_graph()
        self.assertFalse(seen - declared_exports(),
                         "Unpublished Studio imports: " + str(sorted(seen - declared_exports())))

    def test_studio_module_graph_is_in_the_published_product(self):
        # tools/publish_marble_studio_product.py copies a fixed list; a module missing there 404s in the product.
        published = published_product_files()
        missing = studio_module_graph() - published
        self.assertFalse(missing, "Studio imports missing from the published product: " + str(sorted(missing)))
        self.assertIn("MEDIABUNNY_LICENSE.txt", published)

    def test_light_table_modules_are_exported(self):
        self.assertTrue({"marble_optics_station.js", "marble_table_setup_view.js"} <= declared_exports())

    def test_header_and_sql_issue_page_are_exported(self):
        self.assertTrue({"site-nav.js", "issues.html", "issues.js"} <= declared_exports())
        header = (WEB / "site-nav.js").read_text(encoding="utf-8")
        self.assertIn('/issues.html?new=1&source=', header)
        self.assertNotIn('gameButton.click()', header,
                         "A frozen game may still submit its report form to legacy /api/tickets")
        self.assertIn('/api/issues', (WEB / "issues.js").read_text(encoding="utf-8"))

    def test_issue_page_reports_status_of_a_non_json_error(self):
        # A 502/504 HTML page from the proxy must not surface as a JSON SyntaxError on the page that reports problems.
        source = (WEB / "issues.js").read_text(encoding="utf-8")
        request = source[source.index("async function request("):source.index("function status(")]
        self.assertNotIn("const result = await response.json();", request)
        self.assertIn("try { result = await response.json(); }", request)
        self.assertIn("HTTP ${response.status}", request)

    def test_leaving_the_issue_form_drops_the_new_flag(self):
        # ?new=1 opens the form once; after Submit or Cancel a reload must not reopen it,
        # and only "new" is removed (id and other parameters stay).
        source = (WEB / "issues.js").read_text(encoding="utf-8")
        helper = source[source.index("function consumeNewFlag("):source.index('byId("create-form").onsubmit')]
        self.assertIn('url.searchParams.delete("new")', helper)
        self.assertIn("window.history.replaceState(", helper)
        self.assertNotIn("searchParams.set(", helper)
        submit = source[source.index('byId("create-form").onsubmit'):source.index('byId("new-ticket").onclick')]
        self.assertIn("consumeNewFlag();", submit[:submit.index("catch (error)")])
        cancel = source[source.index('byId("cancel").onclick'):source.index('byId("refresh").onclick')]
        self.assertIn("consumeNewFlag();", cancel)

    def test_issue_page_sign_in_returns_to_the_report(self):
        # The header's "Report issue" lands a signed-out visitor on issues.html?new=1&source=...;
        # the Sign in link must carry that address as ?next= so login.js brings them back to the form.
        page = (WEB / "issues.html").read_text(encoding="utf-8")
        self.assertIn('<a id="signin-link" href="/login.html">', page)
        source = (WEB / "issues.js").read_text(encoding="utf-8")
        self.assertIn('byId("signin-link").href = "/login.html?next=" + encodeURIComponent('
                      'location.pathname + location.search + location.hash);', source)
        self.assertIn('new URLSearchParams(location.search).get("next")',
                      (WEB / "login.js").read_text(encoding="utf-8"))

    def test_files_page_explains_a_missing_message_permission(self):
        # /api/user-files is refused without "message"; a signed-in account lacking it must get the reason,
        # not the upload form and file list, and refresh() must not run for it.
        source = (WEB / "files.js").read_text(encoding="utf-8")
        main = source[source.index('const who = await json("/api/whoami");'):]
        guard = main.index('} else if (!(who.capabilities || []).includes("message")) {')
        branch = main[guard:main.index("} else {", guard)]
        self.assertIn("needs the message permission", branch)
        self.assertIn('$("file-key-box").hidden = true;', branch)
        self.assertNotIn("refresh()", branch)
        self.assertNotIn('$("upload-box").hidden = false', branch)
        self.assertLess(guard, main.index('$("upload-box").hidden = false;'))
        self.assertLess(guard, main.index("await refresh();"))
        self.assertIn('link("My files", "/files.html", caps.has("message"))',
                      (WEB / "site-nav.js").read_text(encoding="utf-8"))

    def test_invite_list_error_stays_out_of_the_make_status_line(self):
        # #sent answers the make attempt; render() runs right after "Invitation made", so a failed list read
        # must be shown in the list table, never written over that line (ticket a0756167, case c2320746).
        source = (WEB / "invite.js").read_text(encoding="utf-8")
        start = source.index("async function render() {")
        render = source[start:source.index("\nfunction show(", start)]
        self.assertNotIn('$("sent")', render)
        failure = render[render.index('request("/api/invitations")'):render.index("return;")]
        self.assertIn("list.replaceChildren();", failure)
        self.assertIn("Your invitations could not be read: ${error.message}", failure)
        self.assertIn("cell.textContent =", failure)
        submit = source[source.index('$("form").addEventListener("submit"'):]
        self.assertLess(submit.index('"Invitation made: its link and code are shown below."'),
                        submit.index("await render();"))


if __name__ == "__main__":
    unittest.main()
