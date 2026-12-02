"""In-page "Sign in" links return the visitor to the page they came from.

Issue b3491597f7054ecfad1f6be34bb1dead.  login.js accepts ?next= (same-site paths
only), and site-nav.js, which Apache injects into every page, points the page's
own /login.html links to signInHref() when the visitor is signed out.  Links whose
form is for people without an account are marked data-signin-plain and stay plain.
No JavaScript engine is installed on this machine, so this reads the source.
"""
from __future__ import annotations

from pathlib import Path
import re

WEB = Path(__file__).resolve().parents[1] / "examples" / "meowdoku" / "web"
PLAIN_PAGES = {"register.html", "invited.html"}


def _signed_out_block(nav: str) -> str:
    start = nav.index("if (!who.signed_in) {")
    end = nav.index("return;", start)
    return nav[start:end]


def test_signed_out_nav_points_page_sign_in_links_back_here():
    block = _signed_out_block((WEB / "site-nav.js").read_text(encoding="utf-8"))
    assert "a[href=\"/login.html\"]:not([data-signin-plain])" in block
    assert "setAttribute(\"href\", signInHref())" in block


def test_only_account_less_forms_keep_a_plain_sign_in_link():
    for page in sorted(WEB.glob("*.html")):
        links = re.findall(r"<a\b[^>]*href=\"/login\.html\"[^>]*>", page.read_text(encoding="utf-8"))
        for link in links:
            plain = "data-signin-plain" in link
            assert plain == (page.name in PLAIN_PAGES), f"{page.name}: {link}"
