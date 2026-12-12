"""The dispatch probe names the handler that answered, signed in as an admin (case 8a42e65c, ticket 6984667b)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from meowdoku_dispatch_probe import DispatchProbe  # noqa: E402


def test_probe_names_the_handler_and_the_fallthrough():
    with DispatchProbe() as probe:
        who = probe.request("GET", "/api/whoami")
        assert who.status == 200, who.body
        assert who.json()["role"] == "admin"                 # the fixture account is signed in with its role
        assert who.called("Handler._whoami"), who.calls

        logout = probe.request("POST", "/api/account/logout")
        assert logout.status == 200, logout.body
        again = probe.request("GET", "/api/whoami")          # each request gets its own session
        assert again.json()["role"] == "admin"

        index = probe.request("GET", "/api/index")
        assert index.status == 200 and index.called("routes:index_route"), index.calls

        unknown = probe.request("POST", "/api/no-such-endpoint-for-the-probe")
        assert unknown.status == 404 and unknown.json() == {"error": "unknown endpoint"}
        assert not unknown.called("Handler._whoami") and not unknown.called("routes:index_route")

        guest = probe.request("GET", "/api/profile/me", signed_in=False)
        assert guest.status == 401                           # signed out, the guest gate refuses before any handler


def test_probe_restores_the_thread_profile():
    import threading
    before = threading.getprofile() if hasattr(threading, "getprofile") else None
    with DispatchProbe() as probe:
        probe.request("GET", "/api/whoami")
    after = threading.getprofile() if hasattr(threading, "getprofile") else None
    assert after is before


def test_probe_wires_what_main_wires():
    """main() gives Sessions its profiles, job registry and lifecycle; without them these handlers dropped the connection."""
    with DispatchProbe() as probe:
        lifecycle = probe.request("GET", "/api/lifecycle")
        assert lifecycle.status == 200 and "boot" in lifecycle.json(), lifecycle.body
        assert lifecycle.called("Handler._lifecycle_get"), lifecycle.calls

        profile = probe.request("GET", "/api/profile")
        assert profile.status == 200 and "player" in profile.json(), profile.body
        assert profile.called("server:Table.profile"), profile.calls   # the table answered, not a look-alike dict

        jukebox = probe.request("GET", "/api/radio/jukebox")
        assert jukebox.status == 200, jukebox.body
        assert jukebox.called("Handler._radio_jukebox"), jukebox.calls
