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


def test_probe_exit_survives_a_locked_temp_file():
    """Ticket 6edc3d12: a file Windows keeps locked in the temp dir must not fail __exit__ (it is named instead)."""
    import os
    import pytest
    probe = DispatchProbe()
    root = held = real_cleanup = None
    try:                                             # one finally around both context managers: if __exit__ or
        with pytest.warns(RuntimeWarning, match="dispatch probe left"):   # the warns check fails, the handle
            with probe:                              # still closes and the real cleanup still runs
                root = pathlib.Path(probe._tmp.name)
                real_cleanup = probe._tmp.cleanup

                def locked_cleanup():                # what Python 3.11 raises for a loaded DLL on Windows
                    raise PermissionError(13, "Access is denied", str(root / "palette_scorer.dll.tmp"))
                probe._tmp.cleanup = locked_cleanup
                probe.request("GET", "/api/whoami")
                held = open(root / "held.bin", "wb")  # on Windows this file really cannot be unlinked while open
        if os.name == "nt":
            assert str(root / "held.bin") in probe.left_behind, probe.left_behind
        assert not (root / "web").exists()           # everything that could go, went
    finally:
        if held is not None:
            held.close()
        if real_cleanup is not None:                 # partial setup: nothing to clean before the dir existed
            real_cleanup()
    assert not root.exists()


def test_probe_exit_leaves_nothing_when_nothing_is_locked():
    probe = DispatchProbe()
    with probe:
        root = pathlib.Path(probe._tmp.name)
    assert probe.left_behind == [] and not root.exists()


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
