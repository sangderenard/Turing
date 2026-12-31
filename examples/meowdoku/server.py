"""The Meowdoku web server: the Python state machines behind the WebGL page.

    python examples/meowdoku/server.py --port 8766 --bind 0.0.0.0

Serves ``build/meowdoku/web`` (the exported page, shaders, assets and the
prebaked board database) and a JSON API over the games in ``games.py``:

    GET  /api/catalog                      -> games, Meowdoku levels and boards
    POST /api/new     {"game": "meowdoku", "id": "<board id>"}
                      {"game": "chess"|"checkers"} | {"game": "wordle", "seed": 3}
    POST /api/action  {"type": "cell", "r", "c", "button"} | {"type": "text", "text"}
                      | {"type": "submit"|"backspace"|"undo"|"reset"|"give_up"}
                      | {"type": "tick", "move_axis", "fire"}  (free-board games)
                      | {"type": "autopilot", "on": true|false}  (entity games: the trained policy
                        in ``autopilot.py`` supplies each tick's controls; state field ``autopilot``)
                      | {"type": "worldwalk_goto"|"worldwalk_stop"|"worldwalk_tool"|"worldwalk_place"
                        |"worldwalk_here", ...}  (World Walk: click to walk, build tiles; see ``WorldWalk``)
    GET  /api/state
    POST /api/profile {"name": "..."}      -> pick this session's player profile
    GET  /api/profile                      -> the profile, and the current game's top scores
    POST /api/account/signup {"username","password", alpha agreement}  -> create a real login, own this browser's content
    POST /api/account/preview {}  -> seven-day read-only cookie account
    POST /api/account/keep {"username","password", alpha agreement}  -> keep the preview
    POST /api/account/login  {"username","password"}  -> real login (accounts.py; separate from /api/profile)
    POST /api/account/logout {}
    GET  /api/account/me                   -> the logged-in account, or null
    GET  /api/account/assets               -> this account's owned marble designs/photos + migrated profile

Finished games (``Game.result()``) are recorded on the session's profile
(``profiles.py``); every state carries ``player`` and that game's ``record``.

Every call returns the game's state (see ``games.py``); the page animates
the difference between states.  Meowdoku runs the dt-system law through
``MeowdokuSession``; the server never renders anything.
"""
from __future__ import annotations

import argparse
import base64
import os
import json
import io
import re
import secrets
import sqlite3
import struct
import sys
import threading
import tempfile
import time
from decimal import Decimal, InvalidOperation
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from meowdoku.games import Checkers, Chess, ChessArena, ChessVsNet, LichessGame, MeowdokuGame, Wordle  # noqa: E402
from meowdoku.invaders import SpaceInvaders  # noqa: E402
from meowdoku.scroller import BulletScroller  # noqa: E402
from meowdoku.delve import Delve  # noqa: E402
from meowdoku.platformer import Platformer  # noqa: E402
from meowdoku.sidescroller import SideScroller  # noqa: E402
from meowdoku.tilequest import TileQuest  # noqa: E402
from meowdoku.boardwalk import Boardwalk  # noqa: E402
from meowdoku.worldwalk import WorldWalk  # noqa: E402
from meowdoku.fountain import FountainGame  # noqa: E402
from meowdoku.fountain_game import FountainGame as Fountain3DGame  # noqa: E402  (the 3-D fountain: its own law, products and page controls)
from meowdoku.marble_madness import MarbleMadness  # noqa: E402
from meowdoku.purrline import Purrline  # noqa: E402
from meowdoku.mobroad import Mobroad  # noqa: E402  (the road-defence mob shooter: the fountain law as the mob, an entity law for the shooters)
from meowdoku.profiles import Profiles  # noqa: E402
from meowdoku.realtime_socket import SnapshotEncoder, accept_key, frame, read_frame  # noqa: E402
from meowdoku import share as share_mod  # noqa: E402  (share links and the view-only live stream)
from meowdoku import lifecycle as lifecycle_mod  # noqa: E402  (restart announcements, session save/restore, launch record)
from meowdoku import logring as logring_mod  # noqa: E402  [LOG] (size-capped text log ring behind /api/log)
from meowdoku import private_record as private_mod  # noqa: E402  [PRIVATE] IP/email/user-agent tokens; raw values for private_read only
from meowdoku import issue_tickets as issue_tickets_mod  # Account-owned SQL incidents, separate from workspace reviews.
from meowdoku import ticket_research as ticket_research_mod  # Research cases and development briefs.
from meowdoku import tickets as tickets_mod  # noqa: E402  [TICKETS] persisted client/server diagnostic reports
from meowdoku import startup as startup_mod  # noqa: E402  [LOADING] (bind first; per-product readiness)
from meowdoku import loading_anim as anim_mod  # noqa: E402  [LOADING] (the reduced loading animation's store and validator)
from meowdoku import obj_assets as obj_assets_mod
from meowdoku import marble_objects as marble_objects_mod  # noqa: E402  [MARBLE] immutable saved designs
from meowdoku import marble_photo as marble_photo_mod  # noqa: E402  [MARBLE PHOTO] Spectral worker process
from meowdoku import access as access_mod  # noqa: E402  [ACCESS] (origin -> tier: lan/dns/ip -> edit/dev/play/shader)
from meowdoku import login_guard as login_guard_mod  # noqa: E402  [LOGIN] brute-force limits for /api/account/login
from meowdoku import accounts as accounts_mod  # noqa: E402  [ACCOUNTS] real password login, SQLite-backed, separate from profiles.py
from meowdoku.oauth_mcp import OAuthMCP
from meowdoku import proxy_trust as proxy_trust_mod  # noqa: E402  [PROXY] client origin/scheme from a trusted reverse proxy only
from meowdoku import authz as authz_mod  # noqa: E402  [AUTHZ] roles + capabilities over the origin tiers
from meowdoku import llm_registration as llm_registration_mod  # noqa: E402  [LLM REGISTRATION] an agent registers as a member
from meowdoku import permission_groups as permission_groups_mod
from meowdoku import lowering_library as lowering_mod  # noqa: E402  [LOWERINGS] catalogued, leased lowerings of each core
from meowdoku import listing as listing_mod  # noqa: E402  [LISTING] /browse/<root>/...: the interactive directory listing
from meowdoku.rest_api import routes as shared_rest   # noqa: E402  SpeakToMe owns shared HTTP contracts
from meowdoku.rest_api import reports as shared_reports
from meowdoku.rest_api import groups as shared_groups
from meowdoku import account_content
from meowdoku import kit_registry
from meowdoku import graph_link, play_identity, play_link
from meowdoku import authored_pages, publication_reconciliation as page_releases
from meowdoku.game_pages import GAMES
from meowdoku.rest_api import catalog as shared_catalog   # noqa: E402  the declared REST index (None on an older checkout)
from meowdoku import experience_reports as experience_reports_mod
from meowdoku import messaging as messaging_mod         # noqa: E402  [MESSAGES] user-to-user messaging tables and long poll
from meowdoku import user_files as user_files_mod         # noqa: E402  [USER FILES] account-owned uploads; message subjects grant reads
from meowdoku import agent_workspace as agent_workspace_mod  # noqa: E402
from meowdoku import agent_decisions as agent_decisions_mod  # noqa: E402  [DECISIONS]
from meowdoku import agent_guidance as agent_guidance_mod  # noqa: E402  [GUIDANCE]
from meowdoku import agent_runs as agent_runs_mod  # noqa: E402
from meowdoku import agent_execution as agent_execution_mod  # noqa: E402
from meowdoku import agent_training_arena as agent_training_arena_mod  # noqa: E402
from meowdoku import alpaca_credentials as alpaca_credentials_mod  # noqa: E402  [PAPER CREDENTIALS] secret-state only
from meowdoku import market_data as market_data_mod       # noqa: E402  [MARKETS] read-only Alpaca paper data
from meowdoku import paper_arena as paper_arena_mod
from meowdoku import qualification_runs as qualification_runs_mod
from meowdoku import paper_broker as paper_broker_mod
from meowdoku import paper_mock as paper_mock_mod
from meowdoku import paper_policies as paper_policies_mod
from meowdoku import profile_dashboard as profile_mod    # noqa: E402  [PROFILE] read-only profile page: me, instances + git state, leases, log tails
from meowdoku import worldmap as worldmap_mod      # noqa: E402  [WORLDMAP] repository world maps: index + map.json, read-only
from meowdoku import agent_presence as agent_presence_mod  # noqa: E402  observed agent activity
from meowdoku import nodus_service as nodus_mod    # noqa: E402  [NODUS] read-only view of a running Nodus canvas host's console
from meowdoku import math_jobs as math_jobs_mod         # noqa: E402  [MATHLAB] the math-lab job table and its one worker
from meowdoku import divider_intake as divider_intake_mod  # noqa: E402  [DIVIDER] source-divider intake and status (no worker)
from meowdoku.state_paths import StatePaths  # noqa: E402  [STATE] every state path (--state-dir; default = the old build/meowdoku layout)

WEB_DIR = ROOT / "build" / "meowdoku" / "web"
PRODUCT_WAIT_SECONDS = 90       # [LOADING] how long a request for a building product file waits before "503, retry"
PROFILES = ROOT / "build" / "meowdoku" / "profiles.json"


class Table:
    """One game at a time, picked from the catalog."""

    def __init__(self, web_dir: Path, profiles: Profiles | None = None):
        self.web_dir = web_dir
        self.profiles = profiles
        self.player: str | None = None       # this session's profile name
        self.player_token: str | None = None # the browser's long-lived player token (cookie)
        self.last_award: dict | None = None  # points from the last finished game
        self.bank_start: dict = {}           # a puzzle's banked power-ups at its start
        self.free_start: dict = {}           # ... and its free ones (stock + ongoing extras)
        self.recorded = None                 # the game object whose result is on the profile
        self.lock = threading.RLock()
        database = json.loads((web_dir / "boards.json").read_text(encoding="utf-8"))
        self.boards = {board["id"]: board for board in database["boards"]}
        self.levels = database["levels"]
        self.game = None
        self.rt_seq = 0                      # [LIVEVIEW] real-time ticks landed on this table (a viewer socket sends a snapshot when it moves)
        self.chess_clock = None              # the time control the player last picked (chess against the network)

    def catalog(self) -> dict:
        return {
            "games": list(GAMES),
            "meowdoku": {"levels": self.levels,
                         "boards": [{"id": b["id"], "level": b["level"], "type": b["type"], "n": b["n"]} for b in self.boards.values()]},
        }

    def new(self, payload: dict) -> dict:
        kind = str(payload.get("game", "meowdoku"))
        # A streak game left unsolved breaks its success streak.
        previous = self.game
        if (self.profiles is not None and self.player and previous is not None
                and getattr(previous, "game", None) in ("meowdoku", "wordle")
                and self.recorded is not previous and getattr(previous, "moves", 0) > 0):
            self.profiles.break_streak(self.player, previous.game)
        # Games are views; the learner and the Lichess client are process-wide
        # background workers that a mode switch never stops.
        if kind == "meowdoku":
            self.game = MeowdokuGame(self.boards[str(payload["id"])], **({"palette": str(payload["palette"])} if payload.get("palette") else {}))
            # The player's banked power-ups and any ongoing extras join the tray.
            if self.profiles is not None and self.player:
                bank, bonus = self.profiles.start_puzzle(self.player)
                self.bank_start = {k: int(bank.get(k, 0)) for k in self.game.stock}
                self.free_start = {k: self.game.stock[k] + int(bonus.get(k, 0)) for k in self.game.stock}
                for k in self.game.stock:
                    self.game.stock[k] = self.free_start[k] + self.bank_start[k]
        elif kind == "chess":
            self.game = Chess("chess")
        elif kind == "checkers":
            self.game = Checkers("checkers")
        elif kind == "wordle":
            self.game = Wordle(int(payload.get("seed", 0)), str(payload.get("dictionary") or "builtin"),
                               int(payload.get("length") or 5))
        elif kind == "chess_arena":
            self.game = ChessArena(parallel=int(payload.get("parallel", 4)), lock=self.lock)   # the learner is one per process; 4 searched games
        elif kind == "chess_vs_net":
            self.game = ChessVsNet(clock=payload.get("clock") or self.chess_clock)
            self.game.lock = self.lock       # the network's search lands its move under this table's lock
        elif kind == "lichess":
            self.game = LichessGame()
        elif kind == "space_invaders":
            self.game = SpaceInvaders(aspect=float(payload.get("aspect") or 0.0))
        elif kind == "bullet_hell":
            # The player starts at the level after the highest they have defeated.
            start = 1 + (self.profiles.level(self.player, "bullet_hell") if self.profiles else 0)
            self.game = BulletScroller(aspect=float(payload.get("aspect") or 0.0), level=start)
        elif kind == "platformer":
            self.game = Platformer(aspect=float(payload.get("aspect") or 0.0))
        elif kind == "delve":
            self.game = Delve(aspect=float(payload.get("aspect") or 0.0))
        elif kind == "side_scroller":
            self.game = SideScroller(aspect=float(payload.get("aspect") or 0.0))
        elif kind == "tilequest":
            self.game = TileQuest(aspect=float(payload.get("aspect") or 0.0))
        elif kind == "boardwalk":
            self.game = Boardwalk(aspect=float(payload.get("aspect") or 0.0))
        elif kind == "worldwalk":
            self.game = WorldWalk(aspect=float(payload.get("aspect") or 0.0))
        elif kind == "fountain":
            self.game = FountainGame(aspect=float(payload.get("aspect") or 0.0) or None)       # the page runs the law; the server holds phase, seed, image
        elif kind == "fountain3d":
            self.game = Fountain3DGame(aspect=float(payload.get("aspect") or 0.0) or None)
        elif kind == "marble_madness":
            self.game = MarbleMadness(aspect=float(payload.get("aspect") or 0.0) or None)
        elif kind == "tipjar":
            from meowdoku import tipjar            # the watch-only Bitcoin tip jar on the 3-D fountain (build/meowdoku/tipjar.json; else a DEMO)
            self.game = tipjar.TipJarGameClass()(aspect=float(payload.get("aspect") or 0.0) or None)
        elif kind == "purrline":
            self.game = Purrline(aspect=float(payload.get("aspect") or 0.0))
        elif kind == "mobroad":
            self.game = Mobroad(aspect=float(payload.get("aspect") or 0.0), size=str(payload.get("size") or "4k"))
        else:
            raise ValueError(f"unknown game {kind!r}")
        self.new_payload = dict(payload)        # LIFECYCLE: what rebuilds this game after a restart (lifecycle.dump_table)
        self.apply_hero()
        return self.state()

    def apply_hero(self) -> None:
        """A platformer-style game draws the player's chosen character (the profile's ``avatar`` setting)."""
        if hasattr(self.game, "set_hero") and self.profiles is not None and self.player:
            avatar = ((self.profiles.inventory(self.player) or {}).get("settings") or {}).get("avatar")
            if avatar:
                self.game.set_hero(avatar)

    def action(self, payload: dict) -> dict:
        if self.game is None:
            raise ValueError("no game: POST /api/new first")
        kind = str(payload.get("type"))
        from meowdoku import idle_trainer
        idle_trainer.touch()                            # play is on: the background trainer waits
        if kind == "cell":
            self.game.cell(int(payload["r"]), int(payload["c"]), str(payload.get("button", "primary")))
        elif kind == "text":
            self.game.text(str(payload.get("text", "")))
        elif kind == "tick":
            if hasattr(self.game, "control"):
                self.game.control(payload)          # the held controls ride on the tick
            if hasattr(self.game, "tick"):
                self.game.tick()
        elif kind.startswith("fountain_") or kind.startswith("marble_") or kind.startswith("worldwalk_") or kind.startswith("delve_"):
            if not hasattr(self.game, "do"):
                raise ValueError("this game takes no such action")
            self.game.do(payload)
        elif kind == "clock":
            if not isinstance(self.game, ChessVsNet):
                raise ValueError("only chess against the network has a clock")
            self.chess_clock = str(payload.get("name", ""))
            self.game.set_clock(self.chess_clock)           # a new time control restarts the game
        elif kind == "autopilot":
            if not hasattr(self.game, "set_autopilot"):
                raise ValueError("this game has no autopilot")
            self.game.set_autopilot(bool(payload.get("on")))    # the compiled policy plays; the page keeps drawing
        elif kind == "pilot_arch":
            from meowdoku import autopilot, pilot_decl
            name = getattr(self.game, "game", None)
            if name not in pilot_decl.DECLS:
                raise ValueError("this game has no declared autopilot networks")
            pilot_decl.set_arch(name, str(payload.get("arch")))          # token net or simple graph net, per game
            autopilot._PILOT_WEIGHTS.pop(name, None)
            if self.game.autopilot:
                self.game.set_autopilot(True)                             # re-attach the chosen network's weights
        elif kind == "demo_learning":
            from meowdoku import autopilot
            if getattr(self.game, "game", None) not in autopilot.FEATURE_FUNCTIONS:
                raise ValueError("this game has no autopilot to teach")
            autopilot.DEMO_LEARNING[self.game.game] = bool(payload.get("on"))
            autopilot._save_learning()
        elif kind == "layout":
            if hasattr(self.game, "layout"):
                self.game.layout(float(payload.get("aspect") or 0.0))
        elif kind == "move":
            if not hasattr(self.game, "uci_move") or getattr(self.game, "input", "") == "watch":
                raise ValueError("this game takes no typed moves")
            self.game.uci_move(payload.get("uci", ""))
        elif kind in ("arena_save", "arena_stop", "arena_resume"):
            if not isinstance(self.game, ChessArena):
                raise ValueError("not the chess arena")
            {"arena_save": self.game.learner.save, "arena_stop": self.game.learner.stop,
             "arena_resume": self.game.learner.resume}[kind]()
        elif kind in ("lichess_pause", "lichess_resume"):
            if not isinstance(self.game, LichessGame) or self.game.client is None:
                raise ValueError("Lichess mode is not connected")
            if kind == "lichess_pause":
                self.game.client.pause_at_idle()
            else:
                self.game.client.resume()
        elif kind == "hint":
            self.game.hint()
        elif kind == "power":
            power = str(payload.get("kind", ""))
            self.game.power(power)
            # Free power-ups go first; past them, each one used spends the bank.
            if self.profiles is not None and self.player and power in self.bank_start:
                used = self.free_start[power] + self.bank_start[power] - self.game.stock[power]
                self.profiles.set_bank(self.player, power, self.bank_start[power] - max(0, used - self.free_start[power]))
        elif kind == "buy":
            if self.profiles is None or not self.player:
                raise ValueError("no player")
            self.profiles.buy(self.player, str(payload.get("item", "")))
        elif kind == "settings":
            if self.profiles is not None and self.player and isinstance(payload.get("values"), dict):
                self.profiles.save_settings(self.player, payload["values"])
            if hasattr(self.game, "set_hero") and isinstance(payload.get("values"), dict) and "avatar" in payload["values"]:
                self.game.set_hero(payload["values"]["avatar"])
        elif kind == "place":                                        # [MOBROAD] a tower dropped on the field: the game decides validity and cost
            if not hasattr(self.game, "place"):
                raise ValueError("this game has no placeables")
            self.game.place(payload)
        elif kind == "palette":
            self.game.set_palette(str(payload.get("name", "")))
        elif kind == "mode":
            if not hasattr(self.game, "set_mode"):
                raise ValueError("this game has no modes")
            self.game.set_mode(str(payload.get("name", "")), bool(payload.get("on")))
        elif kind in ("submit", "backspace", "undo", "reset", "give_up"):
            getattr(self.game, kind)()
            if kind in ("undo", "reset"):
                self.recorded = None if self.game.result() is None else self.recorded
        else:
            raise ValueError(f"unknown action {kind!r}")
        return self.state()

    def state(self) -> dict:
        st = self.game.state() if self.game is not None else {"game": None}
        self._record()
        if self.profiles is not None and self.game is not None:
            st["player"] = self.player
            st["record"] = self.profiles.best(self.player, self.game.game)
            st["inventory"] = self.profiles.inventory(self.player)
            st["award"] = self.last_award
        return st

    def _record(self) -> None:
        """Put a finished game's result on the player's profile, once."""
        if self.profiles is None or self.player is None or self.game is None or self.recorded is self.game:
            return
        result = self.game.result()
        if result is not None:
            self.profiles.record(self.player, self.game.game, result)
            self.last_award = self.profiles.award(self.player, self.game.game, result)
            if result.get("won") and result.get("level"):
                self.profiles.defeated(self.player, self.game.game, int(result["level"]))
            self.recorded = self.game

    def set_player(self, payload: dict) -> dict:
        self.player = self.profiles.ensure(str(payload.get("name", "")))
        if self.player_token:
            self.profiles.bind(self.player_token, self.player)     # this browser is now that player
        return self.profile()

    def profile(self) -> dict:
        game = self.game.game if self.game is not None else None
        return {"player": self.player, "profile": self.profiles.profile(self.player),
                "game": game, "leaderboard": self.profiles.leaderboard(game) if game else []}


# Browsers scope cookies by host, not port: two servers on one host (live 8766
# and dev 8767) sharing one cookie name overwrite each other's session token on
# every request, so each sees "no game" and the page restarts in a loop.  The
# default port keeps the historical name; any other port gets its own.
COOKIE = "meowdoku_session"
PLAYER_COOKIE = "meowdoku_player"      # the long-lived player identity (per port, like COOKIE)
PLAYER_COOKIE_SECONDS = 2 * 365 * 24 * 3600
SESSION_IDLE_SECONDS = 2 * 3600
# [LOGIN] the tier a signed-in account lifts a shader-tier request to, by its role (_classify; account_admin uses it too)
SHADER_LIFT = {"member": "play", "dev": "dev", "service": "play", "operator": "dev", "intern": "play", "admin": "edit"}
# [NEWSLETTER] the writes a read-only preview (trial) account may make there: submit, and with the article's key edit,
# withdraw or verify. A preview is never an operator, so newsletter.py keeps every such article pending for review;
# decide stays outside this pattern and is refused with the other preview writes.
_TRIAL_NEWSLETTER_POST = re.compile(r"/api/newsletter(?:/[0-9a-f]{32}/(?:edit|withdraw|verify))?")
ACCOUNT_COOKIE = "meowdoku_account"    # a real login session token (accounts.py) -- distinct from
PREVIEW_RECOVERY_COOKIE = "meowdoku_look_return"
                                       # both COOKIE (game-table) and PLAYER_COOKIE (passwordless name)


class FederationUnavailable(Exception):
    """[FEDERATE] this server fronts no Nodus instance (or its canvas is missing); the message is the refusal reason."""


class Sessions:
    """session token -> that client's own Table; idle ones expire."""

    def __init__(self, web_dir: Path, profiles: Profiles | None = None, state: StatePaths | None = None):
        self.web_dir = web_dir
        self.profiles = profiles
        self.state = state or StatePaths.legacy_at(web_dir.parent)      # [STATE] no --state-dir: everything beside web/, as before
        self.lock = threading.Lock()
        self.tables: dict[str, list] = {}       # token -> [Table, last_seen]
        self.shares = share_mod.ShareStore(self.state.shares_dir)     # build/meowdoku/shares (gitignored with build/)
        self.spectate = share_mod.Spectate()                              # owner session -> its view-only live share
        self.share_hits: dict[str, list] = {}                             # client address -> recent share POST times
        boards = json.loads((web_dir / "boards.json").read_text(encoding="utf-8"))
        self.board_count = len(boards["boards"])
        self.lifecycle = None                   # LIFECYCLE: set by main(); restores a saved session for a cookie that has a file
        self.readiness = startup_mod.Readiness()          # [LOADING] what is built, building, pending (set up by main(); an empty one never holds a request)
        self.anim = anim_mod.Store(self.state.content_dir)        # [LOADING] build/meowdoku/loading_anim.mla
        self.marble_objects = marble_objects_mod.Store(self.state.marble_objects_dir)
        # Same explicit source-root convention as glyph_start; isolated dev
        # instances must not accidentally import the shared production checkout.
        spectral_override = os.environ.get("SPECTRAL_ANALYZER_ROOT")
        self.spectral_root = Path(spectral_override).resolve() if spectral_override else ROOT.parent / "spectral-analyzer"
        if spectral_override and not self.spectral_root.is_dir():
            raise ValueError("SPECTRAL_ANALYZER_ROOT must name an existing checkout")
        from meowdoku.wave_arena_service import WaveArenaService
        self.wave_arena = WaveArenaService(self.spectral_root)
        self.marble_photos = marble_photo_mod.PhotoJobs(self.state.marble_photos_dir, self.spectral_root,
                                                        users_directory=self.state.users_dir)
        from meowdoku.client_ray_process_bridge import ClientRayProcessBridge
        self.client_ray_bridge = ClientRayProcessBridge()
        from meowdoku.living_data_cursor import CursorStore
        self.living_data_cursors = CursorStore()
        from meowdoku.living_data_static import StaticWorlds
        self.living_data_static = StaticWorlds()
        self.studio_pictures = None             # [SHOW] set by main() when a Studio Nodus destination is configured
        self.land_request = None                # [REVIEWS] set by main() when the updater's task table is reachable (--task-port)
        self.system_notify = None               # [TALK] system messages to named accounts (system.broadcast, same table)
        self.fabric_motion = None               # [FABRIC] native row host plus complete UDP frame receiver
        from meowdoku.living_data_query import GraphView
        from meowdoku import rest_api as shared_rest_loader
        # [SITE] a map as pages: rendered on first look and kept under products/site; the maps this host declares
        self.site = shared_rest_loader.site.Site(self.state.products_dir / "site", GraphView)
        self.site_maps = {"system": {"source": self.system_map, "capability": "dev_ui", "ttl": 5.0}}
        self.nodus_graph_page_port = nodus_mod.GRAPH_PAGE_PORT  # what /api/nodus/edge-samples asks
        self.nodus_ui_ports = {}  # managed instance name -> loopback Nodus UI server port
        if shared_rest_loader.manual is not None:
            self.site_maps["manual"] = {"source": shared_rest_loader.manual.as_map, "capability": "view_site", "ttl": 3600.0}
        self.tickets = tickets_mod.Store(self.state.tickets_dir)
        self.anim_busy = threading.Lock()
        self.anim_hits: dict[str, list] = {}
        self.access = access_mod.Access(self.state.access_json)   # [ACCESS] build/meowdoku/access.json (gitignored); main() may point it elsewhere
        self.anim_misses: dict[str, list] = {}            # [STUDIO] wrong owner tokens per address
        self.accounts = accounts_mod.Accounts(self.state.accounts_db)   # [ACCOUNTS] real password login
        self.accounts_db = self.state.accounts_db
        play_identity.prepare(self.accounts_db)
        public_origin = os.environ.get("SPEAKTOME_PUBLIC_ORIGIN")
        public_aliases = [x.strip() for x in os.environ.get("SPEAKTOME_PUBLIC_ORIGIN_ALIASES", "").split(",") if x.strip()]
        self.oauth_mcp = OAuthMCP(self.accounts, self.accounts_db, public_origin, SHADER_LIFT,
                                  lambda: self.route, self.state.tls_dir / "ca.crt", public_aliases) if public_origin else None
        self.radio_lock = threading.Lock()
        self.radio_control = None
        self.radio_jukebox = None
        self.radio_jukebox_runner = None
        self.mathlab_lock = threading.Lock()
        self.mathlab_worker = None                                      # [MATHLAB] set by main() unless --no-mathlab
        self.authz_policy = authz_mod.Policy.beside(self.accounts_db)           # [AUTHZ] authz_policy.json beside accounts.db
        self.instance = ""                                                      # [INSTANCE] --instance NAME (account_instances binding)
        self.route = ""                                                         # [PROXY] --route NAME: balancer stickiness cookie value
        self.obj_assets = obj_assets_mod.Store(self.state.obj_assets_dir, self.accounts, self.spectral_root)
        self.marble_objects.obj_assets = self.obj_assets

    # ---- [FEDERATE begin] what this instance promises a federating peer (see _contract_socket)
    federation_port: int | None = None          # --federation-port: the local Nodus host's 127.0.0.1 contract port (not read from the supervisor yet)
    federation_canvas: str | None = None        # --federation-canvas: the running Nodus instance's canvas file
    mail_submit = None                          # [MAIL] submit(task, message_id) to the Nodus mail table, when --mail-port is given

    def system_map(self) -> dict:
        """[SITE] the running Nodus canvas as the Living Data map: the same document GET /api/nodus/map returns."""
        import sqlite3
        from meowdoku import nodus_service as nodus_mod
        db = sqlite3.connect(Path(self.accounts_db).as_uri() + "?mode=ro", uri=True, timeout=5)
        try:
            g = nodus_mod.graph(db, self.state, None)
            g.setdefault("canvas", nodus_mod.digest(db, self.state, g["instance"]).get("canvas"))
            return nodus_mod.as_living_map(g, g["instance"], nodus_mod.ui_feeds(
                g["instance"], g["instance"] in self.nodus_ui_ports))
        finally:
            db.close()

    def introduce_agents(self, user_id: int | None = None) -> None:
        """Reconcile the site's provisioned agent contacts through messaging's contact writer."""
        db = messaging_mod.connect(self.accounts_db)
        try:
            messaging_mod.introduce_agents(db, user_id)
        finally:
            db.close()

    def federation_identity(self) -> dict:
        """{"graph_definition_digest", "api_digests", "port"} of the Nodus instance this server fronts: sha256 of its canvas file and the
        sorted ``module:entry`` pairs of every ``*.api.yaml`` under web_dir (federation_peer.identity_digests, the same function the peer
        runs).  Raises FederationUnavailable with a reason when no instance is configured (no --federation-port/--federation-canvas)."""
        from meowdoku import federation_peer
        if not self.federation_port or not self.federation_canvas:
            raise FederationUnavailable("no Nodus instance is configured for federation (--federation-port and --federation-canvas)")
        if not Path(self.federation_canvas).is_file():
            raise FederationUnavailable("the configured Nodus canvas file is missing")
        return {**federation_peer.identity_digests(self.federation_canvas, self.web_dir), "port": int(self.federation_port)}
    # ---- [FEDERATE end]

    def get(self, token: str | None) -> tuple[str, Table, bool]:
        now = time.time()
        with self.lock:
            for key in [k for k, (_, seen) in self.tables.items() if now - seen > SESSION_IDLE_SECONDS]:
                del self.tables[key]
                self.spectate.drop_owner(key)       # a session that ended takes its viewer token with it
            fresh = token not in self.tables
            if fresh and token and self.lifecycle is not None:       # LIFECYCLE: a cookie with a saved session gets it back
                restored = self.lifecycle.restore_for(token)
                if restored is not None:
                    self.tables[token] = [restored, now]
                    fresh = False
            if fresh:
                token = secrets.token_urlsafe(24)
                self.tables[token] = [Table(self.web_dir, self.profiles), now]
            entry = self.tables[token]
            entry[1] = now
            return token, entry[0], fresh


def make_handler(sessions: Sessions):
    web_dir = sessions.web_dir

    class Handler(SimpleHTTPRequestHandler):
        # Keep-alive: a real-time page ticks ~30 times a second, and a new TCP
        # connection per tick (HTTP/1.0) piles closed sockets up until Windows
        # refuses (ERR_NO_BUFFER_SPACE).  Every response carries a
        # Content-Length (_json, the static files, send_error), which is what
        # HTTP/1.1 persistence needs.
        protocol_version = "HTTP/1.1"

        def handle(self):
            # A kept-alive connection the browser drops (a closed tab, a phone
            # going to sleep) is the normal end of a connection, not an error.
            try:
                super().handle()
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                pass

        def handle_one_request(self):
            # [IDENTITY] One handler serves one connection, and behind Apache one backend connection carries many
            # visitors' requests in turn (see do_POST). The cookies a request is going to set are per request: measured
            # 2026-11-15, the agent account codex signed in (POST /api/account/login filled _set_cookie with its
            # meowdoku_account session), and the owner's next GET /api/chat/rooms/agents on the same connection, whose
            # route never assigns _set_cookie, was answered with codex's session cookie: the owner's browser became codex.
            # Each request now starts with nothing to set (tests/test_meowdoku_connection_cookies.py).
            self._set_cookie = []
            super().handle_one_request()

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(web_dir), **kwargs)

        def log_message(self, format, *args):  # noqa: A002 - quiet static and polling logs
            if any(part in getattr(self, "path", "") for part in ("/api/connections/", "/oauth/", "/mcp")):
                return  # OAuth codes/state and tool arguments must never enter access logs.
            line = str(args[0]) if args else ""
            if "/api/" in line and "/api/log" not in line and "/api/action" not in line and "/api/state" not in line and "/api/lifecycle?" not in line:   # LIFECYCLE: the poll is quiet
                sys.stderr.write("request - %s\n" % private_mod.redact(format % args))   # no address; [PRIVATE] the rest as tokens

        def _table(self) -> Table:
            from http.cookies import SimpleCookie
            jar = SimpleCookie(self.headers.get("Cookie", ""))
            token, table, fresh = sessions.get(jar[COOKIE].value if COOKIE in jar else None)
            self._token = token
            self._set_cookie = [f"{COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax"] if fresh else []
            # The player: the browser's long-lived token names its profile; a
            # browser without one gets a token and a generated name.
            profiles = sessions.profiles
            if profiles is not None and table.player_token is None:
                held = jar[PLAYER_COOKIE].value if PLAYER_COOKIE in jar else None
                name = profiles.by_token(held)
                if name is None:
                    held = secrets.token_urlsafe(24)
                    name = profiles.generated_name()
                    profiles.bind(held, name)
                    self._set_cookie.append(f"{PLAYER_COOKIE}={held}; Path=/; Max-Age={PLAYER_COOKIE_SECONDS}; HttpOnly; SameSite=Lax")
                table.player_token, table.player = held, name
            return table

        def _job_identity(self):
            import hashlib
            table = self._table()
            account = self._account()
            # A shared browser is not permission to access another login's jobs.
            # Anonymous jobs stay browser-owned; migration is not implicit.
            keys = (["account:" + str(account["id"])] if account is not None else
                    ["browser:" + hashlib.sha256((table.player_token or self._token).encode()).hexdigest()])
            return keys, account

        def _job_authorize(self, digest, *, allow_legacy=True):
            from meowdoku import job_library
            keys, account = self._job_identity()
            if not job_library.allowed(sessions.marble_photos.directory, digest, keys, allow_legacy=allow_legacy):
                raise marble_photo_mod.PhotoError("job belongs to another identity", 403)

        def _is_secure(self) -> bool:
            import ssl
            if not hasattr(self, "_scheme"):
                self._classify()
            return isinstance(self.connection, ssl.SSLSocket) or self._scheme == "https"

        def _play_front_origin(self):
            # The TLS relay keeps the upstream certificate's Host. Only a
            # configured external authority, via the trusted proxy, can replace it.
            if not self._via_proxy or sessions.oauth_mcp is None:
                return None
            return sessions.oauth_mcp.origin_for(self)

        def _account(self) -> dict | None:
            """The logged-in account for this request (accounts.py), or None.
            Inspect cookie and explicit token independently; the token decides identity
            when supplied. Messenger REST also accepts the session token as Bearer,
            over verified HTTPS transport only. No token is minted here."""
            from http.cookies import SimpleCookie
            jar = SimpleCookie(self.headers.get("Cookie", ""))
            cookie_token = jar[ACCOUNT_COOKIE].value if ACCOUNT_COOKIE in jar else None
            cookie_user = sessions.accounts.user_for_token(cookie_token)
            self._cookie_account = cookie_user
            self._token_account = None
            authorization = self.headers.get_all("Authorization", [])
            account_path = self.path.partition("?")[0]
            own_graph = account_path == "/api/nodus/own-graph" or account_path.startswith("/api/nodus/own-graph/")
            kit_path = kit_registry.matches(account_path)
            if (sessions.oauth_mcp is not None and account_path.startswith("/api/") and not own_graph and not kit_path and
                self.client_address[0] in ("127.0.0.1", "::1") and not getattr(self, "_via_proxy", False) and
                len(authorization) == 1 and authorization[0].startswith("Bearer ")):
                user = sessions.oauth_mcp.user_for_token(authorization[0][7:])
                self._token_account = user
                if user is not None:
                    self._oauth_internal = True
                    if self.path.partition("?")[0] != "/api/worldmap/presence/outbound":
                        agent_presence_mod.note_inbound(user["username"], mcp=True)
                    return user
                return None
            if (sessions.oauth_mcp is not None and account_path.startswith("/api/") and not kit_path and
                self.client_address[0] in ("127.0.0.1", "::1") and not getattr(self, "_via_proxy", False) and
                len(authorization) == 1 and authorization[0].startswith("Preview ")):
                user = sessions.accounts.user_for_token(authorization[0][8:])
                self._token_account = user if user is not None and user.get("temporary") else None
                if user is not None and user.get("temporary"):
                    self._mcp_preview_internal = True
                    if self.path.partition("?")[0] != "/api/worldmap/presence/outbound":
                        agent_presence_mod.note_inbound(user["username"], mcp=True)
                    return user
                return None
            if account_path.startswith("/api/messages/") or own_graph or kit_path:
                if authorization:
                    # Explicit credentials win, including invalid ones: never silently
                    # fall back to an ambient browser cookie for another account.
                    if len(authorization) != 1 or not self._is_secure():
                        return None
                    parts = authorization[0].split()
                    if len(parts) != 2 or parts[0].lower() != "bearer":
                        return None
                    user = sessions.accounts.user_for_token(parts[1])
                    self._token_account = user
                    if user is not None:
                        if self.path.partition("?")[0] != "/api/worldmap/presence/outbound":
                            agent_presence_mod.note_inbound(user["username"], mcp=False)
                    return user
            if authorization:
                return None  # an explicit invalid or unsupported token never falls back to an ambient cookie
            user = cookie_user
            if user is not None:                                  # [LOG] an `activity` line when this account was quiet IDLE_SECONDS
                logring_mod.note_activity(user["id"], user["username"], getattr(self, "_client_ip", None))
                if (self.path.partition("?")[0].startswith("/api/") and
                    self.path.partition("?")[0] != "/api/worldmap/presence/outbound"):
                    agent_presence_mod.note_inbound(user["username"], mcp=False)
            return user

        def _set_account_cookie(self, token: str, max_age: int = accounts_mod.SESSION_SECONDS) -> None:
            if not getattr(self, "_set_cookie", None):
                self._set_cookie = []
            secure = "; Secure" if self._is_secure() else ""
            self._set_cookie.append(
                f"{ACCOUNT_COOKIE}={token}; Path=/; Max-Age={max_age}; HttpOnly; SameSite=Lax{secure}")

        def _clear_account_cookie(self) -> None:
            if not getattr(self, "_set_cookie", None):
                self._set_cookie = []
            self._set_cookie.append(f"{ACCOUNT_COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax")

        def _set_preview_recovery_cookie(self, token: str) -> None:
            secure = "; Secure" if self._is_secure() else ""
            self._set_cookie.append(
                f"{PREVIEW_RECOVERY_COOKIE}={token}; Path=/; Max-Age={365 * 86400}; HttpOnly; SameSite=Lax{secure}")

        def _clear_preview_recovery_cookie(self) -> None:
            self._set_cookie.append(f"{PREVIEW_RECOVERY_COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax")

        # ---- [ACCESS] origin and tier, from the client address and the Host header.  The client address is the socket peer, except when the
        # peer is a trusted proxy (proxy_trust.py), whose X-Forwarded-For names the real client; a header from any other peer is never read.
        def _classify(self) -> None:
            client_ip, self._scheme, self._via_proxy = proxy_trust_mod.client_origin(self.client_address[0], self.headers)
            self._client_ip = client_ip
            self._origin, self._origin_tier = sessions.access.decide(client_ip, self.headers.get("Host"))
            self._tier = self._origin_tier
            self._principal_cache = None
            self._oauth_internal = False
            self._mcp_preview_internal = False
            if (sessions.oauth_mcp is not None and self.path.partition("?")[0].startswith("/api/") and
                self.client_address[0] in ("127.0.0.1", "::1") and not self._via_proxy and
                self.headers.get("Authorization", "").startswith(("Bearer ", "Preview "))):
                if self._account() is not None and (self._oauth_internal or self._mcp_preview_internal):
                    origin = self.headers.get("X-Speaktome-MCP-Origin")
                    tier = self.headers.get("X-Speaktome-MCP-Tier")
                    if origin in ("lan", "dns", "ip") and tier in ("shader", "play", "dev", "edit"):
                        self._origin, self._tier = origin, tier
                    else:
                        self._origin, self._tier = "dns", "shader"
                    return
            if self._origin_tier == "shader":                    # [LOGIN] a signed-in account lifts the shader lock; its caps still come from its role
                account = self._account()
                if account is not None:
                    self._tier = SHADER_LIFT.get(authz_mod.role_of(sessions.accounts_db, account["id"]), "shader")

        # ---- [AUTHZ] the request's principal and its capabilities (authz.py); built lazily after _classify
        def _principal(self):
            if getattr(self, "_principal_cache", None) is None:
                self._principal_cache = authz_mod.principal_from(self._account(), self._origin, self._tier, sessions.accounts_db)
            return self._principal_cache

        def _caps(self) -> frozenset:
            return authz_mod.capabilities(self._principal(), sessions.authz_policy.get())

        def _require(self, cap: str) -> bool:
            """True when the request holds ``cap``; otherwise a 403 is sent and False returned (same contract as access.require_tier)."""
            self._classify()
            try:
                authz_mod.require(self._principal(), cap, sessions.authz_policy.get())
            except authz_mod.AuthzError as error:
                self.close_connection = True
                self._set_cookie = []
                self._json({"error": error.message}, error.status)
                return False
            return True

        def _body_json(self, limit: int = 4096):
            """The request body as a JSON object, or None after a 400 was sent."""
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= limit:
                    raise ValueError("body size is invalid")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("expected a JSON object")
                return body
            except (ValueError, TypeError) as error:
                self.close_connection = True
                self._set_cookie = []
                self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
                return None

        def _wave_arena_route(self, method: str) -> None:
            if not self._require("dev_ui"):
                return
            if method == "POST" and self.headers.get("Sec-Fetch-Site") == "cross-site":
                return self._json({"error": "same-origin request required"}, HTTPStatus.FORBIDDEN)
            self._table()
            body = self._body_json() if method == "POST" else None
            if method == "POST" and body is None:
                return
            try:
                return self._json(sessions.wave_arena.command(self._token, body))
            except (ValueError, TypeError) as error:
                return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except RuntimeError as error:
                return self._json({"error": str(error)}, HTTPStatus.SERVICE_UNAVAILABLE)

        def _fabric_route(self, method: str) -> None:
            from urllib.parse import parse_qs
            from meowdoku.fabric_motion import FabricMotionError
            if not self._require("studio_write"):
                return
            if sessions.fabric_motion is None:
                return self._json({"error": "native fabric service is not configured"}, HTTPStatus.SERVICE_UNAVAILABLE)
            owner = self._principal().user_id
            if owner is None:
                return self._json({"error": "sign in first"}, HTTPStatus.FORBIDDEN)
            try:
                if method == "GET":
                    token = (parse_qs(self.path.partition("?")[2]).get("token") or [""])[0]
                    return self._json(sessions.fabric_motion.state(owner, token))
                if self.headers.get("Sec-Fetch-Site") == "cross-site":
                    return self._json({"error": "same-origin request required"}, HTTPStatus.FORBIDDEN)
                body = self._body_json(limit=2_000_000)
                if body is None:
                    return
                action = body.get("action")
                if action == "start":
                    return self._json(sessions.fabric_motion.start(
                        owner, body.get("configuration"), body.get("side"),
                        backend=body.get("backend", "cpu"),
                        substeps=body.get("substeps", 1),
                        gpu_target_ms=body.get("gpuTargetMs", 0),
                        floor_y=body.get("floorY"),
                        table_contact=body.get("tableContact")))
                return self._json(sessions.fabric_motion.command(owner, body.get("token"), action))
            except FabricMotionError as error:
                return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

        def _login_post(self) -> None:
            """[LOGIN] POST /api/account/login: JSON only, rate-limited per client/username (login_guard.py), uniform failure body."""
            self._set_cookie = []
            if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
                self.close_connection = True
                return self._json({"error": "expected application/json"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0 or length > 1024:
                return self._json({"error": "expected {\"username\", \"password\"}"}, HTTPStatus.BAD_REQUEST)
            try:
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("expected an object")
                username, password = str(body.get("username", "")), str(body.get("password", ""))
            except (ValueError, TypeError):
                return self._json({"error": "expected {\"username\", \"password\"}"}, HTTPStatus.BAD_REQUEST)
            client = self._client_ip
            db = login_guard_mod.connect(sessions.accounts_db)
            try:
                wait = login_guard_mod.check(db, client, username)
                if wait:
                    logring_mod.note_login("limited", username, client)          # [LOG]
                    out = json.dumps({"error": "too many attempts", "retry_after": int(wait)}).encode("utf-8")
                    self.send_response(HTTPStatus.TOO_MANY_REQUESTS)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Retry-After", str(int(wait)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                try:
                    user = sessions.accounts.login(username, password)
                except accounts_mod.AccountError:                 # wrong password, unknown user and a malformed name look the same
                    login_guard_mod.record(db, client, username, False)
                    logring_mod.note_login("fail", username, client)             # [LOG]
                    time.sleep(0.25)
                    return self._json({"error": "wrong username or password"}, HTTPStatus.UNAUTHORIZED)
                login_guard_mod.record(db, client, username, True)
                logring_mod.note_login("ok", user["username"], client)           # [LOG]
            finally:
                db.close()
            self._bind_instance(user["id"])
            self._set_account_cookie(sessions.accounts.create_session(user["id"]))
            self._route_after_login(user["id"])                   # [ROUTE]
            from http.cookies import SimpleCookie
            jar = SimpleCookie(self.headers.get("Cookie", ""))
            held = jar[PLAYER_COOKIE].value if PLAYER_COOKIE in jar else None
            name = sessions.profiles.by_token(held) if held else None
            if name:
                sessions.accounts.claim(user["id"], "profile", name)
            return self._json({"account": user})

        def _shader_request(self, path: str, method: str) -> bool:
            """The shader tier gets the shader page and its few assets, nothing else.  True when the request was answered here."""
            if method == "GET" and path in ("/", "/index.html", "/pages.js"):
                return False                              # the released author feed is public
            # Content routes enforce session/group/public policy themselves. This
            # grants no other shader-tier capability or access to other APIs.
            if path == "/api/reports" or path.startswith("/api/reports/") or path == "/api/account/groups" or path.startswith("/api/account/groups/") or path in ("/api/account/authority", "/api/account/authority/grant"):
                return False
            if path == "/api/foyer" or path.startswith("/api/foyer/"):
                return False                                   # [FOYER] the public front face; its route bounds itself
            if path == "/api/newsletter" or path.startswith("/api/newsletter/"):
                return False                                   # [NEWSLETTER] published articles are public; the route bounds itself
            if method == "GET" and path in ("/newsletter.html", "/newsletter.js"):
                return False
            if method == "POST" and path in ("/api/invitations/check", "/api/invitations/redeem"):
                return False                                   # [INVITE] registration by invitation; the route bounds itself
            if method == "GET" and path in ("/invited.html", "/invited.js", "/register.html", "/register.js"):
                return False
            if method == "GET" and path in ("/reports.html", "/reports.js"):
                return False
            if method == "POST" and path in access_mod.SHADER_LOGIN_POSTS:
                return False                                   # [LOGIN] served by do_POST's login/logout branches
            if method == "POST" and path == "/api/account/signup":
                return False                                  # alpha agreement is checked in the signup handler
            if method != "GET":
                self.close_connection = True
                self._set_cookie = []
                self._json({"error": "shader tier"}, HTTPStatus.FORBIDDEN)
                return True
            if path in access_mod.SHADER_APIS or path in access_mod.SHADER_LOGIN_GETS:
                return False                                   # served below (/api/ready is reduced for this tier)
            if path.startswith("/api/") or path.startswith("/ws"):
                self._set_cookie = []
                self._json({"error": "shader tier"}, HTTPStatus.FORBIDDEN)
                return True
            if (path not in access_mod.SHADER_FILES and path not in access_mod.SHADER_LOGIN_FILES
                    and not access_mod.public_static(path)):     # [PUBLIC-STATIC] declared static pages are served as they are
                self.path = access_mod.SHADER_PAGE                # any other page address is the shader page
            super().do_GET()
            return True

        def _reveal_ips(self, entries: list) -> None:            # [PRIVATE]
            """Each entry's ``ip`` token becomes the address behind it, for a private_read holder only; anyone else keeps the token."""
            if "private_read" not in self._caps():
                return
            known = private_mod.RECORD.resolve(e.get("ip") for e in entries)
            for e in entries:
                if e.get("ip") in known:
                    e["ip_token"], e["ip"] = e["ip"], known[e["ip"]]["value"]

        def _private_get(self) -> None:                           # [PRIVATE] GET /api/private/resolve?tokens=ip~...,email~...
            """What tokens stand for: operators and admins (private_read), over HTTPS, never a view-only link."""
            from urllib.parse import parse_qs
            if not self._require("private_read"):
                return
            if self._is_viewer():
                return self._refuse_viewer()
            if not self._is_secure():
                return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            wanted = [t for t in ",".join(parse_qs(self.path.partition("?")[2]).get("tokens") or []).split(",") if t][:200]
            if not wanted:
                return self._json({"error": "tokens: a comma-separated list of ip~/email~/ua~ tokens"}, HTTPStatus.BAD_REQUEST)
            self._set_cookie = []
            principal = self._principal()
            print(f"[private] {getattr(principal, 'username', None) or principal.role} resolved {len(wanted)} token(s)", flush=True)
            return self._json({"resolved": private_mod.RECORD.resolve(wanted)})

        def _log_get(self) -> None:                               # [LOG]
            from urllib.parse import parse_qs
            if not self._is_secure():
                return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            if not self._require("private_read"):                 # [PRIVATE] operators and admins: the ring is server output
                return
            if self._is_viewer():
                return self._refuse_viewer()
            q = parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
            try:
                since, limit = int(q.get("since", ["0"])[0]), int(q.get("limit", ["500"])[0])
            except ValueError:
                return self._json({"error": "since and limit are integers"}, HTTPStatus.BAD_REQUEST)
            self._set_cookie = []
            self._json(logring_mod.RING.fetch(since, limit, set(q["src"][0].split(",")) if q.get("src") else None))

        def _instance_of(self, user_id) -> str | None:
            """The service instance a user is bound to (account_instances, written by bind below / deploy/apache_supervisor.py)."""
            if user_id is None:
                return sessions.instance or None
            import sqlite3
            conn = sqlite3.connect(str(sessions.accounts_db), timeout=10)
            try:
                row = conn.execute("SELECT instance FROM account_instances WHERE user_id = ?", (user_id,)).fetchone()
            except sqlite3.OperationalError:
                row = None
            finally:
                conn.close()
            return row[0] if row else (sessions.instance or None)

        def _bind_instance(self, user_id: int) -> None:
            if not sessions.instance:
                return
            import sqlite3
            authz_mod._connect(sessions.accounts_db).close()          # authz.py owns the account_instances DDL
            conn = sqlite3.connect(str(sessions.accounts_db), timeout=10)
            try:
                conn.execute("INSERT OR IGNORE INTO account_instances (user_id, instance) VALUES (?, ?)", (user_id, sessions.instance))
                conn.commit()
            finally:
                conn.close()

        def _user_list(self) -> list:
            import sqlite3
            conn = sqlite3.connect(str(sessions.accounts_db), timeout=10)
            try:
                try:
                    rows = conn.execute("SELECT u.username, i.instance FROM users u LEFT JOIN account_instances i ON i.user_id = u.id "
                                        "ORDER BY u.username").fetchall()
                except sqlite3.OperationalError:
                    rows = conn.execute("SELECT username, NULL FROM users ORDER BY username").fetchall()
                return [{"username": r[0], "instance": r[1]} for r in rows]
            finally:
                conn.close()

        def _admin_list(self) -> list:
            import sqlite3
            authz_mod._connect(sessions.accounts_db).close()          # make sure account_roles exists
            conn = sqlite3.connect(str(sessions.accounts_db), timeout=10)
            try:
                return [{"username": r[0], "granted_by": r[1], "created_at": r[2]} for r in conn.execute(
                    "SELECT u.username, r.granted_by, r.created_at FROM account_roles r JOIN users u ON u.id = r.user_id "
                    "WHERE r.role = 'admin' ORDER BY u.username")]
            finally:
                conn.close()

        def _lowering_blob(self, sha: str) -> None:
            """Stream a stored lowering's bytes to the account that holds an open, unexpired lease on that exact blob."""
            if not self._require("studio_write"):
                return
            self._set_cookie = []
            if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                return self._json({"error": "expected a sha256"}, HTTPStatus.BAD_REQUEST)
            key = self._job_identity()[0][0]
            leases = lowering_mod._leases(sessions.accounts_db, "WHERE l.returned IS NULL AND l.product_sha256 = ? AND l.account_key = ? "
                                          "AND l.deadline > ?", (sha, key, time.time()))
            data = lowering_mod.blob_bytes(sessions.accounts_db, sha) if leases else None
            if data is None:
                return self._json({"error": "no open lease for that blob"}, HTTPStatus.FORBIDDEN)
            ctype = {"wasm": "application/wasm", "json": "application/json", "wgsl": "text/plain; charset=utf-8",
                     "c": "text/plain; charset=utf-8", "ll": "text/plain; charset=utf-8"}.get(leases[0].kind, "application/octet-stream")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        # ---- [ROUTE] Stable server / Development server selection behind the Apache front (cookie meowdoku_route; the proxy's rewrite rule
        # sends route b to the Development server).  Two shared instances of the whole service.  Not the dev page vs shader page (access tier
        # + role) and not a per-user leased server.  Stored preference values: 'stable' | 'dev'.
        _ROUTE_OPEN = ("/login.html", "/login.js", "/register.html", "/register.js", "/api/account/login",
                       "/api/account/signup", "/api/account/preview", "/api/account/recover", "/api/account/keep", "/api/account/logout",
                       "/api/account/me", "/api/whoami", "/api/route", "/site-nav.js")

        def _route_stable(self) -> str:
            return getattr(sessions, "stable_route", "") or "a"

        def _route_set(self, route: str) -> None:
            if not getattr(self, "_set_cookie", None):
                self._set_cookie = []
            self._set_cookie = [c for c in self._set_cookie if not c.startswith(proxy_trust_mod.ROUTE_COOKIE + "=")]
            self._set_cookie.append(proxy_trust_mod.route_cookie(route))

        def _kiosk(self) -> bool:
            """[KIOSK] True for a kiosk account (authz.KIOSK_ROLES); speaktome_api.routes.index_route reads it too."""
            return authz_mod.kiosk(self._principal())

        def _guest_gated(self) -> bool:
            """[GUEST] True for a visitor with no account (authz.guest_gated); speaktome_api.routes.index_route reads it too."""
            return authz_mod.guest_gated(self._principal())

        def _kiosk_gate(self, path: str, method: str) -> bool:
            """[KIOSK] True when the request was refused here.  A kiosk role (authz.KIOSK_ROLES, the intern) is answered only on the
            catalog endpoints declared kiosk (speaktome_api.catalog.kiosk_endpoint).  [GUEST] A visitor with no account is answered
            on the pages (GET/HEAD outside /api/ and /ws) and on the guest-reachable entries (catalog.guest_endpoint: kiosk, guest,
            and credential entries such as the loopback admin-token lifecycle, whose handler's own check is the authority) and on
            the sockets access.GUEST_SOCKETS and access.CREDENTIAL_SOCKETS declare.
            Every other method and path is refused before any handler runs, including handlers that ask for no capability;
            without the catalog nothing but the pages is answered."""
            if self._kiosk():
                match = getattr(shared_catalog, "kiosk_endpoint", None)
            elif self._guest_gated():
                if method in ("GET", "HEAD") and not (path == "/api" or path.startswith("/api/") or path.startswith("/ws")):
                    return False                                   # the pages; the static handler and its own checks answer them
                if method == "GET" and (path in access_mod.GUEST_SOCKETS or path.startswith(access_mod.CREDENTIAL_SOCKETS)):
                    return False                                   # the declared sockets; the grant-checked bridge decides for itself
                match = getattr(shared_catalog, "guest_endpoint", None)
            else:
                return False
            if method in ("GET", "POST") and match is not None and match(method, path) is not None:
                return False
            self.close_connection = True
            self._set_cookie = []
            if method == "HEAD":
                self.send_response(HTTPStatus.FORBIDDEN); self.send_header("Content-Length", "0"); self.end_headers()
                return True
            if self._kiosk():
                self._json({"error": "this account may use only the kiosk endpoints; see /api/index"}, HTTPStatus.FORBIDDEN)
                return True
            # [GUEST] answer as the refused entry's handler would first: its capability (403, as authz.require words it), else sign in (401)
            entry = getattr(shared_catalog, "endpoint_for", lambda m, p: None)(method, path)
            need = entry.get("capability") if entry else None
            needs = [need] if isinstance(need, str) else list(need or ())
            caps = self._caps()
            if needs and not (all if entry.get("capability_all") else any)(c in caps for c in needs):
                self._json({"error": "this needs " + (" and " if entry.get("capability_all") else " or ").join(needs)}, HTTPStatus.FORBIDDEN)
            else:
                self._json({"error": "sign in for this; without an account only the pages, the game and the kiosk endpoints answer "
                                     "(see /api/index)"}, HTTPStatus.UNAUTHORIZED)
            return True

        def _route_gate(self, path: str, method: str) -> bool:
            """--require-cap: True when the request was refused here (403 + the cookie reset to the Stable server's route).  The route cookie alone never grants access.

            The catalog entries declared with a credential (the loopback admin-token lifecycle the supervisor's stop posts, the
            engine mailbox) take no account, so no account's capability can admit them: their handler's own check is the authority,
            as in _kiosk_gate.  Without the catalog they stay refused."""
            cap = getattr(sessions, "require_cap", "")
            if not cap or path in self._ROUTE_OPEN:
                return False
            entry = getattr(shared_catalog, "endpoint_for", lambda m, p: None)(method, path)
            if entry is not None and entry.get("credential"):
                return False
            self._classify()
            if cap in self._caps():
                return False
            # An author may preview their own publication on the development
            # host. This does not admit the rest of that host's tools.
            if self._principal().user_id is not None and (path in ("/", "/index.html", "/pages.js", "/api/pages")
                                                         or path.startswith("/p/") or path.startswith("/site/programs/")
                                                         or path.startswith("/api/pages/")):
                return False
            self.close_connection = True
            self._set_cookie = []
            self._route_set(self._route_stable())
            self._json({"error": f"this instance needs {cap}"}, HTTPStatus.FORBIDDEN)
            return True

        def _route_site_route(self, site) -> str:
            dev = getattr(sessions, "dev_route", "")
            return dev if site == "dev" and dev else self._route_stable()

        def _route_pref(self, user_id):
            conn = authz_mod._connect(sessions.accounts_db)
            try:
                return authz_mod.get_site_pref(conn, user_id)
            finally:
                conn.close()

        def _route_after_login(self, user_id: int) -> None:
            """Restore a signed-in author's site preference when that route is enabled."""
            role = authz_mod.role_of(sessions.accounts_db, user_id)
            lift = {"member": "play", "service": "play", "operator": "dev", "intern": "play", "admin": "edit"}
            tier = lift.get(role, "shader") if self._origin_tier == "shader" else self._origin_tier
            principal = authz_mod.Principal(role, user_id, None, self._origin, tier)
            site = self._route_pref(user_id)
            self._route_set(self._route_site_route(site))

        def _route_get(self) -> None:
            self._set_cookie = []
            from http.cookies import SimpleCookie
            jar = SimpleCookie(self.headers.get("Cookie", ""))
            account = self._account()
            pref = self._route_pref(account["id"]) if account is not None else None
            self._json({"route": sessions.route or None, "routes": list(getattr(sessions, "routes", [])),
                        "selected": jar[proxy_trust_mod.ROUTE_COOKIE].value if proxy_trust_mod.ROUTE_COOKIE in jar else None,
                        "preference": pref, "stable_route": self._route_stable(),
                        "dev_route": getattr(sessions, "dev_route", "") or None,
                        "dev_available": bool(getattr(sessions, "dev_route", ""))})

        def _route_post(self) -> None:
            """Select a server; authors may select a site, dev_ui may select an instance route."""
            if not self._require("view_site"):
                return
            if self._principal().user_id is None:
                return self._json({"error": "sign in first"}, HTTPStatus.UNAUTHORIZED)
            if "dev_ui" not in self._caps():
                expected_origin = ("https://" if self._is_secure() else "http://") + self.headers.get("Host", "")
                if self.headers.get("Origin") != expected_origin or self.headers.get("Sec-Fetch-Site") == "cross-site":
                    return self._json({"error": "same-origin server selection required"}, HTTPStatus.FORBIDDEN)
            body = self._body_json()
            if body is None:
                return
            if "dev_ui" not in self._caps() and set(body) != {"site"}:
                return self._json({"error": "authors select stable or dev"}, HTTPStatus.FORBIDDEN)
            self._set_cookie = []
            routes = list(getattr(sessions, "routes", []))
            site = body.get("site")
            if site is not None:
                if site not in authz_mod.SITES:
                    return self._json({"error": "site must be stable or dev"}, HTTPStatus.BAD_REQUEST)
                if site == "dev" and not getattr(sessions, "dev_route", ""):
                    return self._json({"error": "no Development server is enabled"}, HTTPStatus.CONFLICT)
                route = self._route_site_route(site)
            else:
                route = str(body.get("route", ""))
                if route not in routes:
                    return self._json({"error": "unknown route", "routes": routes}, HTTPStatus.BAD_REQUEST)
                site = "dev" if route == getattr(sessions, "dev_route", "") else ("stable" if route == self._route_stable() else None)
            account = self._account()
            if site is not None and account is not None:
                conn = authz_mod._connect(sessions.accounts_db)
                try:
                    authz_mod.set_site_pref(conn, account["id"], site)
                finally:
                    conn.close()
            self._route_set(route)
            self._json({"route": route, "site": site, "routes": routes})

        def _whoami(self) -> None:
            self._set_cookie = []
            caps = self._caps()
            self._json({"origin": self._origin, "tier": self._tier,
                        "dev": "dev_ui" in caps, "edit": "owner_tools" in caps,
                        "shader": self._tier == "shader", "role": self._principal().role, "capabilities": sorted(caps),
                        "instance": sessions.instance or None,
                        "signed_in": self._principal().user_id is not None, "username": self._principal().username,
                        "kiosk": self._kiosk(), "guest": self._guest_gated(),
                        "origin_tier": self._origin_tier})

        # ---- [DIVIDER] /api/divider/jobs...: the source divider's intake and status (divider_intake.py; the page is web/divider.html).
        # Capability compile_submit.  A job is visible to its owner (and to account_manage) only; anyone else gets 404.  Nothing here
        # compiles or fetches: a repo link is only recorded.  sessions.divider_hook (None unless an operator sets it) is called after a job
        # is accepted and may run attempts; the server never starts a worker thread for the divider.
        _DIVIDER_BODY_CAP = 20 * 1024 * 1024

        def _divider_who(self):
            self._set_cookie = []
            return self._job_identity()[0][0], "account_manage" in self._caps()

        def _divider_error(self, error) -> None:
            self.close_connection = True
            return self._json({"error": error.message}, error.status)

        def _divider_get(self, path: str) -> None:
            import re as _re
            if not self._require("compile_submit"):
                return
            owner, admin = self._divider_who()
            parts = path[len("/api/divider/"):].split("/")
            if parts == ["jobs"]:
                return self._json({"jobs": divider_intake_mod.list_jobs(sessions.state, owner, admin)})
            if len(parts) == 2 and parts[0] == "jobs" and _re.fullmatch(r"[0-9a-f]{12}", parts[1] or ""):
                job = divider_intake_mod.get_job(sessions.state, parts[1], owner, admin)
                if job is None:
                    return self._json({"error": "no such job"}, HTTPStatus.NOT_FOUND)
                return self._json(job)
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def _divider_post(self, path0: str) -> None:
            import re as _re
            if not self._require("compile_submit"):
                return
            owner, admin = self._divider_who()
            match = _re.fullmatch(r"/api/divider/jobs/([0-9a-f]{12})/cancel", path0)
            try:
                if match:
                    try:
                        if int(self.headers.get("Content-Length") or 0) > 0:
                            self.rfile.read(min(int(self.headers.get("Content-Length")), 4096))
                    except (ValueError, OSError):
                        pass
                    job = divider_intake_mod.cancel_job(sessions.state, match.group(1), owner, admin)
                    if job is None:
                        return self._json({"error": "no such job"}, HTTPStatus.NOT_FOUND)
                    return self._json(job)
                if path0 != "/api/divider/jobs":
                    return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                unstable = self.headers.get("X-Compile-Unstable")
                if unstable is not None and unstable != "source-only":
                    raise divider_intake_mod.DividerError("X-Compile-Unstable must be source-only")
                unstable_source_only = unstable == "source-only"
                inference = self.headers.get("X-Compile-Inference")
                if inference is not None and inference != "allow":
                    raise divider_intake_mod.DividerError("X-Compile-Inference must be allow")
                unstable_allow_inference = inference == "allow"
                if unstable_allow_inference and not unstable_source_only:
                    raise divider_intake_mod.DividerError("unstable inference requires source-only compilation")
                if unstable_source_only:
                    if ctype == "application/json":
                        raise divider_intake_mod.DividerError("unstable source-only compilation requires an upload, not a repository link")
                    if self._principal().user_id is None or "compile_unstable" not in self._caps():
                        raise divider_intake_mod.DividerError("this needs a signed-in account with compile_unstable", 403)
                    hook = getattr(sessions, "divider_hook", None)
                    if not callable(hook) or getattr(hook, "allow_unstable_source", False) is not True:
                        raise divider_intake_mod.DividerError("unstable source-only compilation is not enabled by the operator", 403)
                if ctype == "application/json":
                    body = self._body_json(4096)
                    if body is None:
                        return
                    job_id = divider_intake_mod.accept_repo_link(sessions.state, owner, body.get("repo"), body.get("ref"))
                elif ctype == "application/octet-stream":
                    try:
                        length = int(self.headers.get("Content-Length") or 0)
                    except ValueError:
                        length = 0
                    filename = self.headers.get("X-Filename") or ""
                    cap = (divider_intake_mod.MAX_PY_BYTES if filename.lower().endswith(".py") else self._DIVIDER_BODY_CAP)
                    if length <= 0:
                        raise divider_intake_mod.DividerError("Content-Length is required", 411)
                    if length > cap:                                  # refused BEFORE the body is read
                        raise divider_intake_mod.DividerError(f"body exceeds {cap} bytes", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                    hook = getattr(sessions, 'divider_hook', None)
                    backends = getattr(hook, 'backends', ('wasm',))
                    job_id = divider_intake_mod.accept_upload(sessions.state, owner, filename, self.rfile.read(length), backends=backends,
                                                              unstable_source_only=unstable_source_only,
                                                              unstable_allow_inference=unstable_allow_inference)
                else:
                    raise divider_intake_mod.DividerError("expected application/octet-stream or application/json", 415)
            except divider_intake_mod.DividerError as error:
                return self._divider_error(error)
            hook = getattr(sessions, "divider_hook", None)
            if callable(hook):
                hook(job_id)
            return self._json(divider_intake_mod.get_job(sessions.state, job_id, owner, admin), HTTPStatus.CREATED)
        # ---- end [DIVIDER]

        def _groups_route(self, path: str, method: str) -> None:
            return shared_groups.route(self, path, method,
                service_type=account_content.Groups, accounts=sessions.accounts,
                account_cookie=ACCOUNT_COOKIE, AccessError=account_content.AccessError,
                SchemaVersionError=account_content.schema_version.SchemaVersionError)

        def _invitations_route(self, path: str, method: str) -> None:
            """[INVITE] registration by invitation (invitations.py): a one-time code in a link registers and signs in; the
            route bounds itself (checking and redeeming need no account, and wrong codes count against the login guard)."""
            from meowdoku import invitations

            def sign_in(user):
                sessions.introduce_agents(user["id"])
                self._bind_instance(user["id"])
                self._set_account_cookie(sessions.accounts.create_session(user["id"]))

            self._classify()
            self._set_cookie = []
            return invitations.http_route(self, path, method, accounts_db=sessions.accounts_db, signup=sessions.accounts.signup,
                                          sign_in=sign_in, account_error=accounts_mod.AccountError, guard=login_guard_mod)

        def _newsletter_route(self, path: str, method: str) -> None:
            """[NEWSLETTER] the server's articles (newsletter.py): anyone reads what is published; the route bounds itself."""
            from meowdoku import newsletter
            self._classify()
            self._set_cookie = []
            return newsletter.http_route(self, path, method, accounts_db=sessions.accounts_db, notify=sessions.system_notify)

        def _reports_route(self, path: str, method: str) -> None:
            return shared_reports.route(self, path, method,
                service_type=experience_reports_mod.Service, accounts=sessions.accounts,
                account_cookie=ACCOUNT_COOKIE, ReportError=experience_reports_mod.ReportError,
                SchemaVersionError=experience_reports_mod.schema_version.SchemaVersionError,
                max_body=experience_reports_mod.MAX_BODY)

        # ---- [RADIO] construction is inert; only explicit POST starts native work.
        def _radio_jukebox_services(self):
            # Caller holds sessions.radio_lock, shared by both entry points.
            from meowdoku.nodus_radio_jukebox import Jukebox
            from meowdoku.nodus_radio_jukebox_runner import Runner
            if sessions.radio_jukebox is None:
                sessions.radio_jukebox = Jukebox(sessions.accounts_db, sessions.state.radio_json,
                                                 state=sessions.state)
                sessions.radio_jukebox_runner = Runner(sessions.radio_jukebox, sessions.state.radio_json, sessions.jobs,
                                                       state=sessions.state)
            return sessions.radio_jukebox, sessions.radio_jukebox_runner

        def _radio_playback(self, method):
            from meowdoku.nodus_radio_control import Manager, http_route
            with sessions.radio_lock:
                if sessions.radio_control is None:
                    sessions.radio_control = Manager(sessions.state.radio_json, sessions.jobs)
                    # Station mode is selected by operator config, not request data.
                    # Binding this tap does not start the runner, source, or speakers.
                    try:
                        config = json.loads(sessions.state.radio_json.read_text(encoding="utf-8"))
                        native = config.get("jukebox", {}).get("native")
                    except (OSError, ValueError, AttributeError):
                        native = None
                    if isinstance(native, dict):
                        _, runner = self._radio_jukebox_services()
                        sessions.radio_control.source_provider = runner
                manager = sessions.radio_control
            return http_route(self, method, manager)

        def _radio_jukebox(self, method):
            from meowdoku.nodus_radio_jukebox import http_route
            with sessions.radio_lock:
                store, runner = self._radio_jukebox_services()
            return http_route(self, method, store, runner)

        def _suno_playlists(self, path, method):
            # [RADIO] a Suno connection's playlists onto the jukebox (suno_playlists.py): own or shared connection.
            from meowdoku.remote_connections import service_for
            from meowdoku.suno_playlists import route
            with sessions.radio_lock:
                store, _ = self._radio_jukebox_services()
            return route(self, sessions, path, method, store, service_for)

        # ---- [ISSUES] account-owned SQL incidents. Legacy diagnostic files and workspace reviews remain separate.
        def _issues_route(self, path: str, method: str) -> None:
            from http.cookies import SimpleCookie, CookieError
            from urllib.parse import parse_qs
            import sqlite3
            self._set_cookie = []
            # Never reuse an issue POST connection after a rejected/unread body.
            # do_POST also drains bounded remaining bytes for the shared proxy.
            if method == "POST":
                self.close_connection = True
            if self._is_viewer():
                return self._refuse_viewer()
            if not self._require("view_site"):
                return
            try:
                jar = SimpleCookie(self.headers.get("Cookie", ""))
                token = (self.headers["Authorization"][7:] if self._oauth_internal else
                         self.headers["Authorization"][8:] if self._mcp_preview_internal else
                         jar[ACCOUNT_COOKIE].value if ACCOUNT_COOKIE in jar else None)
                if self._account() is None:
                    raise issue_tickets_mod.IssueError("sign in to use issue tickets", 401)
                service = issue_tickets_mod.Service(sessions.accounts, sessions.oauth_mcp)
                if method == "GET":
                    query = parse_qs(self.path.partition("?")[2], keep_blank_values=True)
                    if path == "/api/issues":
                        if set(query) - {"scope", "status", "offset"} or any(len(v) != 1 for v in query.values()):
                            raise issue_tickets_mod.IssueError("invalid list query")
                        return self._json(service.list(token, scope=query.get("scope", ["mine"])[0],
                            status=query.get("status", ["all"])[0], offset=int(query.get("offset", ["0"])[0])))
                    if path == "/api/issues/operators":
                        if query:
                            raise issue_tickets_mod.IssueError("unexpected operator query")
                        return self._json(service.operators(token))
                    if set(query) - {"before_version"} or any(len(v) != 1 for v in query.values()):
                        raise issue_tickets_mod.IssueError("unexpected ticket query")
                    before = int(query["before_version"][0]) if "before_version" in query else None
                    return self._json(service.get(token, path.removeprefix("/api/issues/"), before_version=before))
                if path != "/api/issues" and not path.endswith(("/status", "/assignments")):
                    raise issue_tickets_mod.IssueError("not found", 404)
                origin = self.headers.get("Origin")
                expected_origin = ("https://" if self._is_secure() else "http://") + self.headers.get("Host", "")
                if origin and origin != expected_origin:
                    raise issue_tickets_mod.IssueError("cross-origin issue updates are not allowed", 403)
                if self.headers.get("Sec-Fetch-Site") == "cross-site" or self.headers.get("X-Meowdoku-Issue") != "1":
                    raise issue_tickets_mod.IssueError("missing same-origin issue header", 403)
                if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                    raise issue_tickets_mod.IssueError("expected application/json", 415)
                if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
                    self.close_connection = True
                    raise issue_tickets_mod.IssueError("one Content-Length is required")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= issue_tickets_mod.MAX_BODY:
                    self.close_connection = True
                    raise issue_tickets_mod.IssueError("issue request exceeds the size limit", 413)
                payload = json.loads(self.rfile.read(length), parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
                if path == "/api/issues":
                    result = service.create(token, payload, server_instance=sessions.instance, server_log_seq=logring_mod.RING.seq)
                    return self._json(result, HTTPStatus.CREATED if result["created"] else HTTPStatus.OK)
                if path.endswith("/assignments"):
                    ticket_id = path.removeprefix("/api/issues/").removesuffix("/assignments")
                    return self._json(service.assign(token, ticket_id, payload))
                ticket_id = path.removeprefix("/api/issues/").removesuffix("/status")
                return self._json(service.update(token, ticket_id, payload))
            except issue_tickets_mod.IssueError as error:
                return self._json({"error": str(error)}, error.status)
            except (ValueError, TypeError, CookieError, RecursionError):
                return self._json({"error": "invalid issue request"}, HTTPStatus.BAD_REQUEST)
            except (sqlite3.Error, issue_tickets_mod.schema_version.SchemaVersionError):
                return self._json({"error": "issue storage is unavailable; no success is confirmed"}, HTTPStatus.SERVICE_UNAVAILABLE)
        # ---- end [ISSUES]

        def _research_route(self, path: str, method: str) -> None:
            from http.cookies import SimpleCookie, CookieError
            import sqlite3
            self._set_cookie = []
            if method == "POST":
                self.close_connection = True
            if self._is_viewer():
                return self._refuse_viewer()
            if not self._require("view_site"):
                return
            try:
                jar = SimpleCookie(self.headers.get("Cookie", ""))
                token = (self.headers["Authorization"][7:] if self._oauth_internal else
                         self.headers["Authorization"][8:] if self._mcp_preview_internal else
                         jar[ACCOUNT_COOKIE].value if ACCOUNT_COOKIE in jar else None)
                service = ticket_research_mod.Service(sessions.accounts, sessions.oauth_mcp)
                parts = path.removeprefix("/api/research/").split("/")
                if not parts or parts[0] != "cases":
                    raise ticket_research_mod.ResearchError("not found", 404)
                if method == "GET":
                    if self.path.partition("?")[2]:
                        raise ticket_research_mod.ResearchError("unexpected research query")
                    if len(parts) == 1:
                        return self._json(service.list_cases(token))
                    if len(parts) == 2:
                        return self._json(service.snapshot(token, parts[1]))
                    raise ticket_research_mod.ResearchError("not found", 404)
                origin = self.headers.get("Origin")
                expected_origin = ("https://" if self._is_secure() else "http://") + self.headers.get("Host", "")
                if origin and origin != expected_origin:
                    raise ticket_research_mod.ResearchError("cross-origin research writes are not allowed", 403)
                if self.headers.get("Sec-Fetch-Site") == "cross-site" or self.headers.get("X-Meowdoku-Research") != "1":
                    raise ticket_research_mod.ResearchError("missing same-origin research header", 403)
                if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                    raise ticket_research_mod.ResearchError("expected application/json", 415)
                if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
                    raise ticket_research_mod.ResearchError("one Content-Length is required")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= ticket_research_mod.MAX_BODY + 4096:
                    raise ticket_research_mod.ResearchError("research request is too large", 413)
                body = json.loads(self.rfile.read(length),
                                  parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
                if len(parts) == 1:
                    return self._json(service.create(token, body), HTTPStatus.CREATED)
                if len(parts) != 3:
                    raise ticket_research_mod.ResearchError("not found", 404)
                methods = {"affirmation": service.affirmation, "document": service.document,
                           "invariants": service.invariants, "brief": service.brief,
                           "promote": service.promote, "propose": service.propose,
                           "vote": service.vote, "survey": service.survey}
                action = methods.get(parts[2])
                if action is None:
                    raise ticket_research_mod.ResearchError("not found", 404)
                return self._json(action(token, parts[1], body))
            except ticket_research_mod.ResearchError as error:
                return self._json({"error": str(error)}, error.status)
            except (ValueError, TypeError, CookieError, RecursionError):
                return self._json({"error": "invalid research request"}, HTTPStatus.BAD_REQUEST)
            except (sqlite3.Error, ticket_research_mod.schema_version.SchemaVersionError):
                return self._json({"error": "research storage is unavailable; no success is confirmed"},
                                  HTTPStatus.SERVICE_UNAVAILABLE)
        # ---- end [RESEARCH]

        # ---- [MESSAGES] /api/messages/*: user-to-user messaging (messaging.py, web/messenger-widget.js).  Capability `message` (members and up, no tier);
        # the account id always comes from the session.  Server-mediated and operator-readable: admin/* needs account_manage and is audited.
        def _messages_route(self, path: str, method: str) -> None:
            return shared_rest.messages_route(self, path, method, messaging=messaging_mod,
                                              accounts_db=sessions.accounts_db)
        # ---- end [MESSAGES]

        def _user_files_route(self, path: str, method: str) -> None:
            import base64
            import binascii
            import sqlite3
            self._set_cookie = []
            if not self._require("message"):
                return
            if not self._is_secure():
                return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            owner_id = self._principal().user_id
            if owner_id is None:
                return self._json({"error": "sign in first"}, HTTPStatus.UNAUTHORIZED)
            db = None
            try:
                db = user_files_mod.connect(sessions.accounts_db)
                if method == "GET" and path == "/api/user-files":
                    return self._json({"files": user_files_mod.list_owned(db, owner_id)})
                if method == "GET" and path.startswith("/api/user-files/"):
                    item, data = user_files_mod.readable(db, sessions.state.users_dir, owner_id,
                                                         path[len("/api/user-files/"):])
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Disposition", "attachment; filename=encrypted-file.bin")
                    self.send_header("X-Meowdoku-File-Meta", base64.urlsafe_b64encode(item["envelope"].encode()).decode().rstrip("="))
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "private, no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Content-Security-Policy", "default-src 'none'; sandbox")
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if method == "POST" and path == "/api/user-files":
                    origin = self.headers.get("Origin")
                    expected = ("https://" if self._is_secure() else "http://") + self.headers.get("Host", "")
                    if origin != expected or self.headers.get("X-Meowdoku-Upload") != "1":
                        return self._json({"error": "same-origin upload required"}, HTTPStatus.FORBIDDEN)
                    if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
                        return self._json({"error": "one Content-Length is required"}, HTTPStatus.LENGTH_REQUIRED)
                    if self.headers.get("Content-Type", "").split(";", 1)[0].lower() != "application/octet-stream":
                        return self._json({"error": "binary upload required"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                    length = int(self.headers["Content-Length"])
                    if not 17 <= length <= user_files_mod.MAX_BLOB_BYTES:
                        return self._json({"error": "encrypted file must be at most 8 MiB"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                    meta_header = self.headers.get("X-Meowdoku-File-Meta", "")
                    if len(meta_header) > 4000:
                        return self._json({"error": "encrypted file metadata too large"}, HTTPStatus.BAD_REQUEST)
                    envelope = json.loads(base64.urlsafe_b64decode(meta_header + "=" * (-len(meta_header) % 4)))
                    return self._json(user_files_mod.put(db, sessions.state.users_dir, owner_id,
                                                          envelope, self.rfile.read(length)), HTTPStatus.CREATED)
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except user_files_mod.FileError as error:
                return self._json({"error": str(error)}, error.status)
            except (ValueError, UnicodeError, binascii.Error):
                return self._json({"error": "invalid upload request"}, HTTPStatus.BAD_REQUEST)
            except (OSError, sqlite3.Error, user_files_mod.schema_version.SchemaVersionError):
                return self._json({"error": "file storage unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            finally:
                if db is not None:
                    db.close()

        def _agent_workspace_route(self, path: str, method: str) -> None:
            from urllib.parse import parse_qs
            self._set_cookie = []
            if not self._is_secure():
                return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            if method == "GET" and path == "/api/agent-workspace/orientation":   # [ORIENT] any signed-in account, its own
                principal = self._principal()
                if principal.user_id is None:
                    return self._json({"error": "sign in first"}, HTTPStatus.UNAUTHORIZED)
                full = parse_qs(self.path.partition("?")[2]).get("full", [""])[0] in ("1", "true", "yes")
                db = agent_workspace_mod.connect(sessions.accounts_db)
                try:
                    return self._json(agent_workspace_mod.orientation(db, principal.user_id, full=full))
                except agent_workspace_mod.WorkspaceError as error:
                    return self._json({"error": str(error)}, error.status)
                finally:
                    db.close()
            if path == "/api/agent-workspace/session":
                # [SESSIONS] any signed-in account keeps or drops its own character's kept session (stage 5)
                principal = self._principal()
                if principal.user_id is None:
                    return self._json({"error": "sign in first"}, HTTPStatus.UNAUTHORIZED)
                if method != "POST":
                    return self._json({"error": "POST keep or drop"}, HTTPStatus.METHOD_NOT_ALLOWED)
                if self.headers.get("X-Meowdoku-Workspace") != "1":
                    return self._json({"error": "workspace write header required"}, HTTPStatus.FORBIDDEN)
                body = self._body_json(limit=4096)
                if body is None:
                    return
                db = agent_workspace_mod.connect(sessions.accounts_db)
                try:
                    if not isinstance(body, dict):
                        raise agent_workspace_mod.WorkspaceError("object required")
                    return self._json(agent_workspace_mod.keep_session(db, principal.user_id, body))
                except agent_workspace_mod.WorkspaceError as error:
                    return self._json({"error": str(error)}, error.status)
                finally:
                    db.close()
            if path == "/api/agent-workspace/guidance":
                # [GUIDANCE] the reducer (an account whose profile declares the job "reduce") claims requests and returns
                # reductions; operators and reducers read the cache's status. agent_guidance.py.
                principal = self._principal()
                if principal.user_id is None:
                    return self._json({"error": "sign in first"}, HTTPStatus.UNAUTHORIZED)
                if method == "POST" and self.headers.get("X-Meowdoku-Workspace") != "1":
                    return self._json({"error": "workspace write header required"}, HTTPStatus.FORBIDDEN)
                db = agent_workspace_mod.connect(sessions.accounts_db)
                try:
                    if method == "GET":
                        if principal.role not in ("operator", "admin") and not agent_guidance_mod.is_reducer(db, principal.user_id):
                            raise agent_guidance_mod.GuidanceError("operators and reducers read the guidance cache", 403)
                        return self._json(agent_guidance_mod.status(db))
                    body = self._body_json(limit=agent_guidance_mod.MAX_BUDGET + 8192)
                    if body is None:
                        return
                    action = body.get("action") if isinstance(body, dict) else None
                    if action == "claim":
                        return self._json(agent_guidance_mod.claim(db, principal.user_id))
                    if action == "submit":
                        return self._json(agent_guidance_mod.submit(db, principal.user_id, body))
                    if action == "fail":
                        return self._json(agent_guidance_mod.fail(db, principal.user_id, body))
                    raise agent_guidance_mod.GuidanceError("action is claim, submit or fail")
                except agent_workspace_mod.WorkspaceError as error:
                    return self._json({"error": str(error)}, error.status)
                finally:
                    db.close()
            if path in ("/api/agent-workspace/decisions/map", "/api/agent-workspace/decisions/at"):
                # [DECISIONS] any signed-in account walks its own decision graph and keeps its own place
                principal = self._principal()
                if principal.user_id is None:
                    return self._json({"error": "sign in first"}, HTTPStatus.UNAUTHORIZED)
                if method == "POST" and self.headers.get("X-Meowdoku-Workspace") != "1":
                    return self._json({"error": "workspace write header required"}, HTTPStatus.FORBIDDEN)
                db = agent_workspace_mod.connect(sessions.accounts_db)
                try:
                    if method == "GET" and path.endswith("/map"):
                        return self._json(agent_decisions_mod.as_map(db, principal.user_id))
                    if method == "GET":
                        return self._json(agent_decisions_mod.here(db, principal.user_id))
                    body = self._body_json(limit=4096)
                    if body is None:
                        return
                    if not isinstance(body, dict) or set(body) != {"at"}:
                        raise agent_decisions_mod.DecisionError("give at: a place of your decision graph")
                    return self._json(agent_decisions_mod.move(db, principal.user_id, body["at"]))
                except agent_workspace_mod.WorkspaceError as error:
                    return self._json({"error": str(error)}, error.status)
                finally:
                    db.close()
            if not self._require("operator_workspace") or self._principal().role not in ("operator", "admin"):
                return
            if method == "POST" and self.headers.get("X-Meowdoku-Workspace") != "1":
                return self._json({"error": "workspace write header required"}, HTTPStatus.FORBIDDEN)
            query = parse_qs(self.path.partition("?")[2])
            db = None
            try:
                db = agent_workspace_mod.connect(sessions.accounts_db)
                if method == "GET":
                    if path == "/api/agent-workspace/profiles":
                        agent_workspace_mod.seed_builtin_profiles(db, self._principal().user_id)
                        return self._json(agent_workspace_mod.profiles(db))
                    if path == "/api/agent-workspace/instances":
                        return self._json(agent_workspace_mod.instances(db))
                    if path.startswith("/api/agent-workspace/instance/"):
                        return self._json(agent_workspace_mod.instance(db, path.rsplit("/", 1)[1]))
                    if path.startswith("/api/agent-workspace/profile/"):
                        return self._json(agent_workspace_mod.profile(db, path.rsplit("/", 1)[1]))
                    if path.startswith("/api/agent-workspace/job/"):
                        return self._json(agent_workspace_mod.profile_job(db, path.rsplit("/", 1)[1]))
                    if path == "/api/agent-workspace/resolve":
                        return self._json(agent_workspace_mod.resolve_profile(
                            db, (query.get("profile") or [None])[0], (query.get("job") or [None])[0]))
                    if path == "/api/agent-workspace":
                        return self._json(agent_workspace_mod.index(db))
                    if path == "/api/agent-workspace/decisions":       # [DECISIONS] a whole graph, for operators
                        return self._json(agent_decisions_mod.listing(
                            db, (query.get("graph") or [agent_decisions_mod.DEFAULT_GRAPH])[0]))
                    if path == "/api/agent-workspace/children":
                        return self._json(agent_workspace_mod.children(db, (query.get("parent") or [None])[0],
                                                                      (query.get("kind") or [None])[0]))
                    if path.startswith("/api/agent-workspace/document/"):
                        return self._json(agent_workspace_mod.document(db, path.rsplit("/", 1)[1]))
                if method == "POST" and path in ("/api/agent-workspace/profiles", "/api/agent-workspace/jobs",
                                                  "/api/agent-workspace/instances"):
                    body = self._body_json(limit=agent_workspace_mod.MAX_DOC_BYTES + 8192)
                    if body is None:
                        return
                    if not isinstance(body, dict):
                        raise agent_workspace_mod.WorkspaceError("object required")
                    if path.endswith("/profiles"):
                        if body.get("action") == "save":
                            return self._json(agent_workspace_mod.save_profile(db, body))
                        if body.get("action") == "delete":
                            return self._json(agent_workspace_mod.delete_profile(db, body.get("id")))
                        if body.get("action") == "capacity":       # [CAPACITY] stateful or stateless, declared
                            return self._json(agent_workspace_mod.save_capacity(db, self._principal().user_id, body))
                    elif path.endswith("/jobs"):
                        if body.get("action") == "save":
                            return self._json(agent_workspace_mod.save_profile_job(db, body))
                        if body.get("action") == "delete":
                            return self._json(agent_workspace_mod.delete_profile_job(db, body.get("id")))
                    else:
                        if body.get("action") == "save":
                            return self._json(agent_workspace_mod.save_instance(db, body))
                        if body.get("action") == "delete":
                            return self._json(agent_workspace_mod.delete_instance(db, body.get("id")))
                        if body.get("action") == "transfer":
                            return self._json(agent_workspace_mod.transfer_instance(
                                db, body.get("id"), body.get("target_profile_id")))
                    raise agent_workspace_mod.WorkspaceError("action must be save or delete")
                if method == "POST" and path == "/api/agent-workspace/decisions":   # [DECISIONS] operator edits
                    body = self._body_json(limit=agent_decisions_mod.MAX_BODY + 8192)
                    if body is None:
                        return
                    return self._json(agent_decisions_mod.change(db, body))
                if method == "POST" and path == "/api/agent-workspace/documents":
                    body = self._body_json(limit=agent_workspace_mod.MAX_DOC_BYTES + 8192)
                    if body is None:
                        return
                    if body.get("action") == "delete":
                        return self._json(agent_workspace_mod.delete_document(db, body.get("id")))
                    if body.get("action") == "save":
                        return self._json(agent_workspace_mod.save_document(db, self._principal().user_id, body))
                    raise agent_workspace_mod.WorkspaceError("action must be save or delete")
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except agent_workspace_mod.WorkspaceError as error:
                return self._json({"error": str(error)}, error.status)
            except (OSError, sqlite3.Error):
                return self._json({"error": "agent workspace unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            finally:
                if db is not None:
                    db.close()

        def _scratch_route(self, path: str, method: str) -> None:
            from urllib.parse import parse_qs
            self._set_cookie = []
            if not self._is_secure():
                return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            account = self._account()
            if account is None:
                return self._json({"error": "sign in first"}, HTTPStatus.UNAUTHORIZED)
            principal = self._principal()
            temporary = principal.role == "trial"
            if not temporary and not self._require("agent_scratch"):
                return
            if method == "POST" and self.headers.get("X-Meowdoku-Workspace") != "1":
                return self._json({"error": "workspace write header required"}, HTTPStatus.FORBIDDEN)
            owner_id = principal.user_id
            query = parse_qs(self.path.partition("?")[2])
            db = None
            try:
                db = agent_workspace_mod.connect(sessions.accounts_db)
                if temporary:
                    files = agent_workspace_mod.temp_files(self.headers.get("Cookie"), owner_id)
                    if files:
                        for name, value in files.items():
                            try:
                                agent_workspace_mod.scratch_read(db, owner_id, name)
                            except agent_workspace_mod.WorkspaceError as error:
                                if error.status != 404:
                                    raise
                                agent_workspace_mod.scratch_write(db, owner_id, name, value)
                        self._set_cookie.append(agent_workspace_mod.TEMP_COOKIE +
                                                "=; Path=/api/scratch; Max-Age=0; HttpOnly; SameSite=Lax; Secure")
                if method == "GET" and path == "/api/scratch":
                    return self._json(agent_workspace_mod.scratch_list(db, owner_id))
                if method == "GET" and path == "/api/scratch/file":
                    return self._json(agent_workspace_mod.scratch_read(db, owner_id, (query.get("name") or [None])[0]))
                if method == "POST" and path == "/api/scratch":
                    body = self._body_json(limit=agent_workspace_mod.MAX_SCRATCH_FILE_BYTES + 8192)
                    if body is None:
                        return
                    if body.get("action") == "write":
                        return self._json(agent_workspace_mod.scratch_write(db, owner_id, body.get("name"), body.get("body")))
                    if body.get("action") == "delete":
                        return self._json(agent_workspace_mod.scratch_delete(db, owner_id, body.get("name")))
                    raise agent_workspace_mod.WorkspaceError("action must be write or delete")
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except agent_workspace_mod.WorkspaceError as error:
                return self._json({"error": str(error)}, error.status)
            except (OSError, sqlite3.Error):
                return self._json({"error": "scratch unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            finally:
                if db is not None:
                    db.close()

        def _memory_route(self, path: str, method: str) -> None:
            if not self._is_secure():
                return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            principal = self._principal()
            if principal.user_id is None:
                return self._json({"error": "sign in first"}, HTTPStatus.UNAUTHORIZED)
            if principal.role == "trial" or not self._require("agent_scratch"):
                return
            if method == "POST" and self.headers.get("X-Meowdoku-Workspace") != "1":
                return self._json({"error": "workspace write header required"}, HTTPStatus.FORBIDDEN)
            db = None
            try:
                db = agent_workspace_mod.connect(sessions.accounts_db)
                operator = principal.role in ("operator", "admin")
                if method == "GET" and path == "/api/memory":
                    return self._json(agent_workspace_mod.memory_list(db, principal.user_id))
                if method == "GET" and path.startswith("/api/memory/file/"):
                    return self._json(agent_workspace_mod.memory_read(
                        db, principal.user_id, path.rsplit("/", 1)[1], operator))
                if method == "POST" and path == "/api/memory":
                    body = self._body_json(limit=agent_workspace_mod.MAX_SCRATCH_FILE_BYTES + 8192)
                    if body is None:
                        return
                    if not isinstance(body, dict):
                        raise agent_workspace_mod.WorkspaceError("object required")
                    if body.get("action") == "write":
                        return self._json(agent_workspace_mod.memory_write(db, principal.user_id, body))
                    if body.get("action") == "delete":
                        return self._json(agent_workspace_mod.memory_delete(db, principal.user_id, body.get("id")))
                    if body.get("action") == "transfer" and operator:
                        return self._json(agent_workspace_mod.memory_transfer(
                            db, principal.user_id, body.get("id"), body.get("to")))
                    raise agent_workspace_mod.WorkspaceError("action must be write, delete or authorized transfer", 403)
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except agent_workspace_mod.WorkspaceError as error:
                return self._json({"error": str(error)}, error.status)
            except (OSError, sqlite3.Error):
                return self._json({"error": "memory unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            finally:
                if db is not None:
                    db.close()

        def _agent_runs_route(self, path: str, method: str) -> None:
            if not self._is_secure():
                return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            principal = self._principal()
            worker = path in ("/api/agent-runs/claim", "/api/agent-runs/complete")
            if worker:
                if principal.username != "llama" or not self._require("agent_scratch"):
                    return self._json({"error": "Llama account required"}, HTTPStatus.FORBIDDEN)
            elif not self._require("operator_workspace") or principal.role not in ("operator", "admin"):
                return
            if method == "POST" and self.headers.get("X-Meowdoku-Workspace") != "1":
                return self._json({"error": "workspace write header required"}, HTTPStatus.FORBIDDEN)
            db = None
            try:
                db = agent_workspace_mod.connect(sessions.accounts_db)
                if method == "GET":
                    if path == "/api/agent-runs":
                        return self._json(agent_runs_mod.list_runs(db))
                    if path.startswith("/api/agent-runs/"):
                        return self._json(agent_runs_mod.read(db, path.rsplit("/", 1)[1]))
                if method == "POST":
                    body = self._body_json(limit=agent_runs_mod.MAX_PROMPT_BYTES + 8192)
                    if body is None:
                        return
                    if not isinstance(body, dict):
                        raise agent_workspace_mod.WorkspaceError("object required")
                    if path == "/api/agent-runs":
                        return self._json(agent_runs_mod.submit(db, body))
                    if path == "/api/agent-runs/claim":
                        return self._json(agent_runs_mod.claim(db, principal.user_id, body.get("limit", 16)))
                    if path == "/api/agent-runs/complete":
                        return self._json(agent_runs_mod.complete(db, principal.user_id, body))
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except agent_workspace_mod.WorkspaceError as error:
                return self._json({"error": str(error)}, error.status)
            except (OSError, sqlite3.Error):
                return self._json({"error": "agent run queue unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            finally:
                if db is not None:
                    db.close()

        def _agent_execution_route(self, path: str, method: str) -> None:
            if not self._is_secure():
                return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            if not self._require("agent_execute"):
                return
            principal = self._principal()
            if method == "POST" and self.headers.get("X-Meowdoku-Workspace") != "1":
                return self._json({"error": "workspace write header required"}, HTTPStatus.FORBIDDEN)
            db = None
            try:
                db = agent_execution_mod.connect(sessions.accounts_db)
                if method == "GET" and path.startswith("/api/agent-execution/"):
                    return self._json(agent_execution_mod.read(db, principal.user_id, path.rsplit("/", 1)[1]))
                if method == "POST" and path in ("/api/agent-execution/exec", "/api/agent-execution/python"):
                    body = self._body_json(limit=agent_execution_mod.MAX_SOURCE_BYTES + 1024)
                    if body is None:
                        return
                    if not isinstance(body, dict) or set(body) != {"source"}:
                        raise agent_execution_mod.ExecutionError("expected source")
                    return self._json(agent_execution_mod.submit(db, principal.user_id, principal.username,
                                                                  path.rsplit("/", 1)[1], body["source"]))
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except agent_execution_mod.ExecutionError as error:
                return self._json({"error": str(error)}, error.status)
            except (OSError, sqlite3.Error):
                return self._json({"error": "agent execution queue unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            finally:
                if db is not None:
                    db.close()

        def _agent_training_arena_route(self, path: str, method: str) -> None:
            if not self._is_secure():
                return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            principal = self._principal()
            if method == "GET" and path == "/api/agent-training-arena/by-source":
                if self._is_viewer():
                    return self._refuse_viewer()
                if not self._require("view_site"):
                    return
                if principal.user_id is None:
                    return self._json({"error": "sign in first"}, HTTPStatus.UNAUTHORIZED)
                from http.cookies import SimpleCookie
                from urllib.parse import parse_qs
                query = parse_qs(self.path.partition("?")[2])
                if set(query) != {"kind", "id"} or any(len(values) != 1 for values in query.values()):
                    return self._json({"error": "kind and id required"}, HTTPStatus.BAD_REQUEST)
                kind, source_id = query["kind"][0], query["id"][0]
                if kind not in ("ticket", "research"):
                    return self._json({"error": "invalid source kind"}, HTTPStatus.BAD_REQUEST)
                jar = SimpleCookie(self.headers.get("Cookie", ""))
                token = jar[ACCOUNT_COOKIE].value if ACCOUNT_COOKIE in jar else None
                try:
                    if kind == "ticket":
                        issue_tickets_mod.Service(sessions.accounts).get(token, source_id)
                    else:
                        source = ticket_research_mod.Service(sessions.accounts).snapshot(token, source_id)
                        if source.get("requires_affirmation"):
                            return self._json({"error": "join the Research case to read its attempts"}, HTTPStatus.FORBIDDEN)
                except (issue_tickets_mod.IssueError, ticket_research_mod.ResearchError) as error:
                    return self._json({"error": str(error)}, error.status)
                db = agent_workspace_mod.connect(sessions.accounts_db)
                try:
                    return self._json(agent_training_arena_mod.by_source(db, kind, source_id))
                except agent_training_arena_mod.ArenaError as error:
                    return self._json({"error": str(error)}, error.status)
                finally:
                    db.close()
            if self._is_viewer():
                return self._refuse_viewer()
            if not self._require("operator_workspace"):
                return
            if principal.role not in ("operator", "admin"):
                return self._json({"error": "operator or admin required"}, HTTPStatus.FORBIDDEN)
            if method == "POST" and self.headers.get("X-Meowdoku-Arena") != "1":
                return self._json({"error": "arena write header required"}, HTTPStatus.FORBIDDEN)
            db = None
            try:
                db = agent_workspace_mod.connect(sessions.accounts_db)
                if method == "GET":
                    if path == "/api/agent-training-arena":
                        return self._json(agent_training_arena_mod.listing(db, principal.user_id))
                    if path.startswith("/api/agent-training-arena/"):
                        return self._json(agent_training_arena_mod.read(db, principal.user_id, path.rsplit("/", 1)[1]))
                if method == "POST":
                    body = self._body_json(limit=agent_training_arena_mod.MAX_RESULT + 8192)
                    if body is None:
                        return
                    if path == "/api/agent-training-arena":
                        agent_training_arena_mod.validate(body)
                        from http.cookies import SimpleCookie
                        jar = SimpleCookie(self.headers.get("Cookie", ""))
                        token = jar[ACCOUNT_COOKIE].value if ACCOUNT_COOKIE in jar else None
                        source = body["source"]
                        if source["kind"] == "ticket":
                            issue_tickets_mod.Service(sessions.accounts).get(token, source["id"])
                        else:
                            resolved = ticket_research_mod.Service(sessions.accounts).snapshot(token, source["id"])
                            if resolved.get("requires_affirmation"):
                                raise agent_training_arena_mod.ArenaError("join the Research case before using it", 403)
                        return self._json(agent_training_arena_mod.submit(db, principal.user_id, body))
                    if path == "/api/agent-training-arena/claim":
                        return self._json(agent_training_arena_mod.claim(db, principal.user_id))
                    if path == "/api/agent-training-arena/heartbeat":
                        return self._json(agent_training_arena_mod.heartbeat(db, principal.user_id, body))
                    if path == "/api/agent-training-arena/complete":
                        return self._json(agent_training_arena_mod.complete(db, principal.user_id, body))
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except agent_training_arena_mod.ArenaError as error:
                return self._json({"error": str(error)}, error.status)
            except (issue_tickets_mod.IssueError, ticket_research_mod.ResearchError) as error:
                return self._json({"error": str(error)}, error.status)
            except (OSError, sqlite3.Error):
                return self._json({"error": "arena storage unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            finally:
                if db is not None:
                    db.close()

        def _pages_route(self, path: str, method: str) -> None:
            """Shared account authorship, with dev previews and release-only stable reads."""
            import base64
            import binascii
            import re
            import sqlite3
            from urllib.parse import parse_qs, unquote

            self._set_cookie = []
            self._classify()
            actor = self._principal().user_id
            site = "dev" if getattr(sessions, "require_cap", "") == "dev_ui" else "release"
            db = None
            try:
                db = authored_pages.connect(sessions.accounts_db)
                caps = self._caps()
                origin = None
                if method == "GET":
                    origin = authored_pages.product_origin(os.environ.get("SPEAKTOME_PRODUCT_ORIGIN"), self.headers.get("Host"),
                                                           site_origin=os.environ.get("SPEAKTOME_PUBLIC_ORIGIN"))
                if method == "GET" and path == "/api/pages":
                    query = parse_qs(self.path.partition("?")[2], keep_blank_values=True)
                    if set(query) - {"author", "mine", "shared"} or any(len(v) != 1 for v in query.values()):
                        raise authored_pages.PageError("invalid feed query")
                    author = query.get("author", [None])[0]
                    if author is not None and (not isinstance(author, str) or not 3 <= len(author) <= 32):
                        raise authored_pages.PageError("invalid author")
                    mine = query.get("mine", ["0"])[0] == "1"
                    shared = query.get("shared", ["0"])[0] == "1"
                    if any(query.get(key, ["0"])[0] not in ("0", "1") for key in ("mine", "shared")):
                        raise authored_pages.PageError("invalid feed query")
                    pages = authored_pages.listing(db, site=site, actor=actor, author=author, mine=mine, shared=shared, caps=caps)
                    for page in pages:
                        if page["stage"] == "release":
                            page["current_view"] = "/p/" + page["id"] + "/?view=current"
                        if origin and page["stage"] == "release":
                            page["product_view"] = "/p/" + page["id"] + "/?view=product"
                    return self._json({"pages": pages})
                from meowdoku import dev_page_projects
                project_match = re.fullmatch(r"/api/pages/([0-9a-f]{32})/project", path)
                if method == "GET" and project_match:
                    return self._json(dev_page_projects.editor(db, project_match[1], actor, caps))
                release_match = re.fullmatch(r"/api/pages/([0-9a-f]{32})/(releases|default|writer)", path)
                if method == "GET" and release_match and release_match[2] == "releases":
                    return self._json(page_releases.owner_versions(db, actor, release_match[1]))
                access_match = re.fullmatch(r"/api/pages/(?:([0-9a-f]{32})/access|access-default)", path)
                if method == "GET" and access_match:
                    return self._json(authored_pages.sharing(db, actor, access_match[1]))
                match = re.fullmatch(r"/api/pages/([0-9a-f]{32})/contract", path)
                if method == "GET" and match:
                    return self._json(authored_pages.descriptor(db, match[1], site=site, actor=actor, caps=caps))
                if method == "GET" and (path.startswith("/p/") or path.startswith("/site/programs/")):
                    if path.startswith("/p/"):
                        match = re.fullmatch(r"/p/([0-9a-f]{32})(?:/(.*))?", path)
                        if match is None:
                            raise authored_pages.PageError("page not found", 404)
                        view = self.path.partition("?")[2]
                        if not match[2] and view == "view=current":
                            selected = page_releases.current(db, match[1])
                            self.send_response(HTTPStatus.TEMPORARY_REDIRECT)
                            self.send_header("Location", "/p/" + selected + "/" + ("?view=product" if origin else ""))
                            self.send_header("Content-Length", "0")
                            self.send_header("Cache-Control", "no-store")
                            self.end_headers()
                            return
                        if not match[2] and view in ("view=product", "view=development", "view=files"):
                            if view == "view=product":
                                data = authored_pages.release_product_shell(db, match[1], origin)
                            elif view == "view=files":
                                data = authored_pages.release_file_index(db, match[1], origin)
                            else:
                                data = authored_pages.development_view(db, match[1], actor, caps, origin=origin)
                            self.send_response(HTTPStatus.OK)
                            self.send_header("Content-Type", "text/html; charset=utf-8")
                            # Keep the site-nav response filter from rewriting the product document.
                            self.send_header("Content-Disposition", "inline")
                            self.send_header("Content-Length", str(len(data)))
                            self.send_header("Cache-Control", "no-store")
                            self.send_header("Content-Security-Policy", ("default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
                                                                        + (f"; frame-src {origin}; script-src 'sha256-{authored_pages.FRAME_HOST_HASH}'" if origin else "")))
                            self.send_header("Referrer-Policy", "no-referrer")
                            self.end_headers()
                            self.wfile.write(data)
                            return
                        page_id, asset = match[1], unquote(match[2] or "index.html")
                    else:
                        page_id, asset = authored_pages.bundle_asset_ref(db, path, site=site, actor=actor)
                    data, content_type, stage = authored_pages.read_asset(db, page_id, path=asset, site=site, actor=actor)
                    if stage == "release" and origin:
                        self.send_response(HTTPStatus.TEMPORARY_REDIRECT)
                        self.send_header("Location", origin + self.path)
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Referrer-Policy", "no-referrer")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", content_type)
                    if stage == "release" and self.path.partition("?")[2] == "download=1":
                        from urllib.parse import quote
                        filename = quote(asset.rsplit("/", 1)[-1], safe="")
                        self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + filename)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Content-Security-Policy", "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval' blob: https: http:; style-src 'unsafe-inline' https: http:; img-src data: blob: https: http:; connect-src https: http:; media-src data: blob: https: http:; worker-src blob:; object-src 'none'; base-uri 'none'")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if method == "POST":
                    if not self._is_secure():
                        return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
                    expected = "https://" + self.headers.get("Host", "")
                    if self.headers.get("Origin") != expected or self.headers.get("Sec-Fetch-Site") == "cross-site":
                        return self._json({"error": "same-origin publication required"}, HTTPStatus.FORBIDDEN)
                    if actor is None:
                        return self._json({"error": "sign in first"}, HTTPStatus.UNAUTHORIZED)
                    if project_match:
                        body = self._body_json(limit=16384)
                        if body is None:
                            return
                        return self._json(dev_page_projects.editor(db, project_match[1], actor, caps, body=body,
                                          deploy=HERE / "deploy", content=sessions.state.content_dir, accounts=sessions.accounts_db))
                    if access_match:
                        body = self._body_json(limit=16384)
                        if body is None:
                            return
                        return self._json(authored_pages.sharing(db, actor, access_match[1], body=body))
                    if release_match:
                        body = self._body_json()
                        if body is None:
                            return
                        if (isinstance(body, dict) and release_match[2] == "default" and "strategy" in body
                                and set(body) <= {"strategy", "release_id", "request_id"}):
                            return self._json(page_releases.select(db, actor, release_match[1], body["strategy"],
                                                                   body.get("release_id"), body.get("request_id")))
                        if isinstance(body, dict) and release_match[2] == "writer" and set(body) == {"writer", "peer_source_ref", "allow"}:
                            return self._json(page_releases.bind(db, actor, release_match[1], body["writer"], body["peer_source_ref"], body["allow"]))
                        raise authored_pages.PageError("invalid source release operation")
                    if path == "/api/pages":
                        body = self._body_json(limit=750000)
                        if body is None:
                            return
                        required = {"title", "description", "content_type", "content_base64", "confirmed_public_copy"}
                        if not required.issubset(body) or set(body) - (required | {"page_contract"}) or body["confirmed_public_copy"] is not True:
                            raise authored_pages.PageError("explicit public-copy confirmation required")
                        raw = base64.b64decode(body["content_base64"], validate=True)
                        return self._json(authored_pages.upload(db, actor, title=body["title"],
                                                                description=body["description"], content=raw,
                                                                content_type=body["content_type"],
                                                                page_contract=body.get("page_contract")), HTTPStatus.CREATED)
                    match = re.fullmatch(r"/api/pages/([0-9a-f]{32})/bake", path)
                    if match:
                        body = self._body_json()
                        if body is None:
                            return
                        if body != {}:
                            raise authored_pages.PageError("expected empty bake request")
                        return self._json(authored_pages.bake(db, actor, match[1]), HTTPStatus.CREATED)
                    match = re.fullmatch(r"/api/pages/([0-9a-f]{32})/stage", path)
                    if match:
                        body = self._body_json()
                        if body is None:
                            return
                        if set(body) != {"stage"}:
                            raise authored_pages.PageError("expected stage")
                        return self._json(authored_pages.stage(db, actor, match[1], body["stage"]))
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except (authored_pages.PageError, authored_pages.account_content.AccessError) as error:
                return self._json({"error": str(error)}, error.status)
            except (ValueError, TypeError, binascii.Error):
                return self._json({"error": "invalid page request"}, HTTPStatus.BAD_REQUEST)
            except (OSError, sqlite3.Error, authored_pages.schema_version.SchemaVersionError):
                return self._json({"error": "page storage unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            finally:
                if db is not None:
                    db.close()

        def _file_keys_route(self, path: str, method: str) -> None:
            from urllib.parse import parse_qs
            import sqlite3
            self._set_cookie = []
            if not self._require("message"):
                return
            if not self._is_secure():
                return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            me = self._principal().user_id
            if me is None:
                return self._json({"error": "sign in first"}, HTTPStatus.UNAUTHORIZED)
            db = None
            try:
                db = user_files_mod.connect(sessions.accounts_db)
                if method == "GET" and path == "/api/file-keys/me":
                    return self._json(user_files_mod.key_bundle(db, me))
                if method == "GET" and path == "/api/file-keys/peer":
                    username = (parse_qs(self.path.partition("?")[2]).get("username") or [""])[0]
                    peer = user_files_mod.peer_key(db, me, username)
                    return self._json({"username": peer["username"], "public_spki": peer["public_spki"],
                                       "fingerprint": peer["fingerprint"]})
                if method == "POST" and path == "/api/file-keys/me":
                    if self.headers.get("Origin") != "https://" + self.headers.get("Host", "") or self.headers.get("X-Meowdoku-Key") != "1":
                        return self._json({"error": "same-origin key setup required"}, HTTPStatus.FORBIDDEN)
                    if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
                        return self._json({"error": "JSON only"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                    body = self._body_json(8192)
                    if body is None:
                        return
                    return self._json(user_files_mod.register_key(db, me, body), HTTPStatus.CREATED)
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except user_files_mod.FileError as error:
                return self._json({"error": str(error)}, error.status)
            except (OSError, sqlite3.Error, user_files_mod.schema_version.SchemaVersionError):
                return self._json({"error": "file key storage unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            finally:
                if db is not None:
                    db.close()

        def _paper_credentials_route(self, method: str) -> None:
            self._set_cookie = []
            if not self._is_secure():
                return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            account_id = self._principal().user_id
            if account_id is None:
                return self._json({"error": "sign in first"}, HTTPStatus.UNAUTHORIZED)
            if method == "GET":
                return self._json({"configured": alpaca_credentials_mod.configured(sessions.state.secrets_dir, account_id)})
            origin = self.headers.get("Origin")
            expected = "https://" + self.headers.get("Host", "")
            if origin != expected or self.headers.get("X-Meowdoku-Secret") != "1":
                return self._json({"error": "same-origin secret submission required"}, HTTPStatus.FORBIDDEN)
            if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
                return self._json({"error": "JSON only"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            body = self._body_json(2048)
            if body is None:
                return
            if set(body) != {"key_id", "secret_key"}:
                return self._json({"error": "provide paper key ID and secret"}, HTTPStatus.BAD_REQUEST)
            try:
                alpaca_credentials_mod.save_paper(sessions.state.secrets_dir, account_id,
                                                   body["key_id"], body["secret_key"])
                market_data_mod.invalidate(account_id)
                return self._json({"configured": True})
            except alpaca_credentials_mod.CredentialError as error:
                return self._json({"error": str(error)}, error.status)
            except OSError:
                return self._json({"error": "credential storage unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)

        def _markets_route(self, path: str) -> None:
            from urllib.parse import parse_qs
            self._set_cookie = []
            if not self._is_secure():
                return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            account_id = self._principal().user_id
            if account_id is None:
                return self._json({"error": "sign in first"}, HTTPStatus.UNAUTHORIZED)
            activity_db = paper_arena_mod.connect(sessions.state.sql_dir / "paper_arena.sqlite")
            try:
                channel = "mcp_reported" if self.headers.get("X-Meowdoku-Entry") == "mcp" else "rest"
                paper_arena_mod.record_activity(activity_db, account_id, self.headers.get("X-Meowdoku-Bot") or None,
                                                channel, "get " + path)
            except paper_arena_mod.ArenaError as error:
                return self._json({"error": str(error)}, error.status)
            finally:
                activity_db.close()
            stock = (parse_qs(self.path.partition("?")[2]).get("stock") or ["AAPL"])[0]
            try:
                action = market_data_mod.history if path.endswith("/history") else market_data_mod.now
                return self._json(action(sessions.state.secrets_dir, account_id, stock))
            except market_data_mod.MarketError as error:
                return self._json({"error": str(error)}, error.status)
            except alpaca_credentials_mod.CredentialError as error:
                return self._json({"error": str(error)}, error.status)

        def _paper_route(self, path: str, method: str) -> None:
            def positive_fill(value) -> bool:
                try:
                    return Decimal(str(value)) > 0
                except (InvalidOperation, TypeError):
                    return False

            self._set_cookie = []
            if not self._is_secure():
                return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            if path == "/api/paper/qualification/live":
                if method != "GET":
                    return self._json({"error": "read-only"}, HTTPStatus.METHOD_NOT_ALLOWED)
                db = paper_arena_mod.connect(sessions.state.sql_dir / "paper_arena.sqlite")
                try:
                    return self._json(qualification_runs_mod.public_snapshot(db))
                finally:
                    db.close()
            account = self._account()
            if account is None:
                return self._json({"error": "sign in to use paper trading"}, HTTPStatus.UNAUTHORIZED)
            if self._is_viewer():
                return self._refuse_viewer()
            if method == "POST":
                expected = "https://" + self.headers.get("Host", "")
                if self.headers.get("Origin") not in (None, expected) or self.headers.get("Sec-Fetch-Site") == "cross-site":
                    return self._json({"error": "cross-origin paper writes are not allowed"}, HTTPStatus.FORBIDDEN)
                if self.headers.get("Content-Type", "").split(";", 1)[0].lower() != "application/json":
                    return self._json({"error": "application/json required"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                body = self._body_json(4096)
                if body is None:
                    return
            else:
                body = None
            dm_query = None
            entry_channel = "dm" if path == "/api/paper/dm" else "mcp_reported" if self.headers.get("X-Meowdoku-Entry") == "mcp" else "rest"
            if path == "/api/paper/dm" and method == "POST":
                if not isinstance(body, dict) or set(body) != {"verb", "target", "input"} or not isinstance(body["input"], dict):
                    return self._json({"error": "expected verb, target and input"}, HTTPStatus.BAD_REQUEST)
                command = (body["verb"], body["target"])
                dispatch = {("look", "account"): ("/api/paper/account", "GET"),
                            ("look", "bots"): ("/api/paper/bots", "GET"),
                            ("look", "presence"): ("/api/paper/presence", "GET"),
                            ("look", "strategies"): ("/api/paper/strategies", "GET"),
                            ("look", "orders"): ("/api/paper/orders", "GET"),
                            ("look", "mock_orders"): ("/api/paper/mock/orders", "GET"),
                            ("look", "mock_ledger"): ("/api/paper/mock/ledger", "GET"),
                            ("look", "scoreboard"): ("/api/paper/scoreboard", "GET"),
                            ("look", "proposals"): ("/api/paper/proposals", "GET"),
                            ("look", "qualification"): ("/api/paper/qualification/live", "GET"),
                            ("look", "picture"): ("/api/nodus/picture", "GET"),
                            ("look", "map"): ("/api/paper/map", "GET"),
                            ("examine", "node"): ("/api/paper/map/query", "GET"),
                            ("make", "strategy"): ("/api/paper/strategies", "POST"),
                            ("make", "bot"): ("/api/paper/bots", "POST"),
                            ("make", "order"): ("/api/paper/orders", "POST"),
                            ("make", "mock_order"): ("/api/paper/mock/orders", "POST"),
                            ("use", "reconcile"): ("/api/paper/orders/reconcile", "POST")}
                dispatch[("use", "nodus_ui")] = ("/api/nodus/action", "POST")
                if command not in dispatch:
                    return self._json({"error": "unknown paper DM command"}, HTTPStatus.BAD_REQUEST)
                path, method = dispatch[command]
                body = body["input"]
                picture_instance = None
                if command == ("look", "picture"):
                    if set(body) - {"instance"} or ("instance" in body and not isinstance(body["instance"], str)):
                        return self._json({"error": "picture accepts an optional instance"}, HTTPStatus.BAD_REQUEST)
                    picture_instance = body.get("instance") or None
                if command == ("examine", "node"):
                    if set(body) - {"at", "radius"}:
                        return self._json({"error": "examine accepts at and radius"}, HTTPStatus.BAD_REQUEST)
                    dm_query = body
                elif command == ("look", "mock_ledger"):
                    if set(body) != {"strategy_id"} or not isinstance(body["strategy_id"], str):
                        return self._json({"error": "mock ledger requires strategy_id"}, HTTPStatus.BAD_REQUEST)
                    dm_query = body
                elif command == ("look", "proposals"):
                    if set(body) - {"stock", "offset", "limit"}:
                        return self._json({"error": "proposals accept stock, offset and limit"}, HTTPStatus.BAD_REQUEST)
                    dm_query = body
                elif command == ("use", "reconcile"):
                    if set(body) != {"id"} or not isinstance(body["id"], str):
                        return self._json({"error": "reconcile requires id"}, HTTPStatus.BAD_REQUEST)
                    path = f"/api/paper/orders/{body['id']}/reconcile"
                    body = {}
                elif method == "GET" and body and command != ("look", "picture"):
                    return self._json({"error": "look accepts an empty input"}, HTTPStatus.BAD_REQUEST)
                if path == "/api/nodus/picture":
                    return self._nodus_get(path, picture_instance)
                if path == "/api/nodus/action":
                    return self._nodus_action(body)
            db = paper_arena_mod.connect(sessions.state.sql_dir / "paper_arena.sqlite")
            try:
                if path == "/api/paper/qualification/clear" and method == "POST":
                    if not self._require("account_manage"):
                        return
                    if not isinstance(body, dict) or set(body) != {"id"}:
                        return self._json({"error": "expected qualification run id"}, HTTPStatus.BAD_REQUEST)
                    try:
                        qualification_runs_mod.clear(db, body["id"], actor_id=account["id"])
                    except ValueError as error:
                        return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
                    except LookupError as error:
                        return self._json({"error": str(error)}, HTTPStatus.NOT_FOUND)
                    except RuntimeError as error:
                        return self._json({"error": str(error)}, HTTPStatus.CONFLICT)
                    return self._json({"cleared": body["id"]})
                bot_id = self.headers.get("X-Meowdoku-Bot") or None
                if path != "/api/paper/trainer-events":
                    paper_arena_mod.record_activity(db, account["id"], bot_id, entry_channel,
                                                    method.lower() + " " + path,
                                                    body.get("strategy_id") if isinstance(body, dict) else None)
                if path == "/api/paper/bots":
                    if method == "GET":
                        return self._json(paper_arena_mod.bots(db, account["id"]))
                    if isinstance(body, dict) and body.get("kind") in ("python", "symbolic", "compiled"):
                        source = body.get("source")
                        ref = source.get("ref", "") if isinstance(source, dict) else ""
                        if not isinstance(ref, str):
                            raise paper_arena_mod.ArenaError("source.ref required")
                        owner_key = self._job_identity()[0][0]
                        if body["kind"] == "python" and (not ref.startswith("divider:") or
                                divider_intake_mod.get_job(sessions.state, ref.removeprefix("divider:"), owner_key) is None):
                            raise paper_arena_mod.ArenaError("owned divider job not found", 404)
                        if body["kind"] == "symbolic":
                            math_db = math_jobs_mod.connect(sessions.accounts_db)
                            try:
                                owned = ref.startswith("mathlab:") and math_jobs_mod.get_job(
                                    math_db, sessions.state, ref.removeprefix("mathlab:"), owner_key) is not None
                            finally:
                                math_db.close()
                            if not owned:
                                raise paper_arena_mod.ArenaError("owned math lab job not found", 404)
                        if body["kind"] == "compiled":
                            with lowering_mod.connect(sessions.accounts_db) as lowering_db:
                                exists = ref.startswith("product:") and lowering_db.execute(
                                    "SELECT 1 FROM lowerings WHERE product_sha256=? LIMIT 1", (ref.removeprefix("product:"),)).fetchone()
                            if not exists:
                                raise paper_arena_mod.ArenaError("compiled product not found", 404)
                    result = paper_arena_mod.register_bot(db, account["id"], body)
                    paper_arena_mod.record_activity(db, account["id"], result["id"], entry_channel, "register bot")
                    return self._json(result, HTTPStatus.OK if result["replayed"] else HTTPStatus.CREATED)
                if path == "/api/paper/presence" and method == "GET":
                    from urllib.parse import parse_qs
                    try:
                        offset = int((parse_qs(self.path.partition("?")[2]).get("offset") or ["0"])[0])
                    except ValueError:
                        raise paper_arena_mod.ArenaError("invalid presence offset")
                    return self._json(paper_arena_mod.presence(db, offset=offset))
                if path == "/api/paper/trainer-events" and method == "GET":
                    if not self._require("paper_train"):
                        return
                    from urllib.parse import parse_qs
                    try:
                        after = int((parse_qs(self.path.partition("?")[2]).get("after") or ["0"])[0])
                    except ValueError:
                        raise paper_arena_mod.ArenaError("invalid trainer cursor")
                    return self._json(paper_arena_mod.trainer_events(db, after))
                if path == "/api/paper/qualification/live" and method == "GET":
                    return self._json(qualification_runs_mod.public_snapshot(db))
                if path == "/api/paper/shared-account":
                    if not self._require("account_manage"):
                        return
                    if method == "GET":
                        owner = paper_arena_mod.shared_owner(db)
                        return self._json({"configured": owner is not None})
                    if not isinstance(body, dict) or set(body) != {"username"} or not isinstance(body["username"], str):
                        raise paper_arena_mod.ArenaError("expected username")
                    authority_db = authz_mod._connect(sessions.accounts_db)
                    try:
                        row = authority_db.execute("SELECT id FROM users WHERE username=? COLLATE NOCASE", (body["username"],)).fetchone()
                        if row is None:
                            raise paper_arena_mod.ArenaError("account not found", 404)
                        target = row[0]
                        target_authority = permission_groups_mod.authority(authority_db, target)
                        if target_authority["highest"] != "admin" and not target_authority["service"]:
                            raise paper_arena_mod.ArenaError("shared paper key holder must be an admin or service account", 403)
                        if not alpaca_credentials_mod.configured(sessions.state.secrets_dir, target):
                            raise paper_arena_mod.ArenaError("paper credentials unavailable for that account", 409)
                    finally:
                        authority_db.close()
                    paper_arena_mod.set_shared_owner(db, target, account["id"])
                    return self._json({"configured": True})
                if path == "/api/paper/strategies":
                    if method == "GET":
                        return self._json({"strategies": paper_arena_mod.strategies(db, account["id"])})
                    result = paper_arena_mod.create_strategy(db, account["id"], body)
                    return self._json(result, HTTPStatus.OK if result["replayed"] else HTTPStatus.CREATED)
                if path == "/api/paper/orders" and method == "GET":
                    return self._json({"orders": paper_arena_mod.intents(db, account["id"])})
                if path == "/api/paper/mock/orders" and method == "GET":
                    return self._json(paper_mock_mod.orders(db, account["id"]))
                if path == "/api/paper/mock/ledger" and method == "GET":
                    from urllib.parse import parse_qs
                    strategy_id = (dm_query or {}).get("strategy_id") if dm_query is not None else (
                        parse_qs(self.path.partition("?")[2]).get("strategy_id") or [None])[0]
                    return self._json(paper_mock_mod.ledger(db, account["id"], strategy_id))
                if path == "/api/paper/map" and method == "GET":
                    return self._json(paper_arena_mod.living_map(db, account["id"]))
                if path == "/api/paper/map/query" and method == "GET":
                    from urllib.parse import parse_qs
                    from meowdoku.living_data_query import GraphView, QueryError
                    args = dm_query if dm_query is not None else parse_qs(self.path.partition("?")[2])
                    if dm_query is not None:
                        args = {key: [value] for key, value in dm_query.items()}
                    at = (args.get("at") or [f"paper:{account['id']}"])[0]
                    try:
                        radius = int((args.get("radius") or ["1"])[0])
                        return self._json(GraphView(paper_arena_mod.living_map(db, account["id"]), "world").query(at, radius=radius))
                    except (ValueError, QueryError) as error:
                        return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
                if path == "/api/paper/mock/orders" and method == "POST":
                    if not isinstance(body, dict):
                        raise paper_arena_mod.ArenaError("mock order object required")
                    paper_arena_mod.require_qualified_order(db, account["id"], body.get("strategy_id"), bot_id)
                    prior = paper_mock_mod.replay(db, account["id"], body)
                    if prior is not None:
                        return self._json(prior)
                if path == "/api/paper/orders" and method == "POST":
                    if not isinstance(body, dict):
                        raise paper_arena_mod.ArenaError("paper order object required")
                    paper_arena_mod.require_qualified_order(db, account["id"], body.get("strategy_id"), bot_id)
                authority_db = authz_mod._connect(sessions.accounts_db)
                try:
                    credential_owner = permission_groups_mod.paper_credential_owner(
                        authority_db, account["id"], paper_arena_mod.shared_owner(db))
                finally:
                    authority_db.close()
                keys = alpaca_credentials_mod.load_paper(sessions.state.secrets_dir, credential_owner)
                if path == "/api/paper/account" and method == "GET":
                    broker = paper_broker_mod.account(keys)
                    return self._json({k: broker.get(k) for k in
                                       ("status", "trading_blocked", "buying_power", "equity", "cash", "currency")})
                if path == "/api/paper/scoreboard" and method == "GET":
                    prices = market_data_mod.latest_prices(sessions.state.secrets_dir, credential_owner)
                    return self._json(paper_arena_mod.scoreboard(db, account["id"], prices))
                if path == "/api/paper/proposals" and method == "GET":
                    from urllib.parse import parse_qs
                    args = dm_query if dm_query is not None else {key: value[0] for key, value in
                        parse_qs(self.path.partition("?")[2]).items()}
                    try:
                        stock = args.get("stock", "AAPL")
                        offset, limit = int(args.get("offset", 0)), int(args.get("limit", 100))
                    except (ValueError, TypeError):
                        raise paper_arena_mod.ArenaError("invalid proposal page")
                    history = market_data_mod.history(sessions.state.secrets_dir, credential_owner, stock)
                    return self._json(paper_policies_mod.proposals(
                        paper_arena_mod.strategies(db, account["id"]), history, offset=offset, limit=limit))
                if path == "/api/paper/mock/orders" and method == "POST":
                    prices = market_data_mod.latest_prices(sessions.state.secrets_dir, credential_owner)
                    if not isinstance(body, dict) or not isinstance(body.get("symbol"), str):
                        raise paper_arena_mod.ArenaError("mock order object required")
                    result = paper_mock_mod.place(db, account["id"], body, prices.get(body.get("symbol")))
                    paper_arena_mod.record_activity(db, account["id"], bot_id, entry_channel,
                                                    "fill internal mock order", body.get("strategy_id"),
                                                    json.dumps({"venue": "internal_mock", "order_id": result["id"],
                                                                "quantity": result["quantity"], "price": result["execution_price"],
                                                                "fee": result["fee"]}))
                    return self._json(result, HTTPStatus.CREATED)
                if path == "/api/paper/orders" and method == "POST":
                    result = paper_arena_mod.submit(db, account["id"], keys, body)
                    paper_arena_mod.record_activity(db, account["id"], bot_id, entry_channel,
                                                    "submit alpaca paper order", body.get("strategy_id"), "alpaca_paper")
                    if not result.get("replayed") and positive_fill(result.get("filled_qty")):
                        paper_arena_mod.record_activity(db, account["id"], bot_id, entry_channel,
                            "alpaca paper fill", result["strategy_id"],
                            json.dumps({"venue": "alpaca_paper", "order_id": result["id"],
                                        "quantity": result["filled_qty"], "price": result["filled_avg_price"],
                                        "symbol": result["symbol"]}))
                    return self._json(result, HTTPStatus.CREATED)
                if path.startswith("/api/paper/orders/") and path.endswith("/reconcile") and method == "POST":
                    if body != {}:
                        raise paper_arena_mod.ArenaError("reconcile accepts an empty object")
                    intent_id = path[len("/api/paper/orders/"):-len("/reconcile")]
                    result = paper_arena_mod.reconcile(db, account["id"], keys, intent_id)
                    paper_arena_mod.record_activity(db, account["id"], bot_id, entry_channel,
                                                    "reconcile alpaca paper order", result["strategy_id"],
                                                    "alpaca_paper:" + str(result.get("broker_status")))
                    if positive_fill(result.get("fill_delta_qty")):
                        paper_arena_mod.record_activity(db, account["id"], bot_id, entry_channel,
                            "alpaca paper fill", result["strategy_id"],
                            json.dumps({"venue": "alpaca_paper", "order_id": result["id"],
                                        "quantity": result["fill_delta_qty"], "price": result["filled_avg_price"],
                                        "symbol": result["symbol"]}))
                    return self._json(result)
                return self._json({"error": "paper command not found"}, HTTPStatus.NOT_FOUND)
            except paper_arena_mod.ArenaError as error:
                return self._json({"error": str(error)}, error.status)
            except paper_broker_mod.PaperBrokerError as error:
                return self._json({"error": str(error)}, error.status)
            except alpaca_credentials_mod.CredentialError as error:
                return self._json({"error": str(error)}, error.status)
            except market_data_mod.MarketError as error:
                return self._json({"error": str(error)}, error.status)
            except RuntimeError as error:
                return self._json({"error": str(error)}, HTTPStatus.SERVICE_UNAVAILABLE)
            finally:
                db.close()

        # ---- [PROFILE] GET /api/profile/{me,instances,leases,diagnostics}: the read-only profile page (profile_dashboard.py, web/profile.html).
        # me: any signed-in account.  The rest need account_manage OR lifecycle_admin (admin, operator).  No writes; POST is refused.
        def _profile_route(self, path: str, method: str) -> None:
            import sqlite3
            from urllib.parse import parse_qs
            self._classify()
            self._set_cookie = []
            if method != "GET":
                self.close_connection = True
                return self._json({"error": "read-only"}, HTTPStatus.METHOD_NOT_ALLOWED)
            principal = self._principal()
            if principal.user_id is None:
                return self._json({"error": "sign in first"}, HTTPStatus.FORBIDDEN)
            db = None
            try:
                if path == "/api/profile/me":
                    db = sqlite3.connect(sessions.accounts_db, timeout=10)
                    return self._json(profile_mod.me(db, principal, self._caps()))
                if path not in ("/api/profile/instances", "/api/profile/leases", "/api/profile/diagnostics"):
                    return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                caps = self._caps()
                if "account_manage" not in caps and "lifecycle_admin" not in caps:
                    return self._json({"error": "this needs account_manage or lifecycle_admin"}, HTTPStatus.FORBIDDEN)
                db = sqlite3.connect(sessions.accounts_db, timeout=10)
                query = {k: v[0] for k, v in parse_qs(self.path.partition("?")[2]).items()}
                if path == "/api/profile/instances":
                    return self._json({"instances": profile_mod.instances(db, HERE / "deploy" / "instances.json", ROOT)})
                if path == "/api/profile/leases":
                    return self._json({"leases": profile_mod.leases(db)})
                return self._json(profile_mod.diagnostics(db, sessions.state, query.get("name"), int(query.get("lines") or 80)))
            except profile_mod.ProfileError as error:
                return self._json({"error": error.message}, error.status)
            except (ValueError, TypeError):
                return self._json({"error": "bad request"}, HTTPStatus.BAD_REQUEST)
            finally:
                if db is not None:
                    db.close()
        # ---- end [PROFILE]

        # ---- [CONTROL] /api/control/instances: force a shutdown, restart or start of an instance (instance_control.py).
        # Not under /api/admin: the proxy refuses that whole prefix, which belongs to the loopback token endpoints.  This one
        # is authorized by the signed-in account's role, so it is reachable wherever the account is.
        # GET lists the instances and the recent requests; POST {instance, action, reason?, delay?, after_jobs?} records a request that the
        # supervisor performs within a second or two, or after ``delay`` seconds (a countdown it announces to every admin
        # through Nodus); a restart or shutdown then waits for running jobs unless after_jobs is false (instance_control.py).
        # POST .../cancel {id} interrupts a request that has not been performed yet.  Capability: account_manage
        # (the admin role, from anywhere) or lifecycle_admin (an operator on the local network); a signed-in account always.
        @staticmethod
        def _comment_kinds():
            from meowdoku import authored_pages, branch_review, newsletter
            return {branch_review.THREAD_KIND: branch_review.comment_kind(),
                    "page": authored_pages.comment_kind(),
                    "research_case": ticket_research_mod.comment_kind(),
                    "article": newsletter.comment_kind()}

        def _guest_route(self, path: str, method: str) -> None:
            from meowdoku import guest_review, account_admin
            self._classify()
            policy, origin, origin_tier = sessions.authz_policy.get(), self._origin, self._origin_tier
            def caps_for(account):
                return account_admin.capabilities_for(sessions.accounts_db, account, origin=origin, origin_tier=origin_tier,
                                                      policy=policy, lift=SHADER_LIFT)[1]
            return guest_review.http_route(self, path, method, accounts_db=sessions.accounts_db,
                                           kinds=self._comment_kinds(), caps_for=caps_for)

        def _talk_route(self, path: str, method: str) -> None:
            """[TALK] comments under a post (comments.py) and the chat server's rooms (chat_rooms.py); an @mention in either
            tells that account (mentions.py) when it may read the place."""
            self._classify()
            if (method == "POST" and self._principal().role == "intern" and
                (path == "/api/comments" or (path.startswith("/api/chat/rooms/") and
                 "/" not in path[len("/api/chat/rooms/"):]))):
                return self._guest_route(path, method)
            policy, origin, origin_tier = sessions.authz_policy.get(), self._origin, self._origin_tier

            def caps_for(account):
                from meowdoku import account_admin
                return account_admin.capabilities_for(sessions.accounts_db, account, origin=origin, origin_tier=origin_tier,
                                                      policy=policy, lift=SHADER_LIFT)[1]
            if path == "/api/comments" or path.startswith("/api/comments/"):
                from meowdoku import comments
                return comments.http_route(self, path, method, accounts_db=sessions.accounts_db,
                                           kinds=self._comment_kinds(),
                                           notify=sessions.system_notify, caps_for=caps_for)
            from meowdoku import chat_rooms
            connections = None
            if "/forward" in path:                  # a lender's connection service, only when forwarding is asked for
                try:
                    from meowdoku import remote_connections
                    connections = remote_connections.service_for(sessions)
                except Exception:
                    connections = None              # not configured here: forwarding answers 503, nothing else changes
            # [REACTIONS] the site's emoji kinds, as published (web_export.emoji_kinds -> emoji_atlas.json); [STICKERS] a
            # writer's own studio photo: "own" is the photo jobs list's rule (job_library.entries), and the picture is
            # opened by the marble_photo store itself.
            def reaction_kinds():
                try:
                    atlas = json.loads((Path(web_dir) / "emoji_atlas.json").read_text(encoding="utf-8"))
                    return [k["name"] for k in atlas.get("kinds", [])[:chat_rooms.MAX_REACTION_KINDS] if isinstance(k, dict)]
                except (OSError, ValueError):
                    return []

            def photo_owned(digest):
                from meowdoku import job_library
                if sessions.marble_photos is None:
                    return False
                keys, account = self._job_identity()
                digests = sessions.accounts.assets_for_user(account["id"], "marble_photo") if account else ()
                listed = job_library.entries(sessions.marble_photos, keys, digests)["entries"]
                return any(e.get("digest") == digest and e.get("state") == "complete" for e in listed)

            def open_photo(digest, name):
                return sessions.marble_photos.open_artifact(digest, name)

            return chat_rooms.http_route(self, path, method, accounts_db=sessions.accounts_db, connections=connections,
                                         notify=sessions.system_notify, caps_for=caps_for, reaction_kinds=reaction_kinds,
                                         photo_owned=photo_owned if sessions.marble_photos is not None else None,
                                         open_photo=open_photo if sessions.marble_photos is not None else None)

        def _reviews_route(self, path: str, method: str) -> None:
            """[REVIEWS] changes put up for review before they reach a default branch (branch_review.py)."""
            from meowdoku import branch_gate, branch_review
            self._classify()
            try:
                policy = branch_gate.load_policy(HERE / "deploy" / "branch_policy.json")
            except (OSError, ValueError, branch_gate.GateError):
                return self._json({"error": "the branch policy is not readable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            notify = None if sessions.system_notify is None else (
                lambda names, text, review_id: sessions.system_notify(names, text, "review", review_id))
            notify_bundle = None if sessions.system_notify is None else (
                lambda names, text, subject: sessions.system_notify(names, text, "review_bundle", subject))

            def open_ticket(title, description, diagnostics):
                """A redelegation's issue ticket, opened by the caller's own account (issue_tickets.py)."""
                import uuid
                from http.cookies import SimpleCookie
                jar = SimpleCookie(self.headers.get("Cookie", ""))
                token = (self.headers["Authorization"][7:] if self._oauth_internal else
                         self.headers["Authorization"][8:] if self._mcp_preview_internal else
                         jar[ACCOUNT_COOKIE].value if ACCOUNT_COOKIE in jar else None)
                try:
                    made = issue_tickets_mod.Service(sessions.accounts, sessions.oauth_mcp).create(token, {
                        "title": title, "description": description, "diagnostics": diagnostics,
                        "client_key": uuid.uuid4().hex})
                except issue_tickets_mod.IssueError as error:
                    raise branch_review.ReviewError(f"the ticket could not be opened: {error}",
                                                    getattr(error, "status", 400)) from None
                return made["id"]
            return branch_review.http_route(self, path, method, policy=policy, accounts_db=sessions.accounts_db,
                                            land_request=sessions.land_request, notify=notify,
                                            notify_bundle=notify_bundle, open_ticket=open_ticket,
                                            landing_schedule_path=sessions.state.jobs_dir / "cron" / "cron.table")

        def _orientation_route(self, path: str, method: str) -> None:
            """[ORIENTATION] every markdown file of the core in causal order, with per-account filters (orientation.py)."""
            from meowdoku import branch_gate, orientation
            self._classify()
            try:
                policy = branch_gate.load_policy(HERE / "deploy" / "branch_policy.json")
            except (OSError, ValueError, branch_gate.GateError):
                return self._json({"error": "the branch policy is not readable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            return orientation.http_route(self, path, method, policy=policy, accounts_db=sessions.accounts_db)

        def _git_route(self, path: str, method: str) -> None:
            """[GIT] Git in the core, regulated: declared read operations for accounts holding core_git (core_git.py)."""
            from meowdoku import branch_gate, core_git
            self._classify()
            try:
                policy = branch_gate.load_policy(HERE / "deploy" / "branch_policy.json")
            except (OSError, ValueError, branch_gate.GateError):
                return self._json({"error": "the branch policy is not readable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            return core_git.http_route(self, path, method, policy=policy, accounts_db=sessions.accounts_db)

        def _checkout_route(self, path: str, method: str) -> None:
            """[CHECKOUT] the central checkout: the service makes an account's branch and working folder and does its Git
            (central_checkout.py); the account reads, writes and commits there through declared operations."""
            from meowdoku import branch_gate, central_checkout
            self._classify()
            try:
                policy = branch_gate.load_policy(HERE / "deploy" / "branch_policy.json")
            except (OSError, ValueError, branch_gate.GateError):
                return self._json({"error": "the branch policy is not readable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            return central_checkout.http_route(self, path, method, policy=policy, accounts_db=sessions.accounts_db,
                                               root=sessions.state.content_dir / "checkouts")

        def _projects_route(self, path: str, method: str) -> None:
            """[PROJECTS] a dev page's project opened in its placement (project_open.py, research case d442be8d); the
            branch placement works through the central checkout, the standalone one in the readable project space
            (project_space.py, research case 35c3b249), configured by the operator in deploy/project_space.json."""
            from meowdoku import branch_gate, project_open, project_space
            self._classify()
            try:
                policy = branch_gate.load_policy(HERE / "deploy" / "branch_policy.json")
            except (OSError, ValueError, branch_gate.GateError):
                return self._json({"error": "the branch policy is not readable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            try:
                config = project_space.load_config(HERE / "deploy" / "project_space.json")
            except project_space.SpaceError as error:
                return self._json({"error": error.message}, HTTPStatus.SERVICE_UNAVAILABLE)
            space = project_space.Space(sessions.accounts_db, sessions.state.content_dir, config)
            if path.startswith("/api/projects/space/"):
                return project_space.http_route(self, path, method, space=space, accounts_db=sessions.accounts_db)
            return project_open.http_route(self, path, method, policy=policy, accounts_db=sessions.accounts_db,
                                           root=sessions.state.content_dir / "checkouts", space=space)

        def _link_ticket_route(self, path: str) -> None:
            """[LINK] POST /api/link/ticket/<prefix> {grant_id, secret, direction} -> the two tickets of one new Nodus link.

            Research case 98d49cb8520e44d092c5d134c37c3c32, stage 3.  The credential is the peer GRANT, checked exactly as
            ``/ws/contract`` checks it (``authz.verify_peer``: secret, live, unrevoked, this prefix, this direction); the grant's
            service account becomes the ticket's account, the peer cannot choose it.  HTTPS only (the body carries the grant
            secret; a direct 127.0.0.1 caller, such as the local Nodus host, is exempt).  The tickets are signed with ``<secrets>/nodus_link.key``, which the native listener reads; this server
            never carries link traffic.  A refused grant gets one reason, as on /ws/contract."""
            from meowdoku import link_tickets
            self._classify()
            self.close_connection = True
            direct_loopback = not self._via_proxy and self.client_address[0] in ("127.0.0.1", "::1")
            if not (self._is_secure() or direct_loopback):        # a direct loopback caller never leaves this machine
                return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            if not self._require("view_site"):
                return
            if self._is_viewer():
                return self._refuse_viewer()
            udp = path.startswith("/api/link/rendezvous/")
            prefix = path[len("/api/link/rendezvous/" if udp else "/api/link/ticket/"):]
            if not prefix or "/" in prefix or len(prefix) > 120:
                return self._json({"error": "expected /api/link/ticket/<prefix> or /api/link/rendezvous/<prefix>"},
                                  HTTPStatus.BAD_REQUEST)
            body = self._body_json(2048)
            if body is None:
                return
            grant = authz_mod.verify_peer(sessions.accounts_db, body.get("grant_id"), body.get("secret"), prefix,
                                          str(body.get("direction") or ""))
            if grant is None:
                print(f"[link] refused grant for prefix {prefix!r} ({private_mod.token('ip', self.client_address[0])})", flush=True)
                return self._json({"error": "grant refused"}, HTTPStatus.FORBIDDEN)
            try:
                key = link_tickets.load_key(sessions.state.secrets_dir)
            except link_tickets.LinkKeyMissing:
                return self._json({"error": "this instance holds no link key"}, HTTPStatus.SERVICE_UNAVAILABLE)
            if udp:
                # [LINK] The UDP broker (link_broker.py, case a02ca4a5): a rendezvous key for this side, and where to say hello.
                # The broker is reached at the name this request used, on the broker's UDP port.
                from meowdoku import link_broker
                answer = link_broker.rendezvous(key, prefix, str(body.get("direction")))
                host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]") or "127.0.0.1"
                answer["broker"] = {"host": host, "port": link_broker.PORT}
                answer["account"] = int(grant["service_user_id"])
                return self._json(answer)
            return self._json(link_tickets.issue(key, prefix, int(grant["service_user_id"])))

        def _relay_route(self, path: str, method: str) -> None:
            """[RELAY] datagrams and packages, address to address, for any signed-in account (relay.py)."""
            from meowdoku import relay
            self._classify()
            declared = HERE / "deploy" / "relay.json"
            return relay.http_route(self, path, method, accounts_db=sessions.accounts_db,
                                    config=relay.load_config(declared if declared.is_file() else None))

        def _condition_route(self, path: str, method: str) -> None:
            """[CONDITION] the operators' switch for the site's condition card at the Apache front (site_condition.py)."""
            from meowdoku import site_condition
            self._classify()
            return site_condition.http_route(self, path, method, accounts_db=sessions.accounts_db,
                                             folder=getattr(sessions, "condition_dir", None))

        def _fortune_route(self, path: str, method: str) -> None:
            """[FORTUNE] fortune(): an I Ching style reading; a repeated question waits out a per-account cool-down (fortune.py)."""
            from meowdoku import fortune
            self._classify()
            return fortune.http_route(self, path, method, accounts_db=sessions.accounts_db)

        def _mail_route(self, path: str, method: str) -> None:
            """[MAIL] the session account's mailbox: inbox, read, send, remove (mail.py). Rows in mail.db beside
            accounts.db; routing through the Nodus mail table when this instance was given its port."""
            from meowdoku import mail
            self._classify()
            declared = HERE / "deploy" / "mail.json"
            return mail.http_route(self, path, method, accounts_db=sessions.accounts_db,
                                   mail_db=mail.mail_db_beside(sessions.accounts_db),
                                   config=mail.load_config(declared if declared.is_file() else None),
                                   submit=sessions.mail_submit)

        def _instance_control(self, method: str, cancel: bool = False) -> None:
            import sqlite3
            from meowdoku import instance_control
            self._classify()
            self._set_cookie = []
            if method == "POST":
                self.close_connection = True
            principal = self._principal()
            if principal.user_id is None:
                return self._json({"error": "sign in first"}, HTTPStatus.UNAUTHORIZED)
            caps = self._caps()
            manager = "account_manage" in caps or "lifecycle_admin" in caps
            # [LOAN] below those, a dev_ui account may only POST a restart or start of its own branch server (checked below)
            if not manager and not ("dev_ui" in caps and method == "POST" and not cancel):
                return self._json({"error": "this needs account_manage or lifecycle_admin"}, HTTPStatus.FORBIDDEN)
            body = None
            if method == "POST":
                if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
                    return self._json({"error": "JSON only"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                body = self._body_json(2048)
                if body is None:
                    return
            db = sqlite3.connect(sessions.accounts_db, timeout=10, isolation_level=None)
            try:
                known = profile_mod.instances(db, HERE / "deploy" / "instances.json", ROOT)
                from meowdoku import branch_servers
                lent = [loan["instance"] for loan in branch_servers.loans(db)]
                if method == "POST" and not manager and not branch_servers.may_restart(
                        db, body.get("instance"), principal.user_id, body.get("action")):
                    return self._json({"error": "you may restart or start only your own branch server"}, HTTPStatus.FORBIDDEN)
                if method == "GET":
                    from meowdoku import service_jobs
                    return self._json({"instances": known, "requests": instance_control.recent(db),
                                       "jobs": service_jobs.listing(db)})
                if cancel:                               # the interrupt: stop a request whose countdown is still running
                    made = instance_control.cancel(db, body.get("id"), user_id=principal.user_id, username=principal.username)
                    print(f"[control] {principal.username} interrupted request {made['id']}", flush=True)
                    return self._json({"request": made})
                made = instance_control.request(db, instance=body.get("instance"), action=body.get("action"),
                                                user_id=principal.user_id, username=principal.username,
                                                reason=body.get("reason"), delay_s=body.get("delay", 0),
                                                known=[i["name"] for i in known] + lent, after_jobs=body.get("after_jobs", True))
                print(f"[control] {principal.username} asked: {made['action']} {made['instance']} (request {made['id']})", flush=True)
                return self._json({"request": made}, HTTPStatus.ACCEPTED)
            except instance_control.ControlError as error:
                return self._json({"error": error.message}, error.status)
            except profile_mod.ProfileError as error:
                return self._json({"error": error.message}, error.status)
            finally:
                db.close()
        # ---- end [CONTROL]

        def _living_data_dm(self, path, method):
            from meowdoku.living_data_cursor import CursorError
            from meowdoku.living_data_query import QueryError, MAX_BODY
            return shared_rest.living_data_dm_route(
                self, path, method, service=sessions.living_data_static,
                CursorError=CursorError, QueryError=QueryError, MAX_BODY=MAX_BODY)

        def _foyer(self, path, method):
            """[FOYER] the one shared demo world (speaktome_api.routes.foyer_route over living_data_static.StaticWorlds).  The
            visitor is the caller's job identity: its account, or its browser session when it has none."""
            from meowdoku.living_data_cursor import CursorError
            from meowdoku.living_data_query import QueryError
            route = getattr(shared_rest, "foyer_route", None)
            if route is None:
                return self._json({"error": "the foyer needs a newer SpeakToMe checkout"}, HTTPStatus.SERVICE_UNAVAILABLE)
            return route(self, path, method, service=sessions.living_data_static, CursorError=CursorError,
                         QueryError=QueryError, visitor=self._job_identity()[0][0])

        def _living_data_cursor(self, path, method):
            from meowdoku.living_data_cursor import CursorError
            from meowdoku.living_data_query import QueryError, MAX_BODY
            return shared_rest.living_data_cursor_route(
                self, path, method, service=sessions.living_data_cursors,
                CursorError=CursorError, QueryError=QueryError, MAX_BODY=MAX_BODY)

        # ---- [SHOW] /api/show/pictures: a picture of the Studio scene, asked for through the shared REST contract and made by
        # the existing photo service (studio_pictures.py).  Account, owner keys and the authority recheck come from this request.
        def _picture_route(self, path, method):
            from meowdoku.studio_pictures import PictureError
            from meowdoku.living_data_query import MAX_BODY
            self._classify()
            account, origin, tier = self._account(), self._origin, self._tier
            keys = ["account:" + str(account["id"])] if account is not None else []

            def recheck():
                principal = authz_mod.principal_from(account, origin, tier, sessions.accounts_db)
                return account is not None and "photo_submit" in authz_mod.capabilities(principal, sessions.authz_policy.get())
            return shared_rest.picture_route(self, path, method, service=sessions.studio_pictures, owners=keys,
                                             recheck=recheck, PictureError=PictureError, MAX_BODY=MAX_BODY)

        def _compute_route(self, path, method):
            from meowdoku.studio_pictures import PictureError
            from meowdoku.living_data_query import MAX_BODY
            self._classify()
            account, origin, tier = self._account(), self._origin, self._tier
            keys = ["account:" + str(account["id"])] if account is not None else []
            # Compiled assets stay under the same account/capability gate as
            # their Nodus receipt. ComputeRuntime fetches these immutable bytes
            # by manifest-relative URL after the browser verifies the receipt.
            file_match = re.fullmatch(r"/api/compute/requests/([0-9a-f]{32})/files/([A-Za-z0-9][A-Za-z0-9_.-]*)", path)
            if method == "GET" and file_match:
                if self._is_viewer():
                    return self._refuse_viewer()
                if account is None:
                    return self._json({"error": "sign in to read compute files"}, 401)
                if self.path.partition("?")[2]:
                    return self._json({"error": "compute file routes accept no query parameters"}, 400)
                try:
                    service = sessions.studio_pictures
                    if service is None:
                        return self._json({"error": "no Nodus compute destination configured"}, 503)
                    receipt = service.status(account["id"], file_match[1])
                    if receipt.get("schema") != "speaktome.compute.v1":
                        return self._json({"error": "not found"}, 404)
                    if not self._require(service.capability(receipt["operation"])):
                        return
                    data = service.product_file(account["id"], file_match[1], file_match[2])
                except PictureError as error:
                    return self._json({"error": str(error)}, error.status)
                self.send_response(200)
                self.send_header("Content-Type", "application/json" if file_match[2].endswith(".json") else
                             "image/png" if file_match[2].endswith(".png") else "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)
                return
            def recheck_for(capability):
                def recheck():
                    principal = authz_mod.principal_from(account, origin, tier, sessions.accounts_db)
                    return account is not None and capability in authz_mod.capabilities(principal, sessions.authz_policy.get())
                return recheck
            return shared_rest.compute_route(self, path, method, service=sessions.studio_pictures,
                owners=keys, recheck_for=recheck_for, ComputeError=PictureError, MAX_BODY=max(MAX_BODY, 32 * 1024 * 1024 - 4096))

        # ---- [SITE] /site/<map>/...: a declared map as pages (speaktome_api.site); each map names its own capability.
        def _site_get(self, path):
            return shared_rest.site_route(self, path, site=sessions.site, maps=sessions.site_maps)

        # Read-only projection of a caller-supplied canonical Living Data map.
        def _living_data_query(self):
            from meowdoku import living_data_query
            return shared_rest.living_data_query_route(self, living_data_query=living_data_query)

        # ---- [WORLDMAP] GET /api/worldmap/index and /api/worldmap/map?repo=<owner__name>&commit=<40 hex> (worldmap.py; the page is web/worldmap.html).
        # dev_ui only, no-store; map.json is streamed (gzip when the client accepts it); the only request-derived parts are the two validated names.
        def _worldmap_get(self, path: str) -> None:
            from urllib.parse import parse_qs
            if not self._require("dev_ui"):
                return
            self._set_cookie = []
            try:
                if path == "/api/worldmap/index":
                    return self._json(worldmap_mod.index(sessions.state))
                if path == "/api/worldmap/presence":
                    # The scheduler may run under a different Windows account from this web service.
                    days = os.environ.get("SPEAKTOME_AGENT_DAYS") or None
                    return self._json(agent_presence_mod.snapshot(sessions.accounts_db, agent_days=days))
                if path == "/api/worldmap/edit-target":
                    from contextlib import closing
                    values = parse_qs(self.path.partition("?")[2], keep_blank_values=True)
                    if set(values) != {"page", "repo", "commit", "file"} or any(len(v) != 1 for v in values.values()):
                        return self._json({"error": "select one project, repository, revision and file"}, 400)
                    try:
                        with closing(authored_pages.connect(sessions.accounts_db)) as db:
                            return self._json(worldmap_mod.edit_target(sessions.state, db, values["page"][0],
                                              self._principal().user_id, self._caps(), values["repo"][0],
                                              values["commit"][0], values["file"][0]))
                    except authored_pages.PageError as error:
                        return self._json({"error": str(error)}, error.status)
                if path == "/api/worldmap/unit":
                    values = parse_qs(self.path.partition("?")[2], keep_blank_values=True)
                    if any(len(v) != 1 for v in values.values()) or set(values) - {"page", "address", "repo", "commit"}:
                        return self._json({"error": "invalid unit query"}, 400)
                    query = {k: v[0] for k, v in values.items()}
                    if "page" in query:
                        if "repo" in query or "commit" in query:
                            return self._json({"error": "a project selects its own prepared commit"}, 400)
                        from contextlib import closing
                        try:
                            with closing(authored_pages.connect(sessions.accounts_db)) as db:
                                return self._json(worldmap_mod.project_unit(sessions.state, db, query["page"],
                                                  self._principal().user_id, self._caps(), query.get("address")))
                        except authored_pages.PageError as error:
                            return self._json({"error": str(error)}, error.status)
                    return self._json(worldmap_mod.served_unit(sessions.state, query.get("repo", ""),
                                      query.get("commit", ""), query.get("address")))
                if path != "/api/worldmap/map":
                    return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                query = {k: v[0] for k, v in parse_qs(self.path.partition("?")[2]).items()}
                file = worldmap_mod.map_path(sessions.state, query.get("repo", ""), query.get("commit", ""))
            except worldmap_mod.WorldMapError as error:
                return self._json({"error": error.message}, error.status)
            body = file.read_bytes()
            gz = "gzip" in self.headers.get("Accept-Encoding", "").lower()
            if gz:
                import gzip
                body = gzip.compress(body, 6)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Vary", "Accept-Encoding")
            if gz:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def _worldmap_outbound_post(self) -> None:
            # A signed-in agent reports only the channel. Identity and time come from the server.
            if not self._require("dev_ui"):
                return
            if self.headers.get("Sec-Fetch-Site") == "cross-site" or self.headers.get("X-Meowdoku-Activity") != "1":
                return self._json({"error": "activity header or same-origin request required"}, HTTPStatus.FORBIDDEN)
            body = self._body_json(256)
            if body is None:
                return
            if set(body) != {"channel"} or body["channel"] not in agent_presence_mod.OUTBOUND_CHANNELS:
                return self._json({"error": "invalid outbound channel"}, HTTPStatus.BAD_REQUEST)
            username = self._principal().username
            agent_presence_mod.known_agents(sessions.accounts_db)
            if not agent_presence_mod.note_outbound(username, body["channel"]):
                return self._json({"error": "agent account required"}, HTTPStatus.FORBIDDEN)
            return self._json({"ok": True})
        # ---- end [WORLDMAP]

        # ---- [NODUS] GET /api/nodus/{instances,digest,graph,tools,activity,meta,abstract}?instance=<name>, POST /api/nodus/share (nodus_service.py; the page is
        # web/nodus.html).  Read access needs dev_ui or the admin-granted nodus group; UI actions need nodus_edit.
        def _nodus_db(self):
            import sqlite3
            return sqlite3.connect(Path(sessions.accounts_db).as_uri() + "?mode=ro", uri=True, timeout=5)

        def _own_nodus_play(self, path, method, database, owner):
            import sqlite3
            from meowdoku import own_nodus_play as play
            from meowdoku.own_nodus_graph import RegistrationMissing, instance_id

            parts = path.removeprefix(play.PATH + "/").split("/")
            instance, tail = parts[0], parts[1:]
            try:
                if method == "GET" and path == play.PROFILES:
                    if not self._caps().intersection({"account_manage", "lifecycle_admin"}):
                        return self._json({"profiles": []})
                    from contextlib import closing
                    with closing(self._nodus_db()) as db:
                        profiles = play.launch_profiles(db, HERE / "deploy" / "instances.json",
                                                        self._principal().username)
                    return self._json({"profiles": profiles})
                launch = path == play.NEW
                if not launch:
                    instance_id(instance)
                if method == "GET" and not tail:
                    if launch:
                        raise play.PlayError("Unknown play endpoint", 404)
                    body = play.page(instance, play.target(database, owner, instance))
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                                     "connect-src 'self'; frame-ancestors 'self'; base-uri 'none'; form-action 'self'")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if method == "GET" and len(tail) == 2 and tail[0] == "turns":
                    return self._json(play.status(database, owner, instance, instance_id(tail[1])))
                if method != "POST":
                    raise play.PlayError("Unknown play endpoint", 404)
                origin = ("https://" if self._is_secure() else "http://") + self.headers.get("Host", "")
                if self.headers.get("Origin") not in (None, origin) or self.headers.get("Sec-Fetch-Site") == "cross-site":
                    raise play.PlayError("Same-origin request required", 403)
                if (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower() != "application/json":
                    raise play.PlayError("JSON only", 415)
                browser = launch or tail == ["turns"]
                if not browser and not self.headers.get("Authorization", "").startswith("Bearer "):
                    raise play.PlayError("Host publication credentials required", 403)
                if not (browser or tail == ["claim"] or
                        (len(tail) == 3 and tail[0] == "turns" and tail[2] == "result")):
                    raise play.PlayError("Unknown play endpoint", 404)
                body = self._body_json(2048 if browser or tail == ["claim"] else 128 * 1024)
                if body is None:
                    return
                if not isinstance(body, dict):
                    raise play.PlayError("Expected a play request")
                if launch:
                    if set(body) != {"instance"}:
                        raise play.PlayError("Expected a private instance")
                    if not self._caps().intersection({"account_manage", "lifecycle_admin"}):
                        raise play.PlayError("Instance management permission required", 403)
                    from contextlib import closing
                    from meowdoku import instance_control
                    try:
                        with closing(sqlite3.connect(sessions.accounts_db, timeout=5, isolation_level=None)) as db:
                            request = play.request_launch(db, HERE / "deploy" / "instances.json",
                                                          self._principal(), body["instance"])
                    except instance_control.ControlError as error:
                        return self._json({"error": error.message}, error.status)
                    return self._json({"request": request["id"]}, HTTPStatus.ACCEPTED)
                if browser and set(body) == {"command"}:
                    ticket = play.submit(database, owner, instance, body["command"])
                    return self._json({"ticket": ticket}, HTTPStatus.ACCEPTED)
                if tail == ["claim"] and not body:
                    return self._json({"turn": play.claim(database, owner, instance)})
                if len(tail) == 3:
                    play.finish(database, owner, instance, instance_id(tail[1]), body)
                    return self._json({"accepted": True})
                raise play.PlayError("Invalid play request")
            except RegistrationMissing:
                return self._json({"error": "Graph registration not found"}, HTTPStatus.NOT_FOUND)
            except play.PlayError as error:
                return self._json({"error": str(error)}, error.status)
            except ValueError:
                return self._json({"error": "Invalid play request"}, HTTPStatus.BAD_REQUEST)
            except (OSError, sqlite3.Error):
                return self._json({"error": "Play storage is unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)

        def _own_nodus_graph(self, path: str, method: str) -> None:
            import sqlite3
            from urllib.parse import parse_qs
            from meowdoku import own_nodus_graph as own

            principal = self._principal()
            if principal.user_id is None or principal.role in ("guest", "trial"):
                self.close_connection = True
                return self._json({"error": "A signed-in account is required"}, HTTPStatus.FORBIDDEN)
            if not self._require("view_site"):
                return
            if self._is_viewer():
                return self._refuse_viewer()
            if method == "POST" and path != own.FEED:
                direct_loopback = not self._via_proxy and self.client_address[0] in ("127.0.0.1", "::1")
                if not (self._is_secure() or direct_loopback):
                    self.close_connection = True
                    return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
            self._set_cookie = []
            path_db = sessions.state.sql_dir / "own_nodus_graph.sqlite"
            owner = str(principal.user_id)
            if path.startswith(own.FEED + "/play/"):
                return self._own_nodus_play(path, method, path_db, owner)
            if path == own.VIEW:
                try:
                    query = parse_qs(self.path.partition("?")[2], keep_blank_values=True)
                    selection = query.get("instance")
                    if selection is not None and len(selection) != 1:
                        return self._json({"error": "Expected one instance"}, HTTPStatus.BAD_REQUEST)
                    instance = own.instance_id(selection[0]) if selection and selection[0] else None
                    registrations = own.instances(path_db, owner)
                    meowdoku_fallback = False
                    if instance is not None:
                        own.reading(path_db, owner, instance)
                    elif own.reading(path_db, owner) is None:
                        instance = next((row["instance"] for row in registrations if row["ready"]), None)
                        meowdoku_fallback = instance is None
                except own.RegistrationMissing:
                    return self._json({"error": "Graph registration not found"}, HTTPStatus.NOT_FOUND)
                except ValueError:
                    return self._json({"error": "Invalid instance ID"}, HTTPStatus.BAD_REQUEST)
                except sqlite3.Error:
                    return self._json({"error": "Graph storage is unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
                try:
                    profiles = []
                    if self._caps().intersection({"account_manage", "lifecycle_admin"}):
                        from contextlib import closing
                        from meowdoku import own_nodus_play as play
                        with closing(self._nodus_db()) as db:
                            profiles = play.launch_profiles(db, HERE / "deploy" / "instances.json", principal.username)
                    page = own.viewer(sessions.nodus_graph_page_port, instance, registrations, profiles,
                                      meowdoku_fallback=meowdoku_fallback)
                except (ValueError, OSError, sqlite3.Error):
                    return self._json({"error": "Graph viewer is unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(page)))
                self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'; "
                                 "style-src 'unsafe-inline'; connect-src 'self'; frame-src 'self'; frame-ancestors 'none'; base-uri 'none'")
                self.end_headers()
                self.wfile.write(page)
                return
            try:
                if path == own.INSTANCES:
                    return self._json({"instances": own.instances(path_db, owner)})
                instance = own.instance_id(path.rsplit("/", 1)[1]) if path not in (own.FEED, own.REGISTER) else None
                if method == "GET":
                    snapshot = own.reading(path_db, owner, instance)
                    if snapshot is None:
                        return self._json({"state": "waiting"}, HTTPStatus.ACCEPTED)
                    return self._json(snapshot)
                expected_origin = ("https://" if self._is_secure() else "http://") + self.headers.get("Host", "")
                if self.headers.get("Origin") not in (None, expected_origin) or self.headers.get("Sec-Fetch-Site") == "cross-site":
                    self.close_connection = True
                    return self._json({"error": "Same-origin request required"}, HTTPStatus.FORBIDDEN)
                if (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower() != "application/json":
                    self.close_connection = True
                    return self._json({"error": "JSON only"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                body = self._body_json(2048 if path == own.REGISTER else own.MAX_BYTES)
                if body is None:
                    return
                if not isinstance(body, dict):
                    raise ValueError("Expected a graph object")
                if path == own.REGISTER:
                    if set(body) != {"instance", "label"}:
                        raise ValueError("Expected instance and label")
                    instance = own.instance_id(body["instance"])
                    own.register(path_db, owner, instance, body["label"])
                    return self._json({"instance": instance, "feed": f"{own.FEED}/{instance}",
                                       "view": f"{own.VIEW}?instance={instance}"}, HTTPStatus.CREATED)
                published = (own.publish(path_db, owner, body) if instance is None
                             else own.publish_instance(path_db, owner, instance, body))
                if not published:
                    return self._json({"error": "Publish at most once a second"}, HTTPStatus.TOO_MANY_REQUESTS)
                return self._json({"view": own.VIEW if instance is None else f"{own.VIEW}?instance={instance}"},
                                  HTTPStatus.ACCEPTED)
            except own.RegistrationMissing:
                return self._json({"error": "Graph registration not found"}, HTTPStatus.NOT_FOUND)
            except own.RegistrationLimit:
                return self._json({"error": "Too many active graph instances"}, HTTPStatus.TOO_MANY_REQUESTS)
            except (ValueError, TypeError):
                return self._json({"error": "Invalid local graph snapshot"}, HTTPStatus.BAD_REQUEST)
            except sqlite3.Error:
                return self._json({"error": "Graph storage is unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)

        def _nodus_get(self, path: str, instance_override=None) -> None:
            from urllib.parse import parse_qs, quote
            if not ({"dev_ui", "nodus_edit"} & self._caps()) and not self._require("nodus_edit"):
                return
            self._set_cookie = []
            name = path[len("/api/nodus/"):]
            parsed_query = parse_qs(self.path.partition("?")[2], keep_blank_values=True)
            if any(len(values) != 1 for values in parsed_query.values()):
                return self._json({"error": "repeated query parameter"}, HTTPStatus.BAD_REQUEST)
            query = {k: v[0] for k, v in parsed_query.items()}
            if name == "edge-samples":      # the graph page's "Real data": for signed-in people with Nodus access only
                try:
                    status, data, version = nodus_mod.edge_samples(
                        sessions.nodus_graph_page_port, query.get("columns", "256"), query.get("have", ""))
                except nodus_mod.NodusError as error:
                    return self._json({"error": error.message}, error.status)
                self.send_response(status)
                self.send_header("Cache-Control", "no-store")
                if status != HTTPStatus.NO_CONTENT:
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("X-Content-Type-Options", "nosniff")
                    if version:
                        self.send_header("X-Graph-Version", version)
                self.end_headers()
                if status != HTTPStatus.NO_CONTENT:
                    self.wfile.write(data)
                return
            if name not in ("instances", "digest", "graph", "tools", "activity", "meta", "abstract", "map", "picture", "frame"):
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            try:
                db = self._nodus_db()
            except Exception:
                return self._json({"error": "the supervisor records are unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            try:
                if name == "instances":
                    return self._json({"instances": nodus_mod.instances(db, sessions.state)})
                inst = instance_override or query.get("instance") or None
                if name == "frame":
                    where = nodus_mod.locate(db, sessions.state, inst)
                    port = sessions.nodus_ui_ports.get(where["name"])
                    if port is None:
                        return self._json({"error": "no Nodus UI feed is configured for this instance"}, HTTPStatus.SERVICE_UNAVAILABLE)
                    region_keys = {"x", "y", "width", "height"}
                    if "frame" in query and (not query["frame"].isdecimal() or len(query["frame"]) > 16):
                        return self._json({"error": "invalid frame revision"}, HTTPStatus.BAD_REQUEST)
                    if set(query) - {"instance", "frame"} not in (set(), region_keys):
                        return self._json({"error": "region requires x, y, width and height"}, HTTPStatus.BAD_REQUEST)
                    try:
                        region = {key: int(query[key]) for key in region_keys} if region_keys <= set(query) else None
                    except ValueError:
                        return self._json({"error": "invalid UI region"}, HTTPStatus.BAD_REQUEST)
                    data = nodus_mod.ui_frame(port, region)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if name == "abstract":
                    g = nodus_mod.graph(db, sessions.state, inst)
                    g.setdefault("canvas", nodus_mod.digest(db, sessions.state, g["instance"]).get("canvas"))
                    return self._json({"instance": g["instance"], "revision": g.get("revision"),
                                       "nodes": nodus_mod.as_generic_graph(g, g["instance"], nodus_mod.ui_feeds(
                                           g["instance"], g["instance"] in sessions.nodus_ui_ports))})
                if name in ("map", "picture"):
                    g = nodus_mod.graph(db, sessions.state, inst)
                    g.setdefault("canvas", nodus_mod.digest(db, sessions.state, g["instance"]).get("canvas"))
                    living = nodus_mod.as_living_map(g, g["instance"], nodus_mod.ui_feeds(
                        g["instance"], g["instance"] in sessions.nodus_ui_ports))
                    return self._json({"instance": g["instance"], "revision": g.get("revision"), "at": living["identity"],
                                       "map": living, **({"view": "/nodus.html?instance=" + quote(g["instance"], safe="") + "#living-map"}
                                                         if name == "picture" else {})})
                return self._json(getattr(nodus_mod, name)(db, sessions.state, inst))
            except nodus_mod.NodusError as error:
                return self._json({"error": error.message}, error.status)
            finally:
                db.close()

        def _nodus_post(self, path: str) -> None:
            if path in ("/api/nodus/action", "/api/nodus/graph-policy"):
                if not self._require("account_manage"):
                    return
                # The graph page's controls are the administrator's own; editing a canvas also needs the nodus group.
                if path == "/api/nodus/action" and not self._require("nodus_edit"):
                    return
                expected_origin = ("https://" if self._is_secure() else "http://") + self.headers.get("Host", "")
                if self.headers.get("Origin") not in (None, expected_origin) or self.headers.get("Sec-Fetch-Site") == "cross-site":
                    return self._json({"error": "cross-origin Nodus actions are not allowed"}, HTTPStatus.FORBIDDEN)
                self._set_cookie = []
                if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
                    return self._json({"error": "JSON only"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                body = self._body_json(4096)
                if path == "/api/nodus/graph-policy":
                    return self._nodus_graph_policy(body) if body is not None else None
                return self._nodus_action(body) if body is not None else None
            if path != "/api/nodus/share":
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            if not self._require("dev_ui") or not self._require("message"):
                return
            self._set_cookie = []
            if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
                self.close_connection = True
                return self._json({"error": "JSON only"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            body = self._body_json(4096)
            if body is None:
                return
            try:
                db = self._nodus_db()
            except Exception:
                return self._json({"error": "the supervisor records are unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            try:
                return self._json(nodus_mod.share(db, sessions.state, sessions.accounts_db, self._principal().user_id,
                                                  body.get("instance") or None, body.get("to"), body.get("note", "")))
            except nodus_mod.NodusError as error:
                return self._json({"error": error.message}, error.status)
            finally:
                db.close()

        # The graph page's administrator controls: fusing and encapsidation, on any instance the page shows.
        def _nodus_graph_policy(self, body: dict) -> None:
            if not isinstance(body, dict) or set(body) != {"order"}:
                return self._json({"error": "expected order"}, HTTPStatus.BAD_REQUEST)
            try:
                db = self._nodus_db()
            except Exception:
                return self._json({"error": "the supervisor records are unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            try:
                return self._json(nodus_mod.graph_policy(db, sessions.state, body["order"]))
            except nodus_mod.NodusError as error:
                return self._json({"error": error.message}, error.status)
            finally:
                db.close()

        def _nodus_action(self, body: dict) -> None:
            if not self._require("account_manage") or not self._require("nodus_edit"):
                return
            if (not isinstance(body, dict) or set(body) != {"instance", "action"}
                    or not isinstance(body["instance"], str) or not isinstance(body["action"], dict)):
                return self._json({"error": "expected instance and action"}, HTTPStatus.BAD_REQUEST)
            try:
                db = self._nodus_db()
            except Exception:
                return self._json({"error": "the supervisor records are unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            try:
                result = nodus_mod.ui_action(db, sessions.state, body["instance"] or None, body["action"])
                return self._json(result)
            except nodus_mod.NodusError as error:
                return self._json({"error": error.message}, error.status)
            finally:
                db.close()
        # ---- end [NODUS]

        # ---- [MATHLAB] POST/GET /api/mathlab/jobs...: the math lab's job endpoints (math_jobs.py; the page is web/mathlab.html).
        # Every endpoint needs compile_submit (members and up; no tier grants it).  A job is visible to its owner only (404 otherwise).
        _MATHLAB_FILES = ("law.at.py", "law.numpy.py", "law.abi.json", "law.wgsl.abi.json", "law.api.yaml")
        _MATHLAB_ATTACHMENTS = ("law.numpy.py", "law.at.py")
        _MATHLAB_BROWSER_LIMIT = 4096

        def _mathlab_served_names(self, directory: Path) -> set:
            """The files a job may serve: the fixed list plus every file products.json names, never the native library or piece."""
            names = set(self._MATHLAB_FILES)
            try:
                record = json.loads((directory / "products.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                record = {}
            native = record.get("targets", {}).get("native", {}) if isinstance(record, dict) else {}
            refused = {str(native.get(k)) for k in ("file", "piece_file") if native.get(k)}
            listed = [v for v in (record.get("files") or {}).values()] if isinstance(record, dict) else []
            for target in (record.get("targets") or {}).values() if isinstance(record, dict) else ():
                listed += [target.get(k) for k in ("file", "abi_file", "api_file") if isinstance(target, dict)]
            for name in listed:
                if isinstance(name, str) and name not in refused and not name.startswith("native/") \
                        and not name.endswith((".dll", ".so", ".dylib", ".piece")):
                    names.add(name)
            names.add("products.json")
            names.add("profile.server.json")
            names.add("profile.browser.json")
            return {n for n in names if "/" not in n and "\\" not in n and not n.endswith((".dll", ".so", ".dylib", ".piece"))}

        def _mathlab_get(self, path: str) -> None:
            import re as _re
            from urllib.parse import unquote
            if not self._require("compile_submit"):
                return
            self._set_cookie = []
            owner = self._job_identity()[0][0]
            self._set_cookie = []
            parts = [unquote(x) for x in path[len("/api/mathlab/"):].split("/")]
            db = math_jobs_mod.connect(sessions.accounts_db)
            try:
                if parts == ["jobs"]:
                    return self._json({"jobs": math_jobs_mod.list_jobs(db, owner)})
                if len(parts) >= 2 and parts[0] == "jobs" and _re.fullmatch(r"[0-9a-f]{16}", parts[1] or ""):
                    job = math_jobs_mod.get_job(db, sessions.state, parts[1], owner)
                    if job is None:
                        return self._json({"error": "no such job"}, HTTPStatus.NOT_FOUND)
                    if len(parts) == 2:
                        return self._json(job)
                    if len(parts) == 4 and parts[2] == "file":
                        directory = math_jobs_mod.job_dir(sessions.state, parts[1])
                        name = parts[3]
                        target = directory / name
                        if name not in self._mathlab_served_names(directory) or not target.is_file():
                            return self._json({"error": "no such file"}, HTTPStatus.NOT_FOUND)
                        data = target.read_bytes()
                        ctype = ("application/wasm" if name.endswith(".wasm") else "application/json" if name.endswith(".json")
                                 else "text/plain; charset=utf-8")
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("Cache-Control", "no-store")
                        if name in self._MATHLAB_ATTACHMENTS:
                            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
                        self.end_headers()
                        self.wfile.write(data)
                        return
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            finally:
                db.close()

        def _mathlab_post(self, path0: str) -> None:
            import math as _math
            import re as _re
            if not self._require("compile_submit"):
                return
            owner = self._job_identity()[0][0]
            self._set_cookie = []
            body = self._body_json(8192)
            if body is None:
                return
            db = math_jobs_mod.connect(sessions.accounts_db)
            try:
                if path0 == "/api/mathlab/jobs":
                    text, targets = body.get("text"), body.get("targets")
                    if not isinstance(text, str) or not (targets is None or isinstance(targets, list)):
                        return self._json({"error": "expected {text: string, targets?: [names]}"}, HTTPStatus.BAD_REQUEST)
                    try:
                        result = math_jobs_mod.submit(db, sessions.state, owner, text, targets)
                    except math_jobs_mod.LimitError as error:
                        return self._json({"error": error.message}, error.status)
                    except ValueError as error:
                        return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
                    if sessions.mathlab_worker is not None:
                        sessions.mathlab_worker.wake()
                    return self._json(result, HTTPStatus.UNPROCESSABLE_ENTITY if result["state"] == "rejected" else HTTPStatus.OK)
                match = _re.fullmatch(r"/api/mathlab/jobs/([0-9a-f]{16})/browser_profile", path0)
                if match:
                    job = math_jobs_mod.get_job(db, sessions.state, match.group(1), owner)
                    if job is None:
                        return self._json({"error": "no such job"}, HTTPStatus.NOT_FOUND)
                    if job["state"] != "complete":
                        return self._json({"error": "the job has not completed"}, HTTPStatus.CONFLICT)

                    def finite(key, low=0.0, optional=False):
                        value = body.get(key)
                        if value is None and optional:
                            return None
                        if isinstance(value, bool) or not isinstance(value, (int, float)) or not _math.isfinite(value) or value < low:
                            raise ValueError(f"{key} must be a finite number >= {low}")
                        return float(value)
                    try:
                        target = body.get("target")
                        if target not in ("wasm", "wgsl"):
                            raise ValueError("target must be wasm or wgsl")
                        rows = finite("rows", 1.0)
                        if rows > 1e9:
                            raise ValueError("rows is out of range")
                        entry = {"target": target, "rows": int(rows), "ns_per_row": finite("ns_per_row"),
                                 "max_abs_err": finite("max_abs_err", optional=True),
                                 "user_agent_hint": private_mod.token("ua", str(body.get("user_agent_hint") or "")[:200]),   # [PRIVATE]
                                 "recorded": time.time()}
                    except ValueError as error:
                        return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
                    with sessions.mathlab_lock:
                        path = math_jobs_mod.job_dir(sessions.state, match.group(1)) / "profile.browser.json"
                        try:
                            held = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
                        except (OSError, ValueError):
                            held = {}
                        results = [r for r in held.get("results", []) if r.get("target") != target] + [entry]
                        path.write_text(json.dumps({"schema": "turing.math-lab-browser-profile.v1", "results": results}, indent=1),
                                        encoding="utf-8")
                    return self._json({"ok": True, "results": results})
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            finally:
                db.close()

        # ---- [LISTING] GET /browse/<root>/<path...> (listing.py): site / math / docs roots, json | text | html
        def _browse_context(self):
            owner = self._job_identity()[0][0] if "compile_submit" in self._caps() else None
            state = sessions.state

            def owned():
                if owner is None:
                    return []
                db = math_jobs_mod.connect(sessions.accounts_db)
                try:
                    return math_jobs_mod.list_jobs(db, owner)
                finally:
                    db.close()

            def owns(job_id):
                if owner is None:
                    return False
                db = math_jobs_mod.connect(sessions.accounts_db)
                try:
                    return math_jobs_mod.get_job(db, state, job_id, owner) is not None
                finally:
                    db.close()

            def page():
                for candidate in (web_dir / "browse.html", Path(__file__).resolve().parent / "web" / "browse.html"):
                    try:
                        return candidate.read_bytes()
                    except OSError:
                        continue
                return None

            return listing_mod.Context(
                web_dir=Path(web_dir), owned_jobs=owned, owns_job=owns, job_dir=lambda job_id: math_jobs_mod.job_dir(state, job_id),
                served_names=self._mathlab_served_names, lowering_rows=lambda: lowering_mod.lowerings(sessions.accounts_db), html_page=page)

        def _browse_get(self) -> None:
            if not self._require("dev_ui"):                      # the weakest gate first: a guest or shader visitor learns nothing, not even root names
                return
            self._set_cookie = []
            status, headers, body = listing_mod.browse(self.path, self.headers.get("Accept", ""), self.client_address[0],
                                                       self._caps(), self._browse_context())
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            if isinstance(body, Path):
                with open(body, "rb") as handle:
                    while True:
                        block = handle.read(1 << 20)
                        if not block:
                            break
                        self.wfile.write(block)
            else:
                self.wfile.write(body)

        def _static_directory_redirect(self, path: str) -> bool:
            """A static GET naming a directory with no index.html (the stock handler would list it): dev_ui holders go to /browse/site/..., others 404."""
            from urllib.parse import quote
            try:
                target = Path(self.translate_path(path))
                if not target.is_dir() or (target / "index.html").exists() or (target / "index.htm").exists():
                    return False
            except (OSError, ValueError):
                return False
            if "dev_ui" in self._caps():
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", "/browse/site/" + quote(path.strip("/"), safe="/") + ("/" if path.strip("/") else ""))
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return True

        def do_HEAD(self):  # noqa: N802
            self._classify()
            if self._kiosk_gate(self.path.split("?", 1)[0], "HEAD"):   # [KIOSK]
                return
            if self._route_gate(self.path.split("?", 1)[0], "HEAD"):   # [ROUTE]
                return
            if self._tier == "shader" or self.path.startswith("/api/") or self.path.startswith("/ws"):
                self.send_response(HTTPStatus.FORBIDDEN); self.send_header("Content-Length", "0"); self.end_headers()
                return
            return super().do_HEAD()

        def _json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            cookies = getattr(self, "_set_cookie", None) or ()
            for cookie in cookies:
                self.send_header("Set-Cookie", cookie)
            if cookies and sessions.route and not any(c.startswith(proxy_trust_mod.ROUTE_COOKIE + "=") for c in cookies):   # [ROUTE]
                self.send_header("Set-Cookie", proxy_trust_mod.route_cookie(sessions.route))
            self.end_headers()
            self.wfile.write(body)

        def end_headers(self):
            if getattr(self, "path", "").partition("?")[0] in (play_identity.PATH, play_link.PATH, graph_link.PATH) and self.close_connection:
                self.send_header("Connection", "close")
            if getattr(self, "command", "") == "POST" and getattr(self, "path", "").split("?", 1)[0].startswith(("/api/issues", "/api/reports", "/api/account/groups")) and self.close_connection:
                self.send_header("Connection", "close")
            # A malformed request (e.g. TLS bytes on this http port) is answered
            # before the request line is parsed, so there may be no path yet.
            if not getattr(self, "path", "").startswith(("/api/", "/browse", "/mcp", "/oauth/", "/.well-known/oauth-")):    # [LISTING] /browse sets its own no-store
                path = getattr(self, "path", "").split("?", 1)[0]
                self.send_header("Cache-Control", "no-store" if path in
                                 ("/marble_studio.html", "/marble_studio.js", "/marble_drive_input.js", "/marble_chase_camera.js", "/marble_studio_scene.js", "/marble_studio_transition.js", "/marble_studio_phong.js", "/marble_studio_dof.js", "/marble_autofocus.js", "/marble_camera_toolbox.js", "/marble_camera_toolbox_mount.js", "/marble_spot_sample.js", "/marble_rangefinder.js", "/marble_rangefinder_panel.js", "/marble_camera_binding.js", "/marble_object.js",
                                  "/marble_mesh.js", "/dice_mesh.js", "/marble_photo.js", "/marble_live.js", "/marble_downloads.js", "/marble_autosave.js", "/marble_object_snapshot.js", "/marble_imported_object.js", "/marble_imported_scene.js", "/marble_scene_archive.js", "/marble_geometry_policy.js", "/marble_film_response.js", "/marble_film_science.js",
                                  "/marble_room.js", "/marble_studio_lighting.js", "/marble_light_strengths.js", "/marble_backdrop.js",
                                  "/marble_glass_preview.js", "/marble_materials.js", "/marble_studio_surfaces.js",
                                  "/marble_studio_table.js", "/marble_studio_scale.js", "/marble_table_lights.js", "/marble_bubbles.js",
                                  "/marble_studio_gobos.js", "/marble_lighting_profiles.js", "/particle_styles.js",
                                  "/marble_optical_authoring.js", "/marble_studio_optical.js", "/marble_optical_diagnostic.js", "/marble_lens_controls.js")
                                 else "no-cache")  # actively edited pages must revalidate
            super().end_headers()

        def _socket(self):
            """``/ws``: this session's real-time channel (realtime_socket.py).
            Each text frame is one tick's input; each answer is a binary
            snapshot delta, preceded by a ``meta`` text frame when one is due."""
            key = self.headers.get("Sec-WebSocket-Key")
            if self._is_viewer() or "viewer=" in self.path or "mdv." in (self.headers.get("Sec-WebSocket-Protocol") or ""):
                return self._refuse_viewer()           # [LIVEVIEW] a viewer token never opens the owner's (input) socket
            if not key or "websocket" not in (self.headers.get("Upgrade") or "").lower():
                return self._json({"error": "expected a WebSocket upgrade"}, HTTPStatus.BAD_REQUEST)
            table = self._table()
            self.send_response(HTTPStatus.SWITCHING_PROTOCOLS)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", accept_key(key))
            self.end_headers()
            self.wfile.flush()
            encoder = SnapshotEncoder()
            try:
                while True:
                    message = read_frame(self.rfile)
                    if message is None or message[0] == 0x8:
                        break
                    received = time.perf_counter()
                    opcode, payload = message
                    if opcode == 0x9:
                        self.wfile.write(frame(0xA, payload)); continue
                    if opcode != 0x1:
                        continue
                    try:
                        request = json.loads(payload.decode("utf-8"))
                        with table.lock:
                            game = table.game
                            if game is None or not hasattr(game, "session"):
                                raise ValueError("no game: POST /api/new first")
                            from meowdoku import idle_trainer
                            idle_trainer.touch()          # a realtime tick: play is on
                            game.control(request)
                            game.tick()
                            table.rt_seq += 1          # [LIVEVIEW]
                            echo = request.get("ct")
                            # (the timing exchange is in the game's virtual wall: the wall integrated by its clock speed)
                            stamp = game.virtual(received) if hasattr(game, "virtual") else received
                            binary, meta = encoder.encode(game, table.state(), echo=echo if isinstance(echo, (int, float)) else None,
                                                          received=stamp)
                        if meta is not None:
                            self.wfile.write(frame(0x1, json.dumps({"meta": meta}).encode("utf-8")))
                        self.wfile.write(frame(0x2, binary))
                    except Exception as error:  # the page shows the refusal
                        self.wfile.write(frame(0x1, json.dumps({"error": f"{type(error).__name__}: {error}"}).encode("utf-8")))
            except (ConnectionError, OSError):
                pass
            finally:
                self.close_connection = True

        def _spectate_socket(self) -> None:
            """[LIVEVIEW] ``/ws/spectate``: the viewer's READ-ONLY push socket.  The owner's page gets one snapshot delta per tick
            over ``/ws``; this sends a viewer the same frames (its own SnapshotEncoder over the owner's game, so a late viewer
            starts on a keyframe) whenever the owner's table has ticked (``Table.rt_seq``).  The token rides the WebSocket
            subprotocol (``mdv.<token>``; a browser cannot set a header, and it stays out of the URL and the log).  The socket
            NEVER reads a message's content: any data frame from the viewer closes the socket (1008).  The registry's heartbeat
            (keep_stream) closes it the moment the token is revoked, expires, or its owner's session ends."""
            key = self.headers.get("Sec-WebSocket-Key")
            protocols = [p.strip() for p in (self.headers.get("Sec-WebSocket-Protocol") or "").split(",")]
            token = next((p[4:] for p in protocols if p.startswith("mdv.")), "")
            if not key or "websocket" not in (self.headers.get("Upgrade") or "").lower():
                return self._json({"error": "expected a WebSocket upgrade"}, HTTPStatus.BAD_REQUEST)
            alive = lambda o: o in sessions.tables           # noqa: E731
            try:
                owner, vid = sessions.spectate.open_stream(token, alive)
            except share_mod.ShareError as error:
                return self._share_error(error)
            self._set_cookie = []
            self.send_response(HTTPStatus.SWITCHING_PROTOCOLS)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", accept_key(key))
            self.send_header("Sec-WebSocket-Protocol", "mdv." + token)
            self.end_headers()
            self.wfile.flush()
            wlock, done = threading.Lock(), threading.Event()

            def send(opcode: int, payload: bytes) -> int:
                with wlock:
                    self.wfile.write(frame(opcode, payload))
                return len(payload) + 4

            def listen() -> None:               # a viewer may only ping and close; every data frame ends the socket unread
                try:
                    while not done.is_set():
                        head = self.rfile.read(2)
                        if len(head) < 2:
                            break
                        op, length = head[0] & 0x0F, head[1] & 0x7F
                        if op in (0x8, 0x9, 0xA) and length < 126:
                            if head[1] & 0x80:
                                mask = self.rfile.read(4)
                            data = self.rfile.read(length)
                            if op == 0x8:
                                break
                            if op == 0x9:
                                send(0xA, data)
                            continue
                        send(0x8, struct.pack(">H", 1008) + b"view-only: this socket accepts no inputs")
                        sessions.spectate_refused = getattr(sessions, "spectate_refused", 0) + 1
                        break
                except (ConnectionError, OSError, ValueError):
                    pass
                finally:
                    done.set()
            threading.Thread(target=listen, name="spectate-listen", daemon=True).start()
            encoder, last_seq, last_at, sent_bytes, reason = SnapshotEncoder(), -1, 0.0, 0, 1000
            try:
                while not done.is_set():
                    if not sessions.spectate.keep_stream(token, vid, sent_bytes, alive):
                        reason = 4410
                        break
                    sent_bytes = 0
                    entry = sessions.tables.get(owner)
                    table = entry[0] if entry else None
                    now = time.perf_counter()
                    if table is not None and table.rt_seq != last_seq and now - last_at >= 0.03:
                        with table.lock:
                            last_seq, game = table.rt_seq, table.game
                            if game is not None and hasattr(game, "session"):
                                stamp = game.virtual(now) if hasattr(game, "virtual") else now
                                binary, meta = encoder.encode(game, table.state(), echo=None, received=stamp)
                            else:
                                binary = meta = None
                        if binary is not None:
                            if meta is not None:
                                sent_bytes += send(0x1, json.dumps({"meta": meta}).encode("utf-8"))
                            sent_bytes += send(0x2, binary)
                            last_at = now
                    done.wait(0.01)
                if not done.is_set():
                    send(0x8, struct.pack(">H", reason) + b"the shared session has ended")
            except (ConnectionError, OSError):
                pass
            finally:
                done.set()
                sessions.spectate.close_stream(token, vid)
                self.close_connection = True

        # ---- share links and the view-only stream (share.py).  A request that presents the viewer header is a viewer's:
        # it may read the catalog, the static page and /api/spectate/watch, and nothing else.
        def _is_viewer(self) -> bool:
            return self.headers.get(share_mod.VIEWER_HEADER) is not None

        def _refuse_viewer(self) -> None:
            self._set_cookie = []
            self.close_connection = True      # the refused request's body is unread: the connection must not carry on
            self._json({"error": "this is a view-only link: it cannot send inputs or controls"}, HTTPStatus.FORBIDDEN)

        # ---- [FEDERATE begin] ``/ws/contract/<prefix>``: a remote Nodus instance joins this instance's loopback contract port.
        def _contract_socket(self, prefix: str) -> None:
            """Bridge one WebSocket to the local contract port (STATE_AND_FEDERATION_2026-11-10.md section 4, phase 1).

            CREDENTIAL.  The peer GRANT (authz.peer_grants; grant_id + secret) IS the credential -- service to service, no login cookie.
            The route still sits behind the normal access tier: a shader-tier origin is refused by do_GET's shader gate before this
            runs, and any other origin must hold ``view_site``.  Viewer links never reach it.  The grant names the prefix, the Nodus role
            (host=participant 1 / engine=producer 2), the frame kinds the peer may send, an expiry, and the local SERVICE account whose
            id becomes Hello.id (the peer cannot choose it).
            FLOW.  1) the peer's first message is a JSON promise {grant_id, secret, direction, graph_definition_digest, api_digests};
            2) the grant is verified, then the peer's digests must equal ``Sessions.federation_identity()`` (the local instance: canvas
            sha256 + api.yaml module:entry pairs); the answer is {"ok":true,"hello_id":N} or {"ok":false,"reason":...} and a refusal
            closes (1008); 3) the server connects to 127.0.0.1:<--federation-port>, writes the Hello itself and relays.  Binary messages
            only, exactly 72 bytes each; a frame whose kind is outside the grant's allowed_ops (or Hello, or malformed) closes 1008.
            Either side closing closes the other."""
            import socket
            import hmac
            if not self._require("view_site"):
                return
            key = self.headers.get("Sec-WebSocket-Key")
            if not key or "websocket" not in (self.headers.get("Upgrade") or "").lower():
                return self._json({"error": "expected a WebSocket upgrade"}, HTTPStatus.BAD_REQUEST)
            self._set_cookie = []
            self.send_response(HTTPStatus.SWITCHING_PROTOCOLS)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", accept_key(key))
            self.end_headers()
            self.wfile.flush()
            self.close_connection = True
            wlock, done, upstream = threading.Lock(), threading.Event(), None

            def send(opcode: int, payload: bytes) -> None:
                with wlock:
                    self.wfile.write(frame(opcode, payload))
                    self.wfile.flush()

            def close(code: int, reason: str = "") -> None:
                try:
                    send(0x8, struct.pack(">H", code) + reason.encode("utf-8")[:100])
                except (OSError, ValueError):
                    pass

            def refuse(reason: str, code: int = 1008) -> None:
                try:
                    send(0x1, json.dumps({"ok": False, "reason": reason}).encode("utf-8"))
                except (OSError, ValueError):
                    pass
                close(code)

            def read(limit: int):
                """The next data message (opcode, payload) within ``limit`` bytes, answering pings; None on close/EOF; "big" past the limit."""
                while True:
                    head = self.rfile.read(2)
                    if len(head) < 2:
                        return None
                    fin, op, length = head[0] & 0x80, head[0] & 0x0F, head[1] & 0x7F
                    if length == 126:
                        length = struct.unpack(">H", self.rfile.read(2))[0]
                    elif length == 127:
                        length = struct.unpack(">Q", self.rfile.read(8))[0]
                    if length > limit or not fin:
                        return "big"
                    mask = self.rfile.read(4) if head[1] & 0x80 else b""
                    data = self.rfile.read(length)
                    if len(data) < length:
                        return None
                    if mask:
                        data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
                    if op == 0x8:
                        return None
                    if op == 0x9:
                        send(0xA, data)
                        continue
                    if op == 0xA:
                        continue
                    return op, data

            try:
                first = read(16384)
                if first is None:
                    return
                if first == "big" or first[0] not in (0x1, 0x2):
                    return refuse("the first message must be the JSON promise (at most 16 KiB)")
                try:
                    promise = json.loads(first[1].decode("utf-8"))
                    direction = str(promise["direction"])
                    grant = authz_mod.verify_peer(sessions.accounts_db, promise["grant_id"], promise["secret"], prefix, direction)
                except (ValueError, KeyError, TypeError):
                    return refuse("malformed promise")
                if grant is None:
                    print(f"[federation] refused grant for prefix {prefix!r} ({private_mod.token('ip', self.client_address[0])})", flush=True)
                    return refuse("grant refused")
                try:
                    local = sessions.federation_identity()
                except FederationUnavailable as error:
                    return refuse(str(error))
                mismatched = []
                if not hmac.compare_digest(str(promise.get("graph_definition_digest")), str(local["graph_definition_digest"])):
                    mismatched.append("graph_definition_digest")
                if promise.get("api_digests") != local["api_digests"]:
                    mismatched.append("api_digests")
                if mismatched:
                    return refuse("promise does not match this instance: " + ", ".join(mismatched) + " differ")
                allowed = {int(k) for k in grant["allowed_ops"].split(",") if k}
                try:
                    upstream = socket.create_connection(("127.0.0.1", int(local["port"])), timeout=5.0)
                    upstream.settimeout(None)
                    # the bridge's Hello (kind 5: v0 role, v1 id, v2 version 2); the peer never sends one
                    upstream.sendall(struct.pack("<II8Q", 0x31434E4E, 5, authz_mod.DIRECTION_ROLE[grant["direction"]],
                                                 int(grant["service_user_id"]), 2, 0, 0, 0, 0, 0))
                except OSError:
                    return refuse("the local contract port is unreachable", 1011)
                send(0x1, json.dumps({"ok": True, "hello_id": int(grant["service_user_id"])}).encode("utf-8"))
                print(f"[federation] {grant['peer']} joined {prefix!r} as {grant['direction']} (id {grant['service_user_id']})", flush=True)

                def downstream() -> None:                # contract port -> peer, whole 72-byte frames
                    buffer = bytearray()
                    try:
                        while not done.is_set():
                            data = upstream.recv(72 - len(buffer))
                            if not data:
                                break
                            buffer.extend(data)
                            if len(buffer) == 72:
                                send(0x2, bytes(buffer))
                                buffer.clear()
                    except (OSError, ValueError):
                        pass
                    finally:
                        done.set()
                        close(1000)
                        try:
                            self.connection.shutdown(socket.SHUT_RD)      # unblock the peer-side read
                        except OSError:
                            pass
                threading.Thread(target=downstream, name="federation-down", daemon=True).start()
                while not done.is_set():
                    message = read(72)
                    if message is None:
                        break
                    if message == "big":
                        close(1009, "frames are exactly 72 bytes")
                        break
                    op, data = message
                    kind = struct.unpack("<II", data[:8])[1] if len(data) >= 8 else 0
                    if op != 0x2 or len(data) != 72 or struct.unpack("<I", data[:4])[0] != 0x31434E4E or kind not in allowed:
                        close(1008, f"frame kind {kind} is outside this grant")
                        break
                    upstream.sendall(data)
            except (ConnectionError, OSError, ValueError, struct.error):
                pass
            finally:
                done.set()
                if upstream is not None:
                    try:
                        upstream.close()
                    except OSError:
                        pass
                self.close_connection = True
        # ---- [FEDERATE end]

        def _share_error(self, error) -> None:
            self._set_cookie = []
            if getattr(error, "status", 0) == 413:
                self.close_connection = True  # a too-large body was not read
            self._json({"error": str(error)}, getattr(error, "status", HTTPStatus.BAD_REQUEST))

        def _watch(self) -> None:
            from urllib.parse import parse_qs, urlparse
            query = parse_qs(urlparse(self.path).query)
            token = self.headers.get(share_mod.VIEWER_HEADER) or ""
            vid, rev, lrev = (query.get(k, [None])[0] for k in ("vid", "rev", "lrev"))

            # [LIVEVIEW] "nostate=1" (a socket carries the game) is honoured only while the viewer holds the owner's CURRENT game
            # (its game name and id, ``gk``): a switch to another game still sends the state.
            want_state = True
            if query.get("nostate", ["0"])[0] == "1":
                try:
                    game = sessions.tables[sessions.spectate.by_token[token].owner][0].game
                    want_state = query.get("gk", [""])[0] != f"{getattr(game, 'game', '')}|{getattr(game, 'id', '')}"
                except (KeyError, AttributeError):
                    want_state = True

            def owner_state():
                owner = sessions.spectate.by_token[token].owner
                table = sessions.tables[owner][0]
                with table.lock:
                    return share_mod.public_state(table.state())
            try:
                payload = sessions.spectate.watch(token, vid, rev, owner_state, owner_alive=lambda o: o in sessions.tables,
                                                  have_live=int(lrev) if lrev and lrev.lstrip("-").isdigit() else None,
                                                  want_state=want_state,
                                                  have_key=int(query["kseq"][0]) if query.get("kseq", [""])[0].isdigit() else None)
            except KeyError:
                return self._share_error(share_mod.ShareError("the shared session has ended", 410))
            except share_mod.ShareError as error:
                return self._share_error(error)
            stats = sessions.spectate.viewer_stats(token, payload["vid"])
            if stats:
                payload["stats"] = stats                    # this viewer's bytes so far, per second (before this reply)
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            sessions.spectate.account(token, payload["vid"], len(body) + 180)     # + the response headers
            self._set_cookie = []
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _share_rate_ok(self) -> bool:
            now, hits = time.time(), sessions.share_hits.setdefault(self.client_address[0], [])
            hits[:] = [t for t in hits if now - t < 60]
            if len(hits) >= 60:
                return False
            hits.append(now)
            return True

        def do_DELETE(self):  # noqa: N802
            self._classify()
            if sessions.oauth_mcp is not None and self.path.split("?", 1)[0] in ("/mcp", "/mcp/guest"):
                return sessions.oauth_mcp.mcp(self, "DELETE", guest=self.path.split("?", 1)[0] == "/mcp/guest")
            self.send_error(HTTPStatus.METHOD_NOT_ALLOWED)

        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            self._classify()                                      # [ACCESS]
            if sessions.oauth_mcp is not None:
                if path in ("/.well-known/oauth-protected-resource/mcp", "/.well-known/oauth-authorization-server"):
                    return sessions.oauth_mcp.metadata(self, path)
                if path == "/oauth/authorize":
                    if not self._is_secure():
                        return self._json({"error": "HTTPS required"}, 403)
                    return sessions.oauth_mcp.authorize_get(self)
                if path == "/mcp":
                    return sessions.oauth_mcp.mcp(self, "GET")
                if path == "/mcp/guest":
                    return sessions.oauth_mcp.mcp(self, "GET", guest=True)
            if self._kiosk_gate(path, "GET"):                     # [KIOSK]
                return
            if self._route_gate(path, "GET"):                     # [ROUTE]
                return
            if path == play_identity.PATH:
                return play_identity.route(self, sessions.accounts_db, PLAYER_COOKIE_SECONDS)
            if kit_registry.matches(path):
                return kit_registry.route(self, sessions, path, "GET")
            if path.startswith("/api/guest/"):
                return self._guest_route(path, "GET")
            if path == "/api/palette":
                from meowdoku import palette_feedback
                return palette_feedback.route(self, path, "GET", accounts_db=sessions.accounts_db)
            if path.startswith("/api/hosted-agents/") and path.endswith(("/last-word", "/controls")):
                from meowdoku import hosted_agent_modes
                return hosted_agent_modes.http_route(self, path, "GET", accounts_db=sessions.accounts_db)
            if path == "/api/pages" or path.startswith("/api/pages/") or path.startswith("/p/") or path.startswith("/site/programs/"):
                return self._pages_route(path, "GET")
            if path == "/api/route":                              # [ROUTE]
                return self._route_get()
            if path == "/api/studio/fabric":
                return self._fabric_route("GET")
            if path == "/api/wave_arena":
                return self._wave_arena_route("GET")
            if path == "/browse" or path.startswith("/browse/"):  # [LISTING] gated per root inside; the shader tier gets 403, never the shader page
                return self._browse_get()
            if self._tier == "shader" and self._shader_request(path, "GET"):
                return
            if path == "/api/log":                                # [LOG] the text ring: private_read over HTTPS, never a view-only link
                return self._log_get()
            if path == "/api/private/resolve":                    # [PRIVATE] tokens -> raw values: private_read (operator, admin) only
                return self._private_get()
            if path.startswith("/api/living-data/dm/"):
                return self._living_data_dm(path, "GET")
            if path == "/api/foyer" or path.startswith("/api/foyer/"):  # [FOYER]
                return self._foyer(path, "GET")
            if path == "/api/living-data/sessions" or path.startswith("/api/living-data/sessions/"):
                return self._living_data_cursor(path, "GET")
            if path.startswith("/api/compute/requests/"):
                return self._compute_route(path, "GET")
            if path.startswith("/api/show/pictures/"):
                return self._picture_route(path, "GET")
            if path == "/api/control/instances":
                return self._instance_control("GET")
            if path == "/api/stable":                    # [STABLE] the candidates for stable and their sign-offs
                if not self._require("dev_ui"):
                    return
                import sqlite3
                from meowdoku import stable_release
                db = sqlite3.connect(sessions.accounts_db, timeout=10, isolation_level=None)
                try:
                    return self._json({"candidates": stable_release.listing(db)})
                finally:
                    db.close()
            if path == "/api/loans":                     # [LOAN] the open branch servers, for the dev site's server menu
                if not self._require("dev_ui"):
                    return
                if self._is_viewer():
                    return self._refuse_viewer()
                import sqlite3
                from meowdoku import branch_servers, central_checkout
                db = sqlite3.connect(sessions.accounts_db, timeout=10, isolation_level=None)
                try:
                    central_checkout.ensure(db)
                    return self._json({"loans": branch_servers.public(db), "ports": [branch_servers.PORT_FIRST, branch_servers.PORT_LAST]})
                finally:
                    db.close()
            if path == "/site" or path.startswith("/site/"):
                return self._site_get(path)
            if path == "/api/issues" or path.startswith("/api/issues/"):
                return self._issues_route(path, "GET")
            if path == "/api/research/cases" or path.startswith("/api/research/cases/"):
                return self._research_route(path, "GET")
            if path == "/api/account/groups" or path.startswith("/api/account/groups/"):
                return self._groups_route(path, "GET")
            if path == "/api/account/authority":
                account = self._account()
                if account is None:
                    return self._json({"error": "sign in to view authority"}, HTTPStatus.UNAUTHORIZED)
                conn = authz_mod._connect(sessions.accounts_db)
                try:
                    return self._json(permission_groups_mod.authority(conn, account["id"]))
                finally:
                    conn.close()
            if path == "/api/newsletter" or path.startswith("/api/newsletter/"):
                return self._newsletter_route(path, "GET")
            if path == "/api/invitations" or path.startswith("/api/invitations/"):
                return self._invitations_route(path, "GET")
            if path == "/api/reports" or path.startswith("/api/reports/"):
                return self._reports_route(path, "GET")
            if path == "/api/tickets":
                if not self._require("dev_ui"):
                    return
                if self._is_viewer():
                    return self._refuse_viewer()
                from urllib.parse import parse_qs
                ticket_id = (parse_qs(self.path.partition("?")[2]).get("id") or [None])[0]
                try:
                    # [PRIVATE] a ticket filed before tokens holds a raw peer and raw ring lines: every string is redacted on the way out
                    return self._json(private_mod.redact_json({"ticket": sessions.tickets.get(ticket_id)} if ticket_id
                                                              else {"tickets": sessions.tickets.list()}))
                except (ValueError, FileNotFoundError):
                    return self._json({"error": "ticket not found"}, HTTPStatus.NOT_FOUND)
            if path == "/api/radio/jukebox":
                return self._radio_jukebox("GET")
            if path == "/api/radio/uploads":
                from meowdoku.radio_upload_assets import route
                return route(self, sessions, "GET")
            if path == "/api/radio/levels":
                if not self._require("view_site"):
                    return
                self._classify()
                if self._principal().user_id is None:
                    return self._json({"error": "Sign in to see Radio levels"}, HTTPStatus.UNAUTHORIZED)
                from urllib.parse import parse_qs
                from meowdoku import radio_upload_assets
                from meowdoku.nodus_radio_control import ControlError
                ids = parse_qs(self.path.partition("?")[2]).get("id", [])
                try:
                    if len(ids) != 1:
                        raise ControlError("Choose one Radio track", 400)
                    data = radio_upload_assets.read_levels(sessions.state, sessions.accounts_db, ids[0])
                except ControlError as error:
                    return self._json({"error": str(error)}, error.status)
                except (OSError, sqlite3.Error, radio_upload_assets.schema_version.SchemaVersionError):
                    return self._json({"error": "Radio levels unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "private, max-age=3600")
                self.send_header("X-Radio-Track-Id", ids[0])
                self.send_header("X-Radio-Analysis-Version", "1")
                self.send_header("X-Radio-Frame-Hop", "256")
                self.send_header("X-Radio-Band-Count", "5")
                self.send_header("X-Radio-Sample-Rate", "48000")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)
                return
            if path == "/api/radio/suno/assets":
                from meowdoku.suno_radio_assets import route
                return route(self, sessions, path, "GET")
            if path in ("/api/radio/suno/playlists", "/api/radio/suno/playlist-job") \
                    or path.startswith("/api/radio/suno/playlists/"):
                return self._suno_playlists(path, "GET")
            if path == "/api/radio/playback":
                return self._radio_playback("GET")
            if path.startswith("/api/radio/hls/"):
                if not self._require("view_site"):
                    return
                from meowdoku import nodus_radio_hls
                try:
                    data, content_type = nodus_radio_hls.read(sessions.state, path.removeprefix("/api/radio/hls/"))
                except (OSError, ValueError, AttributeError):
                    return self._json({"error": "Radio stream unavailable"}, HTTPStatus.NOT_FOUND)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "private, no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)
                return
            if path == "/api/radio/history":
                if not self._require("view_site"):
                    return
                from meowdoku import nodus_radio
                try:
                    return self._json(nodus_radio.history(sessions.state.radio_json, sessions.accounts_db,
                        station=sessions.radio_jukebox_runner.station() if sessions.radio_jukebox_runner else None))
                except (OSError, ValueError, KeyError, nodus_radio.sqlite3.Error, nodus_radio.relay.RelayError):
                    return self._json({"frames": [], "sample_rate": None, "title": "Nodus Radio"}, 503)
            if path == "/api/radio":
                if not self._require("view_site"):
                    return
                from meowdoku import nodus_radio
                try:
                    return self._json(nodus_radio.snapshot(sessions.state.radio_json, sessions.accounts_db,
                        station=sessions.radio_jukebox_runner.station() if sessions.radio_jukebox_runner else None))
                except (OSError, ValueError, nodus_radio.sqlite3.Error, nodus_radio.relay.RelayError):
                    return self._json({"status": "unavailable", "title": "Nodus Radio", "bands": [], "audio": False}, 503)
            if path == "/api/whoami":                             # [ACCESS] the page learns its own tier here
                return self._whoami()
            if path == "/api/reviews" or path.startswith("/api/reviews/"):   # [REVIEWS]
                return self._reviews_route(path, "GET")
            if path == "/api/comments" or path.startswith("/api/chat/"):    # [TALK]
                return self._talk_route(path, "GET")
            if path.startswith("/api/git/"):                      # [GIT]
                return self._git_route(path, "GET")
            if path == "/api/checkouts" or path.startswith("/api/checkouts/"):   # [CHECKOUT]
                return self._checkout_route(path, "GET")
            if path == "/api/projects" or path.startswith("/api/projects/"):   # [PROJECTS]
                return self._projects_route(path, "GET")
            if path == "/api/operator-control":
                from meowdoku import admin_script_control
                return admin_script_control.route(self, sessions, "GET")
            if path == "/api/orientation" or path.startswith("/api/orientation/"):   # [ORIENTATION]
                return self._orientation_route(path, "GET")
            if path.startswith("/api/relay/"):                    # [RELAY]
                return self._relay_route(path, "GET")
            if path.startswith("/api/fortune/"):                  # [FORTUNE]
                return self._fortune_route(path, "GET")
            if path in ("/api/condition", "/api/condition/controls.js", "/api/condition/notice"):   # [CONDITION] [NOTICE]
                return self._condition_route(path, "GET")
            if path.startswith("/api/mail/"):                     # [MAIL]
                return self._mail_route(path, "GET")
            if path.startswith("/api/files/"):                    # [FILES] the cleanup account's flat index of the core (file_index.py)
                from meowdoku import file_index
                self._classify()
                return file_index.http_route(self, path, db_path=Path(sessions.accounts_db).with_name("file_index.db"))
            if path == "/api/index" and shared_catalog is not None:   # [INDEX] the declared catalog of this API
                return shared_rest.index_route(self, path, catalog=shared_catalog)
            if path.startswith("/api/messages/"):                 # [MESSAGES]
                return self._messages_route(path, "GET")
            if path == "/api/user-files" or path.startswith("/api/user-files/"):
                return self._user_files_route(path, "GET")
            if path == "/api/agent-workspace" or path.startswith("/api/agent-workspace/"):
                return self._agent_workspace_route(path, "GET")
            if path == "/api/scratch" or path == "/api/scratch/file":
                return self._scratch_route(path, "GET")
            if path == "/api/memory" or path.startswith("/api/memory/file/"):
                return self._memory_route(path, "GET")
            if path == "/api/agent-runs" or path.startswith("/api/agent-runs/"):
                return self._agent_runs_route(path, "GET")
            if path.startswith("/api/agent-execution/"):
                return self._agent_execution_route(path, "GET")
            if path == "/api/agent-training-arena" or path.startswith("/api/agent-training-arena/"):
                return self._agent_training_arena_route(path, "GET")
            if path in ("/api/file-keys/me", "/api/file-keys/peer"):
                return self._file_keys_route(path, "GET")
            if path.startswith("/api/connections/"):
                from meowdoku.remote_connections import route
                return route(self, sessions, path, "GET")
            if path == "/api/user-secrets/alpaca-paper":
                return self._paper_credentials_route("GET")
            if path in ("/api/markets/history", "/api/markets/now"):
                return self._markets_route(path)
            if path.startswith("/api/paper/"):
                return self._paper_route(path, "GET")
            if path.startswith("/api/profile/"):                  # [PROFILE]
                return self._profile_route(path, "GET")
            if path.startswith("/api/worldmap/"):                 # [WORLDMAP]
                return self._worldmap_get(path)
            if (path in ("/api/nodus/own-graph", "/api/nodus/own-graph/view", "/api/nodus/own-graph/instances")
                    or re.fullmatch(r"/api/nodus/own-graph/[0-9a-f]{32}", path)
                    or path.startswith("/api/nodus/own-graph/play/")):
                return self._own_nodus_graph(path, "GET")
            if path.startswith("/api/nodus/"):                    # [NODUS]
                return self._nodus_get(path)
            if path.startswith("/api/mathlab/"):                  # [MATHLAB]
                return self._mathlab_get(path)
            if path.startswith("/api/divider/"):                  # [DIVIDER]
                return self._divider_get(path)
            if path == "/api/lifecycle":                         # LIFECYCLE: the countdown, and this session's restorable copy
                return self._lifecycle_get()
            if path == "/api/ready":                              # [LOADING] per-product readiness, polled by the page (loading_panel.js)
                return self._ready()
            if path == "/api/loading_anim":
                return self._anim_get()
            if path == "/api/loading_library":                    # [STUDIO] the library listing: anyone may view
                return self._library_get()
            if path == "/api/marble_photo/jobs":
                if self._is_viewer():
                    return self._refuse_viewer()
                if not self._require("photo_read"):
                    return
                from meowdoku import job_library
                keys, account = self._job_identity()
                digests = sessions.accounts.assets_for_user(account["id"], "marble_photo") if account else ()
                return self._json(job_library.entries(sessions.marble_photos, keys, digests))
            if path == "/api/marble_photo/calibration_modes":
                if not self._require("photo_read"):
                    return
                from meowdoku.marble_photo import PhotoError, calibration_modes
                try:
                    return self._json(calibration_modes(sessions.marble_photos.spectral_root))
                except PhotoError as error:
                    return self._json({"error": str(error)}, HTTPStatus.SERVICE_UNAVAILABLE)
            if path == "/api/marble_photo/lenses":
                if not self._require("photo_read"):
                    return
                from meowdoku.marble_lens_contract import lens_catalog
                try:
                    return self._json(lens_catalog(sessions.marble_photos.spectral_root))
                except (ValueError, OSError) as error:
                    return self._json({"error": str(error)}, HTTPStatus.SERVICE_UNAVAILABLE)
            if path in ("/api/marble_photo", "/api/marble_photo/image", "/api/marble_photo/hdr", "/api/marble_photo/field", "/api/marble_photo/animation"):
                if not self._require("photo_read"):
                    return
                from urllib.parse import parse_qs
                query = parse_qs(self.path.partition("?")[2])
                digest = (query.get("digest") or [""])[0]
                try:
                    # Read-only visitors must not inherit the old submitter access to unindexed photos.
                    self._job_authorize(digest, allow_legacy=path != "/api/marble_photo/field" and "photo_submit" in self._caps())
                    if path == "/api/marble_photo":
                        return self._json(sessions.marble_photos.status(digest))
                    name = (query.get("name") or [""])[0]
                    lane_raw = (query.get("lane") or ["0"])[0]
                    if not lane_raw.isdecimal() or len(lane_raw) > 2:
                        raise marble_photo_mod.PhotoError("invalid sensor lane", 400)
                    lane = int(lane_raw)
                    artifact = None
                    if path == "/api/marble_photo/animation":
                        body = sessions.marble_photos.animation(digest)
                        length = len(body)
                    else:
                        artifact = (sessions.marble_photos.open_field(digest, name) if path.endswith("/field") else
                                    sessions.marble_photos.open_artifact(digest, name,
                                        hdr=path.endswith("/hdr"), lane=lane))
                        try:
                            length = os.fstat(artifact.fileno()).st_size
                        except BaseException:
                            artifact.close()
                            raise
                except marble_photo_mod.PhotoError as error:
                    return self._json({"error": str(error)}, error.status)
                try:
                    self._set_cookie = []
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "video/x-msvideo" if path == "/api/marble_photo/animation" else
                                     "application/octet-stream" if path in ("/api/marble_photo/hdr", "/api/marble_photo/field") else "image/png")
                    if path in ("/api/marble_photo/hdr", "/api/marble_photo/animation"):
                        self.send_header("Content-Disposition", f'attachment; filename="{name if path.endswith("/hdr") else "marble-orbit.avi"}"')
                    self.send_header("Content-Length", str(length))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    if artifact is not None:
                        while block := artifact.read(1024 * 1024):
                            self.wfile.write(block)
                    else:
                        self.wfile.write(body)
                finally:
                    if artifact is not None:
                        artifact.close()
                return
            if path == "/api/obj_assets" or path.startswith("/api/obj_assets/"):
                account = self._account()
                account_id = account["id"] if account else None
                try:
                    if path == "/api/obj_assets":
                        return self._json({"entries": sessions.obj_assets.entries(account_id)})
                    parts = path[len("/api/obj_assets/"):].split("/")
                    if len(parts) == 1:
                        return self._json(sessions.obj_assets.get(parts[0], account_id))
                    if len(parts) != 2 or parts[1] not in ("source", "mtl"):
                        return self._json({"error": "OBJ asset unavailable"}, HTTPStatus.NOT_FOUND)
                    body = sessions.obj_assets.source(parts[0], account_id, mtl=parts[1] == "mtl")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                except obj_assets_mod.AssetError as error:
                    return self._json({"error": str(error)}, error.status)
            if path.startswith("/api/studio/optical_transform/"):
                if not self._require("photo_submit"):
                    return
                from meowdoku.studio_transport_store import runs_for_object, manifest_for_run, transform_for_run
                from meowdoku.studio_transform_fit import (models_for_object, model_for_object,
                    point_models_for_object, point_model_for_object)
                bits = path.split("/")
                if len(bits) not in (5, 7) or (len(bits) == 7 and
                        bits[5] not in ("model", "point_model") and bits[-1] not in ("manifest", "rows")):
                    return self._json({"error": "invalid optical transform path"}, HTTPStatus.BAD_REQUEST)
                digest = bits[4]
                account = self._account()
                try:
                    sessions.marble_objects.for_account(account["id"] if account else None).get(digest)
                    archive_root = sessions.state.content_dir / "marble_optical_transforms" / str(account["id"] if account else "guest")
                    if len(bits) == 5:
                        return self._json({"object_digest": digest, "runs": runs_for_object(archive_root, digest),
                                           "models": models_for_object(archive_root, digest),
                                           "point_models": point_models_for_object(archive_root, digest),
                                           "coverage": "not assessed"})
                    if bits[5] in ("model", "point_model"):
                        raw = (model_for_object if bits[5] == "model" else point_model_for_object)(
                            archive_root, digest, bits[6])
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(raw)
                        return
                    if bits[-1] == "rows":
                        rows_path, rows_size = transform_for_run(archive_root, digest, bits[5])
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "application/x-ndjson")
                        self.send_header("Content-Disposition", 'attachment; filename="optical-transform-rows.jsonl"')
                        self.send_header("Content-Length", str(rows_size))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        with rows_path.open("rb") as stream:
                            for block in iter(lambda: stream.read(1024 * 1024), b""):
                                self.wfile.write(block)
                        return
                    raw = manifest_for_run(archive_root, digest, bits[5])
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                except (ValueError, KeyError, FileNotFoundError) as error:
                    return self._json({"error": str(error)}, HTTPStatus.NOT_FOUND)
            if path == "/api/marble_objects":
                account = self._account()
                return self._json({"entries": sessions.marble_objects.for_account(account["id"] if account else None).entries()})
            if path.startswith("/api/marble_objects/"):
                try:
                    account = self._account()
                    return self._json(sessions.marble_objects.for_account(account["id"] if account else None).get(path.rsplit("/", 1)[1]))
                except (KeyError, FileNotFoundError):
                    return self._json({"error": "no such marble object"}, HTTPStatus.NOT_FOUND)
                except marble_objects_mod.ObjectError as error:
                    return self._json({"error": str(error)}, getattr(error, "status", HTTPStatus.INTERNAL_SERVER_ERROR))
            if path == "/api/account/admin/access":
                if not self._require("account_manage"):
                    return
                entries = []
                for entry in logring_mod.RING.fetch(limit=5000, sources={"login", "activity"})["entries"]:
                    match = re.search(r"user=([^ ]+) client=([^ ]+)", entry["text"])
                    if match:
                        entries.append({"ts": entry["ts"], "event": entry["text"].split(" ", 1)[0],
                                        "username": match.group(1), "ip": match.group(2)})
                self._reveal_ips(entries)
                return self._json({"entries": entries, "bounded": True,
                                   "access_log": str(sessions.state.logs_dir / "apache-access.log")})
            if path == "/api/account/admin/look-queue":
                if not self._require("account_manage"):
                    return
                previews = sessions.accounts.look_queue()
                names = {p["username"] for p in previews}
                activity = {name: [] for name in names}
                for entry in logring_mod.RING.fetch(limit=5000, sources={"login", "activity"})["entries"]:
                    match = re.search(r"user=([^ ]+) client=([^ ]+)", entry["text"])
                    if match and match.group(1) in names:
                        activity[match.group(1)].append({"ts": entry["ts"], "event": entry["text"].split(" ", 1)[0],
                                                         "ip": match.group(2)})
                for seen in activity.values():
                    self._reveal_ips(seen)
                return self._json({"previews": previews, "recent_access": activity,
                                   "access_log": str(sessions.state.logs_dir / "apache-access.log")})
            if path in ("/api/account/admin/people", "/api/account/admin/tools"):   # [PEOPLE] the admin's account view (account_admin.py)
                if not self._require("account_manage"):
                    return
                from meowdoku import account_admin
                return account_admin.http_route(self, path, accounts_db=sessions.accounts_db, policy=sessions.authz_policy.get(),
                                                catalog=shared_catalog, lift=SHADER_LIFT)
            if path == "/api/account/admin/records":
                if not self._is_secure():
                    return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
                if not self._require("private_read") or self._is_viewer():   # [PRIVATE] raw IP history: operators and admins
                    return self._refuse_viewer() if self._is_viewer() else None
                from meowdoku import admin_records
                from urllib.parse import parse_qs
                try:
                    limit = int((parse_qs(self.path.partition("?")[2]).get("limit") or ["100"])[0])
                    answer = admin_records.read(sessions.state.logs_dir / "apache-access.log", sessions.state.records_key, limit=limit)
                except ValueError as error:
                    return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
                self._set_cookie = []
                return self._json(answer)
            if path == "/api/account/admin/list":
                if not self._require("account_manage"):
                    return
                self._set_cookie = []
                return self._json({"admins": self._admin_list(), "users": self._user_list()})
            if path == "/api/lowerings":
                if not self._require("view_site"):
                    return
                self._set_cookie = []
                by_core: dict = {}
                for low in lowering_mod.lowerings(sessions.accounts_db):
                    by_core.setdefault(low["core_id"], []).append(low)
                return self._json({"cores": [{**core, "lowerings": by_core.get(core["core_id"], [])}
                                             for core in lowering_mod.cores(sessions.accounts_db)]})
            if path.startswith("/api/lowerings/blob/"):
                return self._lowering_blob(path.rsplit("/", 1)[1])
            if path == "/api/account/me":
                self._set_cookie = []
                account = self._account()
                recovery = sessions.accounts.issue_legacy_recovery(account["id"]) if account and account.get("temporary") else None
                if recovery:
                    self._set_preview_recovery_cookie(recovery["recovery_cookie"])
                role = ("trial" if account.get("temporary") else authz_mod.role_of(sessions.accounts_db, account["id"])) if account else "guest"
                return self._json({"account": account, "role": role,
                                   "recovery_code": recovery["recovery_code"] if recovery else None,
                                   "instance": self._instance_of(account["id"] if account else None)})
            if path == "/api/account/assets":
                self._set_cookie = []
                account = self._account()
                if account is None:
                    return self._json({"error": "not logged in"}, HTTPStatus.UNAUTHORIZED)
                marble_object_digests = sessions.accounts.assets_for_user(account["id"], "marble_object")
                marble_objects = []
                for digest in marble_object_digests:
                    try:
                        entry = sessions.marble_objects.for_account(account["id"]).get(digest)
                        marble_objects.append({"digest": digest, "name": entry.get("name"),
                                               "shape": entry.get("design", {}).get("base-shape")})
                    except (KeyError, FileNotFoundError, marble_objects_mod.ObjectError):
                        continue
                marble_photo_digests = sessions.accounts.assets_for_user(account["id"], "marble_photo")
                marble_photos = []
                for digest in marble_photo_digests:
                    try:
                        from meowdoku import job_library
                        if not job_library.allowed(sessions.marble_photos.directory, digest, ["account:" + str(account["id"])]):
                            continue
                        marble_photos.append({"digest": digest, **sessions.marble_photos.status(digest)})
                    except marble_photo_mod.PhotoError:
                        continue
                profile_names = sessions.accounts.assets_for_user(account["id"], "profile")
                profile = sessions.profiles.profile(profile_names[0]) if profile_names else None
                return self._json({"account": account, "marble_objects": marble_objects,
                                   "marble_photos": marble_photos, "profile": profile,
                                   "obj_assets": sessions.obj_assets.entries(account["id"])})
            if path == "/api/spectate/watch":
                return self._watch()
            if path == "/ws/spectate":                           # [LIVEVIEW] the viewer's read-only push socket
                return self._spectate_socket()
            if path.startswith("/api/share/"):
                try:
                    return self._json(sessions.shares.get(path[len("/api/share/"):]))
                except share_mod.ShareError as error:
                    return self._share_error(error)
            if path.startswith("/ws/contract/") and not self._is_viewer():      # [FEDERATE] a peer's contract-port bridge (grant-authenticated)
                return self._contract_socket(path[len("/ws/contract/"):])
            if self._is_viewer() and (path.startswith("/ws") or (path.startswith("/api/") and not path.startswith("/api/catalog"))):
                return self._refuse_viewer()
            if self.path.startswith("/ws"):
                return self._socket()
            if self.path.startswith("/api/state"):
                table = self._table()
                with table.lock:
                    return self._json(table.state())
            if self.path.startswith("/api/catalog"):
                table = self._table()
                return self._json(table.catalog())
            if self.path.startswith("/api/profile"):
                table = self._table()
                with table.lock:
                    return self._json(table.profile())
            if not path.startswith("/api/") and not sessions.readiness.wait_for_path(path, PRODUCT_WAIT_SECONDS):
                # [LOADING] a product file that is still building: wait for it (above); past the limit, "try again", never a 404 into a broken page
                self.send_response(HTTPStatus.SERVICE_UNAVAILABLE)
                self.send_header("Retry-After", "5"); self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self._static_directory_redirect(path):             # [LISTING] a bare directory is no longer the stock index
                return
            return super().do_GET()

        # ---- [LOADING] readiness and the loading animation
        def _ready(self) -> None:
            self._set_cookie = []
            info = sessions.anim.info()
            out = sessions.readiness.snapshot() if self._tier != "shader" else {}      # [ACCESS] the shader tier sees only the animation
            out["loading_anim"] = ({"present": True, "url": f"/api/loading_anim?v={info['digest']}", **info} if info
                                   else {"present": False, "upload": True})
            self._json(out)

        def _anim_get(self) -> None:
            """The ACTIVE animation; with ``?v=<digest>`` that library entry (any visitor may view one: the studio plays them)."""
            from urllib.parse import parse_qs, urlparse
            self._set_cookie = []
            wanted = (parse_qs(urlparse(self.path).query).get("v") or [None])[0]
            if wanted:
                info = sessions.anim.meta(wanted)
                body = sessions.anim.read(wanted) if info else None
            else:
                info = sessions.anim.info()
                body = sessions.anim.read() if info else None
            if body is None:
                return self._json({"error": "no loading animation recorded yet" if not wanted else "no such library entry"}, HTTPStatus.NOT_FOUND)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("ETag", f'"{info["digest"]}"')
            # the URL carries the digest: immutable.  Without one the answer is whatever is active now (the owner can change it).
            self.send_header("Cache-Control", "public, max-age=31536000, immutable" if wanted else "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def _anim_post(self, length: int, *, temporary: bool = False) -> None:
            """Accept a filtered MLA1 stream from Studio or a Fountain capture. Candidate uploads are temporary and never activate;
            permanent Studio uploads can activate only when the library has no active entry. The custom header forces a CORS
            preflight, and all uploads share the size cap, per-address rate limit, and single compressor."""
            self._set_cookie = []
            def refuse(message, status):
                self.close_connection = True                       # the body may be unread
                return self._json({"error": message}, status)
            if not self._require("play" if temporary else "owner_tools"):
                return
            if self.headers.get("X-Meowdoku-Loading") != "1":
                return refuse("missing the loading-animation header", HTTPStatus.FORBIDDEN)
            if length <= 0:
                return refuse("the animation body is empty", HTTPStatus.BAD_REQUEST)
            now, hits = time.time(), sessions.anim_hits.setdefault(self.client_address[0], [])
            hits[:] = [t for t in hits if now - t < 600]
            if len(hits) >= 5:
                return refuse("too many uploads from this address", HTTPStatus.TOO_MANY_REQUESTS)
            hits.append(now)
            raw = self.rfile.read(length)
            if not sessions.anim_busy.acquire(blocking=False):
                return self._json({"error": "an animation is being stored"}, HTTPStatus.CONFLICT)
            try:
                # [STUDIO] a save goes into the LIBRARY; it becomes the one players get only when there is none (activating needs the owner)
                from urllib.parse import unquote
                try:
                    params = json.loads(unquote(self.headers.get("X-Meowdoku-Params") or "")[:anim_mod.MAX_PARAMS_BYTES] or "{}")
                except ValueError:
                    params = {}
                return self._json({"stored": sessions.anim.put(raw, params, temporary=temporary)}, HTTPStatus.CREATED)
            except anim_mod.AnimError as error:
                return self._json({"error": f"not a valid animation: {error}"}, HTTPStatus.BAD_REQUEST)
            except anim_mod.LibraryFull as error:
                return self._json({"error": str(error)}, HTTPStatus.INSUFFICIENT_STORAGE)
            finally:
                sessions.anim_busy.release()

        # ---- [STUDIO] the library listing (anyone), and the owner's activation, graduation, deletion
        def _library_get(self) -> None:
            self._set_cookie = []
            self._json({"entries": sessions.anim.entries(), "active": sessions.anim.active_digest(), "caps": sessions.anim.caps()})

        def _library_post(self, path: str, length: int) -> None:
            """``/api/loading_library/activate``, ``/graduate`` and ``/delete`` with ``{"digest": ...}``: library state changes, so the owner's
            lifecycle admin token (header ``X-Meowdoku-Admin``, never a URL; constant-time compare) over HTTPS only, a few wrong tries per
            address.  The server never prints or sends the token."""
            self._set_cookie = []
            def refuse(message, status):
                self.close_connection = True
                return self._json({"error": message}, status)
            lc = sessions.lifecycle
            if lc is None:
                return refuse("owner actions are not available on this server", HTTPStatus.SERVICE_UNAVAILABLE)
            if length <= 0 or length > 1024:
                return refuse("expected {\"digest\": ...}", HTTPStatus.BAD_REQUEST)
            import ssl
            forwarded = any(self.headers.get(h) for h in ("X-Forwarded-For", "Forwarded", "X-Real-IP", "Via"))
            host = (self.headers.get("Host") or "").strip()
            host = host.split("]")[0] + "]" if host.startswith("[") else host.rsplit(":", 1)[0]
            direct = self.client_address[0] in ("127.0.0.1", "::1", "::ffff:127.0.0.1") and not forwarded and host in ("127.0.0.1", "localhost", "[::1]")
            now, misses = time.time(), sessions.anim_misses.setdefault(self.client_address[0], [])
            misses[:] = [t for t in misses if now - t < 600]
            if len(misses) >= 5:
                return refuse("too many wrong tokens from this address", HTTPStatus.TOO_MANY_REQUESTS)
            # a LOCAL (LAN-origin) visitor is the owner's own network: no token for the studio (the owner asked for it open to creative use);
            # remote visitors still need the token
            self._classify()
            if getattr(self, "_origin", None) == "lan" and "library_manage" in self._caps():
                ok, status, why = True, 200, ""
            else:
                ok, status, why = anim_mod.owner_authorize(isinstance(self.connection, ssl.SSLSocket), "https" if self._scheme == "https" else None, direct,
                                                           self.headers.get("X-Meowdoku-Admin"), lc.token)
            if not ok:
                if status == 401:
                    misses.append(now)
                return refuse(why, status)
            try:
                digest = str(json.loads(self.rfile.read(length) or b"{}").get("digest", ""))
                done = (sessions.anim.activate(digest) if path.endswith("/activate") else
                        sessions.anim.graduate(digest) if path.endswith("/graduate") else sessions.anim.delete(digest))
            except KeyError:
                return self._json({"error": "no such library entry"}, HTTPStatus.NOT_FOUND)
            except (ValueError, TypeError, AttributeError):
                return self._json({"error": "expected {\"digest\": ...}"}, HTTPStatus.BAD_REQUEST)
            print(f"[meowdoku] loading library: {path.rsplit('/', 1)[1]} {done['digest']} from {private_mod.token('ip', self.client_address[0])}", flush=True)
            return self._json({"ok": True, "entry": done, "active": sessions.anim.active_digest()})

        # ---- LIFECYCLE (lifecycle.py): the announcement every page reads, the page's copy re-seeding a session, and the admin trigger.
        def _lifecycle_get(self) -> None:
            from http.cookies import SimpleCookie
            from urllib.parse import parse_qs, urlparse
            lc = sessions.lifecycle
            self._set_cookie = []
            out = lc.status()
            query = parse_qs(urlparse(self.path).query)
            if query.get("snap") and not self._is_viewer():
                jar = SimpleCookie(self.headers.get("Cookie", ""))
                out.update(lc.snapshot_for(jar[COOKIE].value if COOKIE in jar else None, (query.get("have") or [None])[0]))
            self._json(out)

        def _lifecycle_post(self, path: str, length: int) -> None:
            lc = sessions.lifecycle
            if path == "/api/admin/lifecycle":
                # [GUEST] the loopback + admin token check below is the authority (catalog credential admin_token): the supervisor and
                # Stop-Meowdoku.ps1 call it with no account, and a guest no longer holds owner_tools from the LAN edit tier.
                if lc is None:
                    return self._json({"error": "operator actions are not available on this server"}, HTTPStatus.SERVICE_UNAVAILABLE)
                forwarded = any(self.headers.get(h) for h in ("X-Forwarded-For", "Forwarded", "X-Real-IP", "Via"))
                ok, status, why = lifecycle_mod.admin_authorize(self.client_address[0], self.headers.get("Host", ""), forwarded,
                                                                self.headers.get("X-Meowdoku-Admin"), lc.token)
                if not ok:
                    self.close_connection = True
                    return self._json({"error": why}, status)
                try:
                    return self._json(lc.request_json(json.loads(self.rfile.read(length) or b"{}")))
                except (ValueError, TypeError) as error:
                    return self._json({"error": str(error)}, getattr(error, "status", 400))
            if length > 2 * lifecycle_mod.DUMP_MAX_BYTES:
                self.close_connection = True
                return self._json({"error": "this session copy is too large"}, 413)
            try:
                dump = json.loads(self.rfile.read(length) or b"{}").get("dump")
                table = self._table()
                lifecycle_mod.restore_table(table, dump)
                with table.lock:
                    return self._json(table.state())
            except (ValueError, TypeError, AttributeError) as error:
                return self._json({"error": f"{type(error).__name__}: {error}"}, getattr(error, "status", 400))

        def do_POST(self):  # noqa: N802
            # A POST that answers without reading its body (a 403 before the
            # body, sign-out, ...) leaves those bytes on a kept-alive
            # connection. Behind Apache that connection is shared, so the next
            # request on it, possibly another visitor's, began with the stale
            # bytes and was answered 501 (measured 2026-11-10: sign-out then
            # whoami). Count what the handler reads and drain the rest; a body
            # too large to drain closes the connection instead.
            try:
                declared = max(0, int(self.headers.get("Content-Length") or 0))
            except ValueError:
                declared = 0
            raw, taken = self.rfile, [0]

            class _Counting:
                def read(_s, n=-1):
                    data = raw.read(n); taken[0] += len(data); return data
                def readline(_s, n=-1):
                    data = raw.readline(n); taken[0] += len(data); return data
                def readinto(_s, buffer):
                    count = raw.readinto(buffer); taken[0] += count or 0; return count
                def __getattr__(_s, name):
                    return getattr(raw, name)

            self.rfile = _Counting()
            try:
                return self._do_post()
            finally:
                self.rfile = raw
                left = declared - taken[0]
                if left > 0:
                    if left <= (1 << 20):
                        try:
                            raw.read(left)
                        except OSError:
                            self.close_connection = True
                    else:
                        self.close_connection = True

        def _do_post(self):
            path0 = self.path.split("?", 1)[0]
            self._classify()                                      # [KIOSK] first: no POST route answers an intern unless declared kiosk
            if sessions.oauth_mcp is not None:
                if path0 == "/oauth/register":
                    if not self._is_secure():
                        return self._json({"error": "HTTPS required"}, 403)
                    return sessions.oauth_mcp.register(self)
                if path0 == "/oauth/authorize":
                    if not self._is_secure():
                        return self._json({"error": "HTTPS required"}, 403)
                    return sessions.oauth_mcp.authorize_post(self)
                if path0 == "/oauth/token":
                    if not self._is_secure():
                        return self._json({"error": "HTTPS required"}, 403)
                    return sessions.oauth_mcp.token(self)
                if path0 == "/mcp":
                    return sessions.oauth_mcp.mcp(self, "POST")
                if path0 == "/mcp/guest":
                    return sessions.oauth_mcp.mcp(self, "POST", guest=True)
            if self._principal().role == "trial" and path0 not in (
                    play_identity.PATH, play_link.PATH, graph_link.PATH,
                    "/api/account/keep", "/api/account/recover", "/api/account/logout", "/api/account/login", "/api/account/signup",
                    "/api/guest/tests", "/api/guest/submissions", "/api/guest/inbound-request", "/api/palette/rank", "/api/palette/feedback", "/api/palette/select",
                    "/api/palette/round", "/api/palette/clear", "/api/scratch") and not _TRIAL_NEWSLETTER_POST.fullmatch(path0):
                return self._json({"error": "preview accounts are read-only; keep this account to participate"}, HTTPStatus.FORBIDDEN)
            if self._kiosk_gate(path0, "POST"):
                return
            if self._route_gate(path0, "POST"):                   # [ROUTE]
                return
            if path0 == play_identity.PATH:
                return play_identity.route(self, sessions.accounts_db, PLAYER_COOKIE_SECONDS)
            if path0 == play_link.PATH:
                return play_link.route(self, sessions)
            if path0 == graph_link.PATH:                          # [GRAPH LINK] a run on the shared graph (graph_link.py)
                return graph_link.route(self, sessions)
            if kit_registry.matches(path0):
                return kit_registry.route(self, sessions, path0, "POST")
            if path0.startswith("/api/guest/"):
                return self._guest_route(path0, "POST")
            if path0 in ("/api/palette/rank", "/api/palette/feedback", "/api/palette/select",
                         "/api/palette/round", "/api/palette/clear"):
                from meowdoku import palette_feedback
                return palette_feedback.route(self, path0, "POST", accounts_db=sessions.accounts_db)
            if path0.startswith("/api/hosted-agents/") and path0.endswith(("/last-word", "/controls")):
                from meowdoku import hosted_agent_modes
                return hosted_agent_modes.http_route(self, path0, "POST", accounts_db=sessions.accounts_db)
            if path0 == "/api/pages" or path0.startswith("/api/pages/"):
                return self._pages_route(path0, "POST")
            if path0 == "/api/radio/jukebox":
                return self._radio_jukebox("POST")
            if path0 == "/api/radio/uploads":
                from meowdoku.radio_upload_assets import route
                return route(self, sessions, "POST")
            if path0 == "/api/radio/suno/import":
                from meowdoku.suno_radio_assets import route
                return route(self, sessions, path0, "POST")
            if path0.startswith("/api/radio/suno/playlists/"):
                return self._suno_playlists(path0, "POST")
            if path0 == "/api/radio/playback":
                return self._radio_playback("POST")
            if path0 == "/api/route":                             # [ROUTE]
                return self._route_post()
            if path0 == "/api/studio/fabric":
                return self._fabric_route("POST")
            if path0 in ("/api/studio/electrical", "/api/studio/pose_mixer"):
                if self._is_viewer():
                    return self._refuse_viewer()
                if not self._require("studio_write"):
                    return
                from meowdoku.studio_electrical import (ElectricalError, MAX_REQUEST_BYTES,
                                                        electrical_response, pose_mixer_response)
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    if self.headers.get("Transfer-Encoding") or not 0 < length <= MAX_REQUEST_BYTES:
                        raise ElectricalError("Invalid bounded Studio electrical request")
                    body = self.rfile.read(length)
                    if len(body) != length:
                        raise ElectricalError("Incomplete Studio electrical request")
                    result = (pose_mixer_response if path0.endswith("pose_mixer")
                              else electrical_response)(body)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(result)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(result)
                    return
                except (ValueError, TypeError) as error:
                    return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            if path0 in ("/api/studio/optical_transform/fit", "/api/studio/optical_transform/query",
                         "/api/studio/optical_transform/build", "/api/studio/optical_transform/point_query",
                         "/api/studio/optical_transform/point_validate",
                         "/api/studio/optical_transform/camera_map"):
                if self._is_viewer():
                    return self._refuse_viewer()
                if not self._require("photo_submit"):
                    return
                from meowdoku.studio_transform_fit import (fit_clear_sphere_model,
                                                          query_clear_sphere_model,
                                                          build_point_kernel_model,
                                                          query_point_kernel_model,
                                                          validate_point_kernel_model,
                                                          map_point_kernel_camera)
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    if (self.headers.get("Transfer-Encoding") or
                            not 0 < length <= (1_000_000 if path0.endswith(("/query", "/camera_map")) else 8192) or
                            self.headers.get("Content-Type", "").split(";", 1)[0] != "application/json"):
                        raise ValueError("invalid bounded optical fit request")
                    body = self.rfile.read(length)
                    if len(body) != length:
                        raise ValueError("incomplete optical fit request")
                    request = json.loads(body)
                    digest = request.get("object_digest") if isinstance(request, dict) else None
                    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                        raise ValueError("invalid saved object digest")
                    account = self._account()
                    sessions.marble_objects.for_account(account["id"] if account else None).get(digest)
                    archive_root = (sessions.state.content_dir / "marble_optical_transforms" /
                                    str(account["id"] if account else "guest"))
                    if path0.endswith("/query"):
                        if path0.endswith("/point_query"):
                            return self._json(query_point_kernel_model(
                                archive_root, digest, request,
                                sessions.marble_photos.spectral_root))
                        return self._json(query_clear_sphere_model(
                            archive_root, digest, request,
                            sessions.marble_photos.spectral_root))
                    if path0.endswith("/point_validate"):
                        return self._json(validate_point_kernel_model(
                            archive_root, digest, request,
                            sessions.marble_photos.spectral_root))
                    if path0.endswith("/camera_map"):
                        return self._json(map_point_kernel_camera(
                            archive_root, digest, request,
                            sessions.marble_photos.spectral_root))
                    if path0.endswith("/build"):
                        return self._json({"ok": True, "model": build_point_kernel_model(
                            archive_root, digest, request,
                            sessions.marble_photos.spectral_root)})
                    return self._json({"ok": True, "model": fit_clear_sphere_model(
                        archive_root, digest, request,
                        sessions.marble_photos.spectral_root)})
                except (ValueError, TypeError, KeyError, FileNotFoundError,
                        marble_objects_mod.ObjectError) as error:
                    return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            if path0 in ("/api/studio/native_beams", "/api/studio/optical_transform/scan"):
                if self._is_viewer():
                    return self._refuse_viewer()
                if not self._require("photo_submit"):
                    return
                from meowdoku.studio_native_beams import MAX_BEAM_UPLOAD_BYTES, native_beam_response
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    if self.headers.get("Transfer-Encoding") or not 0 < length <= MAX_BEAM_UPLOAD_BYTES:
                        raise marble_photo_mod.PhotoError("Invalid bounded Studio beam request", 413)
                    body = self.rfile.read(length)
                    if len(body) != length:
                        raise marble_photo_mod.PhotoError("Incomplete Studio beam request")
                    account = self._account()
                    subject_header = self.headers.get("X-Studio-Subject-Present", "true")
                    if subject_header not in ("true", "false"):
                        raise marble_photo_mod.PhotoError("Invalid Studio beam subject custody")
                    result = native_beam_response(
                        body, sessions.marble_objects.for_account(account["id"] if account else None),
                        sessions.marble_photos.spectral_root,
                        subject_present=subject_header == "true",
                        optical_model_root=(sessions.state.content_dir / "marble_optical_transforms" /
                                            str(account["id"] if account else "guest"))
                                           if path0 == "/api/studio/native_beams" else None,
                        archive_root=(sessions.state.content_dir / "marble_optical_transforms" /
                                      str(account["id"] if account else "guest"))
                                     if path0.endswith("/scan") else None)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(result)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(result)
                    return
                except (ValueError, TypeError, marble_photo_mod.PhotoError) as error:
                    return self._json({"error": str(error)}, getattr(error, "status", HTTPStatus.BAD_REQUEST))
            if path0 == "/api/wave_arena":
                return self._wave_arena_route("POST")
            # Worker-only payload mailbox: credentials are process-local and
            # distinct from browser ray credentials. Never accepts browser Origin.
            if path0.startswith("/api/client_rays/engine/"):
                from meowdoku.client_ray_relay import RelayError, MAX_SCENE_BYTES, MAX_BODY
                try:
                    if self.client_address[0] not in ("127.0.0.1", "::1") or self.headers.get("Origin") is not None:
                        raise RelayError("engine mailbox is loopback-only",403)
                    job=self.headers.get("X-Meowdoku-Engine-Job", "")
                    auth=self.headers.get("Authorization", "")
                    if not auth.startswith("Bearer "):
                        raise RelayError("missing engine credential",403)
                    secret=auth[7:]
                    sessions.client_ray_bridge.authenticate(job,secret)
                    action=path0.rsplit("/",1)[1]
                    length=int(self.headers.get("Content-Length",0))
                    if not 0<length<=(MAX_SCENE_BYTES if action=="scene" else MAX_BODY):
                        raise RelayError("invalid bounded engine request",413)
                    body=json.loads(self.rfile.read(length))
                    if not isinstance(body,dict):raise RelayError("expected engine request object")
                    return self._json(sessions.client_ray_bridge.engine(job,secret,action,body))
                except (ValueError,TypeError,KeyError) as error:
                    self.close_connection=True
                    return self._json({"error":str(error)},getattr(error,"status",400))
            self._classify()                                      # [ACCESS]
            if self._tier == "shader":
                if self._shader_request(path0, "POST"):
                    return
            if path0.startswith("/api/living-data/dm/"):
                return self._living_data_dm(path0, "POST")
            if path0 == "/api/foyer" or path0.startswith("/api/foyer/"):  # [FOYER]
                return self._foyer(path0, "POST")
            if path0 == "/api/living-data/sessions" or path0.startswith("/api/living-data/sessions/"):
                return self._living_data_cursor(path0, "POST")
            if path0 == "/api/living-data/query":
                return self._living_data_query()
            if path0 == "/api/compute/requests":
                return self._compute_route(path0, "POST")
            if path0 == "/api/show/pictures":
                return self._picture_route(path0, "POST")
            if path0 == "/api/reviews" or path0.startswith("/api/reviews/"):   # [REVIEWS]
                return self._reviews_route(path0, "POST")
            if path0 == "/api/comments" or path0.startswith("/api/comments/") or path0.startswith("/api/chat/"):   # [TALK]
                return self._talk_route(path0, "POST")
            if path0.startswith("/api/git/"):                     # [GIT]
                return self._git_route(path0, "POST")
            if path0 == "/api/checkouts" or path0.startswith("/api/checkouts/"):   # [CHECKOUT]
                return self._checkout_route(path0, "POST")
            if path0 == "/api/projects" or path0.startswith("/api/projects/"):   # [PROJECTS]
                return self._projects_route(path0, "POST")
            if path0 == "/api/operator-control":
                from meowdoku import admin_script_control
                return admin_script_control.route(self, sessions, "POST")
            if path0 == "/api/orientation" or path0.startswith("/api/orientation/"):   # [ORIENTATION]
                return self._orientation_route(path0, "POST")
            if path0.startswith("/api/relay/"):                   # [RELAY]
                return self._relay_route(path0, "POST")
            if path0.startswith("/api/link/ticket/"):             # [LINK] Nodus link tickets from a peer grant
                return self._link_ticket_route(path0)
            if path0.startswith("/api/link/rendezvous/"):         # [LINK] UDP broker rendezvous from a peer grant
                return self._link_ticket_route(path0)
            if path0 == "/api/fortune" or path0.startswith("/api/fortune/"):   # [FORTUNE]
                return self._fortune_route(path0, "POST")
            if path0 in ("/api/condition", "/api/condition/notice"):   # [CONDITION] [NOTICE]
                return self._condition_route(path0, "POST")
            if path0 == "/api/stable/signoff":           # [STABLE] an admin signs one stable candidate off (stable_release.py)
                self._classify()
                self.close_connection = True
                if not self._is_secure():
                    return self._json({"error": "HTTPS required"}, HTTPStatus.FORBIDDEN)
                if not self._require("account_manage"):
                    return
                if self._is_viewer():
                    return self._refuse_viewer()
                body = self._body_json(1024)
                if body is None:
                    return
                import sqlite3
                from meowdoku import stable_release
                principal = self._principal()
                db = sqlite3.connect(sessions.accounts_db, timeout=10, isolation_level=None)
                try:
                    made = stable_release.sign_off(db, body.get("id"), user_id=principal.user_id, username=principal.username)
                except stable_release.StableError as error:
                    return self._json({"error": error.message}, error.status)
                finally:
                    db.close()
                print(f"[stable] {principal.username} signed off candidate {made['id']}: {made['repository']} {made['commit'][:12]}",
                      flush=True)
                return self._json({"candidate": made})
            if path0.startswith("/api/mail/"):                    # [MAIL]
                return self._mail_route(path0, "POST")
            if path0 == "/api/control/instances":
                return self._instance_control("POST")
            if path0 == "/api/control/instances/cancel":
                return self._instance_control("POST", cancel=True)
            if path0 == "/api/issues" or path0.startswith("/api/issues/"):
                return self._issues_route(path0, "POST")
            if path0 == "/api/research/cases" or path0.startswith("/api/research/cases/"):
                return self._research_route(path0, "POST")
            if path0 == "/api/account/groups" or path0.startswith("/api/account/groups/"):
                return self._groups_route(path0, "POST")
            if path0 == "/api/account/authority/grant":
                if not self._require("account_manage"):
                    return
                expected_origin = ("https://" if self._is_secure() else "http://") + self.headers.get("Host", "")
                if self.headers.get("Origin") not in (None, expected_origin) or self.headers.get("Sec-Fetch-Site") == "cross-site":
                    return self._json({"error": "cross-origin authority writes are not allowed"}, HTTPStatus.FORBIDDEN)
                body = self._body_json()
                if body is None:
                    return
                if not isinstance(body, dict) or set(body) != {"username", "group", "enabled"} or not isinstance(body["username"], str):
                    return self._json({"error": "expected username, group and enabled"}, HTTPStatus.BAD_REQUEST)
                conn = authz_mod._connect(sessions.accounts_db)
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    target = conn.execute("SELECT id FROM users WHERE username=? COLLATE NOCASE", (body["username"],)).fetchone()
                    if target is None:
                        raise LookupError("account not found")
                    result = permission_groups_mod.set_grant(conn, self._account()["id"], target[0], body["group"], body["enabled"])
                    conn.commit()
                    return self._json({"username": body["username"], "authority": result})
                except (ValueError, LookupError, PermissionError) as error:
                    conn.rollback()
                    return self._json({"error": str(error)}, HTTPStatus.FORBIDDEN if isinstance(error, PermissionError) else HTTPStatus.BAD_REQUEST)
                finally:
                    conn.close()
            if path0 == "/api/newsletter" or path0.startswith("/api/newsletter/"):
                return self._newsletter_route(path0, "POST")
            if path0 == "/api/invitations" or path0.startswith("/api/invitations/"):
                return self._invitations_route(path0, "POST")
            if path0 == "/api/reports" or path0.startswith("/api/reports/"):
                return self._reports_route(path0, "POST")
            if path0.startswith("/api/messages/"):             # [MESSAGES]
                return self._messages_route(path0, "POST")
            if path0 == "/api/user-files":
                return self._user_files_route(path0, "POST")
            if path0 in ("/api/agent-workspace/documents", "/api/agent-workspace/profiles", "/api/agent-workspace/jobs",
                         "/api/agent-workspace/instances", "/api/agent-workspace/decisions",
                         "/api/agent-workspace/decisions/at", "/api/agent-workspace/guidance",
                         "/api/agent-workspace/session"):
                return self._agent_workspace_route(path0, "POST")
            if path0 == "/api/worldmap/presence/outbound":
                return self._worldmap_outbound_post()
            if path0 == "/api/scratch":
                return self._scratch_route(path0, "POST")
            if path0 == "/api/memory":
                return self._memory_route(path0, "POST")
            if path0 == "/api/agent-runs" or path0 in ("/api/agent-runs/claim", "/api/agent-runs/complete"):
                return self._agent_runs_route(path0, "POST")
            if path0 in ("/api/agent-execution/exec", "/api/agent-execution/python"):
                return self._agent_execution_route(path0, "POST")
            if path0 in ("/api/agent-training-arena", "/api/agent-training-arena/claim", "/api/agent-training-arena/heartbeat", "/api/agent-training-arena/complete"):
                return self._agent_training_arena_route(path0, "POST")
            if path0 == "/api/file-keys/me":
                return self._file_keys_route(path0, "POST")
            if path0.startswith("/api/connections/"):
                from meowdoku.remote_connections import route
                return route(self, sessions, path0, "POST")
            if path0 == "/api/user-secrets/alpaca-paper":
                return self._paper_credentials_route("POST")
            if path0.startswith("/api/paper/"):
                return self._paper_route(path0, "POST")
            if (path0 in ("/api/nodus/own-graph", "/api/nodus/own-graph/register")
                    or re.fullmatch(r"/api/nodus/own-graph/[0-9a-f]{32}", path0)
                    or path0.startswith("/api/nodus/own-graph/play/")):
                return self._own_nodus_graph(path0, "POST")
            if path0.startswith("/api/nodus/"):                # [NODUS]
                return self._nodus_post(path0)
            if path0.startswith("/api/profile/"):              # [PROFILE]
                return self._profile_route(path0, "POST")
            if path0.startswith("/api/mathlab/"):              # [MATHLAB]
                return self._mathlab_post(path0)
            if path0.startswith("/api/divider/"):              # [DIVIDER]
                return self._divider_post(path0)
            if path0 == "/api/clientlog":                      # CLIENT ERRORS: a page's uncaught error, printed here (phones have no console)
                length = min(int(self.headers.get("Content-Length") or 0), 4096)
                try:
                    note = json.loads(self.rfile.read(length) or b"{}")
                    line = " | ".join([str(note.get(k, ""))[:600] for k in ("kind", "msg", "where", "stack")]
                                      + [private_mod.token("ua", str(note.get("ua", ""))[:600])])   # [PRIVATE] the user agent is a token
                except (ValueError, TypeError):
                    line = "(unreadable)"
                print(f"[client-error] {private_mod.token('ip', self.client_address[0])}: {line}", flush=True)
                self.send_response(204); self.end_headers()
                return
            if path0 in ("/api/tickets", "/api/tickets/status"):
                if self._is_viewer():
                    return self._refuse_viewer()
                if not self._require("owner_tools" if path0.endswith("/status") else "play"):
                    return
                if self.headers.get("X-Meowdoku-Ticket") != "1":
                    self.close_connection = True
                    return self._json({"error": "missing ticket header"}, HTTPStatus.FORBIDDEN)
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0 or length > tickets_mod.MAX_BYTES:
                    self.close_connection = True
                    return self._json({"error": "ticket is too large or empty"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                try:
                    payload = json.loads(self.rfile.read(length))
                    if path0.endswith("/status"):
                        result = sessions.tickets.update(payload.get("id"), payload.get("status"), payload.get("note", ""))
                        return self._json(result)
                    table = self._table()
                    with table.lock:
                        game = table.state()
                    server_state = {k: game.get(k) for k in ("game", "player", "board", "level", "status", "phase", "tick") if k in game}
                    log_seq = logring_mod.RING.seq
                    server_log = logring_mod.RING.fetch(max(0, log_seq - 80), 80)["entries"]
                    result = sessions.tickets.submit(payload, peer=private_mod.token("ip", self.client_address[0]), tier=self._tier,
                                                     server_state=server_state, log_seq=log_seq, server_log=server_log)
                    print(f"[ticket] {result['id']} from {private_mod.token('ip', self.client_address[0])}", flush=True)
                    return self._json(result, HTTPStatus.CREATED)
                except (ValueError, TypeError, json.JSONDecodeError) as error:
                    return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
                except FileNotFoundError:
                    return self._json({"error": "ticket not found"}, HTTPStatus.NOT_FOUND)
            if path0 in ("/api/loading_anim", "/api/loading_candidate") and not self._is_viewer():
                return self._anim_post(int(self.headers.get("Content-Length") or 0), temporary=path0.endswith("candidate"))
            if path0 == "/api/obj_assets":
                if self._is_viewer():
                    return self._refuse_viewer()
                if not self._require("studio_write"):
                    return
                account = self._account()
                if account is None:
                    return self._json({"error": "Log in to add an OBJ asset"}, HTTPStatus.UNAUTHORIZED)
                upload_action = self.headers.get('X-OBJ-Upload-Action')
                if upload_action:
                    try:
                        if self.headers.get('X-Meowdoku-Marble') != '1':
                            raise obj_assets_mod.AssetError('Missing Studio upload header', 403)
                        length = int(self.headers.get('Content-Length') or 0)
                        if self.headers.get('Transfer-Encoding') or length < 0:
                            raise obj_assets_mod.AssetError('OBJ upload size is invalid', 413)
                        store = sessions.obj_assets
                        token = self.headers.get('X-OBJ-Upload-Token', '')
                        if upload_action == 'begin':
                            if not 0 < length <= 4096:
                                raise obj_assets_mod.AssetError('OBJ upload metadata is invalid', 413)
                            meta = json.loads(self.rfile.read(length))
                            if not isinstance(meta, dict):
                                raise obj_assets_mod.AssetError('OBJ upload metadata must be an object')
                            result = store.begin_upload(account['id'], meta.get('name'),
                                                        meta.get('objBytes'), meta.get('mtlBytes'))
                            return self._json(result, HTTPStatus.CREATED)
                        if upload_action == 'append':
                            if not 0 < length <= obj_assets_mod.UPLOAD_CHUNK_BYTES:
                                raise obj_assets_mod.AssetError('OBJ upload chunk size is invalid', 413)
                            data = self.rfile.read(length)
                            if len(data) != length:
                                raise obj_assets_mod.AssetError('Truncated OBJ upload chunk')
                            result = store.append_upload(token, account['id'],
                                self.headers.get('X-OBJ-Upload-Kind'),
                                int(self.headers.get('X-OBJ-Upload-Offset', '-1')), data)
                            return self._json(result)
                        if length:
                            raise obj_assets_mod.AssetError('Unexpected OBJ upload body')
                        if upload_action == 'finish':
                            return self._json(store.finish_upload(token, account['id']), HTTPStatus.ACCEPTED)
                        if upload_action == 'status':
                            return self._json(store.upload_status(token, account['id']))
                        if upload_action == 'abort':
                            return self._json(store.abort_upload(token, account['id']))
                        raise obj_assets_mod.AssetError('Unknown OBJ upload action')
                    except (ValueError, TypeError) as error:
                        self.close_connection = True
                        return self._json({"error": str(error)}, getattr(error, "status", HTTPStatus.BAD_REQUEST))
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    if self.headers.get("Transfer-Encoding") or length <= 0:
                        self.close_connection = True
                        raise obj_assets_mod.AssetError("OBJ upload size is invalid", 413)
                    if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/json":
                        raise obj_assets_mod.AssetError("Expected application/json")
                    if not obj_assets_mod.UPLOAD_LOCK.acquire(blocking=False):
                        self.close_connection = True
                        raise obj_assets_mod.AssetError("Another OBJ import is running", 503)
                    try:
                        if length > obj_assets_mod.upload_capacity(sessions.obj_assets.directory):
                            self.close_connection = True
                            raise obj_assets_mod.AssetError("OBJ exceeds current server memory or disk headroom", 413)
                        deadline = time.monotonic() + obj_assets_mod.UPLOAD_GRACE_SECONDS + length / obj_assets_mod.UPLOAD_MIN_RATE
                        previous_timeout = self.connection.gettimeout()
                        self.connection.settimeout(obj_assets_mod.UPLOAD_RECV_TIMEOUT)
                        try:
                            with tempfile.TemporaryFile() as body:
                                left = length
                                while left:
                                    try:
                                        chunk = self.rfile.read1(min(left, 1024 * 1024))
                                    except TimeoutError:
                                        self.close_connection = True
                                        raise obj_assets_mod.AssetError("OBJ upload stalled", 408) from None
                                    if not chunk:
                                        raise obj_assets_mod.AssetError("Truncated OBJ upload")
                                    body.write(chunk)
                                    left -= len(chunk)
                                    if left and time.monotonic() > deadline:
                                        self.close_connection = True
                                        raise obj_assets_mod.AssetError("OBJ upload is too slow", 408)
                                self.connection.settimeout(previous_timeout)
                                body.seek(0)
                                result = sessions.obj_assets.put(json.load(io.TextIOWrapper(body, encoding="utf-8")), account["id"])
                        finally:
                            self.connection.settimeout(previous_timeout)
                    finally:
                        obj_assets_mod.UPLOAD_LOCK.release()
                    return self._json(result, HTTPStatus.CREATED)
                except (ValueError, TypeError) as error:
                    return self._json({"error": str(error)}, getattr(error, "status", HTTPStatus.BAD_REQUEST))
            if path0 == "/api/marble_objects" and not self._is_viewer():
                if not self._require("studio_write"):
                    return
                length = int(self.headers.get("Content-Length") or 0)
                if self.headers.get("X-Meowdoku-Marble") != "1":
                    return self._json({"error": "missing marble object header"}, HTTPStatus.FORBIDDEN)
                if length <= 0 or length > marble_objects_mod.MAX_BYTES:
                    self.close_connection = True
                    return self._json({"error": "marble object is too large"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                try:
                    value = json.loads(self.rfile.read(length))
                    account = self._account()
                    result = sessions.marble_objects.for_account(account["id"] if account else None).put(value)
                    if account is not None:
                        sessions.accounts.claim(account["id"], "marble_object", result["digest"])
                    return self._json(result, HTTPStatus.CREATED)
                except (ValueError, TypeError, marble_objects_mod.ObjectError) as error:
                    return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            if path0 == "/api/marble_camera/housing":
                if self._is_viewer():
                    return self._refuse_viewer()
                if not self._require("view_site"):
                    return
                from meowdoku.marble_camera_housing import HousingError, MAX_REQUEST_BYTES, housing_response
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    if self.headers.get("Transfer-Encoding") or not 0 < length <= MAX_REQUEST_BYTES:
                        raise HousingError("Invalid bounded camera housing request", 413)
                    body = self.rfile.read(length)
                    if len(body) != length:
                        raise HousingError("Incomplete camera housing request")
                    result = housing_response(body, sessions.marble_photos.spectral_root)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(result)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(result)
                    return
                except (ValueError, TypeError) as error:
                    self.close_connection = True
                    return self._json({"error": str(error)}, getattr(error, "status", HTTPStatus.BAD_REQUEST))
            if path0 == "/api/marble_camera/trigger_grid":
                if self._is_viewer():
                    return self._refuse_viewer()
                if not self._require("photo_submit"):
                    return
                account = self._account()
                if account is None:
                    return self._json({"error": "Log in to edit camera routing"}, HTTPStatus.UNAUTHORIZED)
                body = self._body_json(limit=262144)
                if body is None:
                    return
                try:
                    from meowdoku.trigger_grid_service import command
                    from meowdoku.nodus_radio import snapshot
                    return self._json(command(account["id"], body, sessions.marble_photos.spectral_root,
                        radio_snapshot=lambda: snapshot(sessions.state.radio_json, sessions.accounts_db,
                            station=sessions.radio_jukebox_runner.station() if sessions.radio_jukebox_runner else None)))
                except (ValueError, TypeError) as error:
                    return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            if path0 == "/api/marble_photo/calibration_qr":
                if not self._require("photo_read"):
                    return
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0 or length > 4096:
                    return self._json({"error": "invalid calibration registration request"}, HTTPStatus.BAD_REQUEST)
                try:
                    body = json.loads(self.rfile.read(length))
                    if not isinstance(body, dict):
                        raise ValueError("invalid calibration registration request")
                    digest, name, lane = body.get("digest"), body.get("name"), body.get("lane", 0)
                    self._job_authorize(digest)
                    with sessions.marble_photos.open_artifact(digest, name, lane=lane) as artifact:
                        png = artifact.read(4 * 1024 * 1024 + 1)
                    if len(png) > 4 * 1024 * 1024:
                        raise ValueError("calibration image is too large")
                    from meowdoku.marble_calibration_qr import register_calibration_qr
                    return self._json(register_calibration_qr(png, body.get("modules"),
                        full_card=name.startswith("marker-")))
                except (ValueError, TypeError, marble_photo_mod.PhotoError) as error:
                    return self._json({"error": str(error)}, getattr(error, "status", HTTPStatus.BAD_REQUEST))
            if path0 in ("/api/marble_photo", "/api/marble_photo/cancel", "/api/marble_photo/live", "/api/marble_photo/retouch", "/api/marble_photo/film_preview") and not self._is_viewer():
                if not self._require("share_live" if path0 == "/api/marble_photo/live" else "photo_submit"):
                    return
                length = int(self.headers.get("Content-Length") or 0)
                if path0 == "/api/marble_photo/live":
                    if length <= 0 or length > 4096:
                        return self._json({"error": "invalid live control request"}, HTTPStatus.BAD_REQUEST)
                    try:
                        from meowdoku.marble_live import update_live
                        body = json.loads(self.rfile.read(length))
                        if not isinstance(body, dict):
                            raise ValueError("live control must be an object")
                        digest = str(body.get("digest", ""))
                        self._job_authorize(digest)
                        result = (sessions.marble_photos.cancel(digest, live_only=True) if body.get("stop") is True
                                  else update_live(sessions.marble_photos, digest, body))
                        return self._json(result)
                    except (ValueError, TypeError, marble_photo_mod.PhotoError) as error:
                        return self._json({"error": str(error)}, getattr(error, "status", HTTPStatus.BAD_REQUEST))
                if path0 == "/api/marble_photo/film_preview":
                    if length <= 0 or length > 4096:
                        return self._json({"error": "invalid film preview request"}, HTTPStatus.BAD_REQUEST)
                    try:
                        from meowdoku.film_science import preview_film
                        body = json.loads(self.rfile.read(length))
                        return self._json(preview_film(body, sessions.marble_photos.spectral_root))
                    except (ValueError, TypeError, marble_photo_mod.PhotoError) as error:
                        return self._json({"error": str(error)}, getattr(error, "status", HTTPStatus.BAD_REQUEST))
                if path0 == "/api/marble_photo":
                    if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/octet-stream":
                        return self._json({"error": "expected MRP1 application/octet-stream"}, HTTPStatus.BAD_REQUEST)
                    if length < 16 or length > marble_photo_mod.MAX_UPLOAD_BYTES:
                        self.close_connection = True
                        return self._json({"error": "marble photo upload size is invalid"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                    try:
                        keys, account = self._job_identity()
                        import ssl
                        scheme="https" if isinstance(self.connection,ssl.SSLSocket) else "http"
                        result = sessions.marble_photos.start(self.rfile.read(length), sessions.marble_objects.for_account(account["id"] if account else None), owners=keys,
                            optical_model_root=(sessions.state.content_dir / "marble_optical_transforms" /
                                                str(account["id"] if account else "guest")),
                            client_bridge=sessions.client_ray_bridge,
                            bridge_url=f"{scheme}://127.0.0.1:{self.server.server_port}/api/client_rays/engine",
                            bridge_ca=sessions.state.tls_dir/"ca.crt")
                        if account is not None:
                            sessions.accounts.claim(account["id"], "marble_photo", result["digest"])
                        return self._json(result, HTTPStatus.ACCEPTED)
                    except marble_photo_mod.PhotoError as error:
                        return self._json({"error": str(error)}, error.status)
                if path0 == "/api/marble_photo/retouch":
                    if length <= 0 or length > 4096:
                        return self._json({"error": "invalid retouch request"}, HTTPStatus.BAD_REQUEST)
                    try:
                        body = json.loads(self.rfile.read(length))
                        digest = str(body.get("digest", ""))
                        self._job_authorize(digest)
                        return self._json(sessions.marble_photos.retouch(digest, body))
                    except (ValueError, TypeError, marble_photo_mod.PhotoError) as error:
                        return self._json({"error": str(error)}, getattr(error, "status", HTTPStatus.BAD_REQUEST))
                if length <= 0 or length > 1024:
                    return self._json({"error": "invalid photo cancel request"}, HTTPStatus.BAD_REQUEST)
                try:
                    digest = json.loads(self.rfile.read(length)).get("digest", "")
                    self._job_authorize(digest)
                    return self._json(sessions.marble_photos.cancel(digest))
                except (ValueError, TypeError, marble_photo_mod.PhotoError) as error:
                    return self._json({"error": str(error)}, getattr(error, "status", HTTPStatus.BAD_REQUEST))
            if path0 in ("/api/account/preview", "/api/account/recover", "/api/account/keep"):
                self._set_cookie = []
                if self.headers.get("X-Meowdoku-Preview") != "1" or not (
                        self.headers.get("Content-Type") or "").lower().startswith("application/json"):
                    return self._json({"error": "expected a same-site preview request"}, HTTPStatus.BAD_REQUEST)
                body = self._body_json(1024)
                if body is None:
                    return
                account = self._account()
                if path0.endswith("preview"):
                    if account is not None:
                        return self._json({"error": "already signed in"}, HTTPStatus.CONFLICT)
                    user = sessions.accounts.create_preview()
                    self._set_account_cookie(sessions.accounts.create_session(user["id"]),
                                             accounts_mod.PREVIEW_SECONDS)
                    self._set_preview_recovery_cookie(user.pop("recovery_cookie"))
                    code = user.pop("recovery_code")
                    return self._json({"account": user, "recovery_code": code}, HTTPStatus.CREATED)
                if path0.endswith("recover"):
                    if account is not None:
                        return self._json({"error": "sign out before restoring a preview"}, HTTPStatus.CONFLICT)
                    from http.cookies import SimpleCookie
                    jar = SimpleCookie(self.headers.get("Cookie", ""))
                    cookie = jar[PREVIEW_RECOVERY_COOKIE].value if PREVIEW_RECOVERY_COOKIE in jar else None
                    try:
                        user = sessions.accounts.recover_preview(cookie, body.get("recovery_code"))
                    except accounts_mod.AccountError as error:
                        return self._json({"error": str(error)}, error.status)
                    self._set_account_cookie(sessions.accounts.create_session(user["id"]), accounts_mod.PREVIEW_SECONDS)
                    self._set_preview_recovery_cookie(user.pop("recovery_cookie"))
                    code = user.pop("recovery_code")
                    return self._json({"account": user, "recovery_code": code})
                if account is None or not account.get("temporary"):
                    return self._json({"error": "a live preview is required"}, HTTPStatus.UNAUTHORIZED)
                if (body.get("alpha_terms_version") != accounts_mod.ALPHA_TERMS_VERSION or
                        any(body.get(key) is not True for key in
                            ("agree_mit", "agree_observation", "agree_research"))):
                    return self._json({"error": "agree to the current MIT, observation, and research terms to keep this account"},
                                      HTTPStatus.BAD_REQUEST)
                try:
                    user = sessions.accounts.keep_preview(
                        account["id"], str(body.get("username", "")), str(body.get("password", "")),
                        alpha_terms_version=body["alpha_terms_version"])
                except accounts_mod.AccountError as error:
                    return self._json({"error": str(error)}, error.status)
                sessions.introduce_agents(user["id"])
                self._bind_instance(user["id"])
                from http.cookies import SimpleCookie
                jar = SimpleCookie(self.headers.get("Cookie", ""))
                held = jar[PLAYER_COOKIE].value if PLAYER_COOKIE in jar else None
                name = sessions.profiles.by_token(held) if held else None
                if name:
                    sessions.accounts.claim(user["id"], "profile", name)
                self._set_account_cookie(sessions.accounts.create_session(user["id"]))
                self._clear_preview_recovery_cookie()
                return self._json({"account": user}, HTTPStatus.OK)
            if path0 == "/api/account/login":
                return self._login_post()
            if path0 in ("/api/account/signup", "/api/account/login"):
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0 or length > 1024:
                    self._set_cookie = []
                    return self._json({"error": "expected {\"username\", \"password\"}"}, HTTPStatus.BAD_REQUEST)
                try:
                    body = json.loads(self.rfile.read(length))
                    if not isinstance(body, dict):
                        raise ValueError("expected an object")
                    username, password = str(body.get("username", "")), str(body.get("password", ""))
                    llm = None
                    if path0.endswith("signup"):
                        alpha = body.get("alpha_terms_version")
                        register_as = body.get("register_as", "human")
                        if register_as not in ("human", "llm"):
                            raise ValueError("register_as is human or llm")
                        if alpha is not None or self._origin != "lan" or register_as == "llm":
                            if (alpha != accounts_mod.ALPHA_TERMS_VERSION or
                                    any(body.get(key) is not True for key in
                                        ("agree_mit", "agree_observation", "agree_research"))):
                                raise ValueError("agree to the current MIT, observation, and research terms to request alpha access")
                        if register_as == "llm":                  # [LLM REGISTRATION] llm_registration.py
                            if body.get("agree_credentials") is not True:
                                raise ValueError("an LLM registers by agreeing to keep its credentials (agree_credentials: true); "
                                                 "read the brief at /register.html#llm")
                            llm_registration_mod.check_quota(sessions.accounts_db)
                        user = sessions.accounts.signup(username, password, alpha_terms_version=alpha)
                        if register_as == "llm":
                            llm = llm_registration_mod.admit(sessions.accounts_db, user)
                    else:
                        user = sessions.accounts.login(username, password)
                    sessions.introduce_agents(user["id"])
                    self._set_cookie = []
                    self._bind_instance(user["id"])
                    self._set_account_cookie(sessions.accounts.create_session(user["id"]))
                    # Carry forward this browser's existing passwordless profile
                    # (profiles.py) onto the new/just-logged-in account, so
                    # game stats/inventory earned before the account existed
                    # are not left behind. First claim only: an account that
                    # already has a profile, or a profile another account
                    # already claimed, is left as-is.
                    from http.cookies import SimpleCookie
                    jar = SimpleCookie(self.headers.get("Cookie", ""))
                    held = jar[PLAYER_COOKIE].value if PLAYER_COOKIE in jar else None
                    name = sessions.profiles.by_token(held) if held else None
                    if name:
                        sessions.accounts.claim(user["id"], "profile", name)
                    return self._json({"account": user, **({"llm": llm} if llm else {})},
                                      HTTPStatus.CREATED if path0.endswith("signup") else HTTPStatus.OK)
                except llm_registration_mod.LlmRegistrationError as error:
                    self._set_cookie = []
                    return self._json({"error": str(error)}, error.status)
                except (ValueError, TypeError, json.JSONDecodeError) as error:
                    self._set_cookie = []
                    return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
                except accounts_mod.AccountError as error:
                    self._set_cookie = []
                    return self._json({"error": str(error)}, error.status)
            if path0 in ("/api/account/admin/grant", "/api/account/admin/revoke"):
                if not self._require("account_manage"):
                    return
                body = self._body_json()
                if body is None:
                    return
                self._set_cookie = []
                try:
                    act = authz_mod.grant_admin if path0.endswith("grant") else authz_mod.revoke_admin
                    act(sessions.accounts_db, str(body.get("username", "")), self._principal().username)
                except authz_mod.AuthzError as error:
                    return self._json({"error": error.message}, error.status)
                return self._json({"ok": True, "admins": self._admin_list()})
            if path0 == "/api/account/admin/purge":              # [PURGE] an admin removes an ordinary permanent account
                if not self._require("account_manage"):
                    return
                if authz_mod.role_of(sessions.accounts_db, self._account()["id"]) != "admin":
                    return self._json({"error": "an admin account is required"}, HTTPStatus.FORBIDDEN)
                if self.headers.get("X-Meowdoku-Account-Purge") != "1" or self.headers.get("Sec-Fetch-Site") == "cross-site":
                    return self._json({"error": "same-site purge request required"}, HTTPStatus.FORBIDDEN)
                body = self._body_json(2048)
                if body is None:
                    return
                actor = self._account()
                guard = login_guard_mod.connect(sessions.accounts_db)
                try:
                    wait = login_guard_mod.check(guard, self._client_ip, actor["username"])
                    if wait:
                        return self._json({"error": "too many password attempts", "retry_after": int(wait)}, HTTPStatus.TOO_MANY_REQUESTS)
                    try:
                        sessions.accounts.login(actor["username"], str(body.get("password", "")))
                    except accounts_mod.AccountError:
                        login_guard_mod.record(guard, self._client_ip, actor["username"], False)
                        raise
                    login_guard_mod.record(guard, self._client_ip, actor["username"], True)
                    username = str(body.get("username", ""))
                    lookup = sqlite3.connect(sessions.accounts_db, timeout=10)
                    try:
                        found = lookup.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()
                    finally:
                        lookup.close()
                    if found is None:
                        raise accounts_mod.AccountError("account not found", 404)
                    sessions.accounts.purge_account(found[0], username)
                except (accounts_mod.AccountError, TypeError, ValueError) as error:
                    return self._json({"error": str(error)}, getattr(error, "status", HTTPStatus.BAD_REQUEST))
                finally:
                    guard.close()
                logring_mod.RING.add(f"account-purge actor={actor['username']} user_id={found[0]} client={self._client_ip}", source="server")
                return self._json({"ok": True, "purged_user_id": found[0], "admins": self._admin_list()})
            if path0 == "/api/account/admin/look-wipe":
                if not self._require("account_manage"):
                    return
                if authz_mod.role_of(sessions.accounts_db, self._account()["id"]) != "admin":
                    return self._json({"error": "an admin account is required"}, HTTPStatus.FORBIDDEN)
                if self.headers.get("X-Meowdoku-Look-Wipe") != "1" or self.headers.get("Sec-Fetch-Site") == "cross-site":
                    return self._json({"error": "same-site wipe request required"}, HTTPStatus.FORBIDDEN)
                body = self._body_json(2048)
                if body is None:
                    return
                actor = self._account()
                guard = login_guard_mod.connect(sessions.accounts_db)
                try:
                    wait = login_guard_mod.check(guard, self._client_ip, actor["username"])
                    if wait:
                        return self._json({"error": "too many password attempts", "retry_after": int(wait)}, HTTPStatus.TOO_MANY_REQUESTS)
                    try:
                        sessions.accounts.login(actor["username"], str(body.get("password", "")))
                    except accounts_mod.AccountError:
                        login_guard_mod.record(guard, self._client_ip, actor["username"], False)
                        raise
                    login_guard_mod.record(guard, self._client_ip, actor["username"], True)
                    user_id = int(body.get("user_id"))
                    sessions.accounts.wipe_preview(user_id, str(body.get("username", "")))
                except (accounts_mod.AccountError, TypeError, ValueError) as error:
                    return self._json({"error": str(error)}, getattr(error, "status", HTTPStatus.BAD_REQUEST))
                finally:
                    guard.close()
                logring_mod.RING.add(f"look-wipe actor={actor['username']} user_id={user_id} client={self._client_ip}", source="server")
                return self._json({"ok": True, "wiped_user_id": user_id})
            if path0 == "/api/admin/account/grant":              # bootstrap: the operator's loopback + admin token creates the first admin
                lc = sessions.lifecycle
                if lc is None:
                    return self._json({"error": "operator actions are not available on this server"}, HTTPStatus.SERVICE_UNAVAILABLE)
                forwarded = any(self.headers.get(h) for h in ("X-Forwarded-For", "Forwarded", "X-Real-IP", "Via"))
                ok, status, why = lifecycle_mod.admin_authorize(self.client_address[0], self.headers.get("Host", ""), forwarded,
                                                                self.headers.get("X-Meowdoku-Admin"), lc.token)
                if not ok:
                    self.close_connection = True
                    return self._json({"error": why}, status)
                body = self._body_json()
                if body is None:
                    return
                import hashlib
                self._set_cookie = []
                try:
                    authz_mod.grant_admin(sessions.accounts_db, str(body.get("username", "")),
                                          "operator:" + hashlib.sha256(lc.token.encode("utf-8")).hexdigest()[:12])
                except authz_mod.AuthzError as error:
                    return self._json({"error": error.message}, error.status)
                return self._json({"ok": True, "admins": self._admin_list()})
            if path0 == "/api/lowerings/checkout":
                if not self._require("studio_write"):
                    return
                body = self._body_json()
                if body is None:
                    return
                try:
                    purpose = body.get("purpose")
                    if not (isinstance(purpose, list) and len(purpose) == 2 and all(isinstance(x, str) for x in purpose)):
                        raise ValueError("purpose must be [family, name]")
                    caps, prefer = body.get("capabilities"), body.get("prefer") or []
                    if not (isinstance(caps, list) and all(isinstance(x, str) for x in caps) and isinstance(prefer, list)
                            and all(isinstance(x, str) for x in prefer)):
                        raise ValueError("capabilities and prefer are lists of backend names")
                    seconds = float(body.get("seconds", 60))
                    if not 0 < seconds <= 3600:
                        raise ValueError("seconds must be in (0, 3600]")
                except (ValueError, TypeError) as error:
                    return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
                key = self._job_identity()[0][0]
                lease = lowering_mod.checkout(sessions.accounts_db, tuple(purpose), caps, key, seconds, prefer=tuple(prefer))
                if lease is None:
                    return self._json({"error": "no lowering fits that purpose and those capabilities"}, HTTPStatus.NOT_FOUND)
                import dataclasses
                out = dataclasses.asdict(lease)
                out.pop("account_key", None)
                return self._json(out)
            if path0 == "/api/lowerings/checkin":
                if not self._require("studio_write"):
                    return
                body = self._body_json()
                if body is None:
                    return
                try:
                    lease_id, generation = int(body["lease_id"]), int(body["generation"])
                except (KeyError, ValueError, TypeError):
                    return self._json({"error": "expected {\"lease_id\", \"generation\"}"}, HTTPStatus.BAD_REQUEST)
                key = self._job_identity()[0][0]
                if not lowering_mod.checkin(sessions.accounts_db, lease_id, key, generation):
                    return self._json({"error": "no such open lease for this identity"}, HTTPStatus.CONFLICT)
                return self._json({"ok": True})
            if path0 == "/api/account/logout":
                from http.cookies import SimpleCookie
                jar = SimpleCookie(self.headers.get("Cookie", ""))
                logout_token = jar[ACCOUNT_COOKIE].value if ACCOUNT_COOKIE in jar else None
                leaving = sessions.accounts.user_for_token(logout_token)
                if leaving is not None:                           # [LOG] only a real session's sign-out is a line
                    logring_mod.note_login("logout", leaving["username"], getattr(self, "_client_ip", None))
                sessions.accounts.logout(logout_token)
                self._set_cookie = []
                self._clear_account_cookie()
                self._route_set(self._route_stable())             # [ROUTE]
                return self._json({"ok": True})
            if path0 in ("/api/loading_library/activate", "/api/loading_library/delete", "/api/loading_library/graduate") and not self._is_viewer():     # [STUDIO]
                if not self._require("library_manage"):               # [AUTHZ] the capability is in addition to the owner token checked inside
                    return
                return self._library_post(path0, int(self.headers.get("Content-Length") or 0))
            if path0 in ("/api/admin/lifecycle", "/api/lifecycle/restore") and not self._is_viewer():
                return self._lifecycle_post(path0, int(self.headers.get("Content-Length") or 0))
            if self._is_viewer():
                return self._refuse_viewer()                  # every POST (new, action, profile, share, spectate) is an owner's
            length = int(self.headers.get("Content-Length") or 0)
            path = self.path.split("?", 1)[0]
            if path.startswith("/api/client_rays/"):
                from meowdoku.client_ray_relay import RelayError, handle_relay_post
                if not self._require("share_live"):return
                keys, account=self._job_identity()
                if path=="/api/client_rays/join":
                    try:
                        import ssl
                        secure=isinstance(self.connection,ssl.SSLSocket)
                        if not secure and self.client_address[0] not in ("127.0.0.1","::1"):
                            raise RelayError("ray participation requires HTTPS",403)
                        origin=self.headers.get("Origin")
                        if origin and origin!=("https://" if secure else "http://")+self.headers.get("Host",""):
                            raise RelayError("cross-origin participation is not allowed",403)
                        if self.headers.get("X-Meowdoku-Rays")!="1" or not 0<length<=1024:
                            raise RelayError("invalid ray join request",400)
                        body=json.loads(self.rfile.read(length))
                        if not isinstance(body,dict):raise RelayError("expected ray join object")
                        with sessions.marble_photos.lock:
                            sessions.marble_photos._cleanup_client_bridge_locked()
                        connection=sessions.client_ray_bridge.join(body.get("job"),keys[0])
                        sessions.marble_photos.renew_participant_live(body.get("job"),keys[0])
                        return self._json(connection)
                    except (ValueError,TypeError) as error:
                        return self._json({"error":str(error)},getattr(error,"status",400))
                if handle_relay_post(self,sessions.client_ray_bridge.relay,keys[0],on_poll=sessions.marble_photos.renew_participant_live):return
                return self._json({"error":"unknown ray route"},404)
            if path.startswith("/api/share") or path.startswith("/api/spectate"):
                if length > 2 * share_mod.SHARE_MAX_BYTES:
                    return self._share_error(share_mod.ShareError("too large", 413))
                try:
                    body = json.loads(self.rfile.read(length) or b"{}") if length else {}
                    if path == "/api/share":
                        from meowdoku import rate_limits
                        if rate_limits.enabled() and not self._share_rate_ok():
                            raise share_mod.ShareError("too many shares from this address", 429)
                        return self._json({"id": sessions.shares.put(body.get("view"))})
                    self._table()                                # the owner's cookie session names the owner
                    if path == "/api/spectate":
                        op = body.get("op")
                        if op == "start":
                            sessions.spectate.start(self._token)
                        elif op == "stop":
                            sessions.spectate.stop(self._token)
                        elif op != "status":
                            raise share_mod.ShareError("unknown op")
                        return self._json(sessions.spectate.status(self._token))
                    if path == "/api/spectate/key":              # [LIVEVIEW] the owner's fountain position keyframe (base64 MFK1)
                        import base64
                        return self._json({"seq": sessions.spectate.push_key(self._token, base64.b64decode(str(body.get("key", "")), validate=True))})
                    if path == "/api/spectate/live":
                        return self._json({"rev": sessions.spectate.push_live(self._token, body.get("live"))})
                except (ValueError, TypeError) as error:
                    return self._share_error(error)
                return self._json({"error": "unknown endpoint"}, HTTPStatus.NOT_FOUND)
            if path == "/api/action/batch":
                from meowdoku import action_batch
                if self.headers.get("X-Meowdoku-Batch") != "1":
                    return self._json({"error": "missing batch header"}, HTTPStatus.FORBIDDEN)
                if length <= 0 or length > action_batch.MAX_BYTES:
                    self.close_connection = True
                    return self._json({"error": "batch exceeds 64 KiB"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                try:
                    payload = json.loads(self.rfile.read(length))
                    action_batch.validate(payload)
                    if any(a.get("type") in access_mod.EDIT_ACTIONS for a in payload.get("actions", [])):
                        if not self._require("owner_tools"):
                            return
                    # No payload-selected table, owner, profile, or credential.
                    return self._json(action_batch.execute(self._table(), payload))
                except (ValueError, TypeError, RecursionError) as error:
                    return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            payload = json.loads(self.rfile.read(length) or b"{}") if length else {}
            if path.startswith("/api/action") and str(payload.get("type")) in access_mod.EDIT_ACTIONS and not self._require("owner_tools"):
                return                                            # [AUTHZ] process-wide controls (learner, Lichess, pilot weights)
            table = self._table()
            try:
                with table.lock:
                    if self.path.startswith("/api/new"):
                        return self._json(table.new(payload))
                    if self.path.startswith("/api/action"):
                        return self._json(table.action(payload))
                    if self.path.startswith("/api/profile"):
                        return self._json(table.set_player(payload))
            except Exception as error:  # the page shows the refusal
                return self._json({"error": f"{type(error).__name__}: {error}"}, HTTPStatus.BAD_REQUEST)
            return self._json({"error": "unknown endpoint"}, HTTPStatus.NOT_FOUND)

    return Handler


def install_shell(web_dir: Path) -> None:
    """The mobile reference app's wasm loader, which app.js imports: copied before the server listens (a file copy), because the page
    cannot start without it."""
    import shutil
    shell = ROOT / "examples" / "mobile_reference_app" / "web" / "turing-wasm-shell.js"
    shutil.copyfile(shell, web_dir / "turing-wasm-shell.js")
    # [PUBLIC-STATIC] the declared one-file pages, so a pull and a restart publish them without a full export
    for name in access_mod.PUBLIC_STATIC_FILES:
        page = Path(__file__).resolve().parent / "web" / name.lstrip("/")
        if page.is_file():
            shutil.copyfile(page, web_dir / page.name)


def prepare_predictor(web_dir: Path, ctx=None) -> None:
    """The page's ship predictor: ``entity_motion.damped_axis`` lowered to a
    WebAssembly core (rebuilt only when its source changes)."""
    from meowdoku.entity_motion import build_predictor
    try:
        build_predictor(web_dir)
        print("[meowdoku] engine laws for the page: every entity_motion.PREDICTORS core (motion, travel, ..., shot, climb, project, heading, gate, ballistic) ready", flush=True)
    except Exception as error:  # the page plays without prediction
        print(f"[meowdoku] ship predictor NOT built ({type(error).__name__}: {error}); "
              "free-board games run unpredicted", flush=True)
        if ctx is not None:
            ctx.failed("predictor", f"{type(error).__name__}: {error}"[:300])


def _settle_family(ctx, family: str, wasm: bool) -> None:
    """[LOADING] A fountain family's build finished: its GPU product and (unless MEOWDOKU_FOUNTAIN_WASM=0) its CPU fallbacks are ready."""
    if ctx is None:
        return
    if ctx.readiness.state(family) not in startup_mod.SETTLED:
        ctx.ready(family)
    (ctx.ready if wasm else ctx.skipped)(f"{family}_cpu", "" if wasm else "MEOWDOKU_FOUNTAIN_WASM=0")


def _fail_family(ctx, family: str, error) -> None:
    if ctx is None:
        return
    detail = f"{type(error).__name__}: {error}"[:300]
    for name in (family, f"{family}_cpu"):
        if ctx.readiness.state(name) not in startup_mod.SETTLED:
            ctx.failed(name, detail)


def prepare_fountain(web_dir: Path, ctx=None) -> None:
    """The fountain's compute product (the page's generic compute runtime loads it) (``fountain_build.build``):
    the generated WebGPU compute shader and the wasm product for each size, and
    the manifest holding the compiler's deployment verdicts.  Rebuilt only when
    the law or the emitters change."""
    from meowdoku import fountain_build
    try:
        started = time.perf_counter()
        def gpu_ready(manifest):
            routes = ", ".join(f"{tag}: {rec['n']} ids -> {rec['route']}" for tag, rec in manifest["sizes"].items())
            print(f"[meowdoku] fountain WebGPU products ready ({routes}; {time.perf_counter() - started:.1f}s); "
                  f"CPU fallbacks follow in the background", flush=True)
            if ctx is not None:
                ctx.ready("fountain", "WebGPU products")            # [LOADING] the page can run on a WebGPU browser now
        # MEOWDOKU_FOUNTAIN_WASM=0 skips the CPU (wasm) fallbacks entirely: WebGPU products only (a rushed deploy)
        wasm = os.environ.get("MEOWDOKU_FOUNTAIN_WASM", "1") != "0"
        fountain_build.build(web_dir, wasm=wasm, on_gpu_ready=gpu_ready)
        print(f"[meowdoku] fountain CPU fallbacks {'ready' if wasm else 'skipped (MEOWDOKU_FOUNTAIN_WASM=0)'} "
              f"({time.perf_counter() - started:.1f}s)", flush=True)
        _settle_family(ctx, "fountain", wasm)
    except Exception as error:  # the page reports the missing manifest
        print(f"[meowdoku] fountain products NOT built ({type(error).__name__}: {error})", flush=True)
        _fail_family(ctx, "fountain", error)


def prepare_fountain_wheel(web_dir: Path, ctx=None) -> None:
    """The 2-D fountain's hinged-body (waterwheel) products, beside the default ones (``fountain_build.build_wheel``)."""
    from meowdoku import fountain_build
    try:
        started = time.perf_counter()
        wasm = os.environ.get("MEOWDOKU_FOUNTAIN_WASM", "1") != "0"
        manifest = fountain_build.build_wheel(web_dir, wasm=wasm)
        routes = ", ".join(f"{tag}: {rec['n']} ids -> {rec['route']}" for tag, rec in manifest["sizes"].items())
        print(f"[meowdoku] fountain wheel products ready ({routes}; {time.perf_counter() - started:.1f}s)", flush=True)
        _settle_family(ctx, "fountain_wheel", wasm)
    except Exception as error:  # the page reports the missing manifest
        print(f"[meowdoku] fountain wheel products NOT built ({type(error).__name__}: {error})", flush=True)
        _fail_family(ctx, "fountain_wheel", error)


def prepare_fountain_purrline(web_dir: Path, ctx=None) -> None:
    """The 2-D fountain's purrline sand variant (the occupancy grid and the moving boxes; ``fountain_build.build_purrline``), built after the
    default and wheel products and independent of them: WebGPU products first, the CPU fallbacks too unless MEOWDOKU_FOUNTAIN_WASM=0."""
    from meowdoku import fountain_build
    try:
        started = time.perf_counter()
        wasm = os.environ.get("MEOWDOKU_FOUNTAIN_WASM", "1") != "0"
        manifest = fountain_build.build_purrline(web_dir, wasm=wasm)
        routes = ", ".join(f"{tag}: {rec['n']} ids -> {rec['route']}" for tag, rec in manifest["sizes"].items())
        print(f"[meowdoku] fountain purrline products ready ({routes}; {time.perf_counter() - started:.1f}s)", flush=True)
        _settle_family(ctx, "fountain_purrline", wasm)
    except Exception as error:  # the page reports the missing manifest
        print(f"[meowdoku] fountain purrline products NOT built ({type(error).__name__}: {error})", flush=True)
        _fail_family(ctx, "fountain_purrline", error)


def prepare_fountain_mobroad(web_dir: Path, ctx=None) -> None:
    """The mob road's variant of the 2-D fountain (the kill segments, the goal line, the crush colour; ``fountain_build.build_mobroad``), built after the
    default, wheel and purrline products and independent of them: WebGPU products first, the CPU fallbacks too unless MEOWDOKU_FOUNTAIN_WASM=0."""
    from meowdoku import fountain_build
    try:
        started = time.perf_counter()
        wasm = os.environ.get("MEOWDOKU_FOUNTAIN_WASM", "1") != "0"
        manifest = fountain_build.build_mobroad(web_dir, wasm=wasm)
        routes = ", ".join(f"{tag}: {rec['n']} ids -> {rec['route']}" for tag, rec in manifest["sizes"].items())
        print(f"[meowdoku] fountain mobroad products ready ({routes}; {time.perf_counter() - started:.1f}s)", flush=True)
        _settle_family(ctx, "fountain_mobroad", wasm)
    except Exception as error:  # the page reports the missing manifest
        print(f"[meowdoku] fountain mobroad products NOT built ({type(error).__name__}: {error})", flush=True)
        _fail_family(ctx, "fountain_mobroad", error)


def prepare_fountain3d(web_dir: Path, ctx=None) -> None:
    """The 3-D fountain's compute product, beside the 2-D one and independent of it (``fountain3d_build.build``)."""
    from meowdoku import fountain3d_build
    try:
        started = time.perf_counter()
        wasm = os.environ.get("MEOWDOKU_FOUNTAIN_WASM", "1") != "0"
        manifest = fountain3d_build.build(web_dir, wasm=wasm, variant="flat")      # the box and polygons first: the common case
        flat = time.perf_counter() - started
        print(f"[meowdoku] fountain3d flat products ready ({flat:.1f}s); the SDF products follow", flush=True)
        _settle_family(ctx, "fountain3d_flat", wasm)
        manifest = fountain3d_build.build(web_dir, wasm=wasm, variant="sdf")
        routes = ", ".join(f"{tag}: {rec['n']} ids -> {rec['route']}" for tag, rec in manifest["sizes"].items())
        print(f"[meowdoku] fountain3d products ready ({routes}; {time.perf_counter() - started:.1f}s)", flush=True)
        _settle_family(ctx, "fountain3d", wasm)
    except Exception as error:  # the page reports the missing manifest
        print(f"[meowdoku] fountain3d products NOT built ({type(error).__name__}: {error})", flush=True)
        for family in ("fountain3d_flat", "fountain3d"):
            _fail_family(ctx, family, error)


def prepare_fountain3d_wheel(web_dir: Path, ctx=None) -> None:
    """The 3-D fountain's hinged-body (waterwheel) products, after the flat and SDF sets (``fountain3d_build.build(variant="wheel")``)."""
    from meowdoku import fountain3d_build
    try:
        started = time.perf_counter()
        wasm = os.environ.get("MEOWDOKU_FOUNTAIN_WASM", "1") != "0"
        manifest = fountain3d_build.build(web_dir, sizes=fountain3d_build.WHEEL_SIZES, wasm=wasm, variant="wheel")
        routes = ", ".join(f"{tag}: {rec['n']} ids -> {rec['route']}" for tag, rec in manifest["sizes"].items())
        print(f"[meowdoku] fountain3d wheel products ready ({routes}; {time.perf_counter() - started:.1f}s)", flush=True)
        _settle_family(ctx, "fountain3d_wheel", wasm)
    except Exception as error:  # the page reports the missing manifest
        print(f"[meowdoku] fountain3d wheel products NOT built ({type(error).__name__}: {error})", flush=True)
        _fail_family(ctx, "fountain3d_wheel", error)


def prepare_fountain3d_toy(web_dir: Path, ctx=None) -> None:
    """Build the shared oil toy's SDF chamber and free hinged wheel on WebGPU."""
    from meowdoku import fountain3d_build
    try:
        started = time.perf_counter()
        requested = os.environ.get("MEOWDOKU_TOY_SIZES", "")
        sizes = tuple(tag.strip() for tag in requested.split(",") if tag.strip()) if requested else fountain3d_build.WHEEL_SIZES
        manifest = fountain3d_build.build(web_dir, sizes=sizes, wasm=False, variant="toy")
        routes = ", ".join(f"{tag}: {rec['n']} ids -> {rec['route']}" for tag, rec in manifest["sizes"].items())
        print(f"[meowdoku] fountain3d toy products ready ({routes}; {time.perf_counter() - started:.1f}s)", flush=True)
        _settle_family(ctx, "fountain3d_toy", False)
    except Exception as error:
        print(f"[meowdoku] fountain3d toy products NOT built ({type(error).__name__}: {error})", flush=True)
        _fail_family(ctx, "fountain3d_toy", error)


def prepare_policy(web_dir: Path, ctx=None) -> None:
    """The autopilot policy network as a WebAssembly core beside the engine
    laws (``policy_wasm.build_policy``): ``policy.wasm`` + ``policy.abi.json``,
    with the live weights as ``policy.weights.json`` for the page to feed.
    The MLP architecture only: the token network does not lower yet."""
    from meowdoku import autopilot
    from meowdoku.policy_wasm import build_policy
    for name in autopilot.GAMES:
        if autopilot.GAME_ARCH.get(name) != "mlp":
            continue
        try:
            params = autopilot.live_params(name)
            if params is None:
                continue
            build_policy(web_dir, params)
            print(f"[meowdoku] autopilot policy for the page ({name}): policy.wasm + policy.weights.json ready", flush=True)
        except Exception as error:  # the page plays without it
            print(f"[meowdoku] autopilot policy NOT built for {name} ({type(error).__name__}: {error})", flush=True)
            if ctx is not None:
                ctx.failed("policy", f"{name}: {type(error).__name__}: {error}"[:300])


def prepare_graph_products(web_dir: Path, ctx=None) -> None:
    """The bullet-hell law and the token pilot as buffer-table WebAssembly
    products (``graph_wasm.py``): ``law.wasm`` + ``law.abi.json`` and
    ``pilot.wasm`` + ``pilot.abi.json`` + ``pilot.weights.json``, rebuilt only
    when their source digest changes.  The page loads them
    (``window.meowdokuDebug.lawWasm`` / ``.pilotWasm``); nothing pilots or
    predicts with them yet."""
    from meowdoku import graph_wasm
    for label, build in (("law", graph_wasm.build_law), ("pilot", graph_wasm.build_pilot)):
        try:
            started = time.perf_counter()
            abi = build(web_dir)
            print(f"[meowdoku] page {label} graph product ready ({len(abi['order'])} buffers, "
                  f"{time.perf_counter() - started:.1f}s)", flush=True)
        except Exception as error:  # the page plays without it
            print(f"[meowdoku] page {label} graph product NOT built ({type(error).__name__}: {error})", flush=True)
            if ctx is not None:
                ctx.failed("graph", f"{label}: {type(error).__name__}: {error}"[:300])


def predictor_stems() -> tuple[str, ...]:
    from meowdoku.entity_motion import PREDICTORS
    return tuple(p[3] for p in PREDICTORS)


def prepare_autopilot(args, ctx=None) -> None:
    from meowdoku import autopilot
    print(f"[meowdoku] autopilot weights loaded: {', '.join(autopilot.preload()) or 'none (train with autopilot.py)'}", flush=True)
    autopilot.load_learning()
    from meowdoku import idle_trainer
    if not args.no_idle_train:
        idle_trainer.start_default()                    # studies recorded play whenever the server is idle


def prepare_lanes(web_dir: Path, args) -> dict:
    """[LOADING] The prepare steps as lanes (startup.Lanes): each lane runs its steps in order on its own thread, the lanes side by side.
    ``laws``: the page's engine laws first (the free-board games need them), then the inspection-only policy and graph products;
    ``fountain``: the fountain families as they always ran (GPU products before CPU fallbacks within each); ``autopilot``: the weights."""
    step = lambda products, fn: (products, fn)                                  # noqa: E731
    both = lambda family: (family, f"{family}_cpu")                             # noqa: E731
    lanes = {
        "laws": [step(("predictor",), lambda c: prepare_predictor(web_dir, c)),
                 step(("policy",), lambda c: prepare_policy(web_dir, c)),
                 step(("graph",), lambda c: prepare_graph_products(web_dir, c))],
        "fountain": [step(both("fountain3d_toy"), lambda c: prepare_fountain3d_toy(web_dir, c)),
                     step(both("fountain"), lambda c: prepare_fountain(web_dir, c)),
                     step(both("fountain_wheel"), lambda c: prepare_fountain_wheel(web_dir, c)),
                     step(both("fountain_purrline"), lambda c: prepare_fountain_purrline(web_dir, c)),
                     step(both("fountain_mobroad"), lambda c: prepare_fountain_mobroad(web_dir, c)),
                     step(both("fountain3d_flat") + both("fountain3d"), lambda c: prepare_fountain3d(web_dir, c)),
                     step(both("fountain3d_wheel"), lambda c: prepare_fountain3d_wheel(web_dir, c))],
        "autopilot": [step(("autopilot",), lambda c: prepare_autopilot(args))],
    }
    retained = getattr(args, "retain_fountain_products", None)
    if retained:
        from meowdoku.retained_products import prepare_retained
        # Backend-only restarts must not rebuild changed, unreleased physics.
        # Verify the retained release itself, never manufacture a source digest.
        products = tuple(name for family in startup_mod.FAMILY_NAMES for name in both(family))
        lanes["fountain"] = [step(products, lambda c: prepare_retained(web_dir, Path(retained), c))]
    return lanes


def resolve_state(state_dir, web_dir: Path) -> StatePaths:
    """--state-dir PATH -> the new layout rooted there; absent -> the old layout beside web_dir (what web_dir.parent always meant)."""
    return StatePaths(Path(state_dir)) if state_dir else StatePaths.legacy_at(Path(web_dir).parent)


class _StartupLog:
    """[STARTUP] Owner, 2026-11-18: a restart left the site down for minutes with nothing in the instance's log. Each startup
    step prints ``[startup +12.3s] <step>``; while the server is not yet listening, a watchdog prints every WATCH_SECONDS
    where the main thread is (file:line function, the deepest frame in this tree and the deepest overall), so the log
    says where a start is stuck. It stops at ``listening``."""

    WATCH_SECONDS = 15.0

    def __init__(self):
        self.t0, self.step_name, self.done = time.monotonic(), "parsing arguments", threading.Event()
        self.main_id = threading.get_ident()
        threading.Thread(target=self._watch, name="startup-watchdog", daemon=True).start()

    def step(self, name):
        self.step_name = name
        print(f"[startup +{time.monotonic() - self.t0:7.1f}s] {name}", flush=True)

    def listening(self, where):
        self.step(f"listening on {where}")
        self.done.set()

    def _where(self):
        import traceback
        frame = sys._current_frames().get(self.main_id)
        stack = traceback.extract_stack(frame) if frame is not None else []
        here = str(ROOT).lower()
        ours = [f for f in stack if here in (f.filename or "").lower()]
        pick = ours[-1] if ours else (stack[-1] if stack else None)
        if pick is None:
            return "?"
        text = f"{Path(pick.filename).name}:{pick.lineno} {pick.name}"
        if stack and stack[-1] is not pick:
            text += f" <- {Path(stack[-1].filename).name}:{stack[-1].lineno} {stack[-1].name}"
        return text

    def _watch(self):
        while not self.done.wait(self.WATCH_SECONDS):
            try:
                where = self._where()
            except Exception as error:                       # noqa: BLE001  the watchdog never stops a start
                where = f"? ({type(error).__name__})"
            print(f"[startup +{time.monotonic() - self.t0:7.1f}s] still in: {self.step_name}; at {where}", flush=True)


def main(argv: list[str] | None = None) -> int:
    startup = _StartupLog()                                          # [STARTUP]
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--web-dir", default=str(WEB_DIR))
    parser.add_argument("--state-dir", default=None,
                        help="the state root (sql/ content/ products/ canvas/ logs/ secrets/ run/; see state_paths.py); "
                             "default: the old layout beside --web-dir (build/meowdoku)")
    parser.add_argument("--profiles", default=None,
                        help="profile/score file (default <state>/content/profiles.json, or build/meowdoku/profiles.json without --state-dir); "
                             "a second (dev) server keeps its own so it never clobbers the live one")
    parser.add_argument("--tls-cert", default=None,
                        help="PEM certificate: serve https/wss (browsers expose WebGPU only to secure pages)")
    parser.add_argument("--tls-key", default=None, help="PEM private key for --tls-cert")
    parser.add_argument("--access", default=None,
                        help="access tier policy file (default <state>/sql/access.json, or <web-dir>/../access.json without --state-dir; see access.py)")
    parser.add_argument("--no-wasm", action="store_true",
                        help="build the fountains' GPU products only (skip the slow wasm fallback compiles)")
    parser.add_argument("--retain-fountain-products", metavar="RECEIPT",
                        help="serve SHA-256-pinned existing fountain products without rebuilding; validate before binding; other startup lanes are unchanged")
    parser.add_argument("--condition-dir", default=None,
                        help="[CONDITION] the Apache front's condition folder (srv/state/condition): where an operator's switch "
                             "posts the yellow or red card (site_condition.py); without it the switch answers 503")
    parser.add_argument("--route", default="",
                        help="balancer route name: every response that sets a cookie also sets meowdoku_route=NAME (Apache stickysession)")
    parser.add_argument("--trusted-proxy", action="append", default=[], metavar="ADDRESS",
                        help="[REMOTE] one more proxy address whose X-Forwarded-For is believed, beside loopback (repeatable). "
                             "For a dev Apache on a network address (dev-proxy.conf, MEOWDOKU_DEV_NO_LOCAL); without it the "
                             "proxy's own address would be taken for the visitor's")
    parser.add_argument("--instance", default="",
                        help="service instance name (deploy/apache_supervisor.py): accounts that sign up or log in here are bound to it in account_instances")
    parser.add_argument("--federation-port", type=int, default=None,
                        help="[FEDERATE] the local Nodus host's 127.0.0.1 contract port that /ws/contract/<prefix> bridges to (with --federation-canvas)")
    parser.add_argument("--federation-canvas", default=None,
                        help="[FEDERATE] that Nodus instance's canvas file; its sha256 and web-dir api.yaml module:entry pairs are what a peer must promise")
    parser.add_argument("--task-port", type=int, default=None,
                        help="[REVIEWS] the local Nodus host's 127.0.0.1 contract port of the task prefix the updater performs "
                             "(instances.json system_events); with --task-jobs-dir the landing queue can ask it to land now")
    parser.add_argument("--task-jobs-dir", default=None, help="[REVIEWS] that prefix's jobs directory (the request files)")
    parser.add_argument("--task-engine-id", type=int, default=7204, help="[REVIEWS] this server's engine id on that table")
    parser.add_argument("--studio-nodus-port", type=int, default=None,
                        help="[SHOW] the local Nodus host's 127.0.0.1 contract port of the Studio prefix (with --studio-assets)")
    parser.add_argument("--graph-link-guests", action="store_true",
                        help="[GRAPH LINK] guest players and preview accounts may also arm a run on the shared graph "
                             "(POST /api/nodus/graph-link); without it only signed-in accounts may")
    parser.add_argument("--nodus-ui", action="append", default=[], metavar="INSTANCE:PORT",
                        help="loopback Nodus UI feed for an instance's inner console wall; repeat for multiple instances")
    parser.add_argument("--studio-nodus-prefix", default="studio.product", help="[SHOW] the Studio contract prefix on that port")
    parser.add_argument("--mail-port", type=int, default=None,
                        help="[MAIL] the local Nodus host's contract port of the mail table (appended by the supervisor from mail_prefix)")
    parser.add_argument("--mail-jobs-dir", default=None, help="[MAIL] the mail table's directory (one request file per task)")
    parser.add_argument("--studio-assets", default=None, help="[SHOW] the trusted generated material catalog (JSON) for the Studio builder")
    parser.add_argument("--studio-defaults", default=None,
                        help="[SHOW] a baked Studio settings record (JSON); without it every picture request must carry its settings")
    parser.add_argument("--studio-node", default=None,
                        help="[SHOW] Node executable for Studio scene requests; resolved when a request runs")
    parser.add_argument("--studio-chrome", default=None,
                        help="[SHOW] Chrome executable for Studio Phong pictures (headless, software WebGL2); without it phong requests are refused")
    parser.add_argument("--fabric-row-host", default=None, help="persistent native Nodus spring-row host executable")
    parser.add_argument("--fabric-row-plugin", default=None, help="native Nodus spring-row plugin DLL")
    parser.add_argument("--fabric-core-dir", default=None, help="directory containing the Nodus tensor-core DLL")
    parser.add_argument("--fabric-udp-port", type=int, default=48768, help="loopback NFAB receiver port")
    parser.add_argument("--no-mathlab", action="store_true",
                        help="[MATHLAB] do not start the math lab's single compile worker (jobs can still be queued, none run)")
    parser.add_argument('--site-compiler-config', default=None,
                        help='operator JSON configuring the authenticated divider Nodus worker and external user workspace budgets')
    parser.add_argument("--no-idle-train", action="store_true",
                        help="do not run the background trainer that studies recorded play when the server is idle")
    parser.add_argument("--accounts-db", default=None,      # [ROUTE]
                        help="[ROUTE] accounts.db shared with another instance (one identity, session, role and stored preference); default <state>/sql/accounts.db. "
                             "Content, logs, run files and the job library stay under this instance's own state root; the lowering scan is skipped")
    parser.add_argument("--routes", default="",      # [ROUTE]
                        help="[ROUTE] comma list of every route a dev_ui account may select with POST /api/route (the supervisor passes the enabled instances' routes)")
    parser.add_argument("--require-cap", default="",      # [ROUTE]
                        help="[ROUTE] refuse every request (except login/whoami/route) from a principal without this capability, e.g. dev_ui, and reset the route cookie")
    parser.add_argument("--stable-route", default="",      # [ROUTE]
                        help="[ROUTE] route of the Stable server (the instance without --require-cap)")
    parser.add_argument("--dev-route", default="",      # [ROUTE]
                        help="[ROUTE] route of the Development server; absent = none is enabled (a stored 'dev' preference falls back to the Stable server)")
    args = parser.parse_args(argv)
    nodus_ui_ports = {}
    for item in args.nodus_ui:
        name, sep, raw_port = item.rpartition(":")
        if (sep != ":" or not name or not raw_port.isdecimal()
                or not 1 <= int(raw_port) <= 65535 or name in nodus_ui_ports):
            parser.error("--nodus-ui expects a unique INSTANCE:PORT")
        nodus_ui_ports[name] = int(raw_port)
    for address in args.trusted_proxy:                   # [REMOTE] added to the loopback default, never replacing it
        try:
            import ipaddress
            ipaddress.ip_address(address)
        except ValueError:
            parser.error(f"--trusted-proxy expects an IP address, not {address!r}")
        proxy_trust_mod.TRUSTED_PROXIES.add(proxy_trust_mod._norm(address))
    if args.route:
        try:
            proxy_trust_mod.route_cookie(args.route)
        except ValueError as error:
            parser.error(str(error))
    web_dir = Path(args.web_dir)
    if not (web_dir / "boards.json").exists():
        print(f"no export at {web_dir}; run examples/meowdoku/web_export.py first", flush=True)
        return 1
    if args.retain_fountain_products:
        from meowdoku.retained_products import validate_receipt
        startup.step("retained fountain products: SHA-256 check")
        try:
            validate_receipt(web_dir, Path(args.retain_fountain_products))
        except ValueError as error:
            print(f"[meowdoku] retained fountain startup refused: {error}; no build attempted", flush=True)
            return 1
    # [LOADING] BIND FIRST.  Nothing below the listening socket waits on a compile: the prepare steps run in background lanes
    # (startup.py), each product reporting its state to /api/ready; a game's page starts when ITS products are ready (the Meowdoku
    # puzzle, chess, ... need none: playable at once) and a request for a file that is still building waits for it.
    startup.step("install_shell")
    install_shell(web_dir)
    if args.no_wasm:
        os.environ["MEOWDOKU_FOUNTAIN_WASM"] = "0"                   # the same switch as MEOWDOKU_FOUNTAIN_WASM=0: WebGPU products only
    global COOKIE, PLAYER_COOKIE
    if args.port != 8766:
        COOKIE = f"meowdoku_session_{args.port}"
        PLAYER_COOKIE = f"meowdoku_player_{args.port}"
    startup.step("state root")
    state = resolve_state(args.state_dir, web_dir)
    state.ensure(restrict=False)        # ACLs on secrets/ are set by the operator (operators.py / ensure()), never by a server start
    from meowdoku.secure_records import RecordCipher
    startup.step("record cipher")
    records = RecordCipher(state.records_key, existing_streams=(state.log_ring, state.logs_dir / "apache-access.log"))
    startup.step("private records")
    private_mod.configure(state.private_hash_key, state.private_record_db, cipher=records)   # [PRIVATE] before the ring: nothing enters it raw
    startup.step("log ring")
    logring_mod.RING = logring_mod.Ring(path=state.log_ring, key_path=state.records_key); logring_mod.tee_stdout()   # [LOG]
    profiles_path = Path(args.profiles) if args.profiles else (state.profiles_json if args.state_dir else PROFILES)
    startup.step("Sessions(...)")
    sessions = Sessions(web_dir, Profiles(profiles_path), state)
    sessions.nodus_ui_ports = nodus_ui_ports
    sessions.route = args.route
    sessions.condition_dir = Path(args.condition_dir) if args.condition_dir else None   # [CONDITION]
    sessions.routes = [r for r in args.routes.split(",") if r]                    # [ROUTE]
    if args.accounts_db:                                                          # [ROUTE] every module opens sessions.accounts_db; Accounts and the policy follow it
        sessions.accounts_db = Path(args.accounts_db)
        sessions.accounts = accounts_mod.Accounts(sessions.accounts_db)
        sessions.authz_policy = authz_mod.Policy.beside(sessions.accounts_db)
    startup.step("introduce_agents")
    sessions.introduce_agents()                                                     # [MESSAGES] existing accounts, after --accounts-db overrides
    startup.step("authored pages")
    authored_pages.connect(sessions.accounts_db).close()                          # [PAGES] declare once before concurrent feed requests
    sessions.require_cap, sessions.stable_route, sessions.dev_route = args.require_cap, args.stable_route, args.dev_route   # [ROUTE]
    sessions.instance = args.instance
    from meowdoku import service_jobs                                # [JOBS] the server-wide job table: what a restart waits for
    startup.step("service jobs")
    sessions.jobs = service_jobs.Registry(sessions.accounts_db, sessions.instance)
    sessions.marble_photos.registry = sessions.jobs
    sessions.federation_port, sessions.federation_canvas = args.federation_port, args.federation_canvas      # [FEDERATE]
    sessions.graph_link_guests = args.graph_link_guests                                                      # [GRAPH LINK]
    if args.mail_port and args.mail_jobs_dir:                        # [MAIL] a send asks the Nodus mail table to route it
        from meowdoku import mail as mail_mod
        sessions.mail_submit = mail_mod.table_submitter(port=args.mail_port, jobs_dir=args.mail_jobs_dir,
                                                        engine_id=mail_mod.ENGINE_IDS["server"])
        print(f"[mail] sends are routed through Nodus port {args.mail_port} (the mail table)", flush=True)
    # A supervised instance restart keeps the supervisor's loaded spec. The
    # deployed product is discoverable from this instance's own state root,
    # so installing the native row does not require a whole-stack restart.
    startup.step("fabric row")
    fabric_dir = state.products_dir / "fabric-row"
    if not args.fabric_row_host and (fabric_dir / "spring_network_nodus_host.exe").is_file():
        args.fabric_row_host = str(fabric_dir / "spring_network_nodus_host.exe")
        args.fabric_row_plugin = str(fabric_dir / "spring_network_nodus_row.dll")
        args.fabric_core_dir = str(fabric_dir)
    if args.fabric_row_host and args.fabric_row_plugin and args.fabric_core_dir:
        from meowdoku.fabric_motion import FabricMotion
        sessions.fabric_motion = FabricMotion(Path(args.fabric_row_host), Path(args.fabric_row_plugin),
                                             Path(args.fabric_core_dir), state.run_dir, args.fabric_udp_port)
        print(f"[fabric] native Nodus row UDP receiver on loopback:{args.fabric_udp_port}", flush=True)
    startup.step("studio")
    if args.studio_nodus_port and args.studio_assets:               # [SHOW] settings -> Nodus -> owned photo job
        from meowdoku import studio_agent, studio_phong, studio_pictures
        sessions.studio_pictures = studio_pictures.StudioPictures(
            port=args.studio_nodus_port, prefix=args.studio_nodus_prefix,
            products=studio_agent.StudioAgentProducts(Path(args.studio_assets),
                                                      defaults=Path(args.studio_defaults) if args.studio_defaults else None,
                                                      node=args.studio_node,
                                                      settings_phong_host=studio_phong.StudioPhongSettingsHost(
                                                          chrome=Path(args.studio_chrome), assets=Path(args.studio_assets),
                                                          defaults=Path(args.studio_defaults) if args.studio_defaults else None)
                                                      if args.studio_chrome else None),
            store_dir=sessions.state.jobs_dir / "studio-product", photo_jobs=sessions.marble_photos,
            saved_objects_for=sessions.marble_objects.for_account, obj_assets=sessions.obj_assets, registry=sessions.jobs,
            claim=lambda account_id, digest: sessions.accounts.claim(account_id, "marble_photo", digest))
        print(f"[studio] pictures go through Nodus port {args.studio_nodus_port} ({args.studio_nodus_prefix})", flush=True)
    startup.step("task port")
    if args.task_port and args.task_jobs_dir:                      # [REVIEWS] the landing queue's "land now": one reviews.land task
        import importlib.util
        from meowdoku import studio_product_nodus
        spec = importlib.util.spec_from_file_location("_server_task_request", studio_product_nodus.DEFAULT_NODUS_TOOLS / "task_request.py")
        task_request = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(task_request)

        def land_request(ids, _port=args.task_port, _jobs=args.task_jobs_dir, _engine=args.task_engine_id):
            fields = {"trigger": "request", **({"reviews": list(ids)} if ids else {})}
            try:
                return task_request.submit(studio_product_nodus.nodus_modules()[0], port=_port, engine_id=_engine, jobs_dir=_jobs,
                                           task="reviews.land", fields=fields, timeout=5.0)
            except Exception as error:                              # an unreachable table is an answer, never a crash
                return {"outcome": "failed", "error": f"{type(error).__name__}: {error}"}
        sessions.land_request = land_request

        def system_notify(usernames, text, kind, ref, _port=args.task_port, _jobs=args.task_jobs_dir, _engine=args.task_engine_id):
            """A system message to each named account (system.broadcast, by exact name) about one subject, sent off the
            request thread: a notice that cannot be delivered is logged, never holds up what caused it."""
            fields = {"text": text, "usernames": list(usernames), "msg_type": "question",
                      "subject": {"kind": str(kind), "ref": str(ref)}}

            def send():
                try:
                    outcome = task_request.submit(studio_product_nodus.nodus_modules()[0], port=_port, engine_id=_engine,
                                                  jobs_dir=_jobs, task="system.broadcast", fields=fields, timeout=10.0)
                except Exception as error:
                    outcome = {"outcome": "failed", "error": f"{type(error).__name__}: {error}"}
                print(f"[talk] notice of {kind} {str(ref)[:12]} to {', '.join(usernames)}: {outcome.get('outcome')}", flush=True)
            threading.Thread(target=send, name="system-notice", daemon=True).start()
        sessions.system_notify = system_notify
        print(f"[reviews] the landing queue asks the updater through Nodus port {args.task_port}", flush=True)
    startup.step("site compiler")
    site_compiler = None
    if args.site_compiler_config:
        from meowdoku.site_compiler import configure as configure_site_compiler
        site_compiler = configure_site_compiler(sessions, args.site_compiler_config, federation_port=args.federation_port)
    if args.access:
        sessions.access = access_mod.Access(Path(args.access))
    startup.step("access policy")
    sessions.access.start()                                          # [ACCESS] policy file + the server's own public IP (background lookup)
    startup.step("binding the socket")
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(sessions))
    startup.listening(f"{args.bind}:{args.port}")                    # [STARTUP] the watchdog stops here
    lc = lifecycle_mod.Lifecycle(sessions, state, args.port, lambda: Table(web_dir, sessions.profiles))     # LIFECYCLE
    lc.server, sessions.lifecycle = server, lc
    sessions.readiness.predictor_stems = predictor_stems()
    lanes = prepare_lanes(web_dir, args)
    startup_mod.Lanes(sessions.readiness).declare(lanes)            # every product is visible as "pending" from the first request
    lifecycle_mod.record_launch(lc.paths, args.port, args.bind, web_dir)
    threading.Thread(target=lc.run, name="lifecycle", daemon=True).start()
    if not args.no_mathlab:                                          # [MATHLAB] ONE worker; running jobs from a previous run are requeued once
        sessions.mathlab_worker = math_jobs_mod.Worker(sessions.accounts_db, state, registry=sessions.jobs).start()
    if site_compiler is not None:
        site_compiler.start()
    scheme = "http"
    if args.tls_cert:
        import ssl
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(args.tls_cert, args.tls_key)
        # The handshake runs on the first read, in the request's own thread,
        # so a slow or refusing client never stalls the accept loop.
        server.socket = context.wrap_socket(server.socket, server_side=True,
                                            do_handshake_on_connect=False)
        scheme = "https"
    print(f"[meowdoku] serving {web_dir} at {scheme}://{args.bind}:{args.port}/  ({sessions.board_count} prebaked boards; chess, checkers, wordle)", flush=True)
    prepare_threads = startup_mod.Lanes(sessions.readiness).start(lanes)   # [LOADING] the builds begin once the socket is accepting

    def scan_lowerings():                                            # [LOWERINGS] once, after the products are built/retained; never fatal
        if args.accounts_db:                                         # [ROUTE] the catalogue belongs to the server that owns the database
            print("[meowdoku] lowering scan skipped: --accounts-db is shared, the catalogue belongs to its owner", flush=True)
            return
        for thread in prepare_threads:
            thread.join()
        try:
            found = lowering_mod.scan(web_dir, sessions.accounts_db)
            print(f"[meowdoku] lowering library: {len(found)} products catalogued", flush=True)
        except Exception as error:  # noqa: BLE001
            print(f"[meowdoku] lowering library scan failed: {type(error).__name__}: {error}", flush=True)
    threading.Thread(target=scan_lowerings, name="lowering-scan", daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        lc.stopping = True
        remote_connections = getattr(sessions, "_remote_mcp_connections", None)
        if remote_connections is not None:
            remote_connections.close()
        if sessions.radio_jukebox_runner is not None:
            sessions.radio_jukebox_runner.close()
        if sessions.radio_control is not None:
            sessions.radio_control.close()
        if sessions.mathlab_worker is not None:
            sessions.mathlab_worker.stop()
        if site_compiler is not None:
            site_compiler.stop()
        if sessions.fabric_motion is not None:
            sessions.fabric_motion.close()
        sessions.marble_photos.close()
        if not lc.exit_code:
            lc.save_all()                                   # LIFECYCLE: a Ctrl-C keeps the sessions too
        server.server_close()
    return lc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
