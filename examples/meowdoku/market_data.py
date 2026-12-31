"""Bounded, read-only Alpaca market data for the Meowdoku paper-market view.

Account views use their own paper key server-side. The public BTC book is
anonymous. No trading endpoint is present in this module.
"""
from __future__ import annotations

import http.client
import json
import math
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

from meowdoku import alpaca_credentials

DATA_HOST = "https://data.alpaca.markets"
ETFS = ("SPY", "QQQ", "IWM")
WILDCARDS = ("AAPL", "MSFT", "NVDA", "TSLA")
CRYPTO = "BTC/USD"
HISTORY_SECONDS = 300
NOW_SECONDS = 15
MAX_RESPONSE = 2 * 1024 * 1024
MAX_HISTORY_PAGES = 24
_lock = threading.Lock()
_cache: dict[tuple, tuple[float, dict]] = {}
_key_locks: dict[tuple, threading.Lock] = {}


def invalidate(account_id: int) -> None:
    with _lock:
        for key in tuple(_cache):
            if key[0] == account_id:
                _cache.pop(key, None)


class MarketError(Exception):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


def _stock(stock: str) -> str:
    if stock not in WILDCARDS:
        raise MarketError("unsupported stock selection", 400)
    return stock


def _fetch(path: str, params: dict, keys: tuple[str, str] | None, *, timeout: int = 10) -> tuple[dict, dict]:
    url = DATA_HOST + path + "?" + urllib.parse.urlencode(params)
    headers = {"Accept": "application/json"}
    if keys is not None:
        headers.update({"APCA-API-KEY-ID": keys[0], "APCA-API-SECRET-KEY": keys[1]})
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE + 1)
            if len(raw) > MAX_RESPONSE:
                raise MarketError("Alpaca response was too large")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise MarketError("Alpaca response was invalid")
            quota = {"limit": response.headers.get("X-RateLimit-Limit"),
                     "remaining": response.headers.get("X-RateLimit-Remaining")}
            return data, quota
    except urllib.error.HTTPError as error:
        status = error.code
        raise MarketError(f"Alpaca market data returned HTTP {status}", 429 if status == 429 else 502) from None
    except (OSError, http.client.HTTPException, ValueError, RecursionError):
        raise MarketError("Alpaca market data is unavailable") from None


def _history_pages(path: str, params: dict, keys: tuple[str, str]) -> tuple[dict, dict]:
    """Collect Alpaca's symbol-first pages without silently dropping later symbols."""
    bars: dict[str, list] = {}
    seen: set[str] = set()
    page_token = None
    quota = {}
    for _ in range(MAX_HISTORY_PAGES):
        page, quota = _fetch(path, {**params, **({"page_token": page_token} if page_token else {})}, keys)
        for symbol, series in (page.get("bars") or {}).items():
            if not isinstance(series, list):
                raise MarketError("Alpaca historical bars response was invalid")
            bars.setdefault(symbol, []).extend(series)
        page_token = page.get("next_page_token")
        if not page_token:
            return {"bars": bars}, quota
        if not isinstance(page_token, str) or page_token in seen:
            raise MarketError("Alpaca historical pagination was invalid")
        seen.add(page_token)
    raise MarketError("Alpaca historical bars exceeded the page limit")


def _cached(account_id: int | None, kind: str, stock: str, seconds: int, load) -> dict:
    key = (account_id, kind, stock)
    with _lock:
        key_lock = _key_locks.setdefault(key, threading.Lock())
    with key_lock:
        with _lock:
            prior = _cache.get(key)
            if prior and prior[0] > time.monotonic():
                return prior[1]
        value = load()
        with _lock:
            _cache[key] = (time.monotonic() + seconds, value)
        return value


def book_timestamp(stamp: str) -> datetime:
    try:
        observed = datetime.fromisoformat(stamp)
    except (ValueError, TypeError):
        raise MarketError("Invalid book timestamp") from None
    if observed.utcoffset() != timedelta(0):
        raise MarketError("Book timestamp must be UTC")
    return observed


def _check_book_time(stamp: str) -> None:
    observed = book_timestamp(stamp)
    if not timedelta(0) <= datetime.now(timezone.utc) - observed <= timedelta(seconds=30):
        raise MarketError("BTC/USD book is outside its 30-second validity window")


def validate_book(book: dict) -> dict:
    """Validate the recorded depth independently of the live feed's age limit."""
    try:
        book_timestamp(book["t"])
        result = {"t": book["t"]}
        for side in ("a", "b"):
            levels = book[side]
            if not isinstance(levels, list) or not levels:
                raise MarketError("Missing book side")
            entries = []
            for level in levels:
                price, size = level["p"], level["s"]
                if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in (price, size)):
                    raise MarketError("Invalid book level")
                if entries:
                    prior = entries[-1]["p"]
                    if (side == "a" and price <= prior) or (side == "b" and price >= prior):
                        raise MarketError("Book levels are out of order")
                entries.append({"p": price, "s": size})
            result[side] = entries
        if result["a"][0]["p"] <= result["b"][0]["p"]:
            raise MarketError("Book is locked or crossed")
        return result
    except (KeyError, TypeError, OverflowError):
        raise MarketError("Invalid order book response") from None


def _btc_levels(response: dict) -> dict:
    try:
        book = validate_book(response["orderbooks"][CRYPTO])
    except (KeyError, TypeError):
        raise MarketError("Invalid BTC/USD order book response") from None
    _check_book_time(book["t"])
    return book


def public_btc_book() -> dict:
    """Current anonymous BTC/USD depth for the virtual Safe. No trading or account lookup."""
    def load():
        data, _ = _fetch("/v1beta3/crypto/us/latest/orderbooks", {"symbols": CRYPTO}, None, timeout=4)
        return _btc_levels(data)

    book = _cached(None, "public-book", CRYPTO, 2, load)
    # A book first seen near expiry can go stale inside the cache window.
    _check_book_time(book["t"])
    return {"t": book["t"], "a": [entry.copy() for entry in book["a"]],
            "b": [entry.copy() for entry in book["b"]]}


def history(secrets_dir, account_id: int, stock: str = "AAPL") -> dict:
    stock = _stock(stock)
    keys = alpaca_credentials.load_paper(secrets_dir, account_id)

    def load():
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=30)
        window = {"start": start.isoformat().replace("+00:00", "Z"),
                  "end": end.isoformat().replace("+00:00", "Z"),
                  "timeframe": "1Hour", "limit": "10000"}
        stock_end = end - timedelta(minutes=20)
        equities, equity_quota = _history_pages("/v2/stocks/bars", {**window,
            "end": stock_end.isoformat().replace("+00:00", "Z"),
            "symbols": ",".join((*ETFS, stock)), "feed": "iex"}, keys)
        crypto, crypto_quota = _history_pages("/v1beta3/crypto/us/bars", {**window, "symbols": CRYPTO}, keys)
        return {"asof": end.isoformat(), "stock": stock, "etf_feed": "iex",
                "bars": {**{symbol: (equities.get("bars") or {}).get(symbol, []) for symbol in (*ETFS, stock)},
                         CRYPTO: (crypto.get("bars") or {}).get(CRYPTO, [])},
                "rate_limit": {"stocks": equity_quota, "crypto": crypto_quota}}

    return _cached(account_id, "history", stock, HISTORY_SECONDS, load)


def now(secrets_dir, account_id: int, stock: str = "AAPL") -> dict:
    stock = _stock(stock)
    keys = alpaca_credentials.load_paper(secrets_dir, account_id)

    def load():
        equities, equity_quota = _fetch("/v2/stocks/bars/latest", {"symbols": ",".join((*ETFS, stock)), "feed": "iex"}, keys)
        crypto, crypto_quota = _fetch("/v1beta3/crypto/us/latest/bars", {"symbols": CRYPTO}, keys)
        book = None
        book_note = None
        try:
            books, book_quota = _fetch("/v1beta3/crypto/us/latest/orderbooks", {"symbols": CRYPTO}, keys)
            book = (books.get("orderbooks") or {}).get(CRYPTO)
        except MarketError as error:
            book_note = str(error)
            book_quota = None
        return {"asof": datetime.now(timezone.utc).isoformat(), "stock": stock, "etf_feed": "iex",
                "bars": {**(equities.get("bars") or {}), **(crypto.get("bars") or {})},
                "book": book, "book_note": book_note,
                "rate_limit": {"stocks": equity_quota, "crypto": crypto_quota, "book": book_quota}}

    return _cached(account_id, "now", stock, NOW_SECONDS, load)


def latest_prices(secrets_dir, account_id: int) -> dict[str, float]:
    """One bounded mark set for the paper strategy scoreboard."""
    keys = alpaca_credentials.load_paper(secrets_dir, account_id)

    def load():
        equities, _ = _fetch("/v2/stocks/bars/latest", {"symbols": ",".join((*ETFS, *WILDCARDS)), "feed": "iex"}, keys)
        crypto, _ = _fetch("/v1beta3/crypto/us/latest/bars", {"symbols": CRYPTO}, keys)
        bars = {**(equities.get("bars") or {}), **(crypto.get("bars") or {})}
        return {symbol: bar["c"] for symbol, bar in bars.items()
                if symbol in {*ETFS, *WILDCARDS, CRYPTO} and isinstance(bar, dict) and isinstance(bar.get("c"), (int, float))}

    return _cached(account_id, "prices", "all", NOW_SECONDS, load)
