"""Read-only Alpaca request shapes and cache boundaries."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from meowdoku import alpaca_credentials, market_data  # noqa: E402


class PublicBookTest(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.book = {"a": [{"p": 11, "s": 1}, {"p": 12, "s": .5}],
                     "b": [{"p": 10, "s": .75}, {"p": 9, "s": 1}], "t": self.now.isoformat()}
        self.response = {"orderbooks": {"BTC/USD": self.book}}
        key = (None, "public-book", "BTC/USD")
        market_data._cache.pop(key, None)
        self.addCleanup(market_data._cache.pop, key, None)

    def test_anonymous_get_is_bounded_and_callers_do_not_share_mutable_depth(self):
        def read(request, timeout):
            self.assertEqual(request.get_method(), "GET")
            self.assertEqual(request.full_url,
                             "https://data.alpaca.markets/v1beta3/crypto/us/latest/orderbooks?symbols=BTC%2FUSD")
            self.assertEqual(request.header_items(), [("Accept", "application/json")])
            self.assertEqual(timeout, 4)
            raw = io.BytesIO(json.dumps(self.response).encode())
            raw.headers = {}
            return raw

        with patch.object(market_data.urllib.request, "urlopen", side_effect=read) as opened, \
                patch.object(market_data.time, "monotonic", return_value=10.) as monotonic:
            first = market_data.public_btc_book()
            self.assertEqual(first, self.book)
            first["b"][0]["s"] = 0
            monotonic.return_value = 11.9
            self.assertEqual(market_data.public_btc_book(), self.book)
            self.assertEqual(opened.call_count, 1)
            monotonic.return_value = 12.
            self.assertEqual(market_data.public_btc_book(), self.book)
            self.assertEqual(opened.call_count, 2)

    def test_bad_shapes_sizes_prices_order_and_time_fail_closed(self):
        for key, invalid in (
            ("t", [None, "unknown", self.now.replace(tzinfo=None).isoformat(),
                   self.now.astimezone(timezone(timedelta(hours=1))).isoformat(),
                   (self.now - timedelta(seconds=31)).isoformat(), (self.now + timedelta(seconds=10)).isoformat()]),
            ("a", [None, [], {}, [None], [{}], self.book["a"][::-1], self.book["a"] * 2,
                   [{"p": 10, "s": 1}], [{"p": 9, "s": 1}]]),
            ("b", [[], self.book["b"][::-1], [{"p": 10, "s": 1}] * 2]),
        ):
            for value in invalid:
                with self.subTest(key=key, value=value), self.assertRaises(market_data.MarketError):
                    market_data._btc_levels({"orderbooks": {"BTC/USD": {**self.book, key: value}}})
        for field in ("p", "s"):
            for value in (True, 0, -.1, "2", float("nan"), float("inf"), 10**500):
                book = {**self.book, "a": [{**self.book["a"][0], field: value}]}
                with self.subTest(field=field, value=value), self.assertRaises(market_data.MarketError):
                    market_data._btc_levels({"orderbooks": {"BTC/USD": book}})
        for invalid in ({}, {"orderbooks": None}, {"orderbooks": {"ETH/USD": self.book}}):
            with self.assertRaises(market_data.MarketError):
                market_data._btc_levels(invalid)

    def test_book_can_age_out_during_two_second_cache_window(self):
        with patch.object(market_data, "_fetch", return_value=(self.response, {})) as fetch, \
                patch.object(market_data, "datetime", wraps=datetime) as clock:
            clock.now.return_value = self.now + timedelta(seconds=30)
            self.assertEqual(market_data.public_btc_book(), self.book)
            clock.now.return_value += timedelta(microseconds=1)
            with self.assertRaises(market_data.MarketError):
                market_data.public_btc_book()
            self.assertEqual(fetch.call_count, 1)


class MarketDataTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.secrets = Path(self.temp.name)
        alpaca_credentials.save_paper(self.secrets, 1, "paper-key-123", "paper-secret-123")
        market_data.invalidate(1)

    def test_history_uses_selected_stock_and_account_cache(self):
        calls = []

        def fetch(path, params, keys):
            calls.append((path, params, keys))
            symbol = "BTC/USD" if "crypto" in path else "SPY"
            return {"bars": {symbol: [{"t": "2026-01-01T00:00:00Z", "c": 1}]}}, {"remaining": "199"}

        with patch.object(market_data, "_fetch", side_effect=fetch):
            one = market_data.history(self.secrets, 1, "MSFT")
            self.assertEqual(one, market_data.history(self.secrets, 1, "MSFT"))
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][1]["feed"], "iex")
            self.assertEqual(calls[0][1]["symbols"], "SPY,QQQ,IWM,MSFT")
            self.assertEqual(calls[1][1]["symbols"], "BTC/USD")
            self.assertEqual(one["bars"]["BTC/USD"][0]["c"], 1)
            with self.assertRaises(market_data.MarketError):
                market_data.history(self.secrets, 1, "../OTHER")
            market_data.invalidate(1)
            market_data.history(self.secrets, 1, "MSFT")
            self.assertEqual(len(calls), 4)

    def test_latest_book_failure_keeps_bars(self):
        def fetch(path, params, keys):
            if "orderbooks" in path:
                raise market_data.MarketError("book unavailable")
            symbol = "BTC/USD" if "crypto" in path else "SPY"
            return {"bars": {symbol: {"t": "2026-01-01T00:00:00Z", "c": 1}}}, {}

        with patch.object(market_data, "_fetch", side_effect=fetch):
            result = market_data.now(self.secrets, 1)
        self.assertIsNone(result["book"])
        self.assertEqual(result["book_note"], "book unavailable")
        self.assertIn("BTC/USD", result["bars"])

    def test_latest_prices_share_one_cached_mark_set(self):
        calls = []

        def fetch(path, params, keys):
            calls.append((path, params["symbols"]))
            symbols = params["symbols"].split(",")
            return {"bars": {symbol: {"c": 100} for symbol in symbols}}, {}

        with patch.object(market_data, "_fetch", side_effect=fetch):
            first = market_data.latest_prices(self.secrets, 1)
            self.assertEqual(first, market_data.latest_prices(self.secrets, 1))
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1], "SPY,QQQ,IWM,AAPL,MSFT,NVDA,TSLA")
        self.assertEqual(first["BTC/USD"], 100)

    def test_history_collects_later_symbol_and_crypto_pages(self):
        calls = []

        def fetch(path, params, keys):
            calls.append((path, params.get("page_token")))
            if "stocks" in path:
                if not params.get("page_token"):
                    return {"bars": {"AAPL": [{"c": 1}]}, "next_page_token": "next-stock"}, {}
                return {"bars": {"SPY": [{"c": 2}], "QQQ": [{"c": 3}]}}, {}
            if not params.get("page_token"):
                return {"bars": {"BTC/USD": [{"c": 4}]}, "next_page_token": "next-crypto"}, {}
            return {"bars": {"BTC/USD": [{"c": 5}]}}, {}

        with patch.object(market_data, "_fetch", side_effect=fetch):
            result = market_data.history(self.secrets, 1)
        self.assertEqual([bar["c"] for bar in result["bars"]["BTC/USD"]], [4, 5])
        self.assertEqual(result["bars"]["SPY"][0]["c"], 2)
        self.assertEqual(result["bars"]["QQQ"][0]["c"], 3)
        self.assertEqual(calls, [("/v2/stocks/bars", None), ("/v2/stocks/bars", "next-stock"),
                                 ("/v1beta3/crypto/us/bars", None), ("/v1beta3/crypto/us/bars", "next-crypto")])


if __name__ == "__main__":
    unittest.main()
