"""Fast internal paper venue with explicit, separate simulated accounting.

Bar fills use a simulated spread. Depth fills use the observed bid/ask spread.
Neither is a broker receipt.
"""
from __future__ import annotations

import hashlib
import time
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR, localcontext

from meowdoku import market_data, paper_arena

SPREAD_BPS = Decimal("10")
MARKUP_BPS = Decimal("5")
FEE_BPS = Decimal("5")
DENOM = Decimal("10000")
SATS_PER_UNIT = 100_000_000


def _settle(side, quantity, net, cash, held_qty, held_cost, realized, *, whole_cost=False):
    """Single long-only average-cost calculation for both virtual ledgers."""
    if side == "buy":
        if cash < net:
            raise paper_arena.ArenaError("mock strategy cash exhausted", 403)
        return cash - net, held_qty + quantity, held_cost + net, realized
    if quantity > held_qty:
        raise paper_arena.ArenaError("mock strategy lacks holdings for this sell", 403)
    released_cost = held_cost if quantity == held_qty else held_cost * quantity / held_qty
    if whole_cost:
        # Move the same whole cents from inventory to realized P&L. Closing
        # the position releases the entire remainder, including rounding.
        released_cost = Decimal(round(released_cost))
    return cash + net, held_qty - quantity, held_cost - released_cost, realized + (net - released_cost)


def _depth_terms(side, sats, markup_bp, fee_bp):
    if side not in ("buy", "sell") or type(sats) is not int or sats <= 0:
        raise paper_arena.ArenaError("choose buy or sell and a positive whole quantity of sats")
    if any(type(rate) is not int or not 0 <= rate < DENOM for rate in (markup_bp, fee_bp)):
        raise paper_arena.ArenaError("invalid virtual markup or fee in basis points")


def _depth_receipt(levels, stamp, side, sats, markup_bp, fee_bp):
    """Reconstruct the fill from the consumed levels, including the last partial level."""
    if not isinstance(levels, list) or not levels:
        raise paper_arena.ArenaError("missing fill levels")
    buying = side == "buy"
    with localcontext() as context:
        context.prec = 60
        weighted = Decimal(0)
        total = 0
        prior = None
        for level in levels:
            if not isinstance(level, dict) or set(level) != {"sats", "price"}:
                raise paper_arena.ArenaError("invalid fill level")
            size, value = level["sats"], level["price"]
            if (type(size) is not int or size <= 0 or not isinstance(value, str)
                    or not value.isascii() or not value.replace(".", "", 1).isdigit()):
                raise paper_arena.ArenaError("invalid fill quantity or price")
            price = Decimal(value)
            if price <= 0 or (prior is not None and (price <= prior if buying else price >= prior)):
                raise paper_arena.ArenaError("invalid fill price or depth ordering")
            total += size
            weighted += size * price
            prior = price
        if total != sats:
            raise paper_arena.ArenaError("fill levels do not cover the requested quantity")
        # Apply markup to the book VWAP and fee to the marked notional.
        # Round the cumulative amounts, never each slice. The components
        # then reconcile exactly with a single conservative cash rounding.
        sign = 1 if buying else -1
        rounding = ROUND_CEILING if buying else ROUND_FLOOR
        gross = weighted * 100 / SATS_PER_UNIT
        multiplier = 1 + sign * Decimal(markup_bp) / DENOM
        marked = gross * multiplier
        net = marked * (1 + sign * Decimal(fee_bp) / DENOM)
        gross_cents, marked_cents, cash_cents = (
            int(value.to_integral_value(rounding=rounding)) for value in (gross, marked, net))
        if cash_cents <= 0:
            raise paper_arena.ArenaError("virtual proceeds are less than one cent")
        return {"sats": sats, "side": side, "gross_cents": gross_cents,
                "markup_bp": markup_bp, "fee_bp": fee_bp,
                "markup_cents": sign * (marked_cents - gross_cents),
                "fee_cents": sign * (cash_cents - marked_cents), "cash_cents": cash_cents,
                "levels": levels, "book_time": stamp,
                "execution_price": format(weighted * multiplier / sats, "f")}


def depth_quote(book, side, sats, markup_bp, fee_bp):
    """Quote a complete virtual fill from a UTC depth snapshot. Live age checks belong to the feed."""
    _depth_terms(side, sats, markup_bp, fee_bp)
    try:
        book = market_data.validate_book(book)
    except market_data.MarketError as exc:
        raise paper_arena.ArenaError(str(exc), 503) from None
    remaining = sats
    levels = []
    for level in book["a" if side == "buy" else "b"]:
        available = int(Decimal(str(level["s"])) * SATS_PER_UNIT)
        if not available:
            continue
        take = min(available, remaining)
        levels.append({"sats": take, "price": format(Decimal(str(level["p"])), "f")})
        remaining -= take
        if not remaining:
            return _depth_receipt(levels, book["t"], side, sats, markup_bp, fee_bp)
    raise paper_arena.ArenaError("insufficient visible depth for the full virtual fill", 409)


def settle_depth(quote, cash_cents, held_sats, cost_cents, realized_cents):
    """Apply a server-owned fill to one virtual position. All persisted amounts are integers."""
    account = (cash_cents, held_sats, cost_cents, realized_cents)
    if (any(type(value) is not int for value in account) or min(account[:3]) < 0
            or (not held_sats and cost_cents)):
        raise paper_arena.ArenaError("invalid virtual position")
    if not isinstance(quote, dict):
        raise paper_arena.ArenaError("missing depth quote")
    terms = tuple(quote.get(key) for key in ("side", "sats", "markup_bp", "fee_bp"))
    _depth_terms(*terms)
    try:
        market_data.book_timestamp(quote.get("book_time"))
    except market_data.MarketError as exc:
        raise paper_arena.ArenaError(str(exc)) from None
    verified = _depth_receipt(quote.get("levels"), quote["book_time"], *terms)
    if any(type(quote.get(k)) is not type(v) or quote[k] != v for k, v in verified.items()):
        raise paper_arena.ArenaError("depth quote does not reconcile with its fill levels")
    with localcontext() as context:
        context.prec = 60
        balances = _settle(verified["side"], Decimal(verified["sats"]), Decimal(verified["cash_cents"]),
                           *map(Decimal, account), whole_cost=True)
    return dict(zip(("cash_cents", "held_sats", "cost_cents", "realized_cents"), map(int, balances)))


def prepare(db):
    db.execute("CREATE TABLE IF NOT EXISTS paper_mock_accounts ("
               "strategy_id TEXT PRIMARY KEY, cash TEXT NOT NULL, realized_pnl TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS paper_mock_holdings ("
               "strategy_id TEXT NOT NULL, symbol TEXT NOT NULL, quantity TEXT NOT NULL, cost TEXT NOT NULL, "
               "PRIMARY KEY(strategy_id,symbol))")
    db.execute("CREATE TABLE IF NOT EXISTS paper_mock_orders ("
               "id TEXT PRIMARY KEY, owner_id INTEGER NOT NULL, strategy_id TEXT NOT NULL, "
               "request_id TEXT NOT NULL, digest TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL, "
               "amount TEXT NOT NULL, quantity TEXT NOT NULL, execution_price TEXT NOT NULL, "
               "fee TEXT NOT NULL, cash_after TEXT NOT NULL, created REAL NOT NULL, "
               "UNIQUE(owner_id,request_id))")


def _digest(body):
    return paper_arena._digest(body)


def _public(row):
    return {key: row[key] for key in ("id", "strategy_id", "symbol", "side", "amount", "quantity",
                                     "execution_price", "fee", "cash_after", "created")}


def replay(db, owner, body):
    prepare(db)
    if not isinstance(body, dict) or not isinstance(body.get("request_id"), str):
        return None
    row = db.execute("SELECT * FROM paper_mock_orders WHERE owner_id=? AND request_id=?",
                     (owner, body["request_id"])).fetchone()
    if row is None:
        return None
    if row["digest"] != _digest(body):
        raise paper_arena.ArenaError("request_id was already used for a different mock order", 409)
    return dict(_public(row), replayed=True, venue="internal_mock")


def place(db, owner: int, body: dict, mark) -> dict:
    prepare(db)
    if not isinstance(body, dict) or set(body) != {"request_id", "strategy_id", "symbol", "side", "amount"}:
        raise paper_arena.ArenaError("provide request_id, strategy_id, symbol, side and amount")
    request_id = paper_arena._request_id(body["request_id"])
    strategy = paper_arena._strategy(db, owner, body["strategy_id"])
    symbol, side = body["symbol"], body["side"]
    if symbol not in paper_arena.SYMBOLS or side not in ("buy", "sell"):
        raise paper_arena.ArenaError("unsupported mock order symbol or side")
    amount = paper_arena._amount(body["amount"])
    max_order, initial_cash = paper_arena.RISK[strategy["risk"]]
    if amount > max_order:
        raise paper_arena.ArenaError("mock order exceeds strategy risk limit", 403)
    try:
        mark = Decimal(str(mark))
    except (InvalidOperation, TypeError):
        raise paper_arena.ArenaError("market mark unavailable", 503) from None
    if not mark.is_finite() or mark <= 0:
        raise paper_arena.ArenaError("market mark unavailable", 503)
    digest = _digest(body)
    db.execute("BEGIN IMMEDIATE")
    try:
        old = replay(db, owner, body)
        if old is not None:
            db.execute("COMMIT")
            return old
        account = db.execute("SELECT cash,realized_pnl FROM paper_mock_accounts WHERE strategy_id=?",
                             (strategy["id"],)).fetchone()
        cash = Decimal(account["cash"]) if account else initial_cash
        realized = Decimal(account["realized_pnl"]) if account else Decimal(0)
        holding = db.execute("SELECT quantity,cost FROM paper_mock_holdings WHERE strategy_id=? AND symbol=?",
                             (strategy["id"], symbol)).fetchone()
        held_qty = Decimal(holding["quantity"]) if holding else Decimal(0)
        held_cost = Decimal(holding["cost"]) if holding else Decimal(0)
        direction = Decimal(1) if side == "buy" else Decimal(-1)
        execution = mark * (1 + direction * (SPREAD_BPS + MARKUP_BPS) / DENOM)
        quantity = amount / execution
        fee = amount * FEE_BPS / DENOM
        cash, held_qty, held_cost, realized = _settle(
            side, quantity, amount + direction * fee, cash, held_qty, held_cost, realized)
        db.execute("INSERT INTO paper_mock_accounts VALUES(?,?,?) ON CONFLICT(strategy_id) DO UPDATE "
                   "SET cash=excluded.cash,realized_pnl=excluded.realized_pnl",
                   (strategy["id"], str(cash), str(realized)))
        db.execute("INSERT INTO paper_mock_holdings VALUES(?,?,?,?) ON CONFLICT(strategy_id,symbol) DO UPDATE "
                   "SET quantity=excluded.quantity,cost=excluded.cost",
                   (strategy["id"], symbol, str(held_qty), str(held_cost)))
        identity = hashlib.sha256(f"mock:{owner}:{request_id}".encode()).hexdigest()[:32]
        db.execute("INSERT INTO paper_mock_orders VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (identity, owner, strategy["id"], request_id, digest, symbol, side, str(amount),
                    str(quantity), str(execution), str(fee), str(cash), time.time()))
        row = db.execute("SELECT * FROM paper_mock_orders WHERE id=?", (identity,)).fetchone()
        db.execute("COMMIT")
        return dict(_public(row), replayed=False, venue="internal_mock",
                    assumptions={"spread_bps": str(SPREAD_BPS), "markup_bps": str(MARKUP_BPS),
                                 "fee_bps": str(FEE_BPS), "mark": str(mark)})
    except Exception:
        db.execute("ROLLBACK")
        raise


def ledger(db, owner: int, strategy_id: str) -> dict:
    strategy = paper_arena._strategy(db, owner, strategy_id)
    prepare(db)
    row = db.execute("SELECT cash,realized_pnl FROM paper_mock_accounts WHERE strategy_id=?",
                     (strategy_id,)).fetchone()
    holdings = db.execute("SELECT symbol,quantity,cost FROM paper_mock_holdings WHERE strategy_id=? "
                          "AND quantity!='0' ORDER BY symbol", (strategy_id,)).fetchall()
    return {"strategy_id": strategy_id, "venue": "internal_mock",
            "cash_usd": row["cash"] if row else str(paper_arena.RISK[strategy["risk"]][1]),
            "realized_pnl_usd": row["realized_pnl"] if row else "0",
            "holdings": [dict(item) for item in holdings]}


def orders(db, owner: int) -> dict:
    prepare(db)
    rows = db.execute("SELECT * FROM paper_mock_orders WHERE owner_id=? ORDER BY created DESC LIMIT 500", (owner,))
    return {"orders": [_public(row) for row in rows], "venue": "internal_mock"}
