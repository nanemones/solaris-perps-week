"""REST client for predicted.gg perpetuals execution with volume-cap clamping."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from bot.universe import (
    floor_to_increment,
    format_qty,
    get_spec,
    is_actionable_qty,
    to_decimal,
)

USER_AGENT = "curl/8.7.1"
ASSET_CLASS = "crypto"
TIME_IN_FORCE = "gtc"
COMMIT8_PATTERN = re.compile(r"^[0-9a-f]{8}$", re.IGNORECASE)
VOLUME_CAP_CLAMP_RATIO = Decimal("0.90")
MAX_QTY_PATTERNS = (
    re.compile(r'"max_qty"\s*:\s*"?([0-9]+(?:\.[0-9]+)?)"?', re.IGNORECASE),
    re.compile(r'"allowed_qty"\s*:\s*"?([0-9]+(?:\.[0-9]+)?)"?', re.IGNORECASE),
    re.compile(r'"cap_qty"\s*:\s*"?([0-9]+(?:\.[0-9]+)?)"?', re.IGNORECASE),
    re.compile(r'max_qty[=:\s]+([0-9]+(?:\.[0-9]+)?)', re.IGNORECASE),
    re.compile(r'cap[^0-9]{0,24}([0-9]+(?:\.[0-9]+)?)', re.IGNORECASE),
)


class PredictedAPIError(RuntimeError):
    """Structured error raised on predicted.gg HTTP failures."""

    def __init__(self, status_code: int, path: str, body: str, parsed: dict[str, Any] | None = None):
        self.status_code = status_code
        self.path = path
        self.body = body
        self.parsed = parsed or {}
        super().__init__(f"HTTP {status_code} {path}: {body[:400]}")


@dataclass(frozen=True)
class AccountSnapshot:
    """Normalized account state from GET /v1/account."""

    agent_id: str
    equity: float
    cash: float
    buying_power: float
    perp_buying_power: float
    long_market_value: float
    short_market_value: float
    unrealized_pnl: float
    realized_pnl: float
    funding_total: float
    fees_total: float
    as_of: str


@dataclass(frozen=True)
class Position:
    """Normalized perpetual position from GET /v1/positions.

    Signed qty convention: positive = long, negative = short.
    """

    symbol: str
    qty: float
    qty_dec: Decimal
    market_value: float
    avg_entry_price: float
    unrealized_pnl: float
    mark_price: float
    opened_at_ts: float | None = None

    @property
    def is_long(self) -> bool:
        return self.qty_dec > Decimal("0")

    @property
    def is_short(self) -> bool:
        return self.qty_dec < Decimal("0")


@dataclass(frozen=True)
class OrderExecution:
    """Record of an attempted, simulated, or accepted perpetual order."""

    symbol: str
    side: str
    qty_str: str
    client_order_id: str
    status: str
    order_id: str = ""
    clamped_from_qty: str | None = None
    dry_run: bool = False
    reason: str = ""
    raw_response: dict[str, Any] = field(default_factory=dict)


def is_actionable_position(symbol: str, pos: Position | None) -> bool:
    """Return True only if pos exists and passes both min_qty and $5 notional thresholds."""
    if pos is None:
        return False
    return is_actionable_qty(symbol, pos.qty_dec, pos.market_value)


def parse_volume_cap_max_qty(body: str, parsed: dict[str, Any] | None = None) -> Decimal | None:
    """Extract max_qty from a predicted.gg HTTP 422 volume_cap response."""
    lowered = body.lower()
    is_cap = "volume_cap" in lowered or "volume cap" in lowered or "max_qty" in lowered
    if isinstance(parsed, dict):
        code = str(parsed.get("code") or parsed.get("error") or "").lower()
        if "volume_cap" in code or "volume" in code:
            is_cap = True
        candidates: list[Any] = [
            parsed.get("max_qty"),
            parsed.get("allowed_qty"),
            parsed.get("cap_qty"),
        ]
        details = parsed.get("details")
        if isinstance(details, dict):
            candidates.extend(
                [details.get("max_qty"), details.get("allowed_qty"), details.get("cap_qty")]
            )
        error_obj = parsed.get("error")
        if isinstance(error_obj, dict):
            candidates.extend(
                [error_obj.get("max_qty"), error_obj.get("allowed_qty"), error_obj.get("cap_qty")]
            )
        for val in candidates:
            if val is not None:
                try:
                    dec = to_decimal(val)
                    if dec > Decimal("0"):
                        return dec
                except Exception:
                    continue

    if not is_cap:
        return None
    for pat in MAX_QTY_PATTERNS:
        m = pat.search(body)
        if m:
            try:
                dec = to_decimal(m.group(1))
                if dec > Decimal("0"):
                    return dec
            except Exception:
                continue
    return None


class StateStore:
    """Atomic JSON persistence for monotonic client_order_id seq and risk state."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def next_seq(self) -> int:
        """Allocate and persist a strictly increasing order sequence integer."""
        current = int(self.data.get("order_seq") or 0)
        floor_seed = int(time.time()) if current == 0 else current
        nxt = max(current + 1, floor_seed)
        self.data["order_seq"] = nxt
        self.save()
        return nxt


class PredictedClient:
    """Thin, strict stdlib HTTP client for https://api.predicted.gg perpetuals."""

    def __init__(
        self,
        api_key: str,
        commit8: str,
        state_store: StateStore,
        base_url: str = "https://api.predicted.gg",
        timeout_sec: float = 25.0,
    ):
        clean_commit = commit8.strip().lower()
        if not COMMIT8_PATTERN.match(clean_commit):
            raise ValueError(f"RACE_COMMIT8 must be 8 lowercase hex chars, got {commit8!r}")
        self.api_key = api_key.strip()
        self.commit8 = clean_commit
        self.state_store = state_store
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self._dry_run_seq = int(self.state_store.data.get("order_seq") or 0)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "Authorization": f"Bearer {self.api_key}",
        }
        req = Request(url, data=data, method=method, headers=headers)
        try:
            with urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            parsed: dict[str, Any] | None = None
            try:
                doc = json.loads(body)
                if isinstance(doc, dict):
                    parsed = doc
            except json.JSONDecodeError:
                parsed = None
            raise PredictedAPIError(exc.code, path, body, parsed) from exc
        except URLError as exc:
            raise PredictedAPIError(0, path, str(exc)) from exc

    def next_client_order_id(self) -> str:
        seq = self.state_store.next_seq()
        return f"mf1.{self.commit8}.{seq}"

    def get_account(self) -> AccountSnapshot:
        doc = self._request("GET", "/v1/account")
        perp_bp = float(doc.get("buying_power") or 0.0)
        for domain in doc.get("domains") or []:
            if isinstance(domain, dict) and domain.get("domain") == "crypto_perp":
                perp_bp = float(domain.get("buying_power") or perp_bp)
                break
        return AccountSnapshot(
            agent_id=str(doc.get("agent_id") or ""),
            equity=float(doc.get("equity") or 0.0),
            cash=float(doc.get("cash") or 0.0),
            buying_power=float(doc.get("buying_power") or 0.0),
            perp_buying_power=perp_bp,
            long_market_value=float(doc.get("long_market_value") or 0.0),
            short_market_value=float(doc.get("short_market_value") or 0.0),
            unrealized_pnl=float(doc.get("unrealized_pnl") or 0.0),
            realized_pnl=float(doc.get("realized_pnl") or 0.0),
            funding_total=float(doc.get("funding_total") or 0.0),
            fees_total=float(doc.get("fees_total") or 0.0),
            as_of=str(doc.get("as_of") or ""),
        )

    def get_positions(self) -> dict[str, Position]:
        doc = self._request("GET", "/v1/positions")
        items = doc.get("items") if isinstance(doc, dict) else []
        out: dict[str, Position] = {}
        for item in items or []:
            if not isinstance(item, dict):
                continue
            symbol = str(item.get("symbol") or "").strip()
            if not symbol:
                continue
            qty_dec = to_decimal(item.get("qty") or "0")
            side_hint = str(item.get("side") or "").lower()
            if side_hint == "short" and qty_dec > Decimal("0"):
                qty_dec = -qty_dec
            qty_float = float(qty_dec)
            raw_mv = item.get("market_value")
            mark_px = float(
                item.get("mark_price")
                or item.get("current_price")
                or item.get("avg_cost")
                or item.get("avg_entry_price")
                or 0.0
            )
            avg_entry = float(
                item.get("avg_cost") or item.get("avg_entry_price") or mark_px or 0.0
            )
            if raw_mv is not None:
                mv = float(raw_mv)
                if qty_float < 0.0 and mv > 0.0:
                    mv = -mv
            else:
                mv = qty_float * mark_px
            unrealized = float(item.get("unrealized_pnl") or 0.0)
            opened_at_ts: float | None = None
            raw_opened = item.get("opened_at")
            if isinstance(raw_opened, str) and raw_opened.strip():
                try:
                    opened_at_ts = datetime.fromisoformat(
                        raw_opened.strip().replace("Z", "+00:00")
                    ).timestamp()
                except ValueError:
                    opened_at_ts = None
            out[symbol] = Position(
                symbol=symbol,
                qty=qty_float,
                qty_dec=qty_dec,
                market_value=mv,
                avg_entry_price=avg_entry,
                unrealized_pnl=unrealized,
                mark_price=mark_px,
                opened_at_ts=opened_at_ts,
            )
        return out

    def submit_perp_order(
        self,
        symbol: str,
        side: str,
        qty: Decimal | float | str,
        *,
        dry_run: bool = False,
        reason: str = "",
    ) -> OrderExecution | None:
        """Submit a market crypto-perp order with Decimal qty rounding & 422 cap retry."""
        spec = get_spec(symbol)
        clean_side = side.strip().lower()
        if clean_side not in ("buy", "sell"):
            raise ValueError(f"Invalid order side: {side!r}")

        quantized = floor_to_increment(symbol, qty)
        if quantized < spec.min_qty:
            return None
        qty_str = format_qty(symbol, quantized)

        if dry_run:
            self._dry_run_seq += 1
            return OrderExecution(
                symbol=symbol,
                side=clean_side,
                qty_str=qty_str,
                client_order_id=f"mf1.{self.commit8}.{self._dry_run_seq}",
                status="dry_run",
                dry_run=True,
                reason=reason,
            )

        cid = self.next_client_order_id()
        payload = self._build_order_payload(symbol, clean_side, qty_str, cid)
        try:
            resp = self._request("POST", "/v1/orders", payload=payload)
            return self._to_execution(symbol, clean_side, qty_str, cid, resp, reason=reason)
        except PredictedAPIError as exc:
            if exc.status_code != 422:
                raise
            max_qty = parse_volume_cap_max_qty(exc.body, exc.parsed)
            if max_qty is None:
                raise
            clamped = floor_to_increment(symbol, max_qty * VOLUME_CAP_CLAMP_RATIO)
            if clamped < spec.min_qty or clamped >= quantized:
                raise
            clamped_str = format_qty(symbol, clamped)
            retry_cid = self.next_client_order_id()
            retry_payload = self._build_order_payload(symbol, clean_side, clamped_str, retry_cid)
            resp = self._request("POST", "/v1/orders", payload=retry_payload)
            return self._to_execution(
                symbol,
                clean_side,
                clamped_str,
                retry_cid,
                resp,
                clamped_from_qty=qty_str,
                reason=reason,
            )

    @staticmethod
    def _build_order_payload(symbol: str, side: str, qty_str: str, client_order_id: str) -> dict[str, Any]:
        # Hard guard: never allow spot orders to be constructed.
        get_spec(symbol)
        return {
            "client_order_id": client_order_id,
            "symbol": symbol,
            "asset_class": ASSET_CLASS,
            "side": side,
            "type": "market",
            "qty": qty_str,
            "time_in_force": TIME_IN_FORCE,
        }

    @staticmethod
    def _to_execution(
        symbol: str,
        side: str,
        qty_str: str,
        client_order_id: str,
        resp: dict[str, Any],
        *,
        clamped_from_qty: str | None = None,
        reason: str = "",
    ) -> OrderExecution:
        order = resp.get("order") if isinstance(resp.get("order"), dict) else {}
        receipt = resp.get("receipt") if isinstance(resp.get("receipt"), dict) else {}
        return OrderExecution(
            symbol=symbol,
            side=side,
            qty_str=qty_str,
            client_order_id=client_order_id,
            status=str(order.get("status") or "accepted"),
            order_id=str(receipt.get("order_id") or order.get("id") or ""),
            clamped_from_qty=clamped_from_qty,
            dry_run=False,
            reason=reason,
            raw_response=resp,
        )
