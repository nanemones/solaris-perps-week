"""Real-time Hyperliquid perpetuals market data and feature extraction (stdlib only)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import math
import time
from typing import Any, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from bot.universe import ALL_PERP_SYMBOLS, COIN_TO_SYMBOL, get_spec

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
USER_AGENT = "curl/8.7.1"
HOURS_PER_YEAR = 24.0 * 365.0
BARS_15M_PER_YEAR = 96.0 * 365.0


@dataclass(frozen=True)
class AssetContext:
    """Point-in-time funding, mark/mid/oracle prices, OI, and 24h volume."""

    symbol: str
    coin: str
    mark_px: float
    mid_px: float
    oracle_px: float
    funding_hourly: float
    open_interest: float
    day_ntl_vlm: float


@dataclass(frozen=True)
class Candle:
    """OHLCV candle returned by Hyperliquid candleSnapshot."""

    open_ms: int
    close_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class MarketFeatures:
    """Computed cross-sectional, carry, volatility, and momentum features per perp."""

    symbol: str
    coin: str
    mark_px: float
    mid_px: float
    oracle_px: float
    basis_bps: float
    funding_hourly: float
    funding_ann: float
    open_interest_usd: float
    day_ntl_vlm: float
    ret_1h: float
    ret_4h: float
    ret_12h: float
    ret_24h: float
    vol_1h: float
    vol_24h: float
    rsi_14: float
    ema_fast: float
    ema_slow: float
    ema_trend: float
    z24: float
    rel_strength_vs_btc_4h: float
    rel_strength_vs_btc_12h: float


def compute_log_vol(closes: Sequence[float], periods_per_year: float, floor: float = 0.05) -> float:
    """Compute annualized realized volatility from close-to-close log returns."""
    rets: list[float] = []
    for prev, curr in zip(closes, closes[1:]):
        if prev > 0.0 and curr > 0.0:
            rets.append(math.log(curr / prev))
    if len(rets) < 2:
        return floor
    mean_r = sum(rets) / len(rets)
    var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
    ann_vol = math.sqrt(max(var, 0.0) * periods_per_year)
    return max(floor, ann_vol) if math.isfinite(ann_vol) else floor


def compute_ema(values: Sequence[float], span: int) -> float:
    """Compute exponential moving average over a price series."""
    if not values:
        return 0.0
    alpha = 2.0 / (span + 1.0)
    ema = float(values[0])
    for val in values[1:]:
        ema = alpha * float(val) + (1.0 - alpha) * ema
    return ema


def compute_rsi(closes: Sequence[float], period: int = 14) -> float:
    """Compute Wilder RSI over closes, returning 50.0 when history is insufficient."""
    if len(closes) < period + 1:
        return 50.0
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(d, 0.0) for d in deltas]
    losses = [max(-d, 0.0) for d in deltas]

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for g, l in zip(gains[period:], losses[period:]):
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period

    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 1e-12 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def compute_zscore(current: float, window: Sequence[float]) -> float:
    """Compute price z-score relative to recent rolling closes."""
    if len(window) < 4:
        return 0.0
    mean_v = sum(window) / len(window)
    var = sum((x - mean_v) ** 2 for x in window) / len(window)
    std = math.sqrt(max(var, 0.0))
    if std <= 1e-12:
        return 0.0
    return (current - mean_v) / std


def pct_return(current: float, lookback_series: Sequence[float], steps_back: int) -> float:
    """Compute simple return from lookback_series[-steps_back - 1] to current."""
    if not lookback_series or current <= 0.0:
        return 0.0
    idx = max(0, len(lookback_series) - 1 - steps_back)
    ref = lookback_series[idx]
    if ref <= 0.0:
        return 0.0
    return (current - ref) / ref


def build_features(
    contexts: dict[str, AssetContext],
    candles_1h: dict[str, list[Candle]],
    candles_15m: dict[str, list[Candle]],
) -> dict[str, MarketFeatures]:
    """Assemble full MarketFeatures for all available perpetuals."""
    prelim: dict[str, dict[str, float]] = {}

    for symbol, ctx in contexts.items():
        bars_1h = candles_1h.get(symbol, [])
        bars_15m = candles_15m.get(symbol, [])
        closes_1h = [c.close for c in bars_1h if c.close > 0.0]
        closes_15m = [c.close for c in bars_15m if c.close > 0.0]

        mark = ctx.mark_px if ctx.mark_px > 0.0 else (closes_1h[-1] if closes_1h else 0.0)
        if mark <= 0.0:
            continue

        # Append live mark to 1h closes if not already reflected at tail.
        series_1h = closes_1h if closes_1h else [mark]
        series_15m = closes_15m if closes_15m else [mark]

        ret_1h = pct_return(mark, series_15m, 4) if len(series_15m) >= 5 else pct_return(mark, series_1h, 1)
        ret_4h = pct_return(mark, series_1h, 4)
        ret_12h = pct_return(mark, series_1h, 12)
        ret_24h = pct_return(mark, series_1h, 24)

        vol_1h = compute_log_vol(series_15m[-16:], BARS_15M_PER_YEAR, floor=0.10)
        vol_24h = compute_log_vol(series_1h[-25:], HOURS_PER_YEAR, floor=0.12)

        rsi_14 = compute_rsi(series_1h[-30:], period=14)
        ema_fast = compute_ema(series_1h[-24:], span=6)
        ema_slow = compute_ema(series_1h[-36:], span=18)
        ema_trend = (ema_fast - ema_slow) / ema_slow if ema_slow > 0.0 else 0.0
        z24 = compute_zscore(mark, series_1h[-24:])
        basis_bps = ((mark - ctx.oracle_px) / ctx.oracle_px) * 10_000.0 if ctx.oracle_px > 0.0 else 0.0

        prelim[symbol] = {
            "mark_px": mark,
            "mid_px": ctx.mid_px if ctx.mid_px > 0.0 else mark,
            "oracle_px": ctx.oracle_px if ctx.oracle_px > 0.0 else mark,
            "basis_bps": basis_bps,
            "ret_1h": ret_1h,
            "ret_4h": ret_4h,
            "ret_12h": ret_12h,
            "ret_24h": ret_24h,
            "vol_1h": vol_1h,
            "vol_24h": vol_24h,
            "rsi_14": rsi_14,
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "ema_trend": ema_trend,
            "z24": z24,
        }

    btc_sym = COIN_TO_SYMBOL["BTC"]
    btc_ret_4h = prelim.get(btc_sym, {}).get("ret_4h", 0.0)
    btc_ret_12h = prelim.get(btc_sym, {}).get("ret_12h", 0.0)

    features: dict[str, MarketFeatures] = {}
    for symbol, m in prelim.items():
        ctx = contexts[symbol]
        features[symbol] = MarketFeatures(
            symbol=symbol,
            coin=ctx.coin,
            mark_px=m["mark_px"],
            mid_px=m["mid_px"],
            oracle_px=m["oracle_px"],
            basis_bps=m["basis_bps"],
            funding_hourly=ctx.funding_hourly,
            funding_ann=ctx.funding_hourly * HOURS_PER_YEAR,
            open_interest_usd=ctx.open_interest * m["mark_px"],
            day_ntl_vlm=ctx.day_ntl_vlm,
            ret_1h=m["ret_1h"],
            ret_4h=m["ret_4h"],
            ret_12h=m["ret_12h"],
            ret_24h=m["ret_24h"],
            vol_1h=m["vol_1h"],
            vol_24h=m["vol_24h"],
            rsi_14=m["rsi_14"],
            ema_fast=m["ema_fast"],
            ema_slow=m["ema_slow"],
            ema_trend=m["ema_trend"],
            z24=m["z24"],
            rel_strength_vs_btc_4h=m["ret_4h"] - btc_ret_4h,
            rel_strength_vs_btc_12h=m["ret_12h"] - btc_ret_12h,
        )
    return features


class HyperliquidFeed:
    """Public Hyperliquid info API client (no API key required)."""

    def __init__(
        self,
        info_url: str = HYPERLIQUID_INFO_URL,
        timeout_sec: float = 15.0,
        max_workers: int = 4,
    ):
        self.info_url = info_url
        self.timeout_sec = timeout_sec
        self.max_workers = max_workers

    def _post(self, payload: dict[str, Any], retries: int = 2) -> Any:
        raw_body = json.dumps(payload).encode("utf-8")
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            req = Request(
                self.info_url,
                data=raw_body,
                method="POST",
                headers={
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                    "User-Agent": USER_AGENT,
                },
            )
            try:
                with urlopen(req, timeout=self.timeout_sec) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_exc = exc
                if attempt < retries:
                    time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"Hyperliquid info request failed: {last_exc}") from last_exc

    def fetch_asset_contexts(self, symbols: Sequence[str] = ALL_PERP_SYMBOLS) -> dict[str, AssetContext]:
        """Fetch live funding rates, mark/mid/oracle prices, OI, and 24h volume."""
        wanted_coins = {get_spec(sym).coin: sym for sym in symbols}
        data = self._post({"type": "metaAndAssetCtxs"})
        if not isinstance(data, list) or len(data) < 2:
            raise RuntimeError("Unexpected metaAndAssetCtxs response structure")
        meta, ctxs = data[0], data[1]
        universe = meta.get("universe", []) if isinstance(meta, dict) else []

        out: dict[str, AssetContext] = {}
        for item, ctx in zip(universe, ctxs):
            if not isinstance(item, dict) or not isinstance(ctx, dict):
                continue
            coin = str(item.get("name") or "")
            sym = wanted_coins.get(coin)
            if not sym:
                continue
            mark_px = _safe_float(ctx.get("markPx"))
            mid_px = _safe_float(ctx.get("midPx"), fallback=mark_px)
            oracle_px = _safe_float(ctx.get("oraclePx"), fallback=mark_px)
            out[sym] = AssetContext(
                symbol=sym,
                coin=coin,
                mark_px=mark_px,
                mid_px=mid_px,
                oracle_px=oracle_px,
                funding_hourly=_safe_float(ctx.get("funding")),
                open_interest=_safe_float(ctx.get("openInterest")),
                day_ntl_vlm=_safe_float(ctx.get("dayNtlVlm")),
            )
        return out

    def fetch_candles(self, symbol: str, interval: str, lookback_hours: int) -> list[Candle]:
        """Fetch recent OHLCV candles for a single perpetual contract."""
        spec = get_spec(symbol)
        end_ms = int(time.time() * 1000)
        start_ms = end_ms - int(lookback_hours * 3600 * 1000)
        rows = self._post(
            {
                "type": "candleSnapshot",
                "req": {
                    "coin": spec.coin,
                    "interval": interval,
                    "startTime": start_ms,
                    "endTime": end_ms,
                },
            }
        )
        candles: list[Candle] = []
        if not isinstance(rows, list):
            return candles
        for row in rows:
            if not isinstance(row, dict):
                continue
            candles.append(
                Candle(
                    open_ms=int(row.get("t") or 0),
                    close_ms=int(row.get("T") or 0),
                    open=_safe_float(row.get("o")),
                    high=_safe_float(row.get("h")),
                    low=_safe_float(row.get("l")),
                    close=_safe_float(row.get("c")),
                    volume=_safe_float(row.get("v")),
                )
            )
        candles.sort(key=lambda c: c.open_ms)
        return candles

    def fetch_market_snapshot(self, symbols: Sequence[str] = ALL_PERP_SYMBOLS) -> dict[str, MarketFeatures]:
        """Fetch contexts and 15m/1h candles concurrently and compute MarketFeatures."""
        contexts = self.fetch_asset_contexts(symbols)
        candles_1h: dict[str, list[Candle]] = {}
        candles_15m: dict[str, list[Candle]] = {}

        tasks: list[tuple[str, str, int]] = []
        for sym in contexts:
            tasks.append((sym, "1h", 36))
            tasks.append((sym, "15m", 6))

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            future_map = {
                pool.submit(self.fetch_candles, sym, interval, hours): (sym, interval)
                for sym, interval, hours in tasks
            }
            for fut in as_completed(future_map):
                sym, interval = future_map[fut]
                try:
                    bars = fut.result()
                except Exception:
                    bars = []
                if interval == "1h":
                    candles_1h[sym] = bars
                else:
                    candles_15m[sym] = bars

        return build_features(contexts, candles_1h, candles_15m)


def _safe_float(value: Any, fallback: float = 0.0) -> float:
    if value is None:
        return fallback
    try:
        num = float(value)
        return num if math.isfinite(num) else fallback
    except (TypeError, ValueError):
        return fallback
