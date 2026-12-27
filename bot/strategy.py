"""MPPM(gamma=10)-optimized beta-neutral funding-carry & relative-value pairs engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
import math
from statistics import median
import time
from typing import Any

from bot.hyperliquid_feed import MarketFeatures
from bot.predicted_client import Position, is_actionable_position
from bot.universe import floor_to_increment, get_spec


@dataclass(frozen=True)
class StrategyConfig:
    """Risk, portfolio construction, and turnover parameters tuned for MPPM(gamma=10)."""

    legs_per_side: int = 2
    max_leg_weight: float = 0.15
    max_gross_exposure: float = 0.55
    min_rebalance_usd: float = 1200.0
    min_rebalance_equity_frac: float = 0.03
    max_order_equity_frac: float = 0.22
    leg_stop_loss_pct: float = 0.012
    daily_drawdown_brake_pct: float = 0.0065
    daily_drawdown_flatten_pct: float = 0.014
    peak_drawdown_flatten_pct: float = 0.025
    leg_cooldown_sec: int = 7200
    vol_floor: float = 0.20
    # Incumbent holding hysteresis (prevents fee-bleeding churn on marginal rank flips)
    holding_hysteresis_alpha: float = 0.12
    # Dynamic vol-regime throttle for MPPM(gamma=10) variance protection
    vol_throttle_ref: float = 0.75
    vol_throttle_min_scale: float = 0.50
    # Composite factor weights
    w_carry: float = 0.52
    w_rs: float = 0.30
    w_mean_rev: float = 0.12
    w_ema: float = 0.06
    # Parabolic / extreme guard thresholds
    parabolic_z: float = 2.2
    parabolic_rsi_hi: float = 78.0
    parabolic_rsi_lo: float = 22.0
    mean_rev_z_trigger: float = 2.0


@dataclass(frozen=True)
class SignalBreakdown:
    """Per-symbol cross-sectional factor diagnostics."""

    symbol: str
    carry_score: float
    rs_score: float
    mean_rev_score: float
    ema_score: float
    alpha_raw: float
    alpha_centered: float
    vol_24h: float
    funding_ann: float
    z24: float
    rsi_14: float


@dataclass(frozen=True)
class OrderIntent:
    """Actionable perpetual order decision emitted by the strategy."""

    symbol: str
    side: str  # "buy" or "sell"
    qty: Decimal
    est_notional_usd: float
    target_usd: float
    current_usd: float
    priority: int  # 0 = stop/emergency close, 1 = normal close/reduce, 2 = open/add
    reason: str


@dataclass(frozen=True)
class StrategyDecision:
    """Complete output of a strategy evaluation cycle."""

    risk_mode: str  # "normal", "drawdown_brake", "emergency_flatten"
    daily_drawdown: float
    peak_drawdown: float
    gross_target: float
    net_target: float
    signals: dict[str, SignalBreakdown]
    target_weights: dict[str, float]
    stopped_symbols: list[str]
    intents: list[OrderIntent]
    notes: list[str] = field(default_factory=list)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _zscore_map(values: dict[str, float], min_std: float) -> dict[str, float]:
    if not values:
        return {}
    mean_v = sum(values.values()) / len(values)
    var = sum((v - mean_v) ** 2 for v in values.values()) / len(values)
    std = max(math.sqrt(max(var, 0.0)), min_std)
    return {k: (v - mean_v) / std for k, v in values.items()}


def compute_signals(
    features: dict[str, MarketFeatures],
    config: StrategyConfig = StrategyConfig(),
) -> dict[str, SignalBreakdown]:
    """Score all perpetuals cross-sectionally on carry, relative strength, and extremes."""
    if not features:
        return {}

    symbols = sorted(features.keys())
    carry_raw = {sym: -features[sym].funding_ann for sym in symbols}
    carry_z = _zscore_map(carry_raw, min_std=0.04)

    med_4h = median([features[sym].ret_4h for sym in symbols])
    med_12h = median([features[sym].ret_12h for sym in symbols])

    rs_raw: dict[str, float] = {}
    ema_raw: dict[str, float] = {}
    mr_map: dict[str, float] = {}

    for sym in symbols:
        f = features[sym]
        daily_vol = max(f.vol_24h / math.sqrt(365.0), 0.008)

        # Volatility-adjusted relative return vs basket median.
        rel_blend = 0.45 * (f.ret_4h - med_4h) + 0.55 * (f.ret_12h - med_12h)
        rs_val = rel_blend / daily_vol

        # Prevent chasing parabolic blow-offs or capitulation waterfalls.
        if f.z24 > config.parabolic_z or f.rsi_14 > config.parabolic_rsi_hi:
            rs_val = min(rs_val, 0.0)
        elif f.z24 < -config.parabolic_z or f.rsi_14 < config.parabolic_rsi_lo:
            rs_val = max(rs_val, 0.0)
        rs_raw[sym] = _clamp(rs_val, -2.0, 2.0)

        # Gentle counter-extreme mean-reversion overlay when |z24| > 2.0.
        if abs(f.z24) > config.mean_rev_z_trigger:
            excess = min(1.5, abs(f.z24) - config.mean_rev_z_trigger)
            mr_map[sym] = -math.copysign(excess, f.z24)
        else:
            mr_map[sym] = 0.0

        # Mild EMA trend confirmation, muted at extremes.
        if abs(f.z24) > config.mean_rev_z_trigger:
            ema_raw[sym] = 0.0
        else:
            ema_raw[sym] = _clamp(f.ema_trend / daily_vol, -1.5, 1.5)

    rs_z = _zscore_map(rs_raw, min_std=0.35)
    ema_z = _zscore_map(ema_raw, min_std=0.35)

    alpha_raw_map: dict[str, float] = {}
    carry_score_map: dict[str, float] = {}
    for sym in symbols:
        # Blend cross-sectional carry z-score with economic annualized carry magnitude.
        econ_carry = _clamp(carry_raw[sym] / 0.10, -2.0, 2.0)
        c_score = _clamp(0.65 * carry_z[sym] + 0.35 * econ_carry, -2.5, 2.5)
        carry_score_map[sym] = c_score

        alpha_raw_map[sym] = (
            config.w_carry * c_score
            + config.w_rs * _clamp(rs_z[sym], -2.0, 2.0)
            + config.w_mean_rev * mr_map[sym]
            + config.w_ema * _clamp(ema_z[sym], -1.5, 1.5)
        )

    mean_alpha = sum(alpha_raw_map.values()) / len(alpha_raw_map)
    out: dict[str, SignalBreakdown] = {}
    for sym in symbols:
        f = features[sym]
        out[sym] = SignalBreakdown(
            symbol=sym,
            carry_score=carry_score_map[sym],
            rs_score=_clamp(rs_z[sym], -2.0, 2.0),
            mean_rev_score=mr_map[sym],
            ema_score=_clamp(ema_z[sym], -1.5, 1.5),
            alpha_raw=alpha_raw_map[sym],
            alpha_centered=alpha_raw_map[sym] - mean_alpha,
            vol_24h=f.vol_24h,
            funding_ann=f.funding_ann,
            z24=f.z24,
            rsi_14=f.rsi_14,
        )
    return out


def _allocate_capped_side(
    raw_scores: dict[str, float],
    target_total: float,
    max_leg: float,
) -> dict[str, float]:
    """Allocate non-negative weights summing up to target_total with per-leg cap."""
    if not raw_scores or target_total <= 0.0:
        return {}
    remaining = dict(raw_scores)
    allocated: dict[str, float] = {}
    budget = target_total

    while remaining and budget > 1e-9:
        total_score = sum(remaining.values())
        if total_score <= 0.0:
            break
        capped_any = False
        for sym, sc in list(remaining.items()):
            proposed = budget * (sc / total_score)
            if proposed >= max_leg - 1e-12:
                allocated[sym] = max_leg
                budget -= max_leg
                del remaining[sym]
                capped_any = True
        if not capped_any:
            for sym, sc in remaining.items():
                allocated[sym] = budget * (sc / total_score)
            budget = 0.0
            break
    return allocated


def build_dollar_neutral_weights(
    signals: dict[str, SignalBreakdown],
    config: StrategyConfig = StrategyConfig(),
    gross_scale: float = 1.0,
    blocked_symbols: set[str] | None = None,
    incumbent_sides: dict[str, int] | None = None,
) -> dict[str, float]:
    """Construct inverse-vol-weighted, capped, dollar-neutral long/short weights.

    incumbent_sides maps symbol -> +1 (existing long) or -1 (existing short) so
    existing legs receive a small hysteresis bonus and avoid fee-bleeding churn.
    """
    blocked = blocked_symbols or set()
    incumbents = incumbent_sides or {}
    weights: dict[str, float] = {sym: 0.0 for sym in signals}
    if gross_scale <= 0.0 or len(signals) < 2:
        return weights

    eligible = [s for sym, s in signals.items() if sym not in blocked]
    if len(eligible) < 2:
        return weights

    def long_rank_key(s: SignalBreakdown) -> float:
        bonus = config.holding_hysteresis_alpha if incumbents.get(s.symbol, 0) > 0 else 0.0
        return s.alpha_centered + bonus

    def short_rank_key(s: SignalBreakdown) -> float:
        bonus = config.holding_hysteresis_alpha if incumbents.get(s.symbol, 0) < 0 else 0.0
        return s.alpha_centered - bonus

    long_cands = sorted(
        [s for s in eligible if long_rank_key(s) > 0.0 and s.alpha_centered > -config.holding_hysteresis_alpha * 0.5],
        key=long_rank_key,
        reverse=True,
    )
    short_cands = sorted(
        [s for s in eligible if short_rank_key(s) < 0.0 and s.alpha_centered < config.holding_hysteresis_alpha * 0.5],
        key=short_rank_key,
    )

    if not long_cands or not short_cands:
        return weights

    k = min(config.legs_per_side, len(long_cands), len(short_cands))
    longs = long_cands[:k]
    shorts = short_cands[:k]

    # Ensure disjoint long and short sets even under hysteresis.
    long_syms = {s.symbol for s in longs}
    shorts = [s for s in shorts if s.symbol not in long_syms]
    k = min(len(longs), len(shorts))
    if k == 0:
        return weights
    longs = longs[:k]
    shorts = shorts[:k]

    target_gross = config.max_gross_exposure * _clamp(gross_scale, 0.0, 1.0)
    half_gross = min(target_gross / 2.0, k * config.max_leg_weight)

    long_raw = {
        s.symbol: max(s.alpha_centered, 0.05) / max(s.vol_24h, config.vol_floor)
        for s in longs
    }
    short_raw = {
        s.symbol: max(abs(s.alpha_centered), 0.05) / max(s.vol_24h, config.vol_floor)
        for s in shorts
    }

    long_alloc = _allocate_capped_side(long_raw, half_gross, config.max_leg_weight)
    short_alloc = _allocate_capped_side(short_raw, half_gross, config.max_leg_weight)

    long_sum = sum(long_alloc.values())
    short_sum = sum(short_alloc.values())
    matched = min(long_sum, short_sum)
    if matched <= 1e-6:
        return weights

    long_mult = matched / long_sum if long_sum > 0.0 else 0.0
    short_mult = matched / short_sum if short_sum > 0.0 else 0.0

    for sym, w in long_alloc.items():
        weights[sym] = w * long_mult
    for sym, w in short_alloc.items():
        weights[sym] = -w * short_mult

    return weights


def position_return_pct(pos: Position, mark_px: float) -> float:
    """Compute signed return fraction of an open long or short perpetual position."""
    if pos.avg_entry_price > 0.0 and mark_px > 0.0:
        if pos.is_long:
            return (mark_px - pos.avg_entry_price) / pos.avg_entry_price
        if pos.is_short:
            return (pos.avg_entry_price - mark_px) / pos.avg_entry_price
    notional = abs(pos.market_value)
    if notional > 0.0:
        return pos.unrealized_pnl / notional
    return 0.0


def evaluate_portfolio(
    equity: float,
    features: dict[str, MarketFeatures],
    positions: dict[str, Position],
    risk_state: dict[str, Any],
    config: StrategyConfig = StrategyConfig(),
    now_ts: float | None = None,
) -> StrategyDecision:
    """Run full signal generation, risk braking, stop checks, and order intent planning."""
    if equity <= 0.0 or not math.isfinite(equity):
        raise ValueError(f"Invalid account equity: {equity}")

    now = time.time() if now_ts is None else float(now_ts)
    utc_day = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d")
    notes: list[str] = []

    # Maintain UTC-daily baseline and high-water mark inside risk_state.
    if risk_state.get("utc_day") != utc_day or not risk_state.get("daily_start_equity"):
        risk_state["utc_day"] = utc_day
        risk_state["daily_start_equity"] = equity
        if risk_state.get("emergency_halt_day") != utc_day:
            risk_state["emergency_halt_day"] = ""
    daily_start = float(risk_state["daily_start_equity"])
    peak_equity = max(float(risk_state.get("peak_equity") or equity), equity)
    risk_state["peak_equity"] = peak_equity

    daily_dd = (equity - daily_start) / daily_start if daily_start > 0.0 else 0.0
    peak_dd = (equity - peak_equity) / peak_equity if peak_equity > 0.0 else 0.0

    # Expire old per-leg cooldowns.
    cooldowns: dict[str, float] = {
        sym: float(exp)
        for sym, exp in (risk_state.get("cooldowns") or {}).items()
        if float(exp) > now
    }

    # Check per-leg hard stops on actionable open positions.
    stopped_symbols: list[str] = []
    for sym, pos in positions.items():
        if not is_actionable_position(sym, pos):
            continue
        mark = features[sym].mark_px if sym in features else pos.mark_price
        leg_ret = position_return_pct(pos, mark)
        if leg_ret <= -config.leg_stop_loss_pct:
            stopped_symbols.append(sym)
            cooldowns[sym] = now + config.leg_cooldown_sec
            notes.append(f"leg_stop:{sym}:{leg_ret:.4f}")

    risk_state["cooldowns"] = cooldowns

    # Portfolio-level drawdown brakes.
    emergency_triggered = (
        daily_dd <= -config.daily_drawdown_flatten_pct
        or peak_dd <= -config.peak_drawdown_flatten_pct
        or risk_state.get("emergency_halt_day") == utc_day
    )
    if emergency_triggered:
        risk_mode = "emergency_flatten"
        risk_state["emergency_halt_day"] = utc_day
        gross_scale = 0.0
        notes.append(f"emergency_flatten:daily_dd={daily_dd:.4f},peak_dd={peak_dd:.4f}")
    elif daily_dd <= -config.daily_drawdown_brake_pct:
        risk_mode = "drawdown_brake"
        gross_scale = 0.5
        notes.append(f"drawdown_brake:daily_dd={daily_dd:.4f}")
    else:
        risk_mode = "normal"
        gross_scale = 1.0

    # Dynamic volatility-regime throttle protects MPPM(gamma=10) during vol spikes.
    if features and gross_scale > 0.0:
        basket_med_vol = median([f.vol_24h for f in features.values()])
        if basket_med_vol > config.vol_throttle_ref:
            vol_scale = _clamp(
                config.vol_throttle_ref / basket_med_vol,
                config.vol_throttle_min_scale,
                1.0,
            )
            gross_scale *= vol_scale
            notes.append(f"vol_throttle:med_vol={basket_med_vol:.2f},scale={vol_scale:.2f}")

    incumbent_sides: dict[str, int] = {}
    for sym, pos in positions.items():
        if is_actionable_position(sym, pos):
            incumbent_sides[sym] = 1 if pos.is_long else -1

    signals = compute_signals(features, config=config)
    blocked = set(cooldowns.keys()) | set(stopped_symbols)
    target_weights = build_dollar_neutral_weights(
        signals,
        config=config,
        gross_scale=gross_scale,
        blocked_symbols=blocked,
        incumbent_sides=incumbent_sides,
    )

    # Ensure every open position symbol appears in target_weights (default 0.0).
    for sym in positions:
        if sym not in target_weights:
            target_weights[sym] = 0.0

    deadband_usd = max(config.min_rebalance_usd, config.min_rebalance_equity_frac * equity)
    max_order_usd = config.max_order_equity_frac * equity
    intents: list[OrderIntent] = []

    for sym in sorted(target_weights.keys()):
        try:
            spec = get_spec(sym)
        except ValueError:
            continue

        pos = positions.get(sym)
        actionable = is_actionable_position(sym, pos)
        mark_px = features[sym].mark_px if sym in features else (pos.mark_price if pos else 0.0)
        if mark_px <= 0.0:
            continue

        current_usd = pos.market_value if (actionable and pos is not None) else 0.0
        target_usd = target_weights[sym] * equity

        # Full flatten case: exact close of actionable positions; ignore dust to prevent deadlocks.
        if abs(target_usd) < 1e-6:
            if not actionable or pos is None:
                continue
            close_qty = floor_to_increment(sym, abs(pos.qty_dec))
            if close_qty < spec.min_qty:
                continue
            close_side = "sell" if pos.is_long else "buy"
            is_stop = sym in stopped_symbols or risk_mode == "emergency_flatten"
            intents.append(
                OrderIntent(
                    symbol=sym,
                    side=close_side,
                    qty=close_qty,
                    est_notional_usd=float(close_qty) * mark_px,
                    target_usd=0.0,
                    current_usd=current_usd,
                    priority=0 if is_stop else 1,
                    reason=(
                        "emergency_flatten"
                        if risk_mode == "emergency_flatten"
                        else ("leg_stop_loss" if sym in stopped_symbols else "rotate_exit")
                    ),
                )
            )
            continue

        # Active target leg: enforce rebalance deadband to avoid fee bleed.
        delta_usd = target_usd - current_usd
        if abs(delta_usd) < deadband_usd:
            continue

        # When flipping direction across zero on an actionable position, close exact
        # existing qty first if full flip would exceed the single-order safety cap.
        is_flip = actionable and pos is not None and (target_usd * current_usd < 0.0)
        if is_flip and pos is not None and abs(delta_usd) > max_order_usd:
            close_qty = floor_to_increment(sym, abs(pos.qty_dec))
            if close_qty >= spec.min_qty:
                intents.append(
                    OrderIntent(
                        symbol=sym,
                        side="sell" if pos.is_long else "buy",
                        qty=close_qty,
                        est_notional_usd=float(close_qty) * mark_px,
                        target_usd=0.0,
                        current_usd=current_usd,
                        priority=1,
                        reason="flip_close_first",
                    )
                )
            continue

        # Clamp single-order size safely below predicted.gg's 25% equity cap.
        capped_notional = min(abs(delta_usd), max_order_usd)
        raw_qty = Decimal(str(capped_notional / mark_px))
        order_qty = floor_to_increment(sym, raw_qty)
        if order_qty < spec.min_qty:
            continue

        side = "buy" if delta_usd > 0.0 else "sell"
        is_reducing = abs(target_usd) < abs(current_usd) and (target_usd * current_usd >= 0.0)
        intents.append(
            OrderIntent(
                symbol=sym,
                side=side,
                qty=order_qty,
                est_notional_usd=float(order_qty) * mark_px,
                target_usd=target_usd,
                current_usd=current_usd,
                priority=1 if is_reducing else 2,
                reason="rebalance_reduce" if is_reducing else ("open_leg" if abs(current_usd) < 1e-6 else "rebalance_add"),
            )
        )

    # Execute stops & reductions before opens/adds to release margin cleanly.
    intents.sort(key=lambda it: (it.priority, -it.est_notional_usd, it.symbol))

    gross_target = sum(abs(w) for w in target_weights.values())
    net_target = sum(target_weights.values())

    return StrategyDecision(
        risk_mode=risk_mode,
        daily_drawdown=daily_dd,
        peak_drawdown=peak_dd,
        gross_target=gross_target,
        net_target=net_target,
        signals=signals,
        target_weights=target_weights,
        stopped_symbols=stopped_symbols,
        intents=intents,
        notes=notes,
    )
