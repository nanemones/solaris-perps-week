"""MPPM(gamma=10)-optimized low-turnover funding-carry & relative-value pairs engine (v2)."""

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
    """Risk, portfolio construction, and low-turnover parameters tuned for MPPM(gamma=10)."""

    legs_per_side: int = 2
    max_leg_weight: float = 0.15
    max_gross_exposure: float = 0.55
    hard_gross_cap: float = 0.60
    # Ultra-low turnover discipline: large deadband + 6h minimum hold + strong hysteresis
    min_rebalance_usd: float = 4500.0
    min_rebalance_equity_frac: float = 0.06
    min_hold_sec: int = 6 * 3600
    holding_hysteresis_alpha: float = 0.55
    max_order_equity_frac: float = 0.22
    # Per-leg risk & profit protection
    leg_stop_loss_pct: float = 0.016
    trailing_profit_arm_pct: float = 0.022
    trailing_profit_floor_pct: float = 0.011
    trailing_profit_trail_gap: float = 0.011
    leg_cooldown_sec: int = 7200
    # Portfolio drawdown brakes
    daily_drawdown_brake_pct: float = 0.0065
    daily_drawdown_flatten_pct: float = 0.014
    peak_drawdown_flatten_pct: float = 0.025
    # Dynamic vol-regime throttle for MPPM(gamma=10) variance protection
    vol_floor: float = 0.20
    vol_throttle_ref: float = 0.75
    vol_throttle_min_scale: float = 0.50
    # Disciplined low-variance trend-regime net market tilt (+/- 0.15 max)
    max_net_tilt: float = 0.15
    trend_4h_threshold: float = 0.008
    trend_24h_threshold: float = 0.020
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
    priority: int  # 0 = stop/emergency/trail close, 1 = normal close/reduce, 2 = open/add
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


def compute_trend_net_tilt(
    features: dict[str, MarketFeatures],
    config: StrategyConfig = StrategyConfig(),
) -> float:
    """Compute disciplined low-variance net exposure tilt (+/- 0.15 max) in clear trends.

    Requires BOTH 4h and 24h cross-sectional basket medians to exceed their thresholds
    in the same direction; returns 0.0 (strictly dollar-neutral) in choppy/mixed regimes.
    """
    if len(features) < 3 or config.max_net_tilt <= 0.0:
        return 0.0

    med_4h = median([f.ret_4h for f in features.values()])
    med_24h = median([f.ret_24h for f in features.values()])

    if med_4h >= config.trend_4h_threshold and med_24h >= config.trend_24h_threshold:
        direction = 1.0
    elif med_4h <= -config.trend_4h_threshold and med_24h <= -config.trend_24h_threshold:
        direction = -1.0
    else:
        return 0.0

    s4 = _clamp(abs(med_4h) / (2.5 * config.trend_4h_threshold), 0.0, 1.0)
    s24 = _clamp(abs(med_24h) / (2.5 * config.trend_24h_threshold), 0.0, 1.0)
    strength = 0.5 * (s4 + s24)
    return direction * _clamp(config.max_net_tilt * strength, 0.0, config.max_net_tilt)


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
    hold_locked_sides: dict[str, int] | None = None,
    net_tilt: float = 0.0,
) -> dict[str, float]:
    """Construct inverse-vol-weighted, capped long/short weights with hold-lock & tilt.

    - `incumbent_sides`: symbol -> +1/-1 receives `holding_hysteresis_alpha` rank bonus.
    - `hold_locked_sides`: symbol -> +1/-1 held < `min_hold_sec` stays pinned in its side.
    - `net_tilt`: bounded in `[-max_net_tilt, +max_net_tilt]`, 0.0 = strictly dollar-neutral.
    """
    blocked = blocked_symbols or set()
    incumbents = incumbent_sides or {}
    hold_locked = hold_locked_sides or {}
    weights: dict[str, float] = {sym: 0.0 for sym in signals}
    if gross_scale <= 0.0 or len(signals) < 2:
        return weights

    eligible = [s for sym, s in signals.items() if sym not in blocked]
    if len(eligible) < 2:
        return weights

    def long_rank_key(s: SignalBreakdown) -> float:
        if hold_locked.get(s.symbol, 0) > 0:
            return 100.0 + s.alpha_centered
        bonus = config.holding_hysteresis_alpha if incumbents.get(s.symbol, 0) > 0 else 0.0
        return s.alpha_centered + bonus

    def short_rank_key(s: SignalBreakdown) -> float:
        if hold_locked.get(s.symbol, 0) < 0:
            return -100.0 + s.alpha_centered
        bonus = config.holding_hysteresis_alpha if incumbents.get(s.symbol, 0) < 0 else 0.0
        return s.alpha_centered - bonus

    long_cands = sorted(
        [
            s
            for s in eligible
            if hold_locked.get(s.symbol, 0) >= 0
            and (
                hold_locked.get(s.symbol, 0) > 0
                or (
                    long_rank_key(s) > 0.0
                    and s.alpha_centered > -config.holding_hysteresis_alpha
                )
            )
        ],
        key=long_rank_key,
        reverse=True,
    )
    short_cands = sorted(
        [
            s
            for s in eligible
            if hold_locked.get(s.symbol, 0) <= 0
            and (
                hold_locked.get(s.symbol, 0) < 0
                or (
                    short_rank_key(s) < 0.0
                    and s.alpha_centered < config.holding_hysteresis_alpha
                )
            )
        ],
        key=short_rank_key,
    )

    if not long_cands or not short_cands:
        return weights

    long_locked_count = sum(1 for s in long_cands if hold_locked.get(s.symbol, 0) > 0)
    short_locked_count = sum(1 for s in short_cands if hold_locked.get(s.symbol, 0) < 0)

    k_long = min(max(config.legs_per_side, long_locked_count), len(long_cands))
    k_short = min(max(config.legs_per_side, short_locked_count), len(short_cands))
    longs = long_cands[:k_long]
    long_syms = {s.symbol for s in longs}
    shorts = [s for s in short_cands if s.symbol not in long_syms][:k_short]

    if not longs or not shorts:
        return weights

    # Keep equal leg counts unless hold-locks force an extra leg on one side.
    if long_locked_count == 0 and short_locked_count == 0:
        k = min(len(longs), len(shorts))
        longs = longs[:k]
        shorts = shorts[:k]

    clamped_tilt = _clamp(net_tilt, -config.max_net_tilt, config.max_net_tilt) * _clamp(
        gross_scale, 0.0, 1.0
    )
    max_gross = min(config.max_gross_exposure * _clamp(gross_scale, 0.0, 1.0), config.hard_gross_cap)

    long_cap = len(longs) * config.max_leg_weight
    short_cap = len(shorts) * config.max_leg_weight

    desired_long = max(0.0, (max_gross + clamped_tilt) / 2.0)
    desired_short = max(0.0, (max_gross - clamped_tilt) / 2.0)

    # Cap each side at its leg capacity while preserving the desired net_tilt.
    if desired_long > long_cap:
        desired_long = long_cap
        desired_short = max(0.0, min(short_cap, desired_long - clamped_tilt))
    if desired_short > short_cap:
        desired_short = short_cap
        desired_long = max(0.0, min(long_cap, desired_short + clamped_tilt))

    # Enforce hard gross cap <= 0.60.
    if desired_long + desired_short > config.hard_gross_cap:
        scale = config.hard_gross_cap / (desired_long + desired_short)
        desired_long *= scale
        desired_short *= scale

    long_raw = {
        s.symbol: max(s.alpha_centered, 0.08) / max(s.vol_24h, config.vol_floor)
        for s in longs
    }
    short_raw = {
        s.symbol: max(abs(s.alpha_centered), 0.08) / max(s.vol_24h, config.vol_floor)
        for s in shorts
    }

    long_alloc = _allocate_capped_side(long_raw, desired_long, config.max_leg_weight)
    short_alloc = _allocate_capped_side(short_raw, desired_short, config.max_leg_weight)

    long_sum = sum(long_alloc.values())
    short_sum = sum(short_alloc.values())
    if long_sum <= 1e-6 or short_sum <= 1e-6:
        return weights

    # When net_tilt == 0, enforce exact dollar neutrality even if one side hit cap early.
    if abs(clamped_tilt) < 1e-9:
        matched = min(long_sum, short_sum)
        long_mult = matched / long_sum
        short_mult = matched / short_sum
    else:
        long_mult = 1.0
        short_mult = 1.0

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
    """Run full signal generation, hold-time guard, profit lock, risk brakes, and intents."""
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

    # Sync per-symbol entry timestamps, sides, and peak returns for actionable positions.
    entry_ts: dict[str, float] = {
        sym: float(ts) for sym, ts in (risk_state.get("entry_ts") or {}).items()
    }
    entry_side: dict[str, int] = {
        sym: int(sd) for sym, sd in (risk_state.get("entry_side") or {}).items()
    }
    leg_peak_ret: dict[str, float] = {
        sym: float(pk) for sym, pk in (risk_state.get("leg_peak_ret") or {}).items()
    }

    actionable_syms: set[str] = set()
    for sym, pos in positions.items():
        if not is_actionable_position(sym, pos):
            continue
        actionable_syms.add(sym)
        side_sign = 1 if pos.is_long else -1
        if sym not in entry_ts or entry_side.get(sym) != side_sign:
            inferred_ts = (
                pos.opened_at_ts
                if (pos.opened_at_ts is not None and 0.0 < pos.opened_at_ts <= now)
                else now
            )
            entry_ts[sym] = inferred_ts
            entry_side[sym] = side_sign
            leg_peak_ret[sym] = 0.0

    for sym in list(entry_ts.keys()):
        if sym not in actionable_syms:
            entry_ts.pop(sym, None)
            entry_side.pop(sym, None)
            leg_peak_ret.pop(sym, None)

    # Expire old per-leg cooldowns.
    cooldowns: dict[str, float] = {
        sym: float(exp)
        for sym, exp in (risk_state.get("cooldowns") or {}).items()
        if float(exp) > now
    }

    # Check per-leg hard stops (-1.6%) and trailing profit locks (+2.2% arm -> +1.1% trail).
    stopped_symbols: list[str] = []
    profit_locked_symbols: list[str] = []
    for sym in sorted(actionable_syms):
        pos = positions[sym]
        mark = features[sym].mark_px if sym in features else pos.mark_price
        leg_ret = position_return_pct(pos, mark)
        prev_peak = leg_peak_ret.get(sym, 0.0)
        peak_ret = max(prev_peak, leg_ret)
        leg_peak_ret[sym] = peak_ret

        if leg_ret <= -config.leg_stop_loss_pct:
            stopped_symbols.append(sym)
            cooldowns[sym] = now + config.leg_cooldown_sec
            notes.append(f"leg_stop:{sym}:{leg_ret:.4f}")
        elif peak_ret >= config.trailing_profit_arm_pct:
            trail_stop = max(
                config.trailing_profit_floor_pct,
                peak_ret - config.trailing_profit_trail_gap,
            )
            if leg_ret <= trail_stop:
                profit_locked_symbols.append(sym)
                cooldowns[sym] = now + config.leg_cooldown_sec
                notes.append(
                    f"trailing_profit_lock:{sym}:ret={leg_ret:.4f},peak={peak_ret:.4f},stop={trail_stop:.4f}"
                )

    risk_state["entry_ts"] = entry_ts
    risk_state["entry_side"] = entry_side
    risk_state["leg_peak_ret"] = leg_peak_ret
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

    # Disciplined low-variance trend-regime net market tilt (+/- 0.15 max), disabled in drawdown brake.
    net_tilt = (
        compute_trend_net_tilt(features, config=config)
        if risk_mode == "normal"
        else 0.0
    )
    if abs(net_tilt) > 1e-6:
        notes.append(f"trend_tilt:{net_tilt:+.4f}")

    forced_exit_syms = set(stopped_symbols) | set(profit_locked_symbols)
    incumbent_sides: dict[str, int] = {}
    hold_locked_sides: dict[str, int] = {}
    for sym in actionable_syms:
        if sym in forced_exit_syms:
            continue
        pos = positions[sym]
        side_sign = 1 if pos.is_long else -1
        incumbent_sides[sym] = side_sign
        held_sec = max(0.0, now - entry_ts.get(sym, now))
        if held_sec < config.min_hold_sec:
            hold_locked_sides[sym] = side_sign

    signals = compute_signals(features, config=config)
    blocked = set(cooldowns.keys()) | forced_exit_syms
    target_weights = build_dollar_neutral_weights(
        signals,
        config=config,
        gross_scale=gross_scale,
        blocked_symbols=blocked,
        incumbent_sides=incumbent_sides,
        hold_locked_sides=hold_locked_sides,
        net_tilt=net_tilt,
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
        is_forced_exit = sym in forced_exit_syms or risk_mode == "emergency_flatten"
        is_hold_locked = sym in hold_locked_sides and not is_forced_exit

        # Full flatten case: exact close of actionable positions; ignore dust to prevent deadlocks.
        if abs(target_usd) < 1e-6:
            if not actionable or pos is None:
                continue
            # Minimum hold time guard: NEVER rotate_exit before min_hold_sec unless forced exit.
            if is_hold_locked:
                notes.append(f"hold_lock_skip_exit:{sym}")
                continue
            close_qty = floor_to_increment(sym, abs(pos.qty_dec))
            if close_qty < spec.min_qty:
                continue
            close_side = "sell" if pos.is_long else "buy"
            if risk_mode == "emergency_flatten":
                reason = "emergency_flatten"
            elif sym in stopped_symbols:
                reason = "leg_stop_loss"
            elif sym in profit_locked_symbols:
                reason = "trailing_profit_lock"
            else:
                reason = "rotate_exit"
            intents.append(
                OrderIntent(
                    symbol=sym,
                    side=close_side,
                    qty=close_qty,
                    est_notional_usd=float(close_qty) * mark_px,
                    target_usd=0.0,
                    current_usd=current_usd,
                    priority=0 if is_forced_exit else 1,
                    reason=reason,
                )
            )
            continue

        # Active target leg: enforce minimum hold time guard on existing legs (no premature trim/churn).
        if is_hold_locked:
            continue

        # Enforce wide rebalance deadband (max($4500, 6% equity)) to eliminate fee bleed.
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

    # Execute stops, trailing profit locks & reductions before opens/adds.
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
        stopped_symbols=stopped_symbols + profit_locked_symbols,
        intents=intents,
        notes=notes,
    )
