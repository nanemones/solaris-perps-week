"""Unit tests for Solaris Perps strategy, precision, risk brakes, and sandbox determinism."""

from __future__ import annotations

from decimal import Decimal
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bot.hyperliquid_feed import MarketFeatures
from bot.predicted_client import (
    Position,
    PredictedAPIError,
    PredictedClient,
    StateStore,
    is_actionable_position,
    parse_volume_cap_max_qty,
)
from bot.strategy import (
    StrategyConfig,
    build_dollar_neutral_weights,
    compute_signals,
    compute_trend_net_tilt,
    evaluate_portfolio,
)
from bot.universe import (
    ALL_PERP_SYMBOLS,
    PERP_UNIVERSE,
    floor_to_increment,
    format_qty,
    get_spec,
)


def make_feature(
    symbol: str,
    *,
    mark_px: float = 100.0,
    funding_ann: float = 0.0,
    ret_4h: float = 0.0,
    ret_12h: float = 0.0,
    vol_24h: float = 0.50,
    rsi_14: float = 50.0,
    z24: float = 0.0,
    ema_trend: float = 0.0,
) -> MarketFeatures:
    spec = get_spec(symbol)
    return MarketFeatures(
        symbol=symbol,
        coin=spec.coin,
        mark_px=mark_px,
        mid_px=mark_px,
        oracle_px=mark_px,
        basis_bps=0.0,
        funding_hourly=funding_ann / (24.0 * 365.0),
        funding_ann=funding_ann,
        open_interest_usd=50_000_000.0,
        day_ntl_vlm=100_000_000.0,
        ret_1h=ret_4h * 0.25,
        ret_4h=ret_4h,
        ret_12h=ret_12h,
        ret_24h=ret_12h * 1.5,
        vol_1h=vol_24h,
        vol_24h=vol_24h,
        rsi_14=rsi_14,
        ema_fast=mark_px * (1.0 + ema_trend),
        ema_slow=mark_px,
        ema_trend=ema_trend,
        z24=z24,
        rel_strength_vs_btc_4h=ret_4h,
        rel_strength_vs_btc_12h=ret_12h,
    )


def make_balanced_universe() -> dict[str, MarketFeatures]:
    return {
        "BTC-PERP.HYPERLIQUID": make_feature("BTC-PERP.HYPERLIQUID", mark_px=50000.0, funding_ann=0.11, vol_24h=0.40),
        "ETH-PERP.HYPERLIQUID": make_feature("ETH-PERP.HYPERLIQUID", mark_px=1600.0, funding_ann=-0.09, ret_4h=0.01, ret_12h=0.02, vol_24h=0.52),
        "SOL-PERP.HYPERLIQUID": make_feature("SOL-PERP.HYPERLIQUID", mark_px=60.0, funding_ann=-0.15, ret_4h=0.015, ret_12h=0.025, vol_24h=0.65),
        "XRP-PERP.HYPERLIQUID": make_feature("XRP-PERP.HYPERLIQUID", mark_px=0.80, funding_ann=-0.01, vol_24h=0.55),
        "HYPE-PERP.HYPERLIQUID": make_feature("HYPE-PERP.HYPERLIQUID", mark_px=70.0, funding_ann=0.18, ret_4h=-0.015, ret_12h=-0.025, vol_24h=0.80),
        "NEAR-PERP.HYPERLIQUID": make_feature("NEAR-PERP.HYPERLIQUID", mark_px=2.25, funding_ann=0.14, ret_4h=-0.01, ret_12h=-0.02, vol_24h=0.72),
        "ZEC-PERP.HYPERLIQUID": make_feature("ZEC-PERP.HYPERLIQUID", mark_px=800.0, funding_ann=0.05, vol_24h=0.75),
    }


class TestSolarisPerpsStrategy(unittest.TestCase):
    def test_dollar_neutral_target_weights_and_carry_direction(self) -> None:
        features = make_balanced_universe()
        cfg = StrategyConfig()
        signals = compute_signals(features, cfg)
        weights = build_dollar_neutral_weights(signals, cfg)

        net = sum(weights.values())
        gross = sum(abs(w) for w in weights.values())
        self.assertLess(abs(net), 0.02, f"Net weight {net} not dollar-neutral")
        self.assertLessEqual(gross, cfg.max_gross_exposure + 1e-9)
        self.assertGreater(gross, 0.30)

        for sym, w in weights.items():
            self.assertLessEqual(abs(w), cfg.max_leg_weight + 1e-9, f"{sym} exceeded 15% cap")

        # Negative-funding coins should be LONG; high-positive-funding coins should be SHORT.
        self.assertGreater(weights["SOL-PERP.HYPERLIQUID"], 0.0)
        self.assertGreater(weights["ETH-PERP.HYPERLIQUID"], 0.0)
        self.assertLess(weights["HYPE-PERP.HYPERLIQUID"], 0.0)
        self.assertLess(weights["NEAR-PERP.HYPERLIQUID"], 0.0)

    def test_parabolic_guard_and_mean_reversion_overlay(self) -> None:
        features = make_balanced_universe()
        # Push SOL into a parabolic blow-off (z24=3.1, rsi=86) with neutral funding.
        features["SOL-PERP.HYPERLIQUID"] = make_feature(
            "SOL-PERP.HYPERLIQUID",
            mark_px=80.0,
            funding_ann=0.0,
            ret_4h=0.08,
            ret_12h=0.18,
            vol_24h=0.65,
            rsi_14=86.0,
            z24=3.1,
        )
        signals = compute_signals(features)
        self.assertLess(signals["SOL-PERP.HYPERLIQUID"].mean_rev_score, 0.0)
        self.assertLessEqual(signals["SOL-PERP.HYPERLIQUID"].rs_score, 0.5)

    def test_dust_position_non_deadlock_long_and_short(self) -> None:
        features = make_balanced_universe()
        # Tiny long dust ($1.50) and tiny short dust (-$2.40) on symbols whose target weight is 0.
        positions = {
            "XRP-PERP.HYPERLIQUID": Position(
                symbol="XRP-PERP.HYPERLIQUID",
                qty=1.0,
                qty_dec=Decimal("1"),
                market_value=0.80,  # below $5 threshold -> dust
                avg_entry_price=0.80,
                unrealized_pnl=0.0,
                mark_price=0.80,
            ),
            "ZEC-PERP.HYPERLIQUID": Position(
                symbol="ZEC-PERP.HYPERLIQUID",
                qty=-0.002,
                qty_dec=Decimal("-0.002"),  # below min_qty 0.01 AND below $5
                market_value=-1.60,
                avg_entry_price=800.0,
                unrealized_pnl=0.0,
                mark_price=800.0,
            ),
            "BTC-PERP.HYPERLIQUID": Position(
                symbol="BTC-PERP.HYPERLIQUID",
                qty=-0.00005,
                qty_dec=Decimal("-0.00005"),  # >= min_qty 0.00001 but |$2.50| < $5 -> short dust
                market_value=-2.50,
                avg_entry_price=50000.0,
                unrealized_pnl=0.0,
                mark_price=50000.0,
            ),
        }
        for sym, pos in positions.items():
            self.assertFalse(is_actionable_position(sym, pos), f"{sym} should be treated as dust")

        decision = evaluate_portfolio(
            equity=100_000.0,
            features=features,
            positions=positions,
            risk_state={},
            now_ts=1_800_000_000.0,
        )
        intent_syms = {it.symbol for it in decision.intents}
        self.assertNotIn("XRP-PERP.HYPERLIQUID", intent_syms)
        self.assertNotIn("ZEC-PERP.HYPERLIQUID", intent_syms)
        self.assertNotIn("BTC-PERP.HYPERLIQUID", intent_syms)

    def test_qty_increment_rounding_all_seven_perps(self) -> None:
        samples = {
            "BTC-PERP.HYPERLIQUID": ("0.1234599", "0.12345"),
            "ETH-PERP.HYPERLIQUID": ("1.98769", "1.9876"),
            "SOL-PERP.HYPERLIQUID": ("12.349", "12.34"),
            "XRP-PERP.HYPERLIQUID": ("145.99", "145"),
            "HYPE-PERP.HYPERLIQUID": ("55.559", "55.55"),
            "NEAR-PERP.HYPERLIQUID": ("99.99", "99.9"),
            "ZEC-PERP.HYPERLIQUID": ("3.009", "3.00"),
        }
        self.assertEqual(set(samples.keys()), set(ALL_PERP_SYMBOLS))
        for sym, (raw, expected) in samples.items():
            spec = PERP_UNIVERSE[sym]
            floored = floor_to_increment(sym, Decimal(raw))
            self.assertEqual(floored % spec.qty_increment, Decimal("0"))
            self.assertEqual(format_qty(sym, Decimal(raw)), expected)

        # Spot symbol must be strictly rejected.
        with self.assertRaises(ValueError):
            get_spec("BTC-USD")

    def test_drawdown_brake_and_emergency_flatten(self) -> None:
        features = make_balanced_universe()
        now = 1_800_000_000.0

        # 1) Normal baseline at $100,000
        risk_state: dict = {}
        normal = evaluate_portfolio(100_000.0, features, {}, risk_state, now_ts=now)
        self.assertEqual(normal.risk_mode, "normal")
        self.assertAlmostEqual(normal.gross_target, 0.55, places=3)

        # 2) Daily drawdown -0.75% (< -0.65%) halves gross exposure
        brake = evaluate_portfolio(99_250.0, features, {}, risk_state, now_ts=now + 60)
        self.assertEqual(brake.risk_mode, "drawdown_brake")
        self.assertAlmostEqual(brake.gross_target, 0.275, places=3)
        self.assertLess(abs(brake.net_target), 0.01)

        # 3) Emergency flatten at -1.5% (< -1.4%) closes actionable long and short positions
        open_positions = {
            "SOL-PERP.HYPERLIQUID": Position(
                symbol="SOL-PERP.HYPERLIQUID",
                qty=200.0,
                qty_dec=Decimal("200.00"),
                market_value=12_000.0,
                avg_entry_price=60.0,
                unrealized_pnl=-100.0,
                mark_price=60.0,
            ),
            "HYPE-PERP.HYPERLIQUID": Position(
                symbol="HYPE-PERP.HYPERLIQUID",
                qty=-170.0,
                qty_dec=Decimal("-170.00"),
                market_value=-11_900.0,
                avg_entry_price=70.0,
                unrealized_pnl=-100.0,
                mark_price=70.0,
            ),
        }
        emerg = evaluate_portfolio(98_500.0, features, open_positions, risk_state, now_ts=now + 120)
        self.assertEqual(emerg.risk_mode, "emergency_flatten")
        self.assertEqual(emerg.gross_target, 0.0)
        by_sym = {it.symbol: it for it in emerg.intents}
        self.assertEqual(by_sym["SOL-PERP.HYPERLIQUID"].side, "sell")
        self.assertEqual(by_sym["SOL-PERP.HYPERLIQUID"].qty, Decimal("200.00"))
        self.assertEqual(by_sym["HYPE-PERP.HYPERLIQUID"].side, "buy")
        self.assertEqual(by_sym["HYPE-PERP.HYPERLIQUID"].qty, Decimal("170.00"))

    def test_leg_hard_stop_triggers_close_and_cooldown(self) -> None:
        features = make_balanced_universe()
        now = 1_800_000_000.0
        # Short HYPE entered at 68.0, mark now 70.0 -> -2.94% adverse move (< -1.2% stop)
        positions = {
            "HYPE-PERP.HYPERLIQUID": Position(
                symbol="HYPE-PERP.HYPERLIQUID",
                qty=-150.0,
                qty_dec=Decimal("-150.00"),
                market_value=-10_500.0,
                avg_entry_price=68.0,
                unrealized_pnl=-300.0,
                mark_price=70.0,
            )
        }
        risk_state: dict = {}
        decision = evaluate_portfolio(100_000.0, features, positions, risk_state, now_ts=now)
        self.assertIn("HYPE-PERP.HYPERLIQUID", decision.stopped_symbols)
        self.assertEqual(decision.target_weights["HYPE-PERP.HYPERLIQUID"], 0.0)
        hype_intent = next(it for it in decision.intents if it.symbol == "HYPE-PERP.HYPERLIQUID")
        self.assertEqual(hype_intent.side, "buy")
        self.assertEqual(hype_intent.qty, Decimal("150.00"))
        self.assertEqual(hype_intent.reason, "leg_stop_loss")
        self.assertGreater(risk_state["cooldowns"]["HYPE-PERP.HYPERLIQUID"], now)

    def test_volume_cap_422_clamp_and_monotonic_cids(self) -> None:
        body = '{"code":"volume_cap","message":"exceeds volume cap","max_qty":"10.0"}'
        self.assertEqual(parse_volume_cap_max_qty(body, {"code": "volume_cap", "max_qty": "10.0"}), Decimal("10.0"))

        with tempfile.TemporaryDirectory() as tmpdir:
            store = StateStore(Path(tmpdir) / "state.json")
            client = PredictedClient(api_key="dummy", commit8="a1b2c3d4", state_store=store)
            calls: list[dict] = []

            def fake_request(method: str, path: str, payload: dict | None = None) -> dict:
                assert payload is not None
                calls.append(payload)
                if len(calls) == 1:
                    raise PredictedAPIError(422, path, body, {"code": "volume_cap", "max_qty": "10.0"})
                return {"order": {"id": "ord_123", "status": "filled"}, "receipt": {"order_id": "ord_123"}}

            client._request = fake_request  # type: ignore[method-assign]
            res = client.submit_perp_order("SOL-PERP.HYPERLIQUID", "buy", Decimal("15.00"))
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0]["qty"], "15.00")
            self.assertEqual(calls[1]["qty"], "9.00")  # 0.90 * 10.0
            self.assertEqual(calls[1]["asset_class"], "crypto")
            self.assertEqual(calls[1]["time_in_force"], "gtc")
            self.assertNotEqual(calls[0]["client_order_id"], calls[1]["client_order_id"])
            self.assertEqual(res.clamped_from_qty, "15.00")

    def test_holding_hysteresis_and_vol_throttle(self) -> None:
        features = make_balanced_universe()
        # Simulate high-vol shock (150% median vol across all 7 perps vs 75% ref).
        shock_features = {
            sym: make_feature(
                sym,
                mark_px=f.mark_px,
                funding_ann=f.funding_ann,
                ret_4h=f.ret_4h,
                ret_12h=f.ret_12h,
                vol_24h=1.50,
            )
            for sym, f in features.items()
        }
        decision = evaluate_portfolio(
            equity=100_000.0,
            features=shock_features,
            positions={},
            risk_state={},
            now_ts=1_800_000_000.0,
        )
        # At 150% vol vs 75% ref, vol_throttle cuts gross exposure in half (0.275).
        self.assertAlmostEqual(decision.gross_target, 0.275, places=3)
        self.assertLess(abs(decision.net_target), 0.01)

        # Incumbent short on NEAR with slight rank tie against ZEC stays held under hysteresis.
        signals = compute_signals(features)
        w_with_incumbent = build_dollar_neutral_weights(
            signals,
            incumbent_sides={"NEAR-PERP.HYPERLIQUID": -1, "SOL-PERP.HYPERLIQUID": 1},
        )
        self.assertLess(w_with_incumbent["NEAR-PERP.HYPERLIQUID"], 0.0)
        self.assertGreater(w_with_incumbent["SOL-PERP.HYPERLIQUID"], 0.0)

    def test_flip_close_first_when_exceeding_single_order_cap(self) -> None:
        features = make_balanced_universe()
        now = 1_800_000_000.0
        # Existing large long on HYPE (+15k) held > 6h while target is short (-15k) -> delta = -30k > 22k cap
        positions = {
            "HYPE-PERP.HYPERLIQUID": Position(
                symbol="HYPE-PERP.HYPERLIQUID",
                qty=214.28,
                qty_dec=Decimal("214.28"),
                market_value=15_000.0,
                avg_entry_price=70.0,
                unrealized_pnl=0.0,
                mark_price=70.0,
                opened_at_ts=now - 7 * 3600,
            )
        }
        decision = evaluate_portfolio(
            equity=100_000.0,
            features=features,
            positions=positions,
            risk_state={},
            now_ts=now,
        )
        hype = next(it for it in decision.intents if it.symbol == "HYPE-PERP.HYPERLIQUID")
        self.assertEqual(hype.reason, "flip_close_first")
        self.assertEqual(hype.side, "sell")
        self.assertEqual(hype.qty, Decimal("214.28"))

    def test_min_hold_blocks_premature_rotate_exit_but_allows_hard_stop(self) -> None:
        features = make_balanced_universe()
        now = 1_800_000_000.0
        # Existing 2L/2S basket where BTC (long) and ZEC (short) are NOT the top alpha picks,
        # but were entered only 2 hours ago (< 6h min_hold_sec).
        positions = {
            "BTC-PERP.HYPERLIQUID": Position(
                symbol="BTC-PERP.HYPERLIQUID",
                qty=0.25,
                qty_dec=Decimal("0.25000"),
                market_value=12_500.0,
                avg_entry_price=50000.0,
                unrealized_pnl=0.0,
                mark_price=50000.0,
                opened_at_ts=now - 2 * 3600,
            ),
            "ETH-PERP.HYPERLIQUID": Position(
                symbol="ETH-PERP.HYPERLIQUID",
                qty=9.0,
                qty_dec=Decimal("9.0000"),
                market_value=14_400.0,
                avg_entry_price=1600.0,
                unrealized_pnl=0.0,
                mark_price=1600.0,
                opened_at_ts=now - 2 * 3600,
            ),
            "HYPE-PERP.HYPERLIQUID": Position(
                symbol="HYPE-PERP.HYPERLIQUID",
                qty=-210.0,
                qty_dec=Decimal("-210.00"),
                market_value=-14_700.0,
                avg_entry_price=70.0,
                unrealized_pnl=0.0,
                mark_price=70.0,
                opened_at_ts=now - 2 * 3600,
            ),
            "ZEC-PERP.HYPERLIQUID": Position(
                symbol="ZEC-PERP.HYPERLIQUID",
                qty=-16.0,
                qty_dec=Decimal("-16.00"),
                market_value=-12_800.0,
                avg_entry_price=800.0,
                unrealized_pnl=0.0,
                mark_price=800.0,
                opened_at_ts=now - 2 * 3600,
            ),
        }
        risk_state: dict = {}
        decision = evaluate_portfolio(100_000.0, features, positions, risk_state, now_ts=now)
        # Zero churn: min_hold_sec pins all 4 legs and emits NO rotate_exit or trim orders.
        self.assertEqual(len(decision.intents), 0, f"Unexpected churn intents: {decision.intents}")

        # Now breach -1.6% hard stop on ZEC (short entered at 780, mark 800 -> -2.56%) while still < 6h.
        positions["ZEC-PERP.HYPERLIQUID"] = Position(
            symbol="ZEC-PERP.HYPERLIQUID",
            qty=-16.0,
            qty_dec=Decimal("-16.00"),
            market_value=-12_800.0,
            avg_entry_price=780.0,
            unrealized_pnl=-320.0,
            mark_price=800.0,
            opened_at_ts=now - 2 * 3600,
        )
        stopped = evaluate_portfolio(100_000.0, features, positions, risk_state, now_ts=now + 300)
        self.assertIn("ZEC-PERP.HYPERLIQUID", stopped.stopped_symbols)
        zec_intent = next(it for it in stopped.intents if it.symbol == "ZEC-PERP.HYPERLIQUID")
        self.assertEqual(zec_intent.reason, "leg_stop_loss")
        self.assertEqual(zec_intent.side, "buy")
        self.assertEqual(zec_intent.qty, Decimal("16.00"))

    def test_hysteresis_and_6pct_deadband_zero_churn_on_jitter(self) -> None:
        features = make_balanced_universe()
        now = 1_800_000_000.0
        # Existing 2L/2S basket already held > 8 hours (past min_hold_sec), slightly off target weight
        # (~$11.5k vs ~$13.8k = $2.3k drift, well inside 6% = $6k deadband).
        positions = {
            "SOL-PERP.HYPERLIQUID": Position(
                symbol="SOL-PERP.HYPERLIQUID",
                qty=192.0,
                qty_dec=Decimal("192.00"),
                market_value=11_520.0,
                avg_entry_price=60.0,
                unrealized_pnl=0.0,
                mark_price=60.0,
                opened_at_ts=now - 8 * 3600,
            ),
            "ETH-PERP.HYPERLIQUID": Position(
                symbol="ETH-PERP.HYPERLIQUID",
                qty=9.5,
                qty_dec=Decimal("9.5000"),
                market_value=15_200.0,
                avg_entry_price=1600.0,
                unrealized_pnl=0.0,
                mark_price=1600.0,
                opened_at_ts=now - 8 * 3600,
            ),
            "HYPE-PERP.HYPERLIQUID": Position(
                symbol="HYPE-PERP.HYPERLIQUID",
                qty=-200.0,
                qty_dec=Decimal("-200.00"),
                market_value=-14_000.0,
                avg_entry_price=70.0,
                unrealized_pnl=0.0,
                mark_price=70.0,
                opened_at_ts=now - 8 * 3600,
            ),
            "NEAR-PERP.HYPERLIQUID": Position(
                symbol="NEAR-PERP.HYPERLIQUID",
                qty=-5000.0,
                qty_dec=Decimal("-5000.0"),
                market_value=-11_250.0,
                avg_entry_price=2.25,
                unrealized_pnl=0.0,
                mark_price=2.25,
                opened_at_ts=now - 8 * 3600,
            ),
        }
        # Inject modest alpha jitter so ZEC slightly edges out NEAR in raw score without beating 0.55 hysteresis.
        jittered = dict(features)
        jittered["ZEC-PERP.HYPERLIQUID"] = make_feature(
            "ZEC-PERP.HYPERLIQUID", mark_px=800.0, funding_ann=0.16, ret_4h=-0.012, ret_12h=-0.022, vol_24h=0.75
        )
        decision = evaluate_portfolio(100_000.0, jittered, positions, {}, now_ts=now)
        self.assertEqual(len(decision.intents), 0, f"Expected 0 churn intents under jitter, got {decision.intents}")

    def test_trailing_profit_lock_and_trend_net_tilt(self) -> None:
        features = make_balanced_universe()
        now = 1_800_000_000.0
        risk_state: dict = {}

        # Step 1: Long SOL enters at 60.0 and runs to 61.50 (+2.50% >= +2.2% arm).
        feat_peak = dict(features)
        feat_peak["SOL-PERP.HYPERLIQUID"] = make_feature(
            "SOL-PERP.HYPERLIQUID", mark_px=61.50, funding_ann=-0.15, vol_24h=0.65
        )
        sol_peak = {
            "SOL-PERP.HYPERLIQUID": Position(
                symbol="SOL-PERP.HYPERLIQUID",
                qty=200.0,
                qty_dec=Decimal("200.00"),
                market_value=12_300.0,
                avg_entry_price=60.0,
                unrealized_pnl=300.0,
                mark_price=61.50,
                opened_at_ts=now - 3600,
            )
        }
        d1 = evaluate_portfolio(100_300.0, feat_peak, sol_peak, risk_state, now_ts=now)
        self.assertNotIn("SOL-PERP.HYPERLIQUID", d1.stopped_symbols)
        self.assertGreaterEqual(risk_state["leg_peak_ret"]["SOL-PERP.HYPERLIQUID"], 0.024)

        # Step 2: SOL pulls back to 60.66 (+1.10% <= trail stop 1.40%) -> locks profit even < 6h hold!
        feat_pull = dict(features)
        feat_pull["SOL-PERP.HYPERLIQUID"] = make_feature(
            "SOL-PERP.HYPERLIQUID", mark_px=60.66, funding_ann=-0.15, vol_24h=0.65
        )
        sol_pull = {
            "SOL-PERP.HYPERLIQUID": Position(
                symbol="SOL-PERP.HYPERLIQUID",
                qty=200.0,
                qty_dec=Decimal("200.00"),
                market_value=12_132.0,
                avg_entry_price=60.0,
                unrealized_pnl=132.0,
                mark_price=60.66,
                opened_at_ts=now - 3600,
            )
        }
        d2 = evaluate_portfolio(100_132.0, feat_pull, sol_pull, risk_state, now_ts=now + 300)
        self.assertIn("SOL-PERP.HYPERLIQUID", d2.stopped_symbols)
        sol_intent = next(it for it in d2.intents if it.symbol == "SOL-PERP.HYPERLIQUID")
        self.assertEqual(sol_intent.reason, "trailing_profit_lock")
        self.assertEqual(sol_intent.side, "sell")

        # Trend-regime net tilt: strong bull across all 7 perps yields +0.15 net tilt & gross <= 0.60.
        bull_features = {
            sym: make_feature(
                sym,
                mark_px=f.mark_px,
                funding_ann=f.funding_ann,
                ret_4h=0.025 + f.ret_4h * 0.2,
                ret_12h=0.04 + f.ret_12h * 0.2,
                vol_24h=f.vol_24h,
            )
            for sym, f in features.items()
        }
        tilt = compute_trend_net_tilt(bull_features)
        self.assertGreater(tilt, 0.05)
        self.assertLessEqual(tilt, 0.15 + 1e-9)
        d_bull = evaluate_portfolio(100_000.0, bull_features, {}, {}, now_ts=now)
        self.assertGreater(d_bull.net_target, 0.05)
        self.assertLessEqual(d_bull.net_target, 0.15 + 1e-6)
        self.assertLessEqual(d_bull.gross_target, 0.60 + 1e-6)

    def test_main_py_deterministic_two_runs(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            env1 = {**os.environ, "MAKEFUN_BOT_DIR": str(REPO_ROOT), "MAKEFUN_OUTPUT_DIR": d1}
            env2 = {**os.environ, "MAKEFUN_BOT_DIR": str(REPO_ROOT), "MAKEFUN_OUTPUT_DIR": d2}
            r1 = subprocess.run([sys.executable, str(REPO_ROOT / "main.py")], env=env1, check=True)
            r2 = subprocess.run([sys.executable, str(REPO_ROOT / "main.py")], env=env2, check=True)
            self.assertEqual(r1.returncode, 0)
            self.assertEqual(r2.returncode, 0)
            b1 = (Path(d1) / "PREDICTED.json").read_bytes()
            b2 = (Path(d2) / "PREDICTED.json").read_bytes()
            src = (REPO_ROOT / "PREDICTED.json").read_bytes()
            self.assertEqual(b1, b2)
            self.assertEqual(b1, src)


if __name__ == "__main__":
    unittest.main()
