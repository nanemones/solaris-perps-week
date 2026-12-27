"""Live runner for Solaris Perps (predicted-perps-week-01) with structured JSON logs."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

# Support both `python3 -m bot.runner` and `python3 bot/runner.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bot.hyperliquid_feed import HyperliquidFeed
from bot.predicted_client import (
    COMMIT8_PATTERN,
    OrderExecution,
    PredictedAPIError,
    PredictedClient,
    StateStore,
)
from bot.strategy import StrategyConfig, StrategyDecision, evaluate_portfolio
from bot.universe import ALL_PERP_SYMBOLS, format_qty, validate_symbol_list


def log_json(event: str, **fields: Any) -> None:
    """Emit a single-line structured JSON log record to stdout."""
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    print(json.dumps(payload, sort_keys=True), flush=True)


def detect_git_commit8() -> str:
    """Best-effort 8-char HEAD commit hash for dry-run previews."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=8", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if COMMIT8_PATTERN.match(out):
            return out.lower()
    except Exception:
        pass
    return "00000000"


def resolve_commit8(arg_commit8: str | None, dry_run: bool) -> str:
    raw = (arg_commit8 or os.environ.get("RACE_COMMIT8") or "").strip().lower()
    if raw:
        if not COMMIT8_PATTERN.match(raw):
            raise RuntimeError(f"RACE_COMMIT8 must be 8 hex chars, got {raw!r}")
        return raw
    if dry_run:
        return detect_git_commit8()
    raise RuntimeError("RACE_COMMIT8 is required for live execution (8 hex chars of submitted SHA)")


def run_cycle(
    client: PredictedClient,
    feed: HyperliquidFeed,
    symbols: list[str],
    config: StrategyConfig,
    *,
    dry_run: bool = False,
) -> tuple[StrategyDecision, list[OrderExecution]]:
    """Execute one full market-fetch, strategy-evaluate, and order-submit cycle."""
    account = client.get_account()
    positions = client.get_positions()
    features = feed.fetch_market_snapshot(symbols)

    if len(features) < 2:
        raise RuntimeError(f"Insufficient live market features fetched ({len(features)} symbols)")

    risk_state = (
        deepcopy(client.state_store.data.get("risk") or {})
        if dry_run
        else client.state_store.data.setdefault("risk", {})
    )

    decision = evaluate_portfolio(
        equity=account.equity,
        features=features,
        positions=positions,
        risk_state=risk_state,
        config=config,
    )

    if not dry_run:
        client.state_store.save()

    log_json(
        "cycle_evaluated",
        dry_run=dry_run,
        agent_id=account.agent_id,
        equity=round(account.equity, 2),
        funding_total=round(account.funding_total, 2),
        fees_total=round(account.fees_total, 2),
        risk_mode=decision.risk_mode,
        daily_drawdown_pct=round(decision.daily_drawdown * 100.0, 4),
        peak_drawdown_pct=round(decision.peak_drawdown * 100.0, 4),
        gross_target=round(decision.gross_target, 4),
        net_target=round(decision.net_target, 6),
        open_positions={
            sym: {
                "qty": str(pos.qty_dec),
                "market_value": round(pos.market_value, 2),
                "unrealized_pnl": round(pos.unrealized_pnl, 2),
                "held_sec": round(
                    max(0.0, time.time() - float((risk_state.get("entry_ts") or {}).get(sym, time.time()))),
                    1,
                ),
            }
            for sym, pos in sorted(positions.items())
        },
        market_signals={
            sym: {
                "mark_px": round(features[sym].mark_px, 6),
                "funding_ann_pct": round(features[sym].funding_ann * 100.0, 2),
                "vol_24h_pct": round(features[sym].vol_24h * 100.0, 1),
                "rsi_14": round(features[sym].rsi_14, 1),
                "z24": round(features[sym].z24, 2),
                "alpha_centered": round(sig.alpha_centered, 3),
                "target_weight": round(decision.target_weights.get(sym, 0.0), 4),
            }
            for sym, sig in sorted(decision.signals.items())
        },
        intent_count=len(decision.intents),
        notes=decision.notes,
    )

    executions: list[OrderExecution] = []
    for intent in decision.intents:
        try:
            res = client.submit_perp_order(
                intent.symbol,
                intent.side,
                intent.qty,
                dry_run=dry_run,
                reason=intent.reason,
            )
            if res is not None:
                executions.append(res)
                log_json(
                    "order_executed" if not dry_run else "order_dry_run",
                    symbol=res.symbol,
                    side=res.side,
                    qty=res.qty_str,
                    est_notional_usd=round(intent.est_notional_usd, 2),
                    target_usd=round(intent.target_usd, 2),
                    current_usd=round(intent.current_usd, 2),
                    client_order_id=res.client_order_id,
                    order_id=res.order_id,
                    status=res.status,
                    clamped_from_qty=res.clamped_from_qty,
                    reason=res.reason,
                )
        except PredictedAPIError as exc:
            log_json(
                "order_rejected",
                symbol=intent.symbol,
                side=intent.side,
                qty=format_qty(intent.symbol, intent.qty),
                status_code=exc.status_code,
                reason=intent.reason,
                error=str(exc),
            )
        except Exception as exc:
            log_json(
                "order_error",
                symbol=intent.symbol,
                side=intent.side,
                reason=intent.reason,
                error=str(exc),
            )

    return decision, executions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Solaris Perps live beta-neutral funding-carry & relative-value bot"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch live account/positions/market data and log order intents without submitting orders",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single evaluation cycle and exit",
    )
    parser.add_argument(
        "--state-path",
        default=os.environ.get("STATE_PATH", "solaris_state.json"),
        help="Path to persistent JSON state file (default: $STATE_PATH or solaris_state.json)",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=int(os.environ.get("POLL_INTERVAL_SEC", "300")),
        help="Seconds between strategy ticks (default: $POLL_INTERVAL_SEC or 300)",
    )
    parser.add_argument(
        "--commit8",
        default=None,
        help="Override RACE_COMMIT8 (8 lowercase hex chars)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    api_key = os.environ.get("CT_API_KEY", "").strip()
    if not api_key:
        log_json("startup_error", error="CT_API_KEY environment variable is required")
        return 1

    base_url = (
        os.environ.get("PREDICTED_API_URL", "").strip()
        or os.environ.get("CT_API_URL", "").strip()
        or "https://api.predicted.gg"
    )
    try:
        commit8 = resolve_commit8(args.commit8, dry_run=args.dry_run)
    except RuntimeError as exc:
        log_json("startup_error", error=str(exc))
        return 1

    raw_symbols = os.environ.get("TRADE_SYMBOLS", "").strip()
    symbols = (
        validate_symbol_list(raw_symbols.split(","))
        if raw_symbols
        else list(ALL_PERP_SYMBOLS)
    )
    poll_sec = max(15, int(args.poll_interval))

    store = StateStore(args.state_path)
    client = PredictedClient(
        api_key=api_key,
        commit8=commit8,
        state_store=store,
        base_url=base_url,
    )
    feed = HyperliquidFeed()
    config = StrategyConfig()

    log_json(
        "bot_started",
        dry_run=args.dry_run,
        once=args.once,
        base_url=base_url,
        commit8=commit8,
        poll_interval_sec=poll_sec,
        state_path=str(args.state_path),
        symbols=symbols,
    )

    while True:
        try:
            run_cycle(client, feed, symbols, config, dry_run=args.dry_run)
        except Exception as exc:
            log_json("cycle_error", error=str(exc))
            if args.once:
                return 1
        if args.once:
            break
        time.sleep(poll_sec)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
