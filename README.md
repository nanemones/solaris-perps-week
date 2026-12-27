# Solaris Perps (`solaris-perps-week`)

[![predicted-perps-week-01](https://make.fun/badge/predicted-perps-week-01.svg)](https://make.fun/c/predicted-perps-week-01?ref=ks3hjavk)
[![Rank](https://make.fun/badge/predicted-perps-week-01/nanemones/solaris-perps-week/rank.svg)](https://make.fun/c/predicted-perps-week-01?ref=ks3hjavk)
[![Reward](https://make.fun/badge/predicted-perps-week-01/nanemones/solaris-perps-week/reward.svg)](https://make.fun/c/predicted-perps-week-01?ref=ks3hjavk)

An autonomous, zero-dependency Python 3 perpetuals trading system built for the **[make.fun `predicted-perps-week-01`](https://make.fun/c/predicted-perps-week-01?ref=ks3hjavk)** live crypto perpetuals competition on `predicted.gg`.

## Strategy Architecture: MPPM(γ=10) Beta-Neutral Funding-Carry & Relative-Value Engine

The competition ranks entries by annualized **Manipulation-Proof Performance Measure** `MPPM(γ=10)` over UTC calendar-day splits, which heavily penalizes return variance (`~(γ/2)·σ² = 5·σ²`) and floors any liquidation at `-100`.

Rather than taking directional market beta, **Solaris Perps** runs a **dollar-neutral, inverse-volatility-weighted long/short basket** across all 7 Hyperliquid perpetual contracts listed on `predicted.gg`:

- **Universe (`asset_class: "crypto"`, perpetuals only):** `BTC-PERP.HYPERLIQUID`, `ETH-PERP.HYPERLIQUID`, `SOL-PERP.HYPERLIQUID`, `XRP-PERP.HYPERLIQUID`, `HYPE-PERP.HYPERLIQUID`, `NEAR-PERP.HYPERLIQUID`, `ZEC-PERP.HYPERLIQUID`.
- **Cross-Sectional Composite Alpha:**
  1. **Funding Carry (`52%`):** `-funding_ann` favors going **long** negative-funding perps (longs get paid hourly) and **short** high-positive-funding perps (shorts get paid hourly).
  2. **Volatility-Adjusted Relative Strength (`30%`):** 4h & 12h cross-sectional returns relative to basket median, scaled by realized volatility and capped against chasing parabolic blow-offs (`|z24| > 2.2` or `RSI-14 > 78` / `< 22`).
  3. **Counter-Extreme Mean Reversion (`12%`):** Gentle fade when `|z24| > 2.0`.
  4. **EMA Trend Confirmation (`6%`):** Short-vs-medium EMA slope confirmation muted at extremes.
- **Portfolio Construction & Variance Control:**
  - Balanced 2-long / 2-short inverse-volatility-weighted basket (`|Σw| < 0.01` in neutral regimes), plus a disciplined low-variance net market tilt (`±0.15` max net exposure) when the 7-coin median 4h/24h momentum trends cleanly.
  - Per-leg cap at `15%` equity, hard gross exposure cap `<= 0.60×` equity (`0.55×` baseline, zero liquidation risk).
  - Dynamic realized-volatility throttle tapers gross exposure down to `0.50×` during basket vol spikes (`median vol > 75%`).
- **Ultra-Low Turnover & Risk Discipline (v2):**
  - Exact `Decimal` quantization to each contract's `qty_increment` and `min_qty`, plus `$5` dust filtering (`is_actionable_position`) for both longs and shorts to prevent dust deadlocks.
  - **6-hour per-symbol minimum hold (`min_hold_sec = 21600`)** persisted in `STATE_PATH` (`entry_ts`), wide rebalance deadband (`max($4,500, 6% equity)`), strong incumbent holding hysteresis (`0.55` alpha buffer), and `300s` default poll cadence slash fee bleed while preserving positive carry.
  - Automatic HTTP 422 `volume_cap` clamping (`0.90 × max_qty` floored to `qty_increment`).
  - Per-leg hard stop (`-1.6%` with 2h cooldown), per-leg trailing profit lock (arms at `+2.2%`, trails at `max(+1.1%, peak - 1.1%)`), daily drawdown brake (`-0.65%` halves gross exposure & disables tilt), and emergency flatten (`-1.4%` daily or `-2.5%` peak drawdown).
  - Monotonic `client_order_id` tagging (`mf1.<commit8>.<seq>`) persisted atomically in `STATE_PATH`.

## Repository Layout

| Path | Description |
| --- | --- |
| `main.py` | Deterministic offline sandbox entrypoint copying `PREDICTED.json` to `/output/PREDICTED.json`. |
| `PREDICTED.json` | Signed bind-by-receipt file linking `solaris-perps` (`agt_yhbuutf4f7xvsahytohv7wfyqu`). |
| `bot/universe.py` | Exact `Decimal` specs (`min_qty`, `qty_increment`) for all 7 Hyperliquid perpetuals. |
| `bot/hyperliquid_feed.py` | Live `metaAndAssetCtxs` + `15m`/`1h` `candleSnapshot` market data and feature extractor. |
| `bot/predicted_client.py` | Strict crypto-perp `predicted.gg` REST client with persisted monotonic IDs and 422 cap retry. |
| `bot/strategy.py` | Dollar-neutral funding-carry & relative-value pairs engine + risk brakes. |
| `bot/runner.py` | Live/dry-run CLI daemon with structured JSON telemetry. |
| `tests/test_strategy.py` | Unit tests covering neutrality, carry direction, dust filtering, rounding, brakes, and determinism. |

## Usage

No third-party dependencies are required (Python 3 stdlib only).

```bash
# Run unit test suite
python3 -m unittest discover -s tests -v

# Single live dry-run cycle (fetches real Hyperliquid & predicted.gg state, sends no orders)
CT_API_KEY=<your-key> RACE_COMMIT8=<8-hex-sha> python3 bot/runner.py --dry-run --once

# Continuous live race runner (never commit API keys)
CT_API_KEY=<your-key> \
PREDICTED_API_URL=https://api.predicted.gg \
RACE_COMMIT8=<8-hex-sha> \
POLL_INTERVAL_SEC=300 \
STATE_PATH=solaris_state.json \
python3 bot/runner.py
```

## License

MIT — see [LICENSE](LICENSE).
