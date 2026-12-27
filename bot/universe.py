"""Contract specifications and Decimal precision helpers for Hyperliquid perpetuals."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
from typing import Iterable


@dataclass(frozen=True)
class PerpSpec:
    """Static contract specification for a predicted.gg Hyperliquid perpetual."""

    symbol: str
    coin: str
    min_qty: Decimal
    qty_increment: Decimal
    decimals: int


PERP_SPECS: tuple[PerpSpec, ...] = (
    PerpSpec(
        symbol="BTC-PERP.HYPERLIQUID",
        coin="BTC",
        min_qty=Decimal("0.00001"),
        qty_increment=Decimal("0.00001"),
        decimals=5,
    ),
    PerpSpec(
        symbol="ETH-PERP.HYPERLIQUID",
        coin="ETH",
        min_qty=Decimal("0.0001"),
        qty_increment=Decimal("0.0001"),
        decimals=4,
    ),
    PerpSpec(
        symbol="SOL-PERP.HYPERLIQUID",
        coin="SOL",
        min_qty=Decimal("0.01"),
        qty_increment=Decimal("0.01"),
        decimals=2,
    ),
    PerpSpec(
        symbol="XRP-PERP.HYPERLIQUID",
        coin="XRP",
        min_qty=Decimal("1"),
        qty_increment=Decimal("1"),
        decimals=0,
    ),
    PerpSpec(
        symbol="HYPE-PERP.HYPERLIQUID",
        coin="HYPE",
        min_qty=Decimal("0.01"),
        qty_increment=Decimal("0.01"),
        decimals=2,
    ),
    PerpSpec(
        symbol="NEAR-PERP.HYPERLIQUID",
        coin="NEAR",
        min_qty=Decimal("0.1"),
        qty_increment=Decimal("0.1"),
        decimals=1,
    ),
    PerpSpec(
        symbol="ZEC-PERP.HYPERLIQUID",
        coin="ZEC",
        min_qty=Decimal("0.01"),
        qty_increment=Decimal("0.01"),
        decimals=2,
    ),
)

PERP_UNIVERSE: dict[str, PerpSpec] = {spec.symbol: spec for spec in PERP_SPECS}
COIN_TO_SYMBOL: dict[str, str] = {spec.coin: spec.symbol for spec in PERP_SPECS}
ALL_PERP_SYMBOLS: tuple[str, ...] = tuple(spec.symbol for spec in PERP_SPECS)

# Dust filter threshold in USD to avoid unclosable sub-minimum residuals.
MIN_ACTIONABLE_USD: float = 5.0


def get_spec(symbol: str) -> PerpSpec:
    """Return the PerpSpec for symbol, rejecting any spot or unsupported contract."""
    if symbol not in PERP_UNIVERSE:
        raise ValueError(
            f"Unsupported or non-perpetual symbol {symbol!r}; "
            f"only crypto perpetuals in PERP_UNIVERSE are allowed"
        )
    return PERP_UNIVERSE[symbol]


def is_perp_symbol(symbol: str) -> bool:
    """True strictly when symbol is one of the 7 allowed Hyperliquid perpetuals."""
    return symbol in PERP_UNIVERSE


def to_decimal(value: Decimal | float | int | str) -> Decimal:
    """Convert numeric input to exact Decimal without binary float noise."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    return Decimal(str(value))


def floor_to_increment(symbol: str, qty: Decimal | float | int | str) -> Decimal:
    """Floor a non-negative quantity to the contract's exact qty_increment."""
    spec = get_spec(symbol)
    raw = to_decimal(qty)
    if raw <= Decimal("0"):
        return Decimal("0").quantize(spec.qty_increment)
    steps = (raw / spec.qty_increment).to_integral_value(rounding=ROUND_DOWN)
    return (steps * spec.qty_increment).quantize(spec.qty_increment)


def format_qty(symbol: str, qty: Decimal | float | int | str) -> str:
    """Format a floored quantity as a plain fixed-point decimal string."""
    spec = get_spec(symbol)
    floored = floor_to_increment(symbol, qty)
    return f"{floored:.{spec.decimals}f}"


def is_actionable_qty(symbol: str, signed_qty: Decimal | float | str, market_value: float) -> bool:
    """Check whether a long or short position meets both min_qty and $5 notional."""
    if symbol not in PERP_UNIVERSE:
        return False
    spec = PERP_UNIVERSE[symbol]
    qty_abs = abs(to_decimal(signed_qty))
    return qty_abs >= spec.min_qty and abs(float(market_value)) >= MIN_ACTIONABLE_USD


def validate_symbol_list(symbols: Iterable[str]) -> list[str]:
    """Validate and deduplicate a list of perp symbols."""
    seen: set[str] = set()
    result: list[str] = []
    for sym in symbols:
        cleaned = sym.strip()
        if not cleaned:
            continue
        get_spec(cleaned)
        if cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    if not result:
        raise ValueError("Symbol universe cannot be empty")
    return result
