"""
Synthetic OHLCV Data Generator for Backtesting.

Generates realistic ETH/USDT 15-minute candle data using:
  - Geometric Brownian Motion for trend
  - Mean-reverting volatility (GARCH-like)
  - Realistic intraday volume patterns
  - Regime switching (trending / ranging / volatile)

This is used as a fallback when the Bitunix API is unreachable.
When running on your own machine, the bot will use real API data.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone


def generate_eth_data(
    days: int = 90,
    interval_minutes: int = 15,
    start_price: float = 2800.0,
    annual_volatility: float = 0.75,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic ETHUSDT 15-minute OHLCV data.

    Parameters:
        days: Number of days of data to generate
        interval_minutes: Candle interval in minutes (15 for 15m)
        start_price: Starting ETH price
        annual_volatility: Annualized volatility (~75% for ETH)
        seed: Random seed for reproducibility
    """
    np.random.seed(seed)

    bars_per_day = (24 * 60) // interval_minutes  # 96 for 15m
    total_bars = days * bars_per_day
    dt = interval_minutes / (365.25 * 24 * 60)  # Time step as fraction of year

    # ── Regime switching ────────────────────────────────────
    # States: 0=trending_up, 1=trending_down, 2=ranging, 3=high_vol
    # Transition matrix (rows = from, cols = to)
    transition = np.array([
        [0.92, 0.03, 0.04, 0.01],  # From trending_up
        [0.03, 0.90, 0.05, 0.02],  # From trending_down
        [0.06, 0.06, 0.85, 0.03],  # From ranging
        [0.05, 0.05, 0.10, 0.80],  # From high_vol
    ])

    regime_params = {
        0: {"drift": 0.30, "vol_mult": 0.8},   # Trending up
        1: {"drift": -0.35, "vol_mult": 0.9},   # Trending down
        2: {"drift": 0.0, "vol_mult": 0.6},     # Ranging
        3: {"drift": 0.0, "vol_mult": 1.8},     # High volatility
    }

    # Generate regime sequence
    regimes = np.zeros(total_bars, dtype=int)
    regimes[0] = 2  # Start ranging
    for i in range(1, total_bars):
        probs = transition[regimes[i - 1]]
        regimes[i] = np.random.choice(4, p=probs)

    # ── Price generation (GBM with regime-dependent params) ──
    close_prices = np.zeros(total_bars)
    close_prices[0] = start_price
    vol_base = annual_volatility * np.sqrt(dt)

    for i in range(1, total_bars):
        r = regimes[i]
        drift = regime_params[r]["drift"] * dt
        vol = vol_base * regime_params[r]["vol_mult"]

        # Add autocorrelation in returns (momentum / mean-reversion)
        noise = np.random.normal()
        if i > 1:
            prev_return = (close_prices[i - 1] / close_prices[i - 2]) - 1
            # Slight momentum in trending, mean-reversion in ranging
            if r in (0, 1):
                noise += 0.15 * (prev_return / (vol if vol > 0 else 0.001))
            elif r == 2:
                noise -= 0.10 * (prev_return / (vol if vol > 0 else 0.001))

        ret = drift + vol * noise
        close_prices[i] = close_prices[i - 1] * np.exp(ret)

        # Floor at $100
        close_prices[i] = max(close_prices[i], 100.0)

    # ── Generate OHLCV from close prices ────────────────────
    opens = np.zeros(total_bars)
    highs = np.zeros(total_bars)
    lows = np.zeros(total_bars)
    volumes = np.zeros(total_bars)

    opens[0] = start_price
    for i in range(total_bars):
        if i > 0:
            # Open is close of previous candle with small gap
            gap = np.random.normal(0, vol_base * 0.1) * close_prices[i - 1]
            opens[i] = close_prices[i - 1] + gap

        # Intrabar volatility for high/low
        bar_range = abs(close_prices[i] - opens[i])
        extra_range = abs(np.random.normal(0, vol_base * 0.5)) * close_prices[i]
        total_range = bar_range + extra_range

        high_above = np.random.uniform(0.3, 0.8) * total_range
        low_below = total_range - high_above

        highs[i] = max(opens[i], close_prices[i]) + high_above
        lows[i] = min(opens[i], close_prices[i]) - low_below
        lows[i] = max(lows[i], 50.0)  # Floor

        # Volume: time-of-day pattern + regime-based + noise
        hour = (i % bars_per_day) * interval_minutes / 60
        # Volume peaks at US open (~14:00 UTC) and Asian open (~0:00 UTC)
        vol_tod = 1.0 + 0.4 * np.sin(2 * np.pi * (hour - 14) / 24) + \
                  0.2 * np.sin(2 * np.pi * hour / 24)
        vol_regime = 1.0
        if regimes[i] == 3:
            vol_regime = 2.5
        elif regimes[i] in (0, 1):
            vol_regime = 1.3
        base_vol = 5000  # Base volume in ETH
        volumes[i] = base_vol * vol_tod * vol_regime * np.random.lognormal(0, 0.5)

    # ── Build DataFrame ─────────────────────────────────────
    end_time = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    # Round to nearest 15 minutes
    end_time = end_time.replace(minute=(end_time.minute // 15) * 15)
    start_time = end_time - timedelta(minutes=interval_minutes * total_bars)

    timestamps = pd.date_range(
        start=start_time, periods=total_bars, freq=f"{interval_minutes}min"
    )

    df = pd.DataFrame({
        "open": opens,
        "high": highs,
        "low": lows,
        "close": close_prices,
        "volume": volumes,
    }, index=timestamps)

    # Ensure OHLC consistency
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)

    return df


if __name__ == "__main__":
    df = generate_eth_data()
    print(f"Generated {len(df)} candles")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    print(f"Price range: ${df['low'].min():.2f} - ${df['high'].max():.2f}")
    print(f"\nFirst 5 candles:\n{df.head()}")
    print(f"\nLast 5 candles:\n{df.tail()}")
