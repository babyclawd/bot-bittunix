"""
Technical Indicators Module V2.

Implements:
  - Classic: EMA, RSI, ATR, Bollinger Bands, MACD, ADX, Stochastic RSI
  - Enhanced: VWAP, RSI Divergence, Momentum Score
  - Smart Money Concepts: Order Blocks, Fair Value Gaps, Break of Structure

All functions operate on pandas DataFrames with OHLCV columns.
"""
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional

from bot.config import (
    EMA_FAST, EMA_MID, EMA_SLOW,
    RSI_PERIOD, ATR_PERIOD,
    BB_PERIOD, BB_STD,
    MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    ADX_PERIOD,
    STOCH_RSI_PERIOD, STOCH_RSI_K, STOCH_RSI_D,
    SMC_LOOKBACK, SMC_OB_THRESHOLD, FVG_MIN_GAP_ATR,
)


# ═══════════════════════════════════════════════
#  CLASSIC INDICATORS
# ═══════════════════════════════════════════════

def add_emas(df: pd.DataFrame) -> pd.DataFrame:
    """Add EMA fast/mid/slow columns and EMA slope."""
    df["ema_fast"] = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_mid"] = df["close"].ewm(span=EMA_MID, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()
    # EMA slope (rate of change over 3 bars, normalized by price)
    df["ema_slow_slope"] = (df["ema_slow"] - df["ema_slow"].shift(3)) / df["ema_slow"].shift(3) * 100
    df["ema_fast_slope"] = (df["ema_fast"] - df["ema_fast"].shift(3)) / df["ema_fast"].shift(3) * 100
    return df


def add_rsi(df: pd.DataFrame, period: int = RSI_PERIOD) -> pd.DataFrame:
    """Wilder's RSI calculation."""
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    df["rsi"] = df["rsi"].fillna(50)
    return df


def add_atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.DataFrame:
    """Average True Range using Wilder's smoothing."""
    high = df["high"]
    low = df["low"]
    close_prev = df["close"].shift(1)

    tr1 = high - low
    tr2 = (high - close_prev).abs()
    tr3 = (low - close_prev).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    df["atr"] = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    # ATR percentage (useful for dynamic leverage)
    df["atr_pct"] = df["atr"] / df["close"] * 100
    return df


def add_bollinger(
    df: pd.DataFrame, period: int = BB_PERIOD, std_dev: float = BB_STD
) -> pd.DataFrame:
    """Bollinger Bands."""
    sma = df["close"].rolling(window=period).mean()
    std = df["close"].rolling(window=period).std()
    df["bb_upper"] = sma + std_dev * std
    df["bb_middle"] = sma
    df["bb_lower"] = sma - std_dev * std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_middle"]
    # %B (position within bands, 0=lower, 1=upper)
    bb_range = df["bb_upper"] - df["bb_lower"]
    df["bb_pctb"] = (df["close"] - df["bb_lower"]) / bb_range.replace(0, np.nan)
    return df


def add_volume_profile(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """Volume moving average and relative volume."""
    df["vol_ma"] = df["volume"].rolling(window=period).mean()
    df["rel_volume"] = df["volume"] / df["vol_ma"].replace(0, np.nan)
    return df


def add_macd(
    df: pd.DataFrame,
    fast: int = MACD_FAST,
    slow: int = MACD_SLOW,
    signal: int = MACD_SIGNAL,
) -> pd.DataFrame:
    """MACD indicator."""
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    df["macd_line"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd_line"].ewm(span=signal, adjust=False).mean()
    df["macd_hist"] = df["macd_line"] - df["macd_signal"]
    # MACD histogram direction change
    df["macd_hist_prev"] = df["macd_hist"].shift(1)
    return df


def add_adx(df: pd.DataFrame, period: int = ADX_PERIOD) -> pd.DataFrame:
    """Average Directional Index (ADX) for trend strength."""
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # +DM / -DM
    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    # True Range
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Smoothed with Wilder's
    atr_smooth = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_smooth.replace(0, np.nan))
    minus_di = 100 * (minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_smooth.replace(0, np.nan))

    dx = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan) * 100
    df["adx"] = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    df["plus_di"] = plus_di
    df["minus_di"] = minus_di
    return df


def add_stoch_rsi(
    df: pd.DataFrame,
    rsi_period: int = STOCH_RSI_PERIOD,
    k_period: int = STOCH_RSI_K,
    d_period: int = STOCH_RSI_D,
) -> pd.DataFrame:
    """Stochastic RSI for overbought/oversold timing."""
    rsi = df["rsi"]
    rsi_min = rsi.rolling(window=rsi_period).min()
    rsi_max = rsi.rolling(window=rsi_period).max()
    rsi_range = rsi_max - rsi_min

    stoch_rsi_raw = (rsi - rsi_min) / rsi_range.replace(0, np.nan) * 100
    df["stoch_rsi_k"] = stoch_rsi_raw.rolling(window=k_period).mean()
    df["stoch_rsi_d"] = df["stoch_rsi_k"].rolling(window=d_period).mean()
    df["stoch_rsi_k"] = df["stoch_rsi_k"].fillna(50)
    df["stoch_rsi_d"] = df["stoch_rsi_d"].fillna(50)
    return df


# ═══════════════════════════════════════════════
#  ENHANCED INDICATORS (V2)
# ═══════════════════════════════════════════════

def add_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """
    Volume Weighted Average Price — resets daily.
    Useful as dynamic support/resistance for intraday entries.
    """
    df["vwap"] = np.nan

    if not isinstance(df.index, pd.DatetimeIndex):
        # Fallback: rolling VWAP over 20 bars
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        cum_vol = df["volume"].rolling(window=20, min_periods=1).sum()
        cum_tp_vol = (typical_price * df["volume"]).rolling(window=20, min_periods=1).sum()
        df["vwap"] = cum_tp_vol / cum_vol.replace(0, np.nan)
        return df

    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    tp_vol = typical_price * df["volume"]

    # Group by date for daily VWAP reset
    dates = df.index.date
    for date in np.unique(dates):
        mask = dates == date
        cum_tp_vol = tp_vol[mask].cumsum()
        cum_vol = df["volume"][mask].cumsum()
        df.loc[mask, "vwap"] = cum_tp_vol / cum_vol.replace(0, np.nan)

    df["vwap"] = df["vwap"].ffill()
    return df


def add_rsi_divergence(df: pd.DataFrame, lookback: int = 14) -> pd.DataFrame:
    """
    Detect RSI divergence (bullish and bearish).
    Bullish: price makes lower low, RSI makes higher low
    Bearish: price makes higher high, RSI makes lower high
    """
    df["rsi_bull_div"] = False
    df["rsi_bear_div"] = False

    if len(df) < lookback * 2:
        return df

    price_lows = df["low"].rolling(window=lookback, min_periods=lookback).min()
    price_highs = df["high"].rolling(window=lookback, min_periods=lookback).max()
    rsi_lows = df["rsi"].rolling(window=lookback, min_periods=lookback).min()
    rsi_highs = df["rsi"].rolling(window=lookback, min_periods=lookback).max()

    for i in range(lookback * 2, len(df)):
        # Check previous window
        prev_start = i - lookback * 2
        prev_end = i - lookback
        curr_start = i - lookback
        curr_end = i

        prev_price_low = df["low"].iloc[prev_start:prev_end].min()
        curr_price_low = df["low"].iloc[curr_start:curr_end].min()
        prev_rsi_low = df["rsi"].iloc[prev_start:prev_end].min()
        curr_rsi_low = df["rsi"].iloc[curr_start:curr_end].min()

        prev_price_high = df["high"].iloc[prev_start:prev_end].max()
        curr_price_high = df["high"].iloc[curr_start:curr_end].max()
        prev_rsi_high = df["rsi"].iloc[prev_start:prev_end].max()
        curr_rsi_high = df["rsi"].iloc[curr_start:curr_end].max()

        # Bullish divergence: lower price low + higher RSI low
        if curr_price_low < prev_price_low and curr_rsi_low > prev_rsi_low:
            df.iloc[i, df.columns.get_loc("rsi_bull_div")] = True

        # Bearish divergence: higher price high + lower RSI high
        if curr_price_high > prev_price_high and curr_rsi_high < prev_rsi_high:
            df.iloc[i, df.columns.get_loc("rsi_bear_div")] = True

    return df


def add_momentum_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Composite momentum score combining multiple indicators.
    Range: -100 to +100 (positive = bullish momentum)
    """
    df["momentum_score"] = 0.0

    # RSI component (-50 to +50)
    rsi_component = (df["rsi"] - 50)  # -50 to +50

    # MACD histogram direction
    macd_component = np.where(df.get("macd_hist", pd.Series(0)) > 0, 25, -25)

    # Price vs EMA alignment
    ema_component = np.where(
        df["close"] > df.get("ema_fast", df["close"]),
        np.where(df.get("ema_fast", df["close"]) > df.get("ema_mid", df["close"]), 25, 10),
        np.where(df.get("ema_fast", df["close"]) < df.get("ema_mid", df["close"]), -25, -10),
    )

    df["momentum_score"] = (rsi_component * 0.4 + macd_component * 0.3 +
                            ema_component * 0.3).clip(-100, 100)
    return df


# ═══════════════════════════════════════════════
#  SMART MONEY CONCEPTS (SMC)
# ═══════════════════════════════════════════════

def _is_swing_high(highs: pd.Series, idx: int, lookback: int = 3) -> bool:
    if idx < lookback or idx >= len(highs) - lookback:
        return False
    val = highs.iloc[idx]
    left = highs.iloc[idx - lookback : idx].max()
    right = highs.iloc[idx + 1 : idx + lookback + 1].max()
    return val > left and val > right


def _is_swing_low(lows: pd.Series, idx: int, lookback: int = 3) -> bool:
    if idx < lookback or idx >= len(lows) - lookback:
        return False
    val = lows.iloc[idx]
    left = lows.iloc[idx - lookback : idx].min()
    right = lows.iloc[idx + 1 : idx + lookback + 1].min()
    return val < left and val < right


def detect_structure(df: pd.DataFrame, lookback: int = 3) -> pd.DataFrame:
    """Detect market structure: swing highs/lows and Break of Structure (BoS)."""
    n = len(df)
    df["swing_high"] = np.nan
    df["swing_low"] = np.nan
    df["bos"] = 0

    last_swing_high = np.nan
    last_swing_low = np.nan

    for i in range(lookback, n - lookback):
        if _is_swing_high(df["high"], i, lookback):
            df.iloc[i, df.columns.get_loc("swing_high")] = df["high"].iloc[i]
            last_swing_high = df["high"].iloc[i]

        if _is_swing_low(df["low"], i, lookback):
            df.iloc[i, df.columns.get_loc("swing_low")] = df["low"].iloc[i]
            last_swing_low = df["low"].iloc[i]

        if not np.isnan(last_swing_high) and df["close"].iloc[i] > last_swing_high:
            df.iloc[i, df.columns.get_loc("bos")] = 1
        elif not np.isnan(last_swing_low) and df["close"].iloc[i] < last_swing_low:
            df.iloc[i, df.columns.get_loc("bos")] = -1

    return df


def detect_order_blocks(
    df: pd.DataFrame,
    lookback: int = SMC_LOOKBACK,
    body_ratio_threshold: float = SMC_OB_THRESHOLD,
) -> pd.DataFrame:
    """Detect Order Blocks (OB)."""
    n = len(df)
    df["ob_bull_top"] = np.nan
    df["ob_bull_bottom"] = np.nan
    df["ob_bear_top"] = np.nan
    df["ob_bear_bottom"] = np.nan

    for i in range(2, n):
        if df["bos"].iloc[i] == 1:
            for j in range(i - 1, max(i - lookback, 0), -1):
                o, c = df["open"].iloc[j], df["close"].iloc[j]
                h, l = df["high"].iloc[j], df["low"].iloc[j]
                candle_range = h - l
                if candle_range == 0:
                    continue
                body = abs(c - o)
                is_bearish = c < o
                if is_bearish and (body / candle_range) >= body_ratio_threshold:
                    df.iloc[i, df.columns.get_loc("ob_bull_top")] = h
                    df.iloc[i, df.columns.get_loc("ob_bull_bottom")] = l
                    break

        elif df["bos"].iloc[i] == -1:
            for j in range(i - 1, max(i - lookback, 0), -1):
                o, c = df["open"].iloc[j], df["close"].iloc[j]
                h, l = df["high"].iloc[j], df["low"].iloc[j]
                candle_range = h - l
                if candle_range == 0:
                    continue
                body = abs(c - o)
                is_bullish = c > o
                if is_bullish and (body / candle_range) >= body_ratio_threshold:
                    df.iloc[i, df.columns.get_loc("ob_bear_top")] = h
                    df.iloc[i, df.columns.get_loc("ob_bear_bottom")] = l
                    break

    return df


def detect_fvg(df: pd.DataFrame) -> pd.DataFrame:
    """Detect Fair Value Gaps (FVG)."""
    n = len(df)
    df["fvg_bull_top"] = np.nan
    df["fvg_bull_bottom"] = np.nan
    df["fvg_bear_top"] = np.nan
    df["fvg_bear_bottom"] = np.nan

    min_gap = df.get("atr", pd.Series([0] * n)) * FVG_MIN_GAP_ATR

    for i in range(2, n):
        gap_bottom = df["high"].iloc[i - 2]
        gap_top = df["low"].iloc[i]
        if gap_top > gap_bottom:
            gap_size = gap_top - gap_bottom
            if len(min_gap) > i and gap_size >= min_gap.iloc[i]:
                df.iloc[i, df.columns.get_loc("fvg_bull_top")] = gap_top
                df.iloc[i, df.columns.get_loc("fvg_bull_bottom")] = gap_bottom

        gap_top_bear = df["low"].iloc[i - 2]
        gap_bottom_bear = df["high"].iloc[i]
        if gap_top_bear > gap_bottom_bear:
            gap_size = gap_top_bear - gap_bottom_bear
            if len(min_gap) > i and gap_size >= min_gap.iloc[i]:
                df.iloc[i, df.columns.get_loc("fvg_bear_top")] = gap_top_bear
                df.iloc[i, df.columns.get_loc("fvg_bear_bottom")] = gap_bottom_bear

    return df


# ═══════════════════════════════════════════════
#  MASTER FUNCTION: Apply All Indicators
# ═══════════════════════════════════════════════

def apply_all_indicators(df: pd.DataFrame, include_smc: bool = True) -> pd.DataFrame:
    """Apply all technical indicators and SMC analysis to a DataFrame."""
    df = add_emas(df)
    df = add_rsi(df)
    df = add_atr(df)
    df = add_bollinger(df)
    df = add_volume_profile(df)
    df = add_macd(df)
    df = add_adx(df)
    df = add_stoch_rsi(df)

    # V2 enhancements
    df = add_vwap(df)
    df = add_rsi_divergence(df)
    df = add_momentum_score(df)

    if include_smc:
        df = detect_structure(df)
        df = detect_order_blocks(df)
        df = detect_fvg(df)

    return df
