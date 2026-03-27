"""
Configuration module for the Bitunix Quantitative Trading Bot V4.
Full-Capital Precision Swing System with EMA Trailing.

Key features:
  - Full capital sizing (100% margin, dynamic leverage 3-20x)
  - SL 1.5 ATR, TP1 1.0 ATR (close 50%), TP2 5.0 ATR (trailing)
  - EMA15 trailing exit on 15M for post-TP1 remainder
  - Trading hours: 06-14 UTC (backtested +62%, PF 1.35)
  - Circuit breakers for drawdown protection
"""
import os
from dotenv import load_dotenv
from pathlib import Path

# Load .env from project root
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

# ─────────────────────────────────────────────
# API Keys
# ─────────────────────────────────────────────
BITUNIX_API_KEY = os.getenv("BITUNIX_API_KEY", "")
BITUNIX_SECRET_KEY = os.getenv("BITUNIX_SECRET_KEY", "")
BITUNIX_BASE_URL = "https://fapi.bitunix.com"

# ─────────────────────────────────────────────
# Telegram
# ─────────────────────────────────────────────
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# ─────────────────────────────────────────────
# Trading Pair — USDT-M (linear, margined in USDT)
# ─────────────────────────────────────────────
SYMBOL = "ETHUSDT"
MARGIN_COIN = "USDT"
IS_COIN_M = False             # Linear contract (qty in ETH, margin in USDT)
CONTRACT_FACE_VALUE = 1       # Not used for linear contracts
MIN_CONTRACTS = 1             # Not used for linear contracts
QTY_DECIMALS = 3              # ETH qty precision (e.g. 0.001)

# ─────────────────────────────────────────────
# Mode
# ─────────────────────────────────────────────
PAPER_TRADING = os.getenv("PAPER_TRADING", "false").lower() == "true"

# ─────────────────────────────────────────────
# Multi-Timeframe Configuration
# ─────────────────────────────────────────────
TIMEFRAMES = {
    "trend": "4h",       # Higher TF: trend direction
    "confirm": "1h",     # Mid TF: signal confirmation
    "entry": "15m",      # Lower TF: precise entries
}

INTERVAL_MAP = {
    "1m": "1",
    "5m": "5",
    "15m": "15",
    "30m": "30",
    "1h": "60",
    "4h": "240",
    "1d": "1440",
}

# ─────────────────────────────────────────────
# Strategy Parameters
# ─────────────────────────────────────────────
# EMA Periods
EMA_FAST = 8
EMA_MID = 21
EMA_SLOW = 50

# RSI
RSI_PERIOD = 14
RSI_OVERBOUGHT = 70
RSI_OVERSOLD = 30
RSI_UPPER_FILTER = 68   # Don't long if RSI > this (exhaustion)
RSI_LOWER_FILTER = 32   # Don't short if RSI < this

# ATR (for volatility-based stops)
ATR_PERIOD = 14

# ═══════════════════════════════════════════════
# SL/TP SYSTEM (V4 — TP1 fast + 30M EMA trailing)
# ═══════════════════════════════════════════════
# SL: 1.5 ATR — tighter, reduces max loss per trade
ATR_SL_MULTIPLIER = 1.5       # Max loss ~4.5% at 3x lev (was 7.5% at 2.5 ATR)

# TP1: 1.0 ATR — quick 50% close, high hit rate, then breakeven
ATR_TP1_MULTIPLIER = 1.0      # First target: close 50% fast, then trail free
TP1_CLOSE_PCT = 0.5            # Close 50% at TP1, trail the rest

# TP2: 5.0 ATR — safety net if 30M EMA exit doesn't trigger
ATR_TP2_MULTIPLIER = 5.0      # Far target for remaining 50%
TP2_CLOSE_PCT = 0.5            # Close remaining 50% at TP2 (fallback)

# After TP1: exact breakeven SL (no buffer)
BREAKEVEN_BUFFER_ATR = 0.0     # SL = exact entry after TP1 (was 0.1 = entry + 0.25 ATR)
TRAILING_AFTER_TP1 = True      # Enable trailing on remaining qty after TP1
TRAILING_ATR_DISTANCE = 0.8    # Trail distance: 0.8 ATR behind best price

# Pre-TP1 trailing: activate early to protect profits
TRAILING_ACTIVATION_ATR = 0.5  # Activate trailing after 0.5 ATR profit (was 1.0)
TRAILING_MIN_UPDATE_SECS = 60  # Min seconds between exchange SL updates (API throttle)

# EMA trailing exit: close remaining 50% when price crosses EMA on 15M
# Backtested: EMA15 on 15M outperforms ATR trailing and 30M EMA21
EMA_TRAILING_EXIT_PERIOD = 15  # EMA period for trailing exit (on 15M candles)
EMA_TRAILING_EXIT_TF = "15m"   # Timeframe for trailing EMA (use entry TF for speed)
USE_EMA_TRAILING_EXIT = True   # Enable EMA trailing exit for post-TP1 remainder


# Bollinger Bands
BB_PERIOD = 20
BB_STD = 2.0

# MACD
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

# ADX (Average Directional Index)
ADX_PERIOD = 14
ADX_TREND_THRESHOLD = 20    # ADX > 20 = trending market

# Stochastic RSI
STOCH_RSI_PERIOD = 14
STOCH_RSI_K = 3
STOCH_RSI_D = 3
STOCH_RSI_OVERSOLD = 20
STOCH_RSI_OVERBOUGHT = 80

# SMC (Smart Money Concepts)
SMC_LOOKBACK = 50
SMC_OB_THRESHOLD = 0.5
FVG_MIN_GAP_ATR = 0.3

# ─────────────────────────────────────────────
# Indicator Weights (used by strategy scoring)
# ─────────────────────────────────────────────
# Layer 1 — Trend (4H)
WEIGHT_EMA_ALIGNMENT = 1.5
WEIGHT_ADX = 1.5
WEIGHT_EMA_SLOPE = 0.5
WEIGHT_PRICE_VS_EMA = 0.5

# Layer 2 — Confirmation (1H)
WEIGHT_MACD_POSITIVE = 1.0
WEIGHT_MACD_INCREASING = 0.5
WEIGHT_RSI = 0.5
WEIGHT_RSI_EXTREME = 1.0
WEIGHT_BOLLINGER = 0.5
WEIGHT_RSI_DIVERGENCE = 1.0
WEIGHT_BOS = 0.5

# Layer 3 — Entry (15M)
WEIGHT_STOCHRSI_BOUNCE = 2.0
WEIGHT_STOCHRSI_CROSS = 1.5
WEIGHT_STOCHRSI_TURN = 0.5
WEIGHT_EMA_PULLBACK = 1.0
WEIGHT_VWAP = 0.5
WEIGHT_EMA_CROSS = 0.5
WEIGHT_MACD_15M = 0.5
WEIGHT_ORDER_BLOCKS = 0.5
WEIGHT_MOMENTUM = 0.5
WEIGHT_VOLUME = 0.5

# Min signal score threshold
MIN_SIGNAL_SCORE = 7.0

# ─────────────────────────────────────────────
# Risk Management — FULL CAPITAL SIZING
# ─────────────────────────────────────────────
# Full capital mode: position = capital × leverage / price
# Actual loss per trade = SL_distance% × leverage ≈ 5-7% at 3x
MAX_RISK_PER_TRADE = 1.0      # 100% — uses all capital as margin
MAX_OPEN_POSITIONS = 1
MIN_RR_RATIO = 0.3             # Lower threshold: TP1.3/SL2.5 = 0.52 R:R

# Position Sizing — Full capital, no fractional Kelly
KELLY_LOOKBACK_TRADES = 30     # History window for trade_history trimming

# ═══════════════════════════════════════════════
# CIRCUIT BREAKERS (V3 — tuned for full-capital mode)
# ═══════════════════════════════════════════════
CIRCUIT_BREAKER_DAILY_LOSS = 0.10    # Pause if daily loss > 10%
CIRCUIT_BREAKER_DRAWDOWN = 0.20      # Reduce size 50% if drawdown > 20%
CIRCUIT_BREAKER_MAX_DD = 0.40        # Stop trading if drawdown > 40%
CIRCUIT_BREAKER_COOLDOWN_HOURS = 1   # Hours to pause after daily loss limit
MAX_CONSECUTIVE_LOSSES = 10          # Pause after N consecutive losses

# Max bars to hold remaining position after TP1 (prevents blocking)
MAX_HOLD_BARS_AFTER_TP1 = 48         # 48 × 15m = 12 hours max for TP2

# ─────────────────────────────────────────────
# Leverage — Dynamic (3x-20x based on signal confidence)
# ─────────────────────────────────────────────
LEVERAGE = 5                    # Base leverage — overridden by dynamic system
MARGIN_MODE = "cross"
# Dynamic leverage tiers based on signal confidence score
# Higher signal score = more indicators confirmed = higher confidence = more leverage
LEVERAGE_LOW_CONFIDENCE = 3     # Score 7-8: weak signal, conservative
LEVERAGE_MID_CONFIDENCE = 7     # Score 8-10: decent confluence
LEVERAGE_HIGH_CONFIDENCE = 12   # Score 10-12: strong multi-TF alignment
LEVERAGE_MAX_CONFIDENCE = 20    # Score 12+: exceptional, everything aligns
# Volatility adjustments — reduce leverage in high vol, increase in low vol
LEVERAGE_LOW_VOL = 10           # ATR < 2%: calm market, can push leverage
LEVERAGE_MID_VOL = 7            # ATR 2-4%: normal vol
LEVERAGE_HIGH_VOL = 3           # ATR > 4%: violent moves, reduce leverage

# ─────────────────────────────────────────────
# Trading Hours (UTC) — freeze outside this window
# ─────────────────────────────────────────────
# Backtested: 06-14 UTC = +62.2%, PF 1.35, WR 68.6%
# Covers late Asia + full Europe pre-US. US open (14+) is toxic.
TRADING_HOUR_START = 6         # UTC hour to start accepting new trades
TRADING_HOUR_END = 14          # UTC hour to stop accepting new trades (frozen)
USE_TRADING_HOURS = True       # Enable trading hours filter

# ─────────────────────────────────────────────
# Bot Execution
# ─────────────────────────────────────────────
LOOP_INTERVAL_SECONDS = 30
KLINE_LIMIT = 200
MAX_RETRIES = 3
RETRY_DELAY = 2
STATUS_REPORT_INTERVAL_HOURS = 4  # Send status report every 4 hours

# ─────────────────────────────────────────────
# AI Engine — DeepSeek Full Control
# ─────────────────────────────────────────────
AI_ENGINE_ENABLED = True           # Master switch: True = AI decides, False = classic strategy
AI_SHADOW_MODE = True              # Start in shadow mode (no real trades)
AI_SHADOW_DURATION_HOURS = 24      # Hours before auto-switching to live
AI_MIN_TRADES_PER_DAY = 2          # Prompt pressure: minimum daily trades
AI_MAX_DRAWDOWN_PCT = 0.05         # 5% hard stop — bot shuts down
AI_MAX_LEVERAGE = 20               # Max leverage AI can request
AI_MIN_LEVERAGE = 2                # Min leverage
AI_MAX_CALLS_PER_DAY = 30          # API rate limit (24 normal + 6 retries)

# ─────────────────────────────────────────────
# Backtest
# ─────────────────────────────────────────────
BACKTEST_INITIAL_CAPITAL = 100.0
BACKTEST_DAYS = 90
BACKTEST_COMMISSION = 0.0005   # 0.05% per side (taker fee — realistic for market orders)
BACKTEST_SLIPPAGE = 0.0003     # 0.03% slippage

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "bitunix_quant.db"

# ─────────────────────────────────────────────
# Hot-Reload Support (for auto-optimizer)
# ─────────────────────────────────────────────
_OPTIMIZABLE_PARAMS = {}

def get_param(name: str, default=None):
    """Get parameter value, checking overrides first."""
    if name in _OPTIMIZABLE_PARAMS:
        return _OPTIMIZABLE_PARAMS[name]
    return globals().get(name, default)

def set_param_overrides(params: dict):
    """Apply parameter overrides from optimizer (hot-reload)."""
    global _OPTIMIZABLE_PARAMS
    _OPTIMIZABLE_PARAMS = dict(params)

def clear_param_overrides():
    """Clear all overrides, revert to file defaults."""
    global _OPTIMIZABLE_PARAMS
    _OPTIMIZABLE_PARAMS = {}

def get_all_optimizable():
    """Return dict of current effective values for all optimizable params."""
    names = [
        "ATR_SL_MULTIPLIER", "ATR_TP1_MULTIPLIER", "ATR_TP2_MULTIPLIER",
        "TP1_CLOSE_PCT", "TRAILING_ACTIVATION_ATR", "TRAILING_ATR_DISTANCE",
        "LEVERAGE", "MIN_RR_RATIO", "MIN_SIGNAL_SCORE",
        "WEIGHT_EMA_ALIGNMENT", "WEIGHT_ADX", "WEIGHT_EMA_SLOPE", "WEIGHT_PRICE_VS_EMA",
        "WEIGHT_MACD_POSITIVE", "WEIGHT_MACD_INCREASING", "WEIGHT_RSI", "WEIGHT_RSI_EXTREME",
        "WEIGHT_BOLLINGER", "WEIGHT_RSI_DIVERGENCE", "WEIGHT_BOS",
        "WEIGHT_STOCHRSI_BOUNCE", "WEIGHT_STOCHRSI_CROSS", "WEIGHT_STOCHRSI_TURN",
        "WEIGHT_EMA_PULLBACK", "WEIGHT_VWAP", "WEIGHT_EMA_CROSS", "WEIGHT_MACD_15M",
        "WEIGHT_ORDER_BLOCKS", "WEIGHT_MOMENTUM", "WEIGHT_VOLUME",
    ]
    return {n: get_param(n) for n in names}
