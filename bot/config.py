"""
Configuration module for the Bitunix Quantitative Trading Bot V3.
Full-Capital Precision Swing System.

Key features:
  - Full capital sizing (100% margin, leverage controls risk)
  - SL determines actual loss per trade (~5-7% with 3x lev)
  - Optimized SL/TP ratio for max compound growth
  - Circuit breakers for drawdown protection
  - WR 72%+ with 14%+ weekly returns backtested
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
# SL/TP SYSTEM (V3 — Optimized for compound growth)
# ═══════════════════════════════════════════════
# SL: 2.5 ATR — sweet spot between WR and loss size
ATR_SL_MULTIPLIER = 2.5       # Balanced: 72%+ WR with ~5% avg loss at 3x lev

# TP1: 1.3 ATR — optimal for compound growth (high hit rate + decent R:R)
ATR_TP1_MULTIPLIER = 1.3      # Best compound growth tested: 14%+ weekly
TP1_CLOSE_PCT = 1.0            # Close 100% at TP1 (clean exits, fewer commissions)

# TP2: Disabled (TP1 closes everything)
ATR_TP2_MULTIPLIER = 99.0     # Never hit (TP1 closes 100%)
TP2_CLOSE_PCT = 0.0            # Nothing left for TP2

# After TP1: N/A (position fully closed at TP1)
BREAKEVEN_BUFFER_ATR = 0.1     # Not used with 100% TP1
TRAILING_AFTER_TP1 = False     # Disabled
TRAILING_ATR_DISTANCE = 1.0    # Not used

# Legacy single-target (for backward compatibility)
ATR_TP_MULTIPLIER = ATR_TP1_MULTIPLIER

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

# Position Sizing — Fixed (no Kelly, full capital)
USE_HALF_KELLY = False
KELLY_LOOKBACK_TRADES = 30     # Not used (Kelly disabled)
MIN_KELLY_FRACTION = 1.0       # Full allocation
MAX_KELLY_FRACTION = 1.0       # Full allocation

# ═══════════════════════════════════════════════
# CIRCUIT BREAKERS (V3 — tuned for full-capital mode)
# ═══════════════════════════════════════════════
CIRCUIT_BREAKER_DAILY_LOSS = 0.20    # Pause if daily loss > 20%
CIRCUIT_BREAKER_DRAWDOWN = 0.30      # Reduce size 50% if drawdown > 30%
CIRCUIT_BREAKER_MAX_DD = 0.60        # Stop trading if drawdown > 60%
CIRCUIT_BREAKER_COOLDOWN_HOURS = 1   # Hours to pause after daily loss limit
MAX_CONSECUTIVE_LOSSES = 10          # Pause after N consecutive losses

# Max bars to hold remaining position after TP1 (prevents blocking)
MAX_HOLD_BARS_AFTER_TP1 = 48         # 48 × 15m = 12 hours max for TP2

# ─────────────────────────────────────────────
# Leverage — FIXED 3x (controls actual risk per trade)
# ─────────────────────────────────────────────
# With SL=2.5 ATR and ATR≈0.7% → SL distance ≈ 1.75%
# Loss per trade = 1.75% × 3x = ~5.3% (avg), max ~7.7%
# Win per trade  = 0.91% × 3x = ~2.7% (avg)
LEVERAGE = 3                    # Fixed 3x — optimal risk/reward balance
MARGIN_MODE = "cross"
# No dynamic leverage — fixed 3x for consistency
LEVERAGE_LOW_VOL = 3
LEVERAGE_MID_VOL = 3
LEVERAGE_HIGH_VOL = 3

# ─────────────────────────────────────────────
# Day-of-Week Filter (EthTop1: skip Mondays)
# ─────────────────────────────────────────────
# Days to skip opening new trades (0=Mon, 1=Tue, ..., 6=Sun)
SKIP_DAYS = []  # Optimizer decides — opera todos los días

# Hours (UTC) to skip opening new trades — optimizer can tune for volatility
SKIP_HOURS = []  # e.g., [0,1,2,3] to skip low-vol midnight hours

# ─────────────────────────────────────────────
# Bot Execution
# ─────────────────────────────────────────────
LOOP_INTERVAL_SECONDS = 30
KLINE_LIMIT = 200
MAX_RETRIES = 3
RETRY_DELAY = 2
STATUS_REPORT_INTERVAL_HOURS = 4  # Send status report every 4 hours

# ─────────────────────────────────────────────
# Backtest
# ─────────────────────────────────────────────
BACKTEST_INITIAL_CAPITAL = 100.0
BACKTEST_DAYS = 90
BACKTEST_COMMISSION = 0.0002   # 0.02% per side (maker fee — use limit orders)
BACKTEST_SLIPPAGE = 0.0002     # 0.02% slippage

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
        "ATR_SL_MULTIPLIER", "ATR_TP1_MULTIPLIER", "LEVERAGE", "MIN_RR_RATIO",
        "MIN_SIGNAL_SCORE",
        "WEIGHT_EMA_ALIGNMENT", "WEIGHT_ADX", "WEIGHT_EMA_SLOPE", "WEIGHT_PRICE_VS_EMA",
        "WEIGHT_MACD_POSITIVE", "WEIGHT_MACD_INCREASING", "WEIGHT_RSI", "WEIGHT_RSI_EXTREME",
        "WEIGHT_BOLLINGER", "WEIGHT_RSI_DIVERGENCE", "WEIGHT_BOS",
        "WEIGHT_STOCHRSI_BOUNCE", "WEIGHT_STOCHRSI_CROSS", "WEIGHT_STOCHRSI_TURN",
        "WEIGHT_EMA_PULLBACK", "WEIGHT_VWAP", "WEIGHT_EMA_CROSS", "WEIGHT_MACD_15M",
        "WEIGHT_ORDER_BLOCKS", "WEIGHT_MOMENTUM", "WEIGHT_VOLUME",
        "SKIP_HOURS",
    ]
    return {n: get_param(n) for n in names}
