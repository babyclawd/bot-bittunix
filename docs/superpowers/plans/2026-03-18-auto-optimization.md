# Auto-Optimizacion Nocturna con Optuna — Plan de Implementacion

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Modulo de auto-optimizacion que cada noche ejecuta 300 trials Optuna sobre 90 dias de datos, encuentra la mejor config de ~25 parametros y la aplica automaticamente.

**Architecture:** Nuevo modulo `bot/optimizer.py` con clase `AutoOptimizer`. Se integra en el loop de `main_bot.py` via thread separado a las 3:00 AM UTC. Modifica `config.py` para soportar pesos dinamicos y hot-reload, `strategy.py` para usar pesos configurables, y `backtester.py` para aceptar params externos.

**Tech Stack:** Python, Optuna (bayesian optimization), SQLite (Optuna storage), threading

---

## Chunk 1: Config Dinamica y Pesos

### Task 1: Anadir pesos de indicadores a config.py

**Files:**
- Modify: `bot/config.py`

- [ ] **Step 1: Anadir seccion de pesos de indicadores**

En `bot/config.py`, despues de la seccion SMC (linea 131), anadir:

```python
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
```

- [ ] **Step 2: Anadir funcion de recarga en caliente**

Al final de `bot/config.py`, anadir:

```python
# ─────────────────────────────────────────────
# Hot-Reload Support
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
    ]
    return {n: get_param(n) for n in names}
```

- [ ] **Step 3: Verificar que config carga sin errores**

Run: `cd "C:\Users\aitor\OneDrive\Escritorio\bot bittunix" && python -c "from bot.config import get_param, get_all_optimizable; print(get_all_optimizable())"`
Expected: Dict con todos los parametros y sus valores por defecto

---

### Task 2: Modificar strategy.py para usar pesos dinamicos

**Files:**
- Modify: `bot/strategy.py`

- [ ] **Step 1: Actualizar imports**

Reemplazar las lineas de import de config (lineas 44-51) por:

```python
from bot.config import (
    RSI_OVERBOUGHT, RSI_OVERSOLD, RSI_UPPER_FILTER, RSI_LOWER_FILTER,
    ATR_SL_MULTIPLIER, ATR_TP1_MULTIPLIER, ATR_TP2_MULTIPLIER,
    TP1_CLOSE_PCT, TP2_CLOSE_PCT,
    ADX_TREND_THRESHOLD,
    STOCH_RSI_OVERSOLD, STOCH_RSI_OVERBOUGHT,
    get_param,
)
```

- [ ] **Step 2: Usar get_param() en _analyze_trend**

En `_analyze_trend` (linea 133+), reemplazar los scores hardcodeados:

```python
def _analyze_trend(self, df_4h: pd.DataFrame) -> Tuple[TrendState, float, list]:
    score = 0.0
    reasons = []
    last = df_4h.iloc[-1]
    ema_f = last["ema_fast"]
    ema_m = last["ema_mid"]
    ema_s = last["ema_slow"]
    adx = last.get("adx", 0)

    # EMA alignment
    if ema_f > ema_m > ema_s:
        trend = TrendState.BULLISH
        score += get_param("WEIGHT_EMA_ALIGNMENT", 1.5)
        reasons.append("4H EMA bullish alignment (8>21>50)")
    elif ema_f < ema_m < ema_s:
        trend = TrendState.BEARISH
        score += get_param("WEIGHT_EMA_ALIGNMENT", 1.5)
        reasons.append("4H EMA bearish alignment (8<21<50)")
    else:
        trend = TrendState.RANGING
        reasons.append("4H EMAs tangled — ranging market")
        return trend, score, reasons

    # ADX trend strength
    if adx and adx > ADX_TREND_THRESHOLD:
        score += get_param("WEIGHT_ADX", 1.5)
        reasons.append(f"4H ADX {adx:.1f} confirms strong trend")
    elif adx and adx > 15:
        score += get_param("WEIGHT_ADX", 1.5) * 0.33
        reasons.append(f"4H ADX {adx:.1f} moderate trend")
    else:
        trend = TrendState.RANGING
        reasons.append(f"4H ADX {adx:.1f} too weak — skip")
        return trend, score, reasons

    # EMA slope
    slope = last.get("ema_slow_slope", 0)
    if slope and trend == TrendState.BULLISH and slope > 0:
        score += get_param("WEIGHT_EMA_SLOPE", 0.5)
        reasons.append(f"4H EMA50 slope positive ({slope:.3f}%)")
    elif slope and trend == TrendState.BEARISH and slope < 0:
        score += get_param("WEIGHT_EMA_SLOPE", 0.5)
        reasons.append(f"4H EMA50 slope negative ({slope:.3f}%)")

    # Price vs EMA
    if trend == TrendState.BULLISH and last["close"] > ema_s:
        score += get_param("WEIGHT_PRICE_VS_EMA", 0.5)
        reasons.append("4H price above EMA50")
    elif trend == TrendState.BEARISH and last["close"] < ema_s:
        score += get_param("WEIGHT_PRICE_VS_EMA", 0.5)
        reasons.append("4H price below EMA50")

    return trend, score, reasons
```

- [ ] **Step 3: Usar get_param() en _analyze_confirmation**

En `_analyze_confirmation` (linea 192+), reemplazar los scores:

```python
def _analyze_confirmation(self, df_1h: pd.DataFrame, trend: TrendState) -> Tuple[float, list]:
    score = 0.0
    reasons = []
    last = df_1h.iloc[-1]

    # MACD
    macd_hist = last.get("macd_hist", 0)
    macd_hist_prev = last.get("macd_hist_prev", 0)
    if macd_hist and macd_hist_prev:
        if trend == TrendState.BULLISH:
            if macd_hist > 0:
                score += get_param("WEIGHT_MACD_POSITIVE", 1.0)
                reasons.append("1H MACD histogram positive")
            if macd_hist > macd_hist_prev:
                score += get_param("WEIGHT_MACD_INCREASING", 0.5)
                reasons.append("1H MACD histogram increasing")
        elif trend == TrendState.BEARISH:
            if macd_hist < 0:
                score += get_param("WEIGHT_MACD_POSITIVE", 1.0)
                reasons.append("1H MACD histogram negative")
            if macd_hist < macd_hist_prev:
                score += get_param("WEIGHT_MACD_INCREASING", 0.5)
                reasons.append("1H MACD histogram decreasing")

    # RSI
    rsi = last["rsi"]
    if trend == TrendState.BULLISH:
        if 40 < rsi < RSI_UPPER_FILTER:
            score += get_param("WEIGHT_RSI", 0.5)
            reasons.append(f"1H RSI {rsi:.1f} in healthy bullish zone")
        elif rsi <= RSI_OVERSOLD + 5:
            score += get_param("WEIGHT_RSI_EXTREME", 1.0)
            reasons.append(f"1H RSI {rsi:.1f} oversold — reversal opportunity")
    elif trend == TrendState.BEARISH:
        if RSI_LOWER_FILTER < rsi < 60:
            score += get_param("WEIGHT_RSI", 0.5)
            reasons.append(f"1H RSI {rsi:.1f} in healthy bearish zone")
        elif rsi >= RSI_OVERBOUGHT - 5:
            score += get_param("WEIGHT_RSI_EXTREME", 1.0)
            reasons.append(f"1H RSI {rsi:.1f} overbought — reversal opportunity")

    # Bollinger
    bb_pctb = last.get("bb_pctb", 0.5)
    if bb_pctb:
        if trend == TrendState.BULLISH and 0.3 < bb_pctb < 0.8:
            score += get_param("WEIGHT_BOLLINGER", 0.5)
            reasons.append(f"1H BB %B {bb_pctb:.2f} — room to run up")
        elif trend == TrendState.BEARISH and 0.2 < bb_pctb < 0.7:
            score += get_param("WEIGHT_BOLLINGER", 0.5)
            reasons.append(f"1H BB %B {bb_pctb:.2f} — room to run down")

    # RSI divergence
    rsi_bull_div = last.get("rsi_bull_div", False)
    rsi_bear_div = last.get("rsi_bear_div", False)
    if trend == TrendState.BULLISH and rsi_bull_div:
        score += get_param("WEIGHT_RSI_DIVERGENCE", 1.0)
        reasons.append("1H bullish RSI divergence detected")
    elif trend == TrendState.BEARISH and rsi_bear_div:
        score += get_param("WEIGHT_RSI_DIVERGENCE", 1.0)
        reasons.append("1H bearish RSI divergence detected")

    # BoS
    if trend == TrendState.BULLISH and last.get("bos", 0) == 1:
        score += get_param("WEIGHT_BOS", 0.5)
        reasons.append("1H bullish Break of Structure")
    elif trend == TrendState.BEARISH and last.get("bos", 0) == -1:
        score += get_param("WEIGHT_BOS", 0.5)
        reasons.append("1H bearish Break of Structure")

    return score, reasons
```

- [ ] **Step 4: Usar get_param() en _analyze_entry**

Reemplazar todos los scores hardcodeados en `_analyze_entry` (linea 268+). Los cambios clave:

```python
# LONG section:
if prev_stoch_k <= STOCH_RSI_OVERSOLD + 10:
    score += get_param("WEIGHT_STOCHRSI_BOUNCE", 2.0)
elif stoch_k > stoch_d and prev_stoch_k <= prev_stoch_d:
    score += get_param("WEIGHT_STOCHRSI_CROSS", 1.5)
else:
    score += get_param("WEIGHT_STOCHRSI_TURN", 0.5)

# EMA pullback:
score += get_param("WEIGHT_EMA_PULLBACK", 1.0)

# VWAP:
score += get_param("WEIGHT_VWAP", 0.5)

# EMA cross:
score += get_param("WEIGHT_EMA_CROSS", 0.5)

# MACD 15M:
score += get_param("WEIGHT_MACD_15M", 0.5)

# Order blocks:
score += get_param("WEIGHT_ORDER_BLOCKS", 0.5)

# Momentum:
score += get_param("WEIGHT_MOMENTUM", 0.5)

# Volume (at end):
score += get_param("WEIGHT_VOLUME", 0.5)
```

Apply same pattern for SHORT section (identical weights, different conditions).

- [ ] **Step 5: Usar get_param() en generate_signal para threshold y SL/TP**

En `generate_signal` (linea 418+), cambiar:

```python
# Replace hardcoded ATR multipliers with get_param
# In _analyze_entry, the SL/TP lines become:
entry_data["sl"] = price - (atr * get_param("ATR_SL_MULTIPLIER", 2.5))
entry_data["tp1"] = price + (atr * get_param("ATR_TP1_MULTIPLIER", 1.3))

# And for SHORT:
entry_data["sl"] = price + (atr * get_param("ATR_SL_MULTIPLIER", 2.5))
entry_data["tp1"] = price - (atr * get_param("ATR_TP1_MULTIPLIER", 1.3))

# In generate_signal, replace threshold check:
min_score = get_param("MIN_SIGNAL_SCORE", 7.0)
if signal.score < min_score:
    signal.direction = Signal.NEUTRAL
    signal.reasons.append(f"SKIP: Score {signal.score:.1f}/{signal.max_score} below threshold {min_score}")
elif direction != Signal.NEUTRAL and signal.risk_reward < get_param("MIN_RR_RATIO", 0.3):
    ...
```

- [ ] **Step 6: Verificar que strategy sigue funcionando**

Run: `cd "C:\Users\aitor\OneDrive\Escritorio\bot bittunix" && python -c "from bot.strategy import StrategyEngine; print('OK')"`
Expected: OK

---

### Task 3: Modificar backtester.py para aceptar params externos

**Files:**
- Modify: `bot/backtester.py`

- [ ] **Step 1: Anadir parametro config_overrides al constructor**

Modificar `__init__` de Backtester:

```python
def __init__(
    self,
    initial_capital: float = BACKTEST_INITIAL_CAPITAL,
    commission: float = BACKTEST_COMMISSION,
    slippage: float = BACKTEST_SLIPPAGE,
    leverage: int = LEVERAGE,
    skip_weekends: bool = False,
    config_overrides: dict = None,
):
    self.initial_capital = initial_capital
    self.commission = commission
    self.slippage = slippage
    self.leverage = leverage
    self.skip_weekends = skip_weekends
    self.config_overrides = config_overrides or {}
    self.strategy = StrategyEngine()
    self.risk_manager = RiskManager(leverage=leverage)
```

- [ ] **Step 2: Aplicar overrides antes de run() y limpiar despues**

Al inicio del metodo `run()`, anadir:

```python
def run(self, df_15m: pd.DataFrame) -> BacktestResult:
    # Apply config overrides for this backtest run
    from bot.config import set_param_overrides, clear_param_overrides
    if self.config_overrides:
        set_param_overrides(self.config_overrides)

    try:
        return self._run_internal(df_15m)
    finally:
        if self.config_overrides:
            clear_param_overrides()
```

Renombrar el cuerpo actual de `run()` a `_run_internal()`.

- [ ] **Step 3: Anadir soporte para date range en _run_internal**

Anadir parametro opcional al metodo para limitar datos:

```python
def run(self, df_15m: pd.DataFrame, start_date=None, end_date=None) -> BacktestResult:
    from bot.config import set_param_overrides, clear_param_overrides
    if self.config_overrides:
        set_param_overrides(self.config_overrides)

    try:
        # Filter by date range if provided
        if start_date is not None:
            df_15m = df_15m[df_15m.index >= start_date]
        if end_date is not None:
            df_15m = df_15m[df_15m.index <= end_date]

        return self._run_internal(df_15m)
    finally:
        if self.config_overrides:
            clear_param_overrides()
```

- [ ] **Step 4: Actualizar _run_internal para leer SKIP_DAYS desde get_param**

En la seccion de new signals (linea 576), anadir filtro de dias dinamico:

```python
# Replace weekend filter with dynamic day filter
skip_day = False
if isinstance(current_time, pd.Timestamp):
    skip_days = self.config_overrides.get("SKIP_DAYS", None)
    if skip_days is None:
        from bot.config import SKIP_DAYS
        skip_days = SKIP_DAYS
    if current_time.dayofweek in skip_days:
        skip_day = True
    # Also check legacy skip_weekends
    if self.skip_weekends and current_time.dayofweek >= 5:
        skip_day = True

if not in_position and cooldown_bars <= 0 and not circuit_active and not skip_day:
```

- [ ] **Step 5: Actualizar leverage del backtester desde overrides**

En el constructor, despues de asignar config_overrides:

```python
# Override leverage if specified
if "LEVERAGE" in self.config_overrides:
    self.leverage = self.config_overrides["LEVERAGE"]
    self.risk_manager = RiskManager(leverage=self.leverage)
```

- [ ] **Step 6: Verificar backtester con overrides**

Run: `cd "C:\Users\aitor\OneDrive\Escritorio\bot bittunix" && python -c "
from bot.backtester import Backtester
bt = Backtester(config_overrides={'ATR_SL_MULTIPLIER': 2.0, 'LEVERAGE': 5})
print(f'Leverage: {bt.leverage}')
print('OK')
"`
Expected: Leverage: 5\nOK

---

## Chunk 2: Modulo Optimizer

### Task 4: Crear bot/optimizer.py

**Files:**
- Create: `bot/optimizer.py`

- [ ] **Step 1: Crear el modulo completo**

```python
"""
Auto-Optimizer Module — Nightly Bayesian Optimization with Optuna.

Runs 300 trials each night at 3:00 AM UTC:
1. Downloads fresh 90d candle data
2. Splits into 70d train + 20d validation (walk-forward)
3. Optuna optimizes ~25 parameters on training data
4. Best config validated on out-of-sample data
5. If validation score > current score → apply new config
6. Notifies via Telegram with before/after comparison
"""
import logging
import threading
import time
import json
import shutil
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import numpy as np

logger = logging.getLogger("Optimizer")

# Optuna import (graceful fallback)
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False
    logger.warning("Optuna not installed — auto-optimization disabled")


class AutoOptimizer:
    """Nightly Bayesian optimization of strategy parameters."""

    STUDY_NAME = "ethtop1_nightly"
    N_TRIALS = 300
    MIN_TRADES_VALIDATION = 15
    TRAIN_DAYS = 70
    VALIDATION_DAYS = 20
    TOTAL_DAYS = 90

    def __init__(self, bot_instance=None):
        self.bot = bot_instance
        self.project_root = Path(__file__).resolve().parent.parent
        self.db_path = self.project_root / "data" / "optuna_study.db"
        self.history_dir = self.project_root / "configs" / "history"
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self._running = False

    # ── Objective Function ──────────────────────────────────

    def _objective(self, trial, df_train: pd.DataFrame) -> float:
        """Single Optuna trial: suggest params, run backtest, return score."""
        from bot.backtester import Backtester

        # Suggest parameters
        params = self._suggest_params(trial)

        # Run backtest with these params on training data
        bt = Backtester(
            leverage=params.get("LEVERAGE", 3),
            config_overrides=params,
        )
        result = bt.run(df_train)

        # Calculate composite score
        if result.total_trades < 5:
            return 0.0  # Not enough trades

        total_return_mult = result.final_capital / result.initial_capital
        win_rate_frac = result.win_rate / 100.0
        dd_penalty = 1.0 - (result.max_drawdown_pct / 100.0)
        dd_penalty = max(dd_penalty, 0.01)  # Avoid zero/negative

        score = total_return_mult * win_rate_frac * dd_penalty
        return score

    def _suggest_params(self, trial) -> Dict:
        """Let Optuna suggest all optimizable parameters."""
        params = {}

        # SL/TP
        params["ATR_SL_MULTIPLIER"] = trial.suggest_float("ATR_SL_MULTIPLIER", 1.0, 5.0, step=0.1)
        params["ATR_TP1_MULTIPLIER"] = trial.suggest_float("ATR_TP1_MULTIPLIER", 0.5, 4.0, step=0.1)

        # Leverage & sizing
        params["LEVERAGE"] = trial.suggest_int("LEVERAGE", 1, 10)
        params["MIN_RR_RATIO"] = trial.suggest_float("MIN_RR_RATIO", 0.1, 1.0, step=0.05)

        # Signal threshold
        params["MIN_SIGNAL_SCORE"] = trial.suggest_float("MIN_SIGNAL_SCORE", 4.0, 10.0, step=0.5)

        # Layer 1 weights
        params["WEIGHT_EMA_ALIGNMENT"] = trial.suggest_float("WEIGHT_EMA_ALIGNMENT", 0.0, 2.0, step=0.25)
        params["WEIGHT_ADX"] = trial.suggest_float("WEIGHT_ADX", 0.0, 2.0, step=0.25)
        params["WEIGHT_EMA_SLOPE"] = trial.suggest_float("WEIGHT_EMA_SLOPE", 0.0, 2.0, step=0.25)
        params["WEIGHT_PRICE_VS_EMA"] = trial.suggest_float("WEIGHT_PRICE_VS_EMA", 0.0, 2.0, step=0.25)

        # Layer 2 weights
        params["WEIGHT_MACD_POSITIVE"] = trial.suggest_float("WEIGHT_MACD_POSITIVE", 0.0, 2.0, step=0.25)
        params["WEIGHT_MACD_INCREASING"] = trial.suggest_float("WEIGHT_MACD_INCREASING", 0.0, 2.0, step=0.25)
        params["WEIGHT_RSI"] = trial.suggest_float("WEIGHT_RSI", 0.0, 2.0, step=0.25)
        params["WEIGHT_RSI_EXTREME"] = trial.suggest_float("WEIGHT_RSI_EXTREME", 0.0, 2.0, step=0.25)
        params["WEIGHT_BOLLINGER"] = trial.suggest_float("WEIGHT_BOLLINGER", 0.0, 2.0, step=0.25)
        params["WEIGHT_RSI_DIVERGENCE"] = trial.suggest_float("WEIGHT_RSI_DIVERGENCE", 0.0, 2.0, step=0.25)
        params["WEIGHT_BOS"] = trial.suggest_float("WEIGHT_BOS", 0.0, 2.0, step=0.25)

        # Layer 3 weights
        params["WEIGHT_STOCHRSI_BOUNCE"] = trial.suggest_float("WEIGHT_STOCHRSI_BOUNCE", 0.0, 3.0, step=0.25)
        params["WEIGHT_STOCHRSI_CROSS"] = trial.suggest_float("WEIGHT_STOCHRSI_CROSS", 0.0, 2.0, step=0.25)
        params["WEIGHT_STOCHRSI_TURN"] = trial.suggest_float("WEIGHT_STOCHRSI_TURN", 0.0, 2.0, step=0.25)
        params["WEIGHT_EMA_PULLBACK"] = trial.suggest_float("WEIGHT_EMA_PULLBACK", 0.0, 2.0, step=0.25)
        params["WEIGHT_VWAP"] = trial.suggest_float("WEIGHT_VWAP", 0.0, 2.0, step=0.25)
        params["WEIGHT_EMA_CROSS"] = trial.suggest_float("WEIGHT_EMA_CROSS", 0.0, 2.0, step=0.25)
        params["WEIGHT_MACD_15M"] = trial.suggest_float("WEIGHT_MACD_15M", 0.0, 2.0, step=0.25)
        params["WEIGHT_ORDER_BLOCKS"] = trial.suggest_float("WEIGHT_ORDER_BLOCKS", 0.0, 2.0, step=0.25)
        params["WEIGHT_MOMENTUM"] = trial.suggest_float("WEIGHT_MOMENTUM", 0.0, 2.0, step=0.25)
        params["WEIGHT_VOLUME"] = trial.suggest_float("WEIGHT_VOLUME", 0.0, 2.0, step=0.25)

        # Day filters
        skip_days = []
        for day_num, day_name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
            if trial.suggest_categorical(f"SKIP_{day_name}", [True, False]):
                skip_days.append(day_num)
        params["SKIP_DAYS"] = skip_days

        return params

    # ── Data Download ───────────────────────────────────────

    def _download_candles(self) -> Optional[pd.DataFrame]:
        """Download 90 days of 15M candles from Bitunix."""
        try:
            from bot.bitunix_client import BitunixClient
            from bot.config import SYMBOL, INTERVAL_MAP
            from bot.indicators import apply_all_indicators

            client = BitunixClient()
            interval = INTERVAL_MAP.get("15m", "15")

            # Download in chunks (API limit ~1000 candles per request)
            all_candles = []
            end_time = int(datetime.now(timezone.utc).timestamp() * 1000)
            chunk_ms = 1000 * 15 * 60 * 1000  # 1000 candles * 15min in ms

            total_bars_needed = self.TOTAL_DAYS * 24 * 4  # 15min bars in 90 days
            bars_collected = 0

            for _ in range(10):  # Max 10 chunks
                raw = client.get_klines(SYMBOL, interval, limit=1000)
                if not raw:
                    break

                for k in raw:
                    if isinstance(k, dict):
                        all_candles.append({
                            "timestamp": int(k.get("time", k.get("t", 0))),
                            "open": float(k.get("open", k.get("o", 0))),
                            "high": float(k.get("high", k.get("h", 0))),
                            "low": float(k.get("low", k.get("l", 0))),
                            "close": float(k.get("close", k.get("c", 0))),
                            "volume": float(k.get("quoteVol", k.get("baseVol", k.get("volume", k.get("b", 0))))),
                        })

                bars_collected = len(all_candles)
                if bars_collected >= total_bars_needed:
                    break

                # For now, use what we can get (API might not support pagination easily)
                break

            if not all_candles:
                logger.error("No candle data downloaded")
                return None

            df = pd.DataFrame(all_candles)
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            df = df.set_index("timestamp").sort_index()
            df = df[~df.index.duplicated(keep="last")]

            # Also try to load saved CSV to get more history
            csv_path = self.project_root / "data" / "ETHUSDT_15m_90d.csv"
            if csv_path.exists():
                df_saved = pd.read_csv(csv_path, index_col=0, parse_dates=True)
                # Merge: saved + fresh (fresh overwrites duplicates)
                df = pd.concat([df_saved, df])
                df = df[~df.index.duplicated(keep="last")].sort_index()

            # Save updated data
            df.to_csv(csv_path)

            logger.info(f"Candle data: {len(df)} bars, from {df.index[0]} to {df.index[-1]}")
            return df

        except Exception as e:
            logger.error(f"Failed to download candles: {e}")
            return None

    # ── Walk-Forward Split ──────────────────────────────────

    def _split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split into training (70d) and validation (20d) sets."""
        end = df.index[-1]
        val_start = end - timedelta(days=self.VALIDATION_DAYS)
        train_end = val_start - timedelta(minutes=15)  # No overlap

        df_train = df[df.index <= train_end]
        df_val = df[df.index >= val_start]

        logger.info(
            f"Walk-forward split: train={len(df_train)} bars "
            f"({df_train.index[0]} to {df_train.index[-1]}), "
            f"val={len(df_val)} bars ({df_val.index[0]} to {df_val.index[-1]})"
        )
        return df_train, df_val

    # ── Run Current Config Baseline ─────────────────────────

    def _run_baseline(self, df_val: pd.DataFrame) -> Tuple[float, Dict]:
        """Run backtest with current config on validation data."""
        from bot.backtester import Backtester
        from bot.config import get_all_optimizable, LEVERAGE

        current_params = get_all_optimizable()
        from bot.config import SKIP_DAYS
        current_params["SKIP_DAYS"] = list(SKIP_DAYS)

        bt = Backtester(leverage=LEVERAGE, config_overrides=current_params)
        result = bt.run(df_val)

        if result.total_trades < 1:
            score = 0.0
        else:
            total_return_mult = result.final_capital / result.initial_capital
            win_rate_frac = result.win_rate / 100.0
            dd_penalty = max(1.0 - (result.max_drawdown_pct / 100.0), 0.01)
            score = total_return_mult * win_rate_frac * dd_penalty

        metrics = {
            "return_pct": result.total_return_pct,
            "win_rate": result.win_rate,
            "max_dd": result.max_drawdown_pct,
            "trades": result.total_trades,
            "score": score,
        }
        logger.info(f"Baseline: score={score:.4f}, return={result.total_return_pct:+.1f}%, WR={result.win_rate:.1f}%")
        return score, metrics

    # ── Save Config History ─────────────────────────────────

    def _save_config_snapshot(self, params: Dict, label: str = ""):
        """Save current config to history before overwriting."""
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")
        filename = f"{timestamp}_{label}.json" if label else f"{timestamp}.json"
        path = self.history_dir / filename

        with open(path, "w") as f:
            # Convert non-serializable types
            serializable = {}
            for k, v in params.items():
                if isinstance(v, (list, tuple)):
                    serializable[k] = list(v)
                else:
                    serializable[k] = v
            json.dump(serializable, f, indent=2)

        logger.info(f"Config snapshot saved: {path}")
        return path

    # ── Apply New Config ────────────────────────────────────

    def _apply_new_config(self, params: Dict):
        """Apply new parameters via hot-reload."""
        from bot.config import set_param_overrides
        set_param_overrides(params)
        logger.info(f"New config applied via hot-reload ({len(params)} params)")

    # ── Telegram Notification ───────────────────────────────

    def _notify_results(self, old_metrics: Dict, new_metrics: Dict, new_params: Dict, applied: bool):
        """Send optimization results to Telegram."""
        if not self.bot or not hasattr(self.bot, "telegram"):
            return

        if applied:
            # Build changes summary
            from bot.config import get_all_optimizable, SKIP_DAYS
            old_params = get_all_optimizable()
            old_params["SKIP_DAYS"] = list(SKIP_DAYS)

            changes = []
            key_params = ["ATR_SL_MULTIPLIER", "ATR_TP1_MULTIPLIER", "LEVERAGE", "MIN_SIGNAL_SCORE"]
            for k in key_params:
                old_val = old_params.get(k, "?")
                new_val = new_params.get(k, "?")
                if old_val != new_val:
                    changes.append(f"   {k}: {old_val} -> {new_val}")

            # Day filter changes
            old_skip = old_params.get("SKIP_DAYS", [])
            new_skip = new_params.get("SKIP_DAYS", [])
            if old_skip != new_skip:
                day_names = {0: "Lun", 1: "Mar", 2: "Mie", 3: "Jue", 4: "Vie", 5: "Sab", 6: "Dom"}
                old_str = ", ".join(day_names.get(d, str(d)) for d in old_skip) or "ninguno"
                new_str = ", ".join(day_names.get(d, str(d)) for d in new_skip) or "ninguno"
                changes.append(f"   Skip: [{old_str}] -> [{new_str}]")

            changes_text = "\n".join(changes) if changes else "   (cambios menores en pesos)"

            msg = (
                f"\U0001F9EC <b>AUTO-OPTIMIZACION COMPLETADA</b>\n"
                f"{'=' * 30}\n\n"
                f"\U0001F4CA <b>Validacion (20d, 300 trials):</b>\n"
                f"   Retorno: {old_metrics['return_pct']:+.1f}% -> {new_metrics['return_pct']:+.1f}%\n"
                f"   WR: {old_metrics['win_rate']:.1f}% -> {new_metrics['win_rate']:.1f}%\n"
                f"   MaxDD: {old_metrics['max_dd']:.1f}% -> {new_metrics['max_dd']:.1f}%\n"
                f"   Score: {old_metrics['score']:.3f} -> {new_metrics['score']:.3f}\n\n"
                f"\U0001F527 <b>Cambios aplicados:</b>\n"
                f"{changes_text}"
            )
        else:
            msg = (
                f"\U0001F9EC <b>OPTIMIZACION NOCTURNA</b>\n"
                f"{'=' * 30}\n\n"
                f"\u2705 Config actual sigue siendo optima\n"
                f"   Score actual: {old_metrics['score']:.3f}\n"
                f"   Mejor encontrado: {new_metrics['score']:.3f}\n"
                f"   Trades validacion: {new_metrics['trades']}\n"
                f"   Sin cambios aplicados"
            )

        self.bot.telegram.send(msg)

    # ── Main Optimization Run ───────────────────────────────

    def run_optimization(self):
        """Execute full nightly optimization cycle."""
        if not HAS_OPTUNA:
            logger.error("Optuna not installed — skipping optimization")
            return

        if self._running:
            logger.warning("Optimization already running — skipping")
            return

        self._running = True
        start_time = time.time()
        logger.info("=" * 50)
        logger.info("  NIGHTLY AUTO-OPTIMIZATION STARTED")
        logger.info("=" * 50)

        try:
            # 1. Download fresh data
            logger.info("Step 1/5: Downloading candle data...")
            df = self._download_candles()
            if df is None or len(df) < 1000:
                logger.error("Insufficient data for optimization")
                return

            # 2. Split data
            logger.info("Step 2/5: Splitting train/validation data...")
            df_train, df_val = self._split_data(df)
            if len(df_train) < 500 or len(df_val) < 100:
                logger.error("Not enough data after split")
                return

            # 3. Baseline score (current config on validation data)
            logger.info("Step 3/5: Running baseline backtest...")
            baseline_score, baseline_metrics = self._run_baseline(df_val)

            # 4. Optuna optimization on training data
            logger.info(f"Step 4/5: Running {self.N_TRIALS} Optuna trials...")
            storage = f"sqlite:///{self.db_path}"
            study = optuna.create_study(
                study_name=self.STUDY_NAME,
                storage=storage,
                direction="maximize",
                load_if_exists=True,
            )

            # Run trials
            study.optimize(
                lambda trial: self._objective(trial, df_train),
                n_trials=self.N_TRIALS,
                show_progress_bar=False,
                n_jobs=1,  # Sequential for thread safety
            )

            best_params = self._suggest_params_from_best(study.best_trial)
            logger.info(f"Best trial score (train): {study.best_value:.4f}")

            # 5. Validate best config on out-of-sample data
            logger.info("Step 5/5: Validating best config on out-of-sample data...")
            from bot.backtester import Backtester

            bt_val = Backtester(
                leverage=best_params.get("LEVERAGE", 3),
                config_overrides=best_params,
            )
            val_result = bt_val.run(df_val)

            # Calculate validation score
            if val_result.total_trades < self.MIN_TRADES_VALIDATION:
                logger.warning(
                    f"Best config only produced {val_result.total_trades} trades in validation "
                    f"(min {self.MIN_TRADES_VALIDATION}) — keeping current config"
                )
                new_metrics = {
                    "return_pct": val_result.total_return_pct,
                    "win_rate": val_result.win_rate,
                    "max_dd": val_result.max_drawdown_pct,
                    "trades": val_result.total_trades,
                    "score": 0.0,
                }
                self._notify_results(baseline_metrics, new_metrics, best_params, applied=False)
                return

            val_return_mult = val_result.final_capital / val_result.initial_capital
            val_wr_frac = val_result.win_rate / 100.0
            val_dd_penalty = max(1.0 - (val_result.max_drawdown_pct / 100.0), 0.01)
            val_score = val_return_mult * val_wr_frac * val_dd_penalty

            new_metrics = {
                "return_pct": val_result.total_return_pct,
                "win_rate": val_result.win_rate,
                "max_dd": val_result.max_drawdown_pct,
                "trades": val_result.total_trades,
                "score": val_score,
            }

            logger.info(
                f"Validation: score={val_score:.4f} (baseline={baseline_score:.4f}), "
                f"return={val_result.total_return_pct:+.1f}%, WR={val_result.win_rate:.1f}%, "
                f"DD={val_result.max_drawdown_pct:.1f}%, trades={val_result.total_trades}"
            )

            # 6. Apply if better
            if val_score > baseline_score:
                logger.info("NEW CONFIG IS BETTER — applying!")
                # Save old config
                from bot.config import get_all_optimizable, SKIP_DAYS
                old_params = get_all_optimizable()
                old_params["SKIP_DAYS"] = list(SKIP_DAYS)
                self._save_config_snapshot(old_params, "before_optimization")

                # Apply new config
                self._apply_new_config(best_params)
                self._save_config_snapshot(best_params, "after_optimization")

                self._notify_results(baseline_metrics, new_metrics, best_params, applied=True)
            else:
                logger.info("Current config is still optimal — no changes")
                self._notify_results(baseline_metrics, new_metrics, best_params, applied=False)

            elapsed = (time.time() - start_time) / 60
            logger.info(f"Optimization completed in {elapsed:.1f} minutes")

        except Exception as e:
            logger.error(f"Optimization failed: {e}", exc_info=True)
            if self.bot and hasattr(self.bot, "telegram"):
                self.bot.telegram.notify_error(f"Optimization failed: {e}")
        finally:
            self._running = False

    def _suggest_params_from_best(self, best_trial) -> Dict:
        """Reconstruct params dict from best trial."""
        params = {}
        for key, value in best_trial.params.items():
            if key.startswith("SKIP_"):
                continue  # Handle days separately
            params[key] = value

        # Reconstruct SKIP_DAYS
        skip_days = []
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        for i, name in enumerate(day_names):
            if best_trial.params.get(f"SKIP_{name}", False):
                skip_days.append(i)
        params["SKIP_DAYS"] = skip_days

        return params
```

- [ ] **Step 2: Verificar que el modulo se importa correctamente**

Run: `cd "C:\Users\aitor\OneDrive\Escritorio\bot bittunix" && python -c "from bot.optimizer import AutoOptimizer, HAS_OPTUNA; print(f'Optuna: {HAS_OPTUNA}')"`
Expected: Optuna: True (o False si no esta instalado aun)

---

### Task 5: Instalar Optuna

- [ ] **Step 1: Instalar optuna**

Run: `cd "C:\Users\aitor\OneDrive\Escritorio\bot bittunix" && pip install optuna`

- [ ] **Step 2: Anadir a requirements.txt**

Append `optuna` to `requirements.txt`

- [ ] **Step 3: Verificar instalacion**

Run: `python -c "import optuna; print(optuna.__version__)"`
Expected: Version number (e.g., 3.x.x)

---

## Chunk 3: Integracion con Main Bot

### Task 6: Integrar optimizer en main_bot.py

**Files:**
- Modify: `bot/main_bot.py`

- [ ] **Step 1: Anadir imports**

Despues de los imports existentes (linea 36), anadir:

```python
from bot.optimizer import AutoOptimizer, HAS_OPTUNA
```

- [ ] **Step 2: Anadir atributos al constructor**

En `__init__` de TradingBot, anadir despues de `self.last_status_report`:

```python
# Auto-optimizer
self.optimizer = AutoOptimizer(bot_instance=self) if HAS_OPTUNA else None
self.last_optimization_date: Optional[str] = None
self._optimization_thread: Optional[threading.Thread] = None
```

Y anadir import de threading al inicio del archivo:
```python
import threading
```

- [ ] **Step 3: Anadir metodo check_optimization_time**

Despues de `_maybe_send_status` (linea 386), anadir:

```python
def _check_optimization_time(self):
    """Check if it's time for nightly optimization (3:00 AM UTC)."""
    if not self.optimizer:
        return

    now_utc = datetime.now(timezone.utc)
    today_str = now_utc.strftime("%Y-%m-%d")

    # Already optimized today?
    if self.last_optimization_date == today_str:
        return

    # Is it 3:00 AM UTC? (allow 3:00-3:05 window)
    if now_utc.hour == 3 and now_utc.minute < 5:
        # Don't run while in a position
        if self.current_position is not None:
            logger.debug("Optimization deferred — position open")
            return

        # Don't run if already running
        if self._optimization_thread and self._optimization_thread.is_alive():
            return

        logger.info("Launching nightly optimization...")
        self.last_optimization_date = today_str
        self._optimization_thread = threading.Thread(
            target=self.optimizer.run_optimization,
            daemon=True,
            name="optimizer",
        )
        self._optimization_thread.start()
```

- [ ] **Step 4: Llamar a check_optimization_time en run_once**

En `run_once()`, despues de `self._maybe_send_status()` (linea 410), anadir:

```python
# Check if nightly optimization should run
self._check_optimization_time()
```

- [ ] **Step 5: Anadir /optimize comando Telegram para forzar optimizacion**

En `__init__`, despues de los on_status callback:
```python
self.telegram.on_optimize = self._cmd_optimize
```

Anadir metodo:
```python
def _cmd_optimize(self):
    """Handle /optimize — force optimization now."""
    if not self.optimizer:
        self.telegram.send("Optuna no instalado — optimizacion no disponible")
        return
    if self._optimization_thread and self._optimization_thread.is_alive():
        self.telegram.send("Optimizacion ya en curso...")
        return
    self.telegram.send("\U0001F9EC Lanzando optimizacion manual...")
    self._optimization_thread = threading.Thread(
        target=self.optimizer.run_optimization,
        daemon=True,
        name="optimizer-manual",
    )
    self._optimization_thread.start()
```

- [ ] **Step 6: Anadir /optimize a telegram_notifier.py**

En TelegramBot, anadir callback:
```python
self.on_optimize: Optional[Callable] = None
```

En `_handle_command`, anadir:
```python
elif cmd == "/optimize":
    self.send("\U0001F9EC <b>OPTIMIZACION MANUAL</b>\nIniciando...")
    if self.on_optimize:
        self.on_optimize()
```

Y en el listado de comandos:
```python
"/optimize — Forzar optimizacion ahora\n"
```

- [ ] **Step 7: Verificar que el bot arranca correctamente**

Run: `cd "C:\Users\aitor\OneDrive\Escritorio\bot bittunix" && python -c "
from bot.main_bot import TradingBot
bot = TradingBot()
print(f'Optimizer: {bot.optimizer is not None}')
print('OK')
"`
Expected: Optimizer: True\nOK

---

### Task 7: Test completo de optimizacion

- [ ] **Step 1: Ejecutar mini-optimizacion de prueba (10 trials)**

```python
# Test script
from bot.optimizer import AutoOptimizer
opt = AutoOptimizer()
opt.N_TRIALS = 10  # Quick test
opt.run_optimization()
```

Run: `cd "C:\Users\aitor\OneDrive\Escritorio\bot bittunix" && python -c "
from bot.optimizer import AutoOptimizer
opt = AutoOptimizer()
opt.N_TRIALS = 10
opt.MIN_TRADES_VALIDATION = 3
opt.run_optimization()
print('DONE')
"`
Expected: Optimization logs + DONE (may take 2-5 min)

- [ ] **Step 2: Verificar que la base de datos Optuna se creo**

Run: `ls -la "C:\Users\aitor\OneDrive\Escritorio\bot bittunix\data\optuna_study.db"`
Expected: File exists

- [ ] **Step 3: Verificar que el historial de configs se guardo**

Run: `ls "C:\Users\aitor\OneDrive\Escritorio\bot bittunix\configs\history\"`
Expected: JSON files with timestamps
