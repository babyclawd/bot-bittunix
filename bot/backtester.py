"""
Backtesting Engine V2 — Multi-Target TP System.

Simulates the hybrid strategy on historical data with:
  - Multi-target take profit (TP1 + TP2 + trailing)
  - Breakeven after TP1
  - Realistic commission and slippage
  - Multi-timeframe candle alignment
  - Circuit breakers (daily loss, drawdown)
  - Full position sizing simulation
  - Comprehensive performance metrics

Position State Machine:
  State 0: No position
  State 1: Full position (100%) — waiting for TP1 or SL
  State 2: Partial position (50%) — TP1 hit, SL at breakeven, waiting for TP2/trailing
  State 3: Closed — back to State 0
"""
import numpy as np
import pandas as pd
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from datetime import datetime, timedelta

from bot.config import (
    BACKTEST_INITIAL_CAPITAL, BACKTEST_COMMISSION, BACKTEST_SLIPPAGE,
    LEVERAGE, ATR_SL_MULTIPLIER,
    ATR_TP1_MULTIPLIER, ATR_TP2_MULTIPLIER,
    TP1_CLOSE_PCT, TP2_CLOSE_PCT,
    BREAKEVEN_BUFFER_ATR, TRAILING_AFTER_TP1, TRAILING_ATR_DISTANCE,
    MAX_RISK_PER_TRADE, KLINE_LIMIT,
    CIRCUIT_BREAKER_DAILY_LOSS, CIRCUIT_BREAKER_DRAWDOWN,
    CIRCUIT_BREAKER_MAX_DD, MAX_CONSECUTIVE_LOSSES,
    MAX_HOLD_BARS_AFTER_TP1,
)

# V4 trailing params — import with fallback for backward compat
try:
    from bot.config import TRAILING_ACTIVATION_ATR, TRAILING_PCT_FROM_CLOSE
except ImportError:
    TRAILING_ACTIVATION_ATR = 99.0  # Disabled by default
    TRAILING_PCT_FROM_CLOSE = 0.20
from bot.indicators import apply_all_indicators
from bot.strategy import StrategyEngine, TradeSignal, Signal, TrendState
from bot.risk_manager import RiskManager

logger = logging.getLogger(__name__)


@dataclass
class BacktestTrade:
    entry_time: pd.Timestamp = None
    exit_time: pd.Timestamp = None
    side: str = ""
    entry_price: float = 0.0
    exit_price: float = 0.0
    quantity: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    take_profit_2: float = 0.0
    pnl: float = 0.0
    pnl_pct: float = 0.0
    commission: float = 0.0
    exit_reason: str = ""
    score: float = 0.0
    risk_reward_actual: float = 0.0
    # V2: track partial exits
    tp1_pnl: float = 0.0
    tp2_pnl: float = 0.0
    partial_exits: int = 0


@dataclass
class BacktestResult:
    trades: List[BacktestTrade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=pd.Series)
    initial_capital: float = BACKTEST_INITIAL_CAPITAL
    final_capital: float = 0.0
    total_return_pct: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0
    max_drawdown_pct: float = 0.0
    max_drawdown_duration: int = 0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    avg_risk_reward: float = 0.0
    expectancy: float = 0.0
    longest_win_streak: int = 0
    longest_lose_streak: int = 0
    total_commission: float = 0.0
    trades_per_day: float = 0.0
    # V2 metrics
    avg_win_with_tp2: float = 0.0
    tp1_hit_rate: float = 0.0
    tp2_hit_rate: float = 0.0
    weekly_return_avg: float = 0.0


def resample_to_timeframe(df_15m: pd.DataFrame, target_tf: str) -> pd.DataFrame:
    rule_map = {"1h": "1h", "4h": "4h", "1d": "1D"}
    rule = rule_map.get(target_tf, target_tf)
    resampled = df_15m.resample(rule).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna()
    return resampled


class Backtester:
    """Event-driven backtester V2 with multi-target TP system."""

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
        # Override leverage if specified
        if "LEVERAGE" in self.config_overrides:
            self.leverage = self.config_overrides["LEVERAGE"]
        self.strategy = StrategyEngine()
        self.risk_manager = RiskManager(leverage=self.leverage)

    def _apply_slippage(self, price: float, side: str) -> float:
        if side == "BUY":
            return price * (1 + self.slippage)
        return price * (1 - self.slippage)

    def _calc_commission(self, notional: float) -> float:
        return notional * self.commission

    def run(self, df_15m: pd.DataFrame) -> BacktestResult:
        """Run backtest, applying config overrides if set."""
        from bot.config import set_param_overrides, clear_param_overrides
        if self.config_overrides:
            set_param_overrides(self.config_overrides)
        try:
            return self._run_internal(df_15m)
        finally:
            if self.config_overrides:
                clear_param_overrides()

    def _run_internal(self, df_15m: pd.DataFrame) -> BacktestResult:
        result = BacktestResult(initial_capital=self.initial_capital)
        capital = self.initial_capital
        peak_capital = capital
        equity_history = []
        trades = []

        if not isinstance(df_15m.index, pd.DatetimeIndex):
            df_15m.index = pd.to_datetime(df_15m.index)

        df_1h = resample_to_timeframe(df_15m, "1h")
        df_4h = resample_to_timeframe(df_15m, "4h")

        df_15m = apply_all_indicators(df_15m, include_smc=True)
        df_1h = apply_all_indicators(df_1h, include_smc=True)
        df_4h = apply_all_indicators(df_4h, include_smc=True)

        # Position state machine
        in_position = False
        tp1_hit = False
        current_trade: Optional[BacktestTrade] = None
        remaining_qty = 0.0
        current_sl = 0.0
        trailing_high = 0.0
        trailing_low = float("inf")

        cooldown_bars = 0
        COOLDOWN_PERIOD = 4  # 4 bars = 1 hour
        tp1_hit_bar = 0      # Bar when TP1 was hit (for max hold time)
        trailing_active = False  # V4: trailing SL activated after 1.5 ATR
        trailing_sl_level = 0.0  # V4: current trailing SL (never goes back)

        # Circuit breakers
        daily_pnl = 0.0
        consecutive_losses = 0
        current_day = None
        circuit_paused_until = 0

        warmup = max(60, len(df_15m) // 10)

        logger.info(
            f"Backtesting V2 {len(df_15m)} bars (15m), "
            f"{len(df_1h)} bars (1h), {len(df_4h)} bars (4h)"
        )

        for i in range(warmup, len(df_15m)):
            current_time = df_15m.index[i]
            current_high = df_15m["high"].iloc[i]
            current_low = df_15m["low"].iloc[i]
            bar_open = df_15m["open"].iloc[i]

            # Daily P&L reset
            if isinstance(current_time, pd.Timestamp):
                day = current_time.date()
                if day != current_day:
                    daily_pnl = 0.0
                    current_day = day

            mask_1h = df_1h.index <= current_time
            mask_4h = df_4h.index <= current_time

            if mask_1h.sum() < 30 or mask_4h.sum() < 10:
                equity_history.append(capital)
                continue

            slice_4h = df_4h[mask_4h].iloc[-60:]
            slice_1h = df_1h[mask_1h].iloc[-100:]
            slice_15m = df_15m.iloc[max(0, i - 150) : i + 1]

            # ════════════════════════════════════════════
            # MANAGE OPEN POSITION (Multi-Target V2)
            # ════════════════════════════════════════════
            if in_position and current_trade is not None:
                sl = current_sl
                tp1 = current_trade.take_profit
                tp2 = current_trade.take_profit_2
                entry = current_trade.entry_price
                side = current_trade.side

                if side == "BUY":
                    # ── STATE 1: Full position, waiting for TP1 or SL ──
                    if not tp1_hit:
                        tp1_triggered = current_high >= tp1
                        sl_triggered = current_low <= sl

                        if tp1_triggered and sl_triggered:
                            dist_tp = abs(bar_open - tp1)
                            dist_sl = abs(bar_open - sl)
                            tp1_triggered = dist_tp <= dist_sl
                            sl_triggered = not tp1_triggered

                        if tp1_triggered:
                            # TP1 hit: close TP1_CLOSE_PCT of position
                            close_qty = current_trade.quantity * TP1_CLOSE_PCT
                            exit_price = self._apply_slippage(tp1, "SELL")
                            notional = close_qty * exit_price
                            comm = self._calc_commission(notional)
                            partial_pnl = (exit_price - entry) * close_qty - comm

                            current_trade.tp1_pnl = partial_pnl
                            current_trade.commission += comm
                            current_trade.partial_exits += 1
                            capital += partial_pnl
                            daily_pnl += partial_pnl
                            remaining_qty = current_trade.quantity - close_qty

                            # If TP1 closes 100%, finalize trade immediately
                            if remaining_qty <= 0.000001:
                                current_trade.pnl = partial_pnl
                                current_trade.exit_price = exit_price
                                current_trade.exit_time = current_time
                                current_trade.pnl_pct = (partial_pnl / (entry * current_trade.quantity)) * 100
                                current_trade.exit_reason = "Take Profit"
                                consecutive_losses = 0
                                trades.append(current_trade)
                                in_position = False
                                tp1_hit = False
                                current_trade = None
                                cooldown_bars = COOLDOWN_PERIOD
                                equity_history.append(capital)
                                continue

                            # Move to State 2: partial position
                            tp1_hit = True
                            tp1_hit_bar = i
                            be_buffer = df_15m["atr"].iloc[i] * BREAKEVEN_BUFFER_ATR if "atr" in df_15m.columns else 0
                            current_sl = entry + be_buffer
                            trailing_high = current_high
                            equity_history.append(capital)
                            continue

                        if sl_triggered:
                            # Full SL hit
                            exit_price = self._apply_slippage(sl, "SELL")
                            notional = current_trade.quantity * exit_price
                            comm = self._calc_commission(notional)
                            pnl = (exit_price - entry) * current_trade.quantity - comm - current_trade.commission
                            current_trade.exit_price = exit_price
                            current_trade.exit_time = current_time
                            current_trade.pnl = pnl
                            current_trade.pnl_pct = (pnl / (entry * current_trade.quantity)) * 100
                            current_trade.exit_reason = "Stop Loss"
                            current_trade.commission += comm
                            capital += pnl
                            daily_pnl += pnl
                            consecutive_losses += 1
                            trades.append(current_trade)
                            in_position = False
                            tp1_hit = False
                            current_trade = None
                            cooldown_bars = COOLDOWN_PERIOD
                            equity_history.append(capital)
                            continue

                    # ── STATE 2: 50% remaining after TP1, SL at breakeven, trailing system ──
                    else:
                        current_close = df_15m["close"].iloc[i]
                        current_atr = df_15m["atr"].iloc[i] if "atr" in df_15m.columns else 0

                        # Time-based exit: close at market after MAX_HOLD_BARS_AFTER_TP1
                        bars_since_tp1 = i - tp1_hit_bar
                        if bars_since_tp1 >= MAX_HOLD_BARS_AFTER_TP1:
                            exit_price = self._apply_slippage(current_close, "SELL")
                            notional = remaining_qty * exit_price
                            comm = self._calc_commission(notional)
                            time_pnl = (exit_price - entry) * remaining_qty - comm
                            current_trade.tp2_pnl = time_pnl
                            current_trade.commission += comm
                            total_pnl = current_trade.tp1_pnl + time_pnl
                            current_trade.pnl = total_pnl
                            current_trade.exit_price = exit_price
                            current_trade.exit_time = current_time
                            current_trade.pnl_pct = (total_pnl / (entry * current_trade.quantity)) * 100
                            current_trade.exit_reason = "TP1+TimeExit"
                            capital += time_pnl
                            daily_pnl += time_pnl
                            consecutive_losses = 0
                            trades.append(current_trade)
                            in_position = False
                            tp1_hit = False
                            trailing_active = False
                            current_trade = None
                            cooldown_bars = COOLDOWN_PERIOD
                            equity_history.append(capital)
                            continue

                        # V4: Check if trailing should activate (price passed 1.5 ATR)
                        activation_price = entry + TRAILING_ACTIVATION_ATR * current_atr
                        if not trailing_active and current_high >= activation_price:
                            trailing_active = True
                            # Initialize trailing SL: protect 80% of profit (give back 20%)
                            profit_from_entry = current_close - entry
                            trailing_sl_level = entry + profit_from_entry * (1 - TRAILING_PCT_FROM_CLOSE)
                            # Ensure trailing SL is at least breakeven
                            trailing_sl_level = max(trailing_sl_level, entry)

                        # V4: Update trailing SL if active (never goes back — ratchet)
                        if trailing_active:
                            profit_from_entry = current_close - entry
                            if profit_from_entry > 0:
                                new_trail = entry + profit_from_entry * (1 - TRAILING_PCT_FROM_CLOSE)
                                trailing_sl_level = max(trailing_sl_level, new_trail)  # Never goes back

                        # Determine effective SL
                        if trailing_active:
                            effective_sl = trailing_sl_level
                        else:
                            effective_sl = current_sl  # Breakeven

                        sl_triggered = current_low <= effective_sl

                        if sl_triggered:
                            exit_price = self._apply_slippage(effective_sl, "SELL")
                            notional = remaining_qty * exit_price
                            comm = self._calc_commission(notional)
                            remaining_pnl = (exit_price - entry) * remaining_qty - comm

                            current_trade.tp2_pnl = remaining_pnl
                            current_trade.commission += comm
                            total_pnl = current_trade.tp1_pnl + remaining_pnl
                            current_trade.pnl = total_pnl
                            current_trade.exit_price = exit_price
                            current_trade.exit_time = current_time
                            current_trade.pnl_pct = (total_pnl / (entry * current_trade.quantity)) * 100
                            if trailing_active:
                                current_trade.exit_reason = "TP1+Trail"
                            elif exit_price <= entry * 1.001:
                                current_trade.exit_reason = "TP1+Breakeven"
                            else:
                                current_trade.exit_reason = "TP1+BE_Profit"
                            capital += remaining_pnl
                            daily_pnl += remaining_pnl
                            consecutive_losses = 0  # TP1 already hit, this is a win
                            trades.append(current_trade)
                            in_position = False
                            tp1_hit = False
                            trailing_active = False
                            current_trade = None
                            cooldown_bars = COOLDOWN_PERIOD
                            equity_history.append(capital)
                            continue

                else:  # SHORT
                    if not tp1_hit:
                        tp1_triggered = current_low <= tp1
                        sl_triggered = current_high >= sl

                        if tp1_triggered and sl_triggered:
                            dist_tp = abs(bar_open - tp1)
                            dist_sl = abs(bar_open - sl)
                            tp1_triggered = dist_tp <= dist_sl
                            sl_triggered = not tp1_triggered

                        if tp1_triggered:
                            close_qty = current_trade.quantity * TP1_CLOSE_PCT
                            exit_price = self._apply_slippage(tp1, "BUY")
                            notional = close_qty * exit_price
                            comm = self._calc_commission(notional)
                            partial_pnl = (entry - exit_price) * close_qty - comm

                            current_trade.tp1_pnl = partial_pnl
                            current_trade.commission += comm
                            current_trade.partial_exits += 1
                            capital += partial_pnl
                            daily_pnl += partial_pnl
                            remaining_qty = current_trade.quantity - close_qty

                            # If TP1 closes 100%, finalize trade immediately
                            if remaining_qty <= 0.000001:
                                current_trade.pnl = partial_pnl
                                current_trade.exit_price = exit_price
                                current_trade.exit_time = current_time
                                current_trade.pnl_pct = (partial_pnl / (entry * current_trade.quantity)) * 100
                                current_trade.exit_reason = "Take Profit"
                                consecutive_losses = 0
                                trades.append(current_trade)
                                in_position = False
                                tp1_hit = False
                                current_trade = None
                                cooldown_bars = COOLDOWN_PERIOD
                                equity_history.append(capital)
                                continue

                            tp1_hit = True
                            tp1_hit_bar = i
                            be_buffer = df_15m["atr"].iloc[i] * BREAKEVEN_BUFFER_ATR if "atr" in df_15m.columns else 0
                            current_sl = entry - be_buffer
                            trailing_low = current_low
                            equity_history.append(capital)
                            continue

                        if sl_triggered:
                            exit_price = self._apply_slippage(sl, "BUY")
                            notional = current_trade.quantity * exit_price
                            comm = self._calc_commission(notional)
                            pnl = (entry - exit_price) * current_trade.quantity - comm - current_trade.commission
                            current_trade.exit_price = exit_price
                            current_trade.exit_time = current_time
                            current_trade.pnl = pnl
                            current_trade.pnl_pct = (pnl / (entry * current_trade.quantity)) * 100
                            current_trade.exit_reason = "Stop Loss"
                            current_trade.commission += comm
                            capital += pnl
                            daily_pnl += pnl
                            consecutive_losses += 1
                            trades.append(current_trade)
                            in_position = False
                            tp1_hit = False
                            current_trade = None
                            cooldown_bars = COOLDOWN_PERIOD
                            equity_history.append(capital)
                            continue

                    # ── STATE 2 SHORT: 50% remaining, trailing system ──
                    else:
                        current_close = df_15m["close"].iloc[i]
                        current_atr = df_15m["atr"].iloc[i] if "atr" in df_15m.columns else 0

                        # Time-based exit for SHORT
                        bars_since_tp1 = i - tp1_hit_bar
                        if bars_since_tp1 >= MAX_HOLD_BARS_AFTER_TP1:
                            exit_price = self._apply_slippage(current_close, "BUY")
                            notional = remaining_qty * exit_price
                            comm = self._calc_commission(notional)
                            time_pnl = (entry - exit_price) * remaining_qty - comm
                            current_trade.tp2_pnl = time_pnl
                            current_trade.commission += comm
                            total_pnl = current_trade.tp1_pnl + time_pnl
                            current_trade.pnl = total_pnl
                            current_trade.exit_price = exit_price
                            current_trade.exit_time = current_time
                            current_trade.pnl_pct = (total_pnl / (entry * current_trade.quantity)) * 100
                            current_trade.exit_reason = "TP1+TimeExit"
                            capital += time_pnl
                            daily_pnl += time_pnl
                            consecutive_losses = 0
                            trades.append(current_trade)
                            in_position = False
                            tp1_hit = False
                            trailing_active = False
                            current_trade = None
                            cooldown_bars = COOLDOWN_PERIOD
                            equity_history.append(capital)
                            continue

                        # V4: Check if trailing should activate (price dropped 1.5 ATR below entry)
                        activation_price = entry - TRAILING_ACTIVATION_ATR * current_atr
                        if not trailing_active and current_low <= activation_price:
                            trailing_active = True
                            # Initialize trailing SL: protect 80% of profit (give back 20%)
                            profit_from_entry = entry - current_close
                            trailing_sl_level = entry - profit_from_entry * (1 - TRAILING_PCT_FROM_CLOSE)
                            # Ensure trailing SL is at most breakeven
                            trailing_sl_level = min(trailing_sl_level, entry)

                        # V4: Update trailing SL if active (never goes back for shorts = never goes DOWN)
                        if trailing_active:
                            profit_from_entry = entry - current_close
                            if profit_from_entry > 0:
                                new_trail = entry - profit_from_entry * (1 - TRAILING_PCT_FROM_CLOSE)
                                trailing_sl_level = min(trailing_sl_level, new_trail)  # Never goes back

                        # Determine effective SL
                        if trailing_active:
                            effective_sl = trailing_sl_level
                        else:
                            effective_sl = current_sl  # Breakeven

                        sl_triggered = current_high >= effective_sl

                        if sl_triggered:
                            exit_price = self._apply_slippage(effective_sl, "BUY")
                            notional = remaining_qty * exit_price
                            comm = self._calc_commission(notional)
                            remaining_pnl = (entry - exit_price) * remaining_qty - comm

                            current_trade.tp2_pnl = remaining_pnl
                            current_trade.commission += comm
                            total_pnl = current_trade.tp1_pnl + remaining_pnl
                            current_trade.pnl = total_pnl
                            current_trade.exit_price = exit_price
                            current_trade.exit_time = current_time
                            current_trade.pnl_pct = (total_pnl / (entry * current_trade.quantity)) * 100
                            if trailing_active:
                                current_trade.exit_reason = "TP1+Trail"
                            elif exit_price >= entry * 0.999:
                                current_trade.exit_reason = "TP1+Breakeven"
                            else:
                                current_trade.exit_reason = "TP1+BE_Profit"
                            capital += remaining_pnl
                            daily_pnl += remaining_pnl
                            consecutive_losses = 0
                            trades.append(current_trade)
                            in_position = False
                            tp1_hit = False
                            trailing_active = False
                            current_trade = None
                            cooldown_bars = COOLDOWN_PERIOD
                            equity_history.append(capital)
                            continue

            # ── Cooldown ──
            if cooldown_bars > 0:
                cooldown_bars -= 1

            # ── Circuit Breakers ──
            circuit_active = False

            # Daily loss limit
            if capital > 0 and daily_pnl / capital < -CIRCUIT_BREAKER_DAILY_LOSS:
                circuit_active = True

            # Consecutive losses
            if consecutive_losses >= MAX_CONSECUTIVE_LOSSES:
                circuit_active = True

            # Max drawdown - stop completely
            if peak_capital > 0:
                current_dd = (peak_capital - capital) / peak_capital
                if current_dd >= CIRCUIT_BREAKER_MAX_DD:
                    circuit_active = True

            # Track peak
            peak_capital = max(peak_capital, capital)

            # ── Day filter: configurable via config_overrides or SKIP_DAYS ──
            skip_time = False
            if isinstance(current_time, pd.Timestamp):
                skip_days_list = self.config_overrides.get("SKIP_DAYS", None)
                if skip_days_list is None:
                    from bot.config import SKIP_DAYS
                    skip_days_list = SKIP_DAYS
                if current_time.dayofweek in skip_days_list:
                    skip_time = True
                # Legacy skip_weekends support
                if self.skip_weekends and current_time.dayofweek >= 5:
                    skip_time = True
                # Hour filter (UTC): skip low-volatility hours
                skip_hours_list = self.config_overrides.get("SKIP_HOURS", None)
                if skip_hours_list is None:
                    from bot.config import SKIP_HOURS
                    skip_hours_list = SKIP_HOURS
                if current_time.hour in skip_hours_list:
                    skip_time = True

            # ── New signals ──
            if not in_position and cooldown_bars <= 0 and not circuit_active and not skip_time:
                signal = self.strategy.generate_signal(slice_4h, slice_1h, slice_15m)

                if signal.is_valid:
                    # Dynamic risk based on drawdown
                    risk_pct = MAX_RISK_PER_TRADE
                    if peak_capital > 0:
                        dd = (peak_capital - capital) / peak_capital
                        if dd > CIRCUIT_BREAKER_DRAWDOWN:
                            risk_pct *= 0.5  # Halve risk in drawdown

                    sizing = self.risk_manager.calculate_position_size(
                        signal, capital, 0
                    )
                    if sizing.is_valid:
                        side = "BUY" if signal.direction == Signal.LONG else "SELL"
                        entry_price = self._apply_slippage(signal.entry_price, side)
                        notional = sizing.quantity * entry_price
                        comm = self._calc_commission(notional)

                        current_trade = BacktestTrade(
                            entry_time=current_time,
                            side=side,
                            entry_price=entry_price,
                            quantity=sizing.quantity,
                            stop_loss=signal.stop_loss,
                            take_profit=signal.take_profit,
                            take_profit_2=signal.take_profit_2,
                            commission=comm,
                            score=signal.score,
                        )
                        in_position = True
                        tp1_hit = False
                        trailing_active = False
                        trailing_sl_level = 0.0
                        current_sl = signal.stop_loss
                        remaining_qty = sizing.quantity
                        trailing_high = entry_price
                        trailing_low = entry_price

            equity_history.append(capital)

        # Close remaining position at end
        if in_position and current_trade is not None:
            last_price = df_15m["close"].iloc[-1]
            side = current_trade.side
            close_side = "SELL" if side == "BUY" else "BUY"
            exit_price = self._apply_slippage(last_price, close_side)
            qty_to_close = remaining_qty if tp1_hit else current_trade.quantity
            notional = qty_to_close * exit_price
            comm = self._calc_commission(notional)
            if side == "BUY":
                end_pnl = (exit_price - current_trade.entry_price) * qty_to_close
            else:
                end_pnl = (current_trade.entry_price - exit_price) * qty_to_close
            end_pnl -= comm
            total_pnl = current_trade.tp1_pnl + end_pnl if tp1_hit else end_pnl
            current_trade.exit_price = exit_price
            current_trade.exit_time = df_15m.index[-1]
            current_trade.pnl = total_pnl
            current_trade.pnl_pct = (total_pnl / (current_trade.entry_price * current_trade.quantity)) * 100
            current_trade.exit_reason = "End of Backtest"
            current_trade.commission += comm
            capital += end_pnl
            trades.append(current_trade)

        # ═══════════════════════════════════════════════
        #  CALCULATE METRICS
        # ═══════════════════════════════════════════════
        result.trades = trades
        result.equity_curve = pd.Series(equity_history)
        result.final_capital = capital
        result.total_return_pct = ((capital - self.initial_capital) / self.initial_capital) * 100
        result.total_trades = len(trades)

        if len(df_15m) > 0:
            total_days = (df_15m.index[-1] - df_15m.index[warmup]).total_seconds() / 86400
            result.trades_per_day = len(trades) / max(total_days, 1)

        if trades:
            wins = [t for t in trades if t.pnl > 0]
            losses = [t for t in trades if t.pnl <= 0]
            result.winning_trades = len(wins)
            result.losing_trades = len(losses)
            result.win_rate = len(wins) / len(trades) * 100

            result.avg_win = np.mean([t.pnl for t in wins]) if wins else 0
            result.avg_loss = np.mean([abs(t.pnl) for t in losses]) if losses else 0

            gross_profit = sum(t.pnl for t in wins)
            gross_loss = abs(sum(t.pnl for t in losses))
            result.profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

            result.total_commission = sum(t.commission for t in trades)

            rr_list = []
            for t in trades:
                risk = abs(t.entry_price - t.stop_loss) * t.quantity
                if risk > 0:
                    rr_list.append(t.pnl / risk)
            result.avg_risk_reward = np.mean(rr_list) if rr_list else 0

            result.expectancy = (
                (result.win_rate / 100) * result.avg_win
                - (1 - result.win_rate / 100) * result.avg_loss
            )

            streak = 0
            max_win_streak = 0
            max_lose_streak = 0
            for t in trades:
                if t.pnl > 0:
                    streak = streak + 1 if streak > 0 else 1
                    max_win_streak = max(max_win_streak, streak)
                else:
                    streak = streak - 1 if streak < 0 else -1
                    max_lose_streak = max(max_lose_streak, abs(streak))
            result.longest_win_streak = max_win_streak
            result.longest_lose_streak = max_lose_streak

            # V2: TP hit rates
            tp1_hits = [t for t in trades if t.partial_exits >= 1]
            tp2_hits = [t for t in trades if "TP2" in t.exit_reason]
            result.tp1_hit_rate = len(tp1_hits) / len(trades) * 100 if trades else 0
            result.tp2_hit_rate = len(tp2_hits) / len(trades) * 100 if trades else 0
            result.avg_win_with_tp2 = np.mean([t.pnl for t in tp2_hits]) if tp2_hits else 0

        if len(equity_history) > 0:
            equity = pd.Series(equity_history)
            peak = equity.cummax()
            drawdown = (equity - peak) / peak * 100
            result.max_drawdown_pct = abs(drawdown.min())

            underwater = drawdown < 0
            groups = (~underwater).cumsum()
            if underwater.any():
                durations = underwater.groupby(groups).sum()
                result.max_drawdown_duration = int(durations.max())

            returns = equity.pct_change().dropna()
            if len(returns) > 1 and returns.std() > 0:
                ann_factor = np.sqrt(35040)  # 15-min bars per year
                result.sharpe_ratio = (returns.mean() / returns.std()) * ann_factor
                downside = returns[returns < 0]
                if len(downside) > 0 and downside.std() > 0:
                    result.sortino_ratio = (returns.mean() / downside.std()) * ann_factor

            # Weekly returns
            if len(df_15m) > 0:
                total_days = (df_15m.index[-1] - df_15m.index[warmup]).total_seconds() / 86400
                total_weeks = total_days / 7
                if total_weeks > 0:
                    result.weekly_return_avg = result.total_return_pct / total_weeks

        return result


def format_backtest_report(result: BacktestResult) -> str:
    report = []
    report.append("=" * 60)
    report.append("   BACKTEST V2 — MULTI-TARGET PRECISION SWING")
    report.append("=" * 60)
    report.append(f"  Initial Capital:     ${result.initial_capital:,.2f}")
    report.append(f"  Final Capital:       ${result.final_capital:,.2f}")
    report.append(f"  Total Return:        {result.total_return_pct:+.2f}%")
    report.append(f"  Weekly Return Avg:   {result.weekly_return_avg:+.2f}%")
    report.append(f"  Total Trades:        {result.total_trades}")
    report.append(f"  Trades/Day:          {result.trades_per_day:.1f}")
    report.append("-" * 60)
    report.append(f"  Win Rate:            {result.win_rate:.1f}%")
    report.append(f"  Winning Trades:      {result.winning_trades}")
    report.append(f"  Losing Trades:       {result.losing_trades}")
    report.append(f"  Avg Win:             ${result.avg_win:,.4f}")
    report.append(f"  Avg Loss:            ${result.avg_loss:,.4f}")
    report.append(f"  Profit Factor:       {result.profit_factor:.2f}")
    report.append(f"  Expectancy:          ${result.expectancy:,.4f}")
    report.append("-" * 60)
    report.append(f"  TP1 Hit Rate:        {result.tp1_hit_rate:.1f}%")
    report.append(f"  TP2 Hit Rate:        {result.tp2_hit_rate:.1f}%")
    report.append(f"  Avg Win (TP1+TP2):   ${result.avg_win_with_tp2:,.4f}")
    report.append("-" * 60)
    report.append(f"  Max Drawdown:        {result.max_drawdown_pct:.2f}%")
    report.append(f"  Max DD Duration:     {result.max_drawdown_duration} bars")
    report.append(f"  Sharpe Ratio:        {result.sharpe_ratio:.2f}")
    report.append(f"  Sortino Ratio:       {result.sortino_ratio:.2f}")
    report.append(f"  Avg R:R Actual:      {result.avg_risk_reward:.2f}")
    report.append("-" * 60)
    report.append(f"  Best Win Streak:     {result.longest_win_streak}")
    report.append(f"  Worst Lose Streak:   {result.longest_lose_streak}")
    report.append(f"  Total Commissions:   ${result.total_commission:,.4f}")
    report.append("=" * 60)

    if result.trades:
        reasons = {}
        for t in result.trades:
            reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
        report.append("  EXIT REASONS:")
        for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
            pct = count / result.total_trades * 100
            report.append(f"    {reason:20s}: {count:4d} ({pct:.1f}%)")
        report.append("=" * 60)

    return "\n".join(report)
