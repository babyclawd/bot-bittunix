"""
Risk Management Module V2 — Circuit Breakers + Half-Kelly.

Core principles:
  - Multi-target TP with breakeven after TP1
  - Half-Kelly dynamic position sizing
  - Circuit breakers: daily loss, drawdown, consecutive losses
  - Dynamic leverage based on ATR volatility
  - Position sizing based on account risk
"""
import logging
from dataclasses import dataclass
from typing import Optional, List

from bot.config import (
    MAX_RISK_PER_TRADE, MAX_OPEN_POSITIONS, LEVERAGE,
    ATR_SL_MULTIPLIER,
    LEVERAGE_LOW_VOL, LEVERAGE_MID_VOL, LEVERAGE_HIGH_VOL,
    USE_HALF_KELLY, KELLY_LOOKBACK_TRADES,
    MIN_KELLY_FRACTION, MAX_KELLY_FRACTION,
    CIRCUIT_BREAKER_DAILY_LOSS, CIRCUIT_BREAKER_DRAWDOWN,
    CIRCUIT_BREAKER_MAX_DD, MAX_CONSECUTIVE_LOSSES,
    CIRCUIT_BREAKER_COOLDOWN_HOURS,
    TRAILING_ATR_DISTANCE,
    IS_COIN_M, CONTRACT_FACE_VALUE, MIN_CONTRACTS,
)
from bot.strategy import TradeSignal, Signal

logger = logging.getLogger(__name__)


@dataclass
class PositionSizing:
    """Calculated position parameters."""
    quantity: float = 0.0
    notional_value: float = 0.0
    risk_amount: float = 0.0
    margin_required: float = 0.0
    leverage: int = LEVERAGE
    is_valid: bool = False
    rejection_reason: str = ""


@dataclass
class TrailingStopState:
    """Tracks multi-target position management for live trading."""
    tp1_hit: bool = False
    tp2_hit: bool = False
    current_stop: float = 0.0
    highest_price: float = 0.0
    lowest_price: float = 0.0
    breakeven_price: float = 0.0
    tp1_price: float = 0.0
    tp2_price: float = 0.0
    trail_distance: float = 0.0
    side: str = ""
    entry_price: float = 0.0
    sl_distance: float = 0.0
    original_qty: float = 0.0
    remaining_qty: float = 0.0
    realized_pnl: float = 0.0


@dataclass
class CircuitBreakerState:
    """Tracks circuit breaker status."""
    daily_pnl: float = 0.0
    daily_loss_triggered: bool = False
    consecutive_losses: int = 0
    max_consecutive_triggered: bool = False
    peak_capital: float = 0.0
    drawdown_pct: float = 0.0
    drawdown_triggered: bool = False
    max_dd_triggered: bool = False
    paused_until: float = 0.0


class RiskManager:
    """Manages position sizing, circuit breakers, and trailing stops."""

    def __init__(
        self,
        max_risk: float = MAX_RISK_PER_TRADE,
        max_positions: int = MAX_OPEN_POSITIONS,
        leverage: int = LEVERAGE,
    ):
        self.max_risk = max_risk
        self.max_positions = max_positions
        self.leverage = leverage
        self.trailing_stops: dict = {}
        self.circuit_breaker = CircuitBreakerState()
        self.trade_history: List[float] = []

    # ═══════════════════════════════════════════════
    # HALF-KELLY POSITION SIZING
    # ═══════════════════════════════════════════════

    def _calculate_kelly_fraction(self) -> float:
        """
        Calculate Half-Kelly fraction from recent trade history.
        K% = W - (1-W)/R, then use half.
        """
        if not USE_HALF_KELLY or len(self.trade_history) < 10:
            return self.max_risk

        recent = self.trade_history[-KELLY_LOOKBACK_TRADES:]
        wins = [p for p in recent if p > 0]
        losses = [abs(p) for p in recent if p <= 0]

        if not wins or not losses:
            return self.max_risk

        win_rate = len(wins) / len(recent)
        avg_win = sum(wins) / len(wins)
        avg_loss = sum(losses) / len(losses)

        if avg_loss == 0:
            return MAX_KELLY_FRACTION

        rr_ratio = avg_win / avg_loss
        kelly = win_rate - (1 - win_rate) / rr_ratio

        # Half-Kelly for safety
        half_kelly = kelly / 2

        result = max(MIN_KELLY_FRACTION, min(MAX_KELLY_FRACTION, half_kelly))
        return result

    def calculate_position_size(
        self,
        signal: TradeSignal,
        account_balance: float,
        current_open_positions: int = 0,
    ) -> PositionSizing:
        """Calculate position size based on risk parameters and Kelly.

        For USDT-M: balance in USDT, qty in ETH (decimals)
        For Coin-M:  balance in ETH, qty in contracts (integers, min 100)
            Each contract = $1 USD face value
            contracts = balance_eth * price * leverage
            margin = contracts / (price * leverage) in ETH
        """
        sizing = PositionSizing(leverage=self.leverage)

        if current_open_positions >= self.max_positions:
            sizing.rejection_reason = f"Max positions ({self.max_positions}) already open"
            return sizing

        if not signal.is_valid:
            sizing.rejection_reason = "Signal is not valid"
            return sizing

        entry = signal.entry_price
        sl = signal.stop_loss

        if entry <= 0 or sl <= 0:
            sizing.rejection_reason = "Invalid entry or SL price"
            return sizing

        sl_distance = abs(entry - sl)
        sl_pct = sl_distance / entry

        if sl_pct <= 0:
            sizing.rejection_reason = "Stop loss distance is zero"
            return sizing

        risk_fraction = self._calculate_kelly_fraction()

        if self.circuit_breaker.drawdown_triggered:
            risk_fraction *= 0.5

        risk_amount = account_balance * risk_fraction
        sizing.risk_amount = risk_amount

        if IS_COIN_M:
            # Coin-M inverse: balance is in ETH, qty is in contracts
            # Each contract = CONTRACT_FACE_VALUE USD
            # Notional = contracts * face_value (USD)
            # Margin = notional / (price * leverage) in ETH
            balance_usd = account_balance * entry  # Convert ETH balance to USD
            # Max notional the leverage allows (use 99% to leave room for fees)
            max_notional_usd = balance_usd * self.leverage * 0.99
            # Risk-adjusted notional
            notional_usd = min(balance_usd * risk_fraction / sl_pct, max_notional_usd)

            contracts = int(notional_usd / CONTRACT_FACE_VALUE)
            sizing.quantity = float(contracts)
            sizing.notional_value = contracts * CONTRACT_FACE_VALUE
            sizing.margin_required = sizing.notional_value / (entry * self.leverage)  # in ETH

            if contracts < MIN_CONTRACTS:
                logger.warning(
                    f"Contracts {contracts} < min {MIN_CONTRACTS} — "
                    f"balance {account_balance:.6f} ETH may be too low"
                )

            sizing.is_valid = contracts > 0
        else:
            # USDT-M: standard calculation
            notional = risk_amount / sl_pct
            sizing.notional_value = notional

            quantity = notional / entry
            sizing.quantity = quantity

            margin_required = notional / self.leverage
            sizing.margin_required = margin_required

            available_margin = account_balance * 0.95
            if margin_required > available_margin:
                scale = available_margin / margin_required
                sizing.quantity *= scale
                sizing.notional_value *= scale
                sizing.margin_required = available_margin
                sizing.risk_amount *= scale

            sizing.is_valid = sizing.quantity > 0

        return sizing

    def record_trade(self, pnl: float):
        """Record trade P&L for Kelly calculation."""
        self.trade_history.append(pnl)
        if len(self.trade_history) > KELLY_LOOKBACK_TRADES * 2:
            self.trade_history = self.trade_history[-KELLY_LOOKBACK_TRADES:]

    # ═══════════════════════════════════════════════
    # CIRCUIT BREAKERS
    # ═══════════════════════════════════════════════

    def update_circuit_breaker(
        self,
        pnl: float,
        capital: float,
        is_loss: bool = False,
    ):
        """Update circuit breaker state after a trade."""
        cb = self.circuit_breaker

        cb.daily_pnl += pnl
        if capital > 0 and cb.daily_pnl / capital < -CIRCUIT_BREAKER_DAILY_LOSS:
            cb.daily_loss_triggered = True
            logger.warning(f"CIRCUIT BREAKER: Daily loss {cb.daily_pnl:.2f} exceeds limit")

        if is_loss:
            cb.consecutive_losses += 1
            if cb.consecutive_losses >= MAX_CONSECUTIVE_LOSSES:
                cb.max_consecutive_triggered = True
                logger.warning(f"CIRCUIT BREAKER: {cb.consecutive_losses} consecutive losses")
        else:
            cb.consecutive_losses = 0

        cb.peak_capital = max(cb.peak_capital, capital)
        if cb.peak_capital > 0:
            cb.drawdown_pct = (cb.peak_capital - capital) / cb.peak_capital
            if cb.drawdown_pct > CIRCUIT_BREAKER_DRAWDOWN:
                cb.drawdown_triggered = True
            if cb.drawdown_pct > CIRCUIT_BREAKER_MAX_DD:
                cb.max_dd_triggered = True

    def reset_daily(self):
        """Reset daily circuit breaker."""
        self.circuit_breaker.daily_pnl = 0.0
        self.circuit_breaker.daily_loss_triggered = False

    def is_trading_allowed(self) -> bool:
        """Check if trading is allowed by circuit breakers."""
        cb = self.circuit_breaker
        if cb.max_dd_triggered:
            return False
        if cb.daily_loss_triggered:
            return False
        if cb.max_consecutive_triggered:
            return False
        return True

    # ═══════════════════════════════════════════════
    # TRAILING STOP MANAGEMENT (Live Trading)
    # ═══════════════════════════════════════════════

    def init_trailing_stop(
        self,
        position_id: str,
        entry_price: float,
        stop_loss: float,
        tp1_price: float,
        tp2_price: float,
        side: str,
        atr: float,
        quantity: float,
    ) -> TrailingStopState:
        """Initialize multi-target stop for a new position."""
        sl_distance = abs(entry_price - stop_loss)
        trail_distance = atr * TRAILING_ATR_DISTANCE

        state = TrailingStopState(
            tp1_hit=False,
            tp2_hit=False,
            current_stop=stop_loss,
            highest_price=entry_price if side == "BUY" else 0,
            lowest_price=entry_price if side == "SELL" else float("inf"),
            breakeven_price=entry_price,
            tp1_price=tp1_price,
            tp2_price=tp2_price,
            trail_distance=trail_distance,
            side=side,
            entry_price=entry_price,
            sl_distance=sl_distance,
            original_qty=quantity,
            remaining_qty=quantity,
            realized_pnl=0.0,
        )

        self.trailing_stops[position_id] = state
        logger.info(
            f"Multi-target system initialized for {position_id}: "
            f"TP1={tp1_price:.2f}, TP2={tp2_price:.2f}, SL={stop_loss:.2f}"
        )
        return state

    def update_position(
        self, position_id: str, current_price: float
    ) -> dict:
        """
        Update multi-target position. Returns action dict.
        """
        state = self.trailing_stops.get(position_id)
        if state is None:
            return {"action": "none"}

        if state.side == "BUY":
            state.highest_price = max(state.highest_price, current_price)

            if not state.tp1_hit:
                if current_price >= state.tp1_price:
                    from bot.config import TP1_CLOSE_PCT, BREAKEVEN_BUFFER_ATR
                    close_qty = state.original_qty * TP1_CLOSE_PCT
                    state.tp1_hit = True
                    state.remaining_qty -= close_qty
                    state.current_stop = state.entry_price + (state.sl_distance * BREAKEVEN_BUFFER_ATR)
                    return {"action": "close_partial", "qty": close_qty, "reason": "TP1"}

                if current_price <= state.current_stop:
                    return {"action": "close_all", "qty": state.remaining_qty, "reason": "Stop Loss"}
            else:
                trailing_sl = state.highest_price - state.trail_distance
                state.current_stop = max(state.current_stop, trailing_sl)

                if current_price >= state.tp2_price:
                    return {"action": "close_all", "qty": state.remaining_qty, "reason": "TP2"}

                if current_price <= state.current_stop:
                    reason = "Breakeven" if current_price <= state.entry_price * 1.001 else "Trailing"
                    return {"action": "close_all", "qty": state.remaining_qty, "reason": reason}

        elif state.side == "SELL":
            state.lowest_price = min(state.lowest_price, current_price)

            if not state.tp1_hit:
                if current_price <= state.tp1_price:
                    from bot.config import TP1_CLOSE_PCT, BREAKEVEN_BUFFER_ATR
                    close_qty = state.original_qty * TP1_CLOSE_PCT
                    state.tp1_hit = True
                    state.remaining_qty -= close_qty
                    state.current_stop = state.entry_price - (state.sl_distance * BREAKEVEN_BUFFER_ATR)
                    return {"action": "close_partial", "qty": close_qty, "reason": "TP1"}

                if current_price >= state.current_stop:
                    return {"action": "close_all", "qty": state.remaining_qty, "reason": "Stop Loss"}
            else:
                trailing_sl = state.lowest_price + state.trail_distance
                state.current_stop = min(state.current_stop, trailing_sl)

                if current_price <= state.tp2_price:
                    return {"action": "close_all", "qty": state.remaining_qty, "reason": "TP2"}

                if current_price >= state.current_stop:
                    reason = "Breakeven" if current_price >= state.entry_price * 0.999 else "Trailing"
                    return {"action": "close_all", "qty": state.remaining_qty, "reason": reason}

        return {"action": "none"}

    def remove_trailing_stop(self, position_id: str):
        self.trailing_stops.pop(position_id, None)

    def get_dynamic_leverage(self, atr_pct: float) -> int:
        """Dynamic leverage based on current volatility."""
        if atr_pct < 0.02:
            return LEVERAGE_LOW_VOL
        elif atr_pct < 0.04:
            return LEVERAGE_MID_VOL
        else:
            return LEVERAGE_HIGH_VOL
