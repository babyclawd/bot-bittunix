"""
Risk Management Module V2 — Circuit Breakers + Trailing Stops.

Core principles:
  - Multi-target TP with breakeven after TP1
  - Full-capital position sizing (100% margin)
  - Circuit breakers: daily loss, drawdown, consecutive losses
  - Dynamic leverage based on ATR volatility
  - Pre/post-TP1 trailing stop management
"""
import logging
from dataclasses import dataclass
from typing import Optional, List

from bot.config import (
    MAX_RISK_PER_TRADE, MAX_OPEN_POSITIONS, LEVERAGE,
    ATR_SL_MULTIPLIER,
    LEVERAGE_LOW_VOL, LEVERAGE_MID_VOL, LEVERAGE_HIGH_VOL,
    KELLY_LOOKBACK_TRADES,
    CIRCUIT_BREAKER_DAILY_LOSS, CIRCUIT_BREAKER_DRAWDOWN,
    CIRCUIT_BREAKER_MAX_DD, MAX_CONSECUTIVE_LOSSES,
    CIRCUIT_BREAKER_COOLDOWN_HOURS,
    TRAILING_ATR_DISTANCE, TRAILING_ACTIVATION_ATR,
    TRAILING_MIN_UPDATE_SECS,
    IS_COIN_M, CONTRACT_FACE_VALUE, MIN_CONTRACTS,
    AI_MAX_DRAWDOWN_PCT,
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
    trailing_active: bool = False          # NEW: trailing activated (pre or post TP1)
    current_stop: float = 0.0
    highest_price: float = 0.0
    lowest_price: float = 0.0
    breakeven_price: float = 0.0
    tp1_price: float = 0.0
    tp2_price: float = 0.0
    trail_distance: float = 0.0
    activation_price: float = 0.0          # NEW: price at which trailing activates
    side: str = ""
    entry_price: float = 0.0
    sl_distance: float = 0.0
    atr: float = 0.0                       # NEW: stored ATR for dynamic calcs
    original_qty: float = 0.0
    remaining_qty: float = 0.0
    realized_pnl: float = 0.0
    last_sl_update_time: float = 0.0       # NEW: timestamp of last exchange SL update
    ema_exit_triggered: bool = False       # True when 30M EMA exit has been executed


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
    # POSITION SIZING
    # ═══════════════════════════════════════════════

    def calculate_position_size(
        self,
        signal: TradeSignal,
        account_balance: float,
        current_open_positions: int = 0,
    ) -> PositionSizing:
        """Calculate position size based on risk parameters.

        For USDT-M: balance in USDT, qty in ETH (decimals)
        For Coin-M:  balance in ETH, qty in contracts (integers)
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

        risk_fraction = self.max_risk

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
        """Record trade P&L for history tracking."""
        self.trade_history.append(pnl)
        if len(self.trade_history) > KELLY_LOOKBACK_TRADES * 2:
            self.trade_history = self.trade_history[-KELLY_LOOKBACK_TRADES:]

    def check_max_drawdown(self, current_balance: float, peak_balance: float) -> bool:
        """Return True if drawdown >= AI_MAX_DRAWDOWN_PCT (hard stop)."""
        if peak_balance <= 0:
            return False
        drawdown = (peak_balance - current_balance) / peak_balance
        return drawdown >= AI_MAX_DRAWDOWN_PCT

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

        # Calculate activation price: entry ± TRAILING_ACTIVATION_ATR * ATR
        if side == "BUY":
            activation_price = entry_price + (TRAILING_ACTIVATION_ATR * atr)
        else:
            activation_price = entry_price - (TRAILING_ACTIVATION_ATR * atr)

        state = TrailingStopState(
            tp1_hit=False,
            tp2_hit=False,
            trailing_active=False,
            current_stop=stop_loss,
            highest_price=entry_price if side == "BUY" else 0,
            lowest_price=entry_price if side == "SELL" else float("inf"),
            breakeven_price=entry_price,
            tp1_price=tp1_price,
            tp2_price=tp2_price,
            trail_distance=trail_distance,
            activation_price=activation_price,
            side=side,
            entry_price=entry_price,
            sl_distance=sl_distance,
            atr=atr,
            original_qty=quantity,
            remaining_qty=quantity,
            realized_pnl=0.0,
            last_sl_update_time=0.0,
        )

        self.trailing_stops[position_id] = state
        logger.info(
            f"Trailing system initialized for {position_id}: "
            f"TP1={tp1_price:.2f}, TP2={tp2_price:.2f}, SL={stop_loss:.2f}, "
            f"Trail activation={activation_price:.2f} ({TRAILING_ACTIVATION_ATR} ATR), "
            f"Trail distance={trail_distance:.2f} ({TRAILING_ATR_DISTANCE} ATR)"
        )
        return state

    def update_position(
        self, position_id: str, current_price: float
    ) -> dict:
        """
        Update multi-target position. Returns action dict.

        Possible actions:
          - {"action": "none"}                             — no change
          - {"action": "update_sl", "new_sl": float}       — move SL on exchange
          - {"action": "close_partial", "qty": float, "reason": str}  — close part at TP1
          - {"action": "close_all", "qty": float, "reason": str}     — close everything
        """
        import time as _time

        state = self.trailing_stops.get(position_id)
        if state is None:
            return {"action": "none"}

        now = _time.time()

        if state.side == "BUY":
            state.highest_price = max(state.highest_price, current_price)

            if not state.tp1_hit:
                # ── PRE-TP1: Check trailing activation ──
                if not state.trailing_active and current_price >= state.activation_price:
                    state.trailing_active = True
                    logger.info(
                        f"TRAILING ACTIVATED (pre-TP1) at ${current_price:.2f} "
                        f"(activation threshold: ${state.activation_price:.2f})"
                    )

                # ── PRE-TP1: Update trailing SL if active ──
                if state.trailing_active:
                    new_sl = state.highest_price - state.trail_distance
                    # Ratchet: never lower the SL
                    new_sl = max(new_sl, state.current_stop)
                    # Ensure at least breakeven
                    new_sl = max(new_sl, state.entry_price)

                    if new_sl > state.current_stop:
                        old_sl = state.current_stop
                        state.current_stop = new_sl
                        # Throttle API updates
                        if now - state.last_sl_update_time >= TRAILING_MIN_UPDATE_SECS:
                            state.last_sl_update_time = now
                            return {"action": "update_sl", "new_sl": new_sl}

                # ── PRE-TP1: Check TP1 hit ──
                if current_price >= state.tp1_price:
                    from bot.config import TP1_CLOSE_PCT, BREAKEVEN_BUFFER_ATR
                    close_qty = state.original_qty * TP1_CLOSE_PCT
                    state.tp1_hit = True
                    state.remaining_qty -= close_qty
                    # Move SL to breakeven + buffer
                    be_sl = state.entry_price + (state.sl_distance * BREAKEVEN_BUFFER_ATR)
                    state.current_stop = max(state.current_stop, be_sl)
                    state.trailing_active = True  # Ensure trailing is on after TP1
                    if state.remaining_qty <= 0.000001:
                        return {"action": "close_all", "qty": state.original_qty, "reason": "TP1 (100%)"}
                    return {"action": "close_partial", "qty": close_qty, "reason": "TP1"}

                # ── PRE-TP1: Check SL hit ──
                if current_price <= state.current_stop:
                    return {"action": "close_all", "qty": state.remaining_qty, "reason": "Stop Loss"}

            else:
                # ── POST-TP1: Trailing on remaining quantity ──
                trailing_sl = state.highest_price - state.trail_distance
                trailing_sl = max(trailing_sl, state.current_stop)  # Ratchet
                trailing_sl = max(trailing_sl, state.entry_price)   # At least breakeven

                if trailing_sl > state.current_stop:
                    state.current_stop = trailing_sl
                    if now - state.last_sl_update_time >= TRAILING_MIN_UPDATE_SECS:
                        state.last_sl_update_time = now
                        return {"action": "update_sl", "new_sl": trailing_sl}

                if current_price >= state.tp2_price:
                    return {"action": "close_all", "qty": state.remaining_qty, "reason": "TP2"}

                if current_price <= state.current_stop:
                    reason = "Breakeven" if current_price <= state.entry_price * 1.001 else "Trailing"
                    return {"action": "close_all", "qty": state.remaining_qty, "reason": reason}

        elif state.side == "SELL":
            state.lowest_price = min(state.lowest_price, current_price)

            if not state.tp1_hit:
                # ── PRE-TP1: Check trailing activation ──
                if not state.trailing_active and current_price <= state.activation_price:
                    state.trailing_active = True
                    logger.info(
                        f"TRAILING ACTIVATED (pre-TP1) at ${current_price:.2f} "
                        f"(activation threshold: ${state.activation_price:.2f})"
                    )

                # ── PRE-TP1: Update trailing SL if active ──
                if state.trailing_active:
                    new_sl = state.lowest_price + state.trail_distance
                    # Ratchet: never raise the SL for shorts
                    new_sl = min(new_sl, state.current_stop)
                    # Ensure at least breakeven
                    new_sl = min(new_sl, state.entry_price)

                    if new_sl < state.current_stop:
                        state.current_stop = new_sl
                        if now - state.last_sl_update_time >= TRAILING_MIN_UPDATE_SECS:
                            state.last_sl_update_time = now
                            return {"action": "update_sl", "new_sl": new_sl}

                # ── PRE-TP1: Check TP1 hit ──
                if current_price <= state.tp1_price:
                    from bot.config import TP1_CLOSE_PCT, BREAKEVEN_BUFFER_ATR
                    close_qty = state.original_qty * TP1_CLOSE_PCT
                    state.tp1_hit = True
                    state.remaining_qty -= close_qty
                    be_sl = state.entry_price - (state.sl_distance * BREAKEVEN_BUFFER_ATR)
                    state.current_stop = min(state.current_stop, be_sl)
                    state.trailing_active = True
                    if state.remaining_qty <= 0.000001:
                        return {"action": "close_all", "qty": state.original_qty, "reason": "TP1 (100%)"}
                    return {"action": "close_partial", "qty": close_qty, "reason": "TP1"}

                # ── PRE-TP1: Check SL hit ──
                if current_price >= state.current_stop:
                    return {"action": "close_all", "qty": state.remaining_qty, "reason": "Stop Loss"}

            else:
                # ── POST-TP1: Trailing on remaining quantity ──
                trailing_sl = state.lowest_price + state.trail_distance
                trailing_sl = min(trailing_sl, state.current_stop)  # Ratchet
                trailing_sl = min(trailing_sl, state.entry_price)   # At least breakeven

                if trailing_sl < state.current_stop:
                    state.current_stop = trailing_sl
                    if now - state.last_sl_update_time >= TRAILING_MIN_UPDATE_SECS:
                        state.last_sl_update_time = now
                        return {"action": "update_sl", "new_sl": trailing_sl}

                if current_price <= state.tp2_price:
                    return {"action": "close_all", "qty": state.remaining_qty, "reason": "TP2"}

                if current_price >= state.current_stop:
                    reason = "Breakeven" if current_price >= state.entry_price * 0.999 else "Trailing"
                    return {"action": "close_all", "qty": state.remaining_qty, "reason": reason}

        return {"action": "none"}

    def remove_trailing_stop(self, position_id: str):
        self.trailing_stops.pop(position_id, None)

    def get_dynamic_leverage(self, atr_pct: float, signal_score: float = 0.0) -> int:
        """
        Dynamic leverage based on signal confidence AND volatility.

        Two factors determine leverage:
        1. Signal score (quality) — higher score = more indicators confirm = more leverage
        2. ATR volatility (risk) — higher vol = reduce leverage as cap

        Final leverage = min(confidence_leverage, volatility_cap)
        This ensures high-confidence trades get max leverage BUT volatile markets
        force a cap regardless of signal quality.
        """
        from bot.config import (
            LEVERAGE_LOW_CONFIDENCE, LEVERAGE_MID_CONFIDENCE,
            LEVERAGE_HIGH_CONFIDENCE, LEVERAGE_MAX_CONFIDENCE,
        )

        # Step 1: Confidence-based leverage (from signal quality)
        if signal_score >= 12.0:
            confidence_lev = LEVERAGE_MAX_CONFIDENCE   # 20x — everything aligns
        elif signal_score >= 10.0:
            confidence_lev = LEVERAGE_HIGH_CONFIDENCE   # 12x — strong
        elif signal_score >= 8.0:
            confidence_lev = LEVERAGE_MID_CONFIDENCE    # 7x — decent
        else:
            confidence_lev = LEVERAGE_LOW_CONFIDENCE    # 3x — weak, be careful

        # Step 2: Volatility cap (market conditions)
        if atr_pct < 0.02:
            vol_cap = LEVERAGE_LOW_VOL       # Calm market → can go higher
        elif atr_pct < 0.04:
            vol_cap = LEVERAGE_MID_VOL       # Normal vol
        else:
            vol_cap = LEVERAGE_HIGH_VOL      # High vol → force low leverage

        # Final: use the minimum of both (safety wins)
        final_lev = min(confidence_lev, vol_cap)

        logger.info(
            f"Dynamic leverage: score={signal_score:.1f} → {confidence_lev}x, "
            f"ATR={atr_pct:.3f} → cap {vol_cap}x, FINAL={final_lev}x"
        )
        return max(3, final_lev)  # Never below 3x
