"""Tests for RiskManager — position sizing, circuit breakers, Kelly."""
import pytest
from bot.risk_manager import RiskManager
from bot.strategy import TradeSignal, Signal, TrendState
from bot import config


class TestPositionSizing:
    def setup_method(self):
        self.rm = RiskManager()

    def test_valid_long_position(self, mock_signal):
        sizing = self.rm.calculate_position_size(mock_signal, account_balance=100.0)
        assert sizing.is_valid
        assert sizing.quantity > 0
        assert sizing.margin_required > 0
        assert sizing.margin_required <= 100.0 * 0.95  # Max 95% of balance

    def test_rejects_invalid_signal(self):
        sig = TradeSignal()
        sig.direction = Signal.NEUTRAL
        sizing = self.rm.calculate_position_size(sig, account_balance=100.0)
        assert not sizing.is_valid
        assert "not valid" in sizing.rejection_reason.lower()

    def test_rejects_max_positions(self, mock_signal):
        sizing = self.rm.calculate_position_size(
            mock_signal, account_balance=100.0, current_open_positions=1
        )
        assert not sizing.is_valid
        assert "max positions" in sizing.rejection_reason.lower()

    def test_rejects_zero_entry(self, mock_signal):
        mock_signal.entry_price = 0
        sizing = self.rm.calculate_position_size(mock_signal, account_balance=100.0)
        assert not sizing.is_valid

    def test_margin_scales_down_when_insufficient(self, mock_signal):
        # With tiny balance, margin should be capped at 95% of balance
        sizing = self.rm.calculate_position_size(mock_signal, account_balance=1.0)
        assert sizing.is_valid
        assert sizing.margin_required <= 1.0 * 0.95

    def test_drawdown_halves_risk_fraction(self, mock_signal):
        # Use small max_risk so margin cap doesn't neutralize the halving
        rm = RiskManager(max_risk=0.02)
        rm.circuit_breaker.drawdown_triggered = False
        normal = rm.calculate_position_size(mock_signal, account_balance=100000.0)
        rm.circuit_breaker.drawdown_triggered = True
        reduced = rm.calculate_position_size(mock_signal, account_balance=100000.0)
        assert reduced.risk_amount == pytest.approx(normal.risk_amount * 0.5, rel=0.01)


class TestCircuitBreakers:
    def setup_method(self):
        self.rm = RiskManager()

    def test_daily_loss_triggers(self):
        assert self.rm.is_trading_allowed()
        # Lose more than 10% of 100 USDT capital
        self.rm.update_circuit_breaker(pnl=-11.0, capital=100.0, is_loss=True)
        assert not self.rm.is_trading_allowed()

    def test_consecutive_losses_triggers(self):
        for i in range(config.MAX_CONSECUTIVE_LOSSES):
            self.rm.update_circuit_breaker(pnl=-1.0, capital=100.0, is_loss=True)
        assert not self.rm.is_trading_allowed()

    def test_win_resets_consecutive(self):
        for _ in range(5):
            self.rm.update_circuit_breaker(pnl=-1.0, capital=100.0, is_loss=True)
        self.rm.update_circuit_breaker(pnl=2.0, capital=100.0, is_loss=False)
        assert self.rm.circuit_breaker.consecutive_losses == 0

    def test_drawdown_triggers(self):
        self.rm.circuit_breaker.peak_capital = 100.0
        # Capital drops to 78 → 22% drawdown > 20% threshold
        self.rm.update_circuit_breaker(pnl=-2.0, capital=78.0, is_loss=True)
        assert self.rm.circuit_breaker.drawdown_triggered

    def test_max_drawdown_stops_trading(self):
        self.rm.circuit_breaker.peak_capital = 100.0
        self.rm.update_circuit_breaker(pnl=-5.0, capital=55.0, is_loss=True)
        assert self.rm.circuit_breaker.max_dd_triggered
        assert not self.rm.is_trading_allowed()

    def test_daily_reset(self):
        self.rm.update_circuit_breaker(pnl=-15.0, capital=100.0, is_loss=True)
        assert not self.rm.is_trading_allowed()
        self.rm.reset_daily()
        # Daily loss reset, but drawdown may still be triggered
        assert self.rm.circuit_breaker.daily_pnl == 0.0
        assert not self.rm.circuit_breaker.daily_loss_triggered


class TestTrailingStop:
    """Tests for the new trailing stop system."""

    def setup_method(self):
        self.rm = RiskManager()

    def _init_long(self, entry=2000.0, sl=1950.0, tp1=2050.0, tp2=2200.0, atr=20.0, qty=1.0):
        return self.rm.init_trailing_stop(
            "test_pos", entry, sl, tp1, tp2, "BUY", atr, qty
        )

    def _init_short(self, entry=2000.0, sl=2050.0, tp1=1950.0, tp2=1800.0, atr=20.0, qty=1.0):
        return self.rm.init_trailing_stop(
            "test_pos", entry, sl, tp1, tp2, "SELL", atr, qty
        )

    def test_trailing_activates_after_threshold(self):
        """Trailing should activate when price exceeds entry + TRAILING_ACTIVATION_ATR * ATR."""
        state = self._init_long(entry=2000.0, atr=20.0)
        # activation_price = 2000 + 0.5 * 20 = 2010 (TRAILING_ACTIVATION_ATR=0.5)
        assert state.activation_price == 2010.0
        assert not state.trailing_active

        # Price below activation — should not activate
        action = self.rm.update_position("test_pos", 2005.0)
        state = self.rm.trailing_stops["test_pos"]
        assert not state.trailing_active
        assert action["action"] == "none"

        # Price at activation — should activate
        action = self.rm.update_position("test_pos", 2010.0)
        state = self.rm.trailing_stops["test_pos"]
        assert state.trailing_active

    def test_trailing_sl_ratchets_up(self):
        """SL should only increase, never decrease (ratchet)."""
        self._init_long(entry=2000.0, atr=20.0)
        # trail_distance = 0.8 * 20 = 16

        # Activate trailing
        self.rm.update_position("test_pos", 2025.0)
        state = self.rm.trailing_stops["test_pos"]
        assert state.trailing_active
        first_sl = state.current_stop  # Should be max(original_sl, 2025 - 16) = max(1950, 2009) = 2009

        # Price goes higher → SL should ratchet up
        self.rm.update_position("test_pos", 2040.0)
        state = self.rm.trailing_stops["test_pos"]
        assert state.current_stop >= first_sl  # Ratchet: never goes down

        # Price drops → SL should NOT drop
        high_sl = state.current_stop
        self.rm.update_position("test_pos", 2030.0)
        state = self.rm.trailing_stops["test_pos"]
        assert state.current_stop >= high_sl  # Still ratcheted

    def test_trailing_returns_update_sl_action(self):
        """Should return update_sl action when SL moves."""
        # Use far TP1 so trailing activates before TP1 is hit
        self._init_long(entry=2000.0, tp1=2100.0, tp2=2300.0, atr=20.0)

        # Activate trailing and push price up
        self.rm.update_position("test_pos", 2025.0)

        # Reset throttle timer so the next call can return update_sl
        state = self.rm.trailing_stops["test_pos"]
        state.last_sl_update_time = 0.0

        # Move price higher (still below TP1=2100) — should trigger update_sl
        action = self.rm.update_position("test_pos", 2060.0)
        # Should return update_sl with the new SL
        assert action["action"] == "update_sl"
        assert "new_sl" in action
        assert action["new_sl"] > 2000.0  # Above entry (breakeven at minimum)

    def test_partial_close_at_tp1(self):
        """Should close 50% at TP1 with new config."""
        # TP1 at 2040 (exactly 2 ATR above entry with atr=20)
        self._init_long(entry=2000.0, tp1=2040.0, tp2=2200.0, atr=20.0, qty=2.0)

        # Activate trailing first (new threshold: 0.5 ATR = 2010)
        # This consumes the throttle budget for SL updates
        self.rm.update_position("test_pos", 2012.0)

        # Now hit TP1 — throttle prevents update_sl, falls through to TP1 check
        action = self.rm.update_position("test_pos", 2040.0)
        assert action["action"] == "close_partial"
        assert action["reason"] == "TP1"
        assert action["qty"] == 1.0  # 50% of 2.0

        state = self.rm.trailing_stops["test_pos"]
        assert state.tp1_hit
        assert state.remaining_qty == 1.0
        assert state.trailing_active  # Trailing enabled after TP1


class TestMaxDrawdown:
    def setup_method(self):
        self.rm = RiskManager()

    def test_no_drawdown(self):
        assert self.rm.check_max_drawdown(1000.0, 1000.0) is False

    def test_below_limit(self):
        # 3% drawdown, limit is 5%
        assert self.rm.check_max_drawdown(970.0, 1000.0) is False

    def test_at_limit(self):
        # Exactly 5%
        assert self.rm.check_max_drawdown(950.0, 1000.0) is True

    def test_above_limit(self):
        # 10% drawdown
        assert self.rm.check_max_drawdown(900.0, 1000.0) is True

    def test_zero_peak(self):
        # Edge case: peak is 0 (first run)
        assert self.rm.check_max_drawdown(100.0, 0.0) is False

