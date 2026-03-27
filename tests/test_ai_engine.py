import pytest
from bot.ai_engine import validate_action, ShadowTracker


class TestValidateAction:
    """Test the action validator independently."""

    def test_valid_open_long(self):
        action = {
            "action": "OPEN_LONG", "leverage": 5,
            "sl_price": 2420.0, "tp_price": 2490.0, "reasoning": "test"
        }
        result = validate_action(action, current_price=2450.0, has_position=False)
        assert result["valid"] is True

    def test_open_long_sl_wrong_side(self):
        action = {
            "action": "OPEN_LONG", "leverage": 5,
            "sl_price": 2500.0, "tp_price": 2490.0, "reasoning": "test"
        }
        result = validate_action(action, current_price=2450.0, has_position=False)
        assert result["valid"] is False
        assert "SL" in result["reason"]

    def test_open_long_tp_wrong_side(self):
        action = {
            "action": "OPEN_LONG", "leverage": 5,
            "sl_price": 2420.0, "tp_price": 2400.0, "reasoning": "test"
        }
        result = validate_action(action, current_price=2450.0, has_position=False)
        assert result["valid"] is False
        assert "TP" in result["reason"]

    def test_capital_at_risk_exceeded(self):
        # SL 3% away at 10x leverage = 30% loss > 5% limit
        action = {
            "action": "OPEN_LONG", "leverage": 10,
            "sl_price": 2376.5, "tp_price": 2550.0, "reasoning": "test"
        }
        result = validate_action(action, current_price=2450.0, has_position=False)
        assert result["valid"] is False
        assert "capital" in result["reason"].lower()

    def test_capital_at_risk_within_limit(self):
        # SL 0.4% away at 10x leverage = 4% loss < 5% limit
        action = {
            "action": "OPEN_LONG", "leverage": 10,
            "sl_price": 2440.2, "tp_price": 2490.0, "reasoning": "test"
        }
        result = validate_action(action, current_price=2450.0, has_position=False)
        assert result["valid"] is True

    def test_open_when_position_exists(self):
        action = {
            "action": "OPEN_LONG", "leverage": 5,
            "sl_price": 2420.0, "tp_price": 2490.0, "reasoning": "test"
        }
        result = validate_action(action, current_price=2450.0, has_position=True)
        assert result["valid"] is False

    def test_close_when_no_position(self):
        action = {"action": "CLOSE", "reasoning": "test"}
        result = validate_action(action, current_price=2450.0, has_position=False)
        assert result["valid"] is False

    def test_valid_close(self):
        action = {"action": "CLOSE", "reasoning": "test"}
        result = validate_action(action, current_price=2450.0, has_position=True)
        assert result["valid"] is True

    def test_valid_wait(self):
        action = {"action": "WAIT", "reasoning": "no opportunity"}
        result = validate_action(action, current_price=2450.0, has_position=False)
        assert result["valid"] is True

    def test_leverage_clamped(self):
        action = {
            "action": "OPEN_LONG", "leverage": 50,
            "sl_price": 2448.0, "tp_price": 2490.0, "reasoning": "test"
        }
        result = validate_action(action, current_price=2450.0, has_position=False)
        assert result["action"]["leverage"] == 20  # Clamped to max

    def test_valid_open_short(self):
        action = {
            "action": "OPEN_SHORT", "leverage": 5,
            "sl_price": 2480.0, "tp_price": 2400.0, "reasoning": "test"
        }
        result = validate_action(action, current_price=2450.0, has_position=False)
        assert result["valid"] is True

    def test_move_sl_valid(self):
        action = {"action": "MOVE_SL", "new_sl_price": 2460.0, "reasoning": "test"}
        result = validate_action(action, current_price=2450.0, has_position=True)
        assert result["valid"] is True

    def test_move_sl_no_position(self):
        action = {"action": "MOVE_SL", "new_sl_price": 2460.0, "reasoning": "test"}
        result = validate_action(action, current_price=2450.0, has_position=False)
        assert result["valid"] is False


class TestShadowTracker:
    def setup_method(self):
        self.tracker = ShadowTracker()

    def test_no_position_initially(self):
        assert self.tracker.has_position is False

    def test_open_long(self):
        self.tracker.open_position("LONG", 2450.0, 2420.0, 2490.0, 5)
        assert self.tracker.has_position is True
        assert self.tracker.position.direction == "LONG"

    def test_sl_hit_long(self):
        self.tracker.open_position("LONG", 2450.0, 2420.0, 2490.0, 5)
        result = self.tracker.check_price(2419.0)
        assert result is not None
        assert result["close_reason"] == "sl_hit"
        assert result["pnl_pct"] < 0

    def test_tp_hit_long(self):
        self.tracker.open_position("LONG", 2450.0, 2420.0, 2490.0, 5)
        result = self.tracker.check_price(2491.0)
        assert result is not None
        assert result["close_reason"] == "tp_hit"
        assert result["pnl_pct"] > 0

    def test_no_hit(self):
        self.tracker.open_position("LONG", 2450.0, 2420.0, 2490.0, 5)
        result = self.tracker.check_price(2455.0)
        assert result is None

    def test_close_by_ai(self):
        self.tracker.open_position("LONG", 2450.0, 2420.0, 2490.0, 5)
        result = self.tracker.close_position(2460.0)
        assert result["close_reason"] == "ai_close"
        assert result["pnl_pct"] > 0

    def test_move_sl(self):
        self.tracker.open_position("LONG", 2450.0, 2420.0, 2490.0, 5)
        self.tracker.move_sl(2440.0)
        assert self.tracker.position.sl_price == 2440.0

    def test_short_sl_hit(self):
        self.tracker.open_position("SHORT", 2450.0, 2480.0, 2400.0, 5)
        result = self.tracker.check_price(2481.0)
        assert result is not None
        assert result["close_reason"] == "sl_hit"

    def test_short_tp_hit(self):
        self.tracker.open_position("SHORT", 2450.0, 2480.0, 2400.0, 5)
        result = self.tracker.check_price(2399.0)
        assert result is not None
        assert result["close_reason"] == "tp_hit"
        assert result["pnl_pct"] > 0

    def test_summary_empty(self):
        summary = self.tracker.get_summary()
        assert summary["total_trades"] == 0

    def test_summary_with_trades(self):
        self.tracker.open_position("LONG", 2450.0, 2420.0, 2490.0, 5)
        self.tracker.check_price(2491.0)  # TP hit
        self.tracker.open_position("SHORT", 2490.0, 2510.0, 2460.0, 3)
        self.tracker.check_price(2511.0)  # SL hit
        summary = self.tracker.get_summary()
        assert summary["total_trades"] == 2
        assert summary["wins"] == 1
        assert summary["losses"] == 1
