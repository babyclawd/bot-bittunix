import json
import pytest
from pathlib import Path

from bot.persistence import load_peak_balance, save_peak_balance, load_api_calls_today, save_api_calls_today


class TestPeakBalance:
    def setup_method(self):
        self.path = Path("data/test_peak_balance.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()

    def teardown_method(self):
        if self.path.exists():
            self.path.unlink()

    def test_load_missing_file_returns_zero(self):
        assert load_peak_balance(self.path) == 0.0

    def test_save_and_load(self):
        save_peak_balance(1050.0, self.path)
        assert load_peak_balance(self.path) == 1050.0

    def test_save_overwrites(self):
        save_peak_balance(1000.0, self.path)
        save_peak_balance(1100.0, self.path)
        assert load_peak_balance(self.path) == 1100.0


class TestApiCalls:
    def setup_method(self):
        self.path = Path("data/test_api_calls.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()

    def teardown_method(self):
        if self.path.exists():
            self.path.unlink()

    def test_load_missing_file_returns_zero(self):
        count, date = load_api_calls_today(self.path)
        assert count == 0

    def test_save_and_load_same_day(self):
        save_api_calls_today(5, "2026-03-26", self.path)
        count, date = load_api_calls_today(self.path)
        assert count == 5
        assert date == "2026-03-26"

    def test_resets_on_new_day(self):
        save_api_calls_today(25, "2026-03-25", self.path)
        count, date = load_api_calls_today(self.path)
        # If today != stored date, count resets to 0
        from datetime import datetime, timezone
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != "2026-03-25":
            assert count == 0
