"""Persistence helpers for AI Engine state (peak balance, API call counter)."""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ── Peak Balance ──────────────────────────────

def load_peak_balance(path: Path = None) -> float:
    path = path or DATA_DIR / "peak_balance.json"
    try:
        if path.exists():
            data = json.loads(path.read_text())
            return float(data.get("peak_balance", 0.0))
    except Exception as e:
        logger.warning(f"Failed to load peak balance: {e}")
    return 0.0


def save_peak_balance(balance: float, path: Path = None):
    path = path or DATA_DIR / "peak_balance.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "peak_balance": balance,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    path.write_text(json.dumps(data))


# ── API Call Counter ──────────────────────────

def load_api_calls_today(path: Path = None) -> tuple:
    """Returns (count, date_str). Resets to 0 if date doesn't match today."""
    path = path or DATA_DIR / "api_calls.json"
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        if path.exists():
            data = json.loads(path.read_text())
            if data.get("date") == today:
                return int(data.get("count", 0)), today
    except Exception as e:
        logger.warning(f"Failed to load API call counter: {e}")
    return 0, today


def save_api_calls_today(count: int, date_str: str, path: Path = None):
    path = path or DATA_DIR / "api_calls.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"count": count, "date": date_str}
    path.write_text(json.dumps(data))
