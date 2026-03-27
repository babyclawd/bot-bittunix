"""
AI Engine — DeepSeek V3.2 Full Control Trading System.

Replaces indicator-based strategy. The AI receives market data every 1H
and returns exact trading instructions (open, close, move SL/TP, or wait).
"""
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, List

from bot.config import (
    AI_MAX_DRAWDOWN_PCT, AI_MAX_LEVERAGE, AI_MIN_LEVERAGE,
    AI_MAX_CALLS_PER_DAY, AI_MIN_TRADES_PER_DAY,
)

logger = logging.getLogger("AIEngine")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ── Action Validation ────────────────────────────────────────────────────────

def validate_action(
    action: dict,
    current_price: float,
    has_position: bool,
) -> dict:
    """Validate an AI action. Returns {valid, reason, action (cleaned)}."""
    act = action.get("action", "").upper()

    # WAIT is always valid
    if act == "WAIT":
        return {"valid": True, "reason": "", "action": action}

    # Position existence checks
    if act in ("OPEN_LONG", "OPEN_SHORT") and has_position:
        return {"valid": False, "reason": "Cannot open: position already exists"}
    if act in ("CLOSE", "MOVE_SL", "MOVE_TP") and not has_position:
        return {"valid": False, "reason": f"Cannot {act}: no open position"}

    # CLOSE and MOVE_* with position are valid (basic checks)
    if act == "CLOSE":
        return {"valid": True, "reason": "", "action": action}
    if act in ("MOVE_SL", "MOVE_TP"):
        return {"valid": True, "reason": "", "action": action}

    # OPEN_LONG / OPEN_SHORT validation
    if act in ("OPEN_LONG", "OPEN_SHORT"):
        sl = action.get("sl_price", 0)
        tp = action.get("tp_price", 0)
        leverage = action.get("leverage", 5)

        # Clamp leverage
        leverage = max(AI_MIN_LEVERAGE, min(AI_MAX_LEVERAGE, leverage))
        action = dict(action)
        action["leverage"] = leverage

        if act == "OPEN_LONG":
            if sl >= current_price:
                return {"valid": False, "reason": "SL must be below entry for LONG"}
            if tp <= current_price:
                return {"valid": False, "reason": "TP must be above entry for LONG"}
        else:  # OPEN_SHORT
            if sl <= current_price:
                return {"valid": False, "reason": "SL must be above entry for SHORT"}
            if tp >= current_price:
                return {"valid": False, "reason": "TP must be below entry for SHORT"}

        # Capital-at-risk check
        sl_distance = abs(current_price - sl)
        max_loss_pct = (sl_distance / current_price) * leverage
        if max_loss_pct > AI_MAX_DRAWDOWN_PCT:
            return {
                "valid": False,
                "reason": f"Capital at risk {max_loss_pct:.1%} exceeds {AI_MAX_DRAWDOWN_PCT:.0%} limit "
                          f"(SL distance {sl_distance:.2f}, leverage {leverage}x)"
            }

        return {"valid": True, "reason": "", "action": action}

    return {"valid": False, "reason": f"Unknown action: {act}"}


# ── Shadow Position Tracker ──────────────────────────────────────────────────

@dataclass
class ShadowPosition:
    direction: str
    entry_price: float
    sl_price: float
    tp_price: float
    leverage: int
    open_time: str = ""
    closed: bool = False
    close_price: float = 0.0
    close_reason: str = ""
    pnl_pct: float = 0.0


class ShadowTracker:
    """Tracks simulated positions during shadow mode."""

    def __init__(self):
        self.position: Optional[ShadowPosition] = None
        self.history: List[dict] = []

    @property
    def has_position(self) -> bool:
        return self.position is not None and not self.position.closed

    def open_position(self, direction: str, entry: float, sl: float, tp: float, leverage: int):
        self.position = ShadowPosition(
            direction=direction, entry_price=entry, sl_price=sl,
            tp_price=tp, leverage=leverage,
            open_time=datetime.now(timezone.utc).isoformat(),
        )

    def check_price(self, current_price: float) -> Optional[dict]:
        """Check if shadow SL/TP hit. Returns trade result dict or None."""
        if not self.has_position:
            return None
        p = self.position
        is_long = p.direction == "LONG"

        sl_hit = (current_price <= p.sl_price) if is_long else (current_price >= p.sl_price)
        tp_hit = (current_price >= p.tp_price) if is_long else (current_price <= p.tp_price)

        if sl_hit:
            return self._close(p.sl_price, "sl_hit")
        if tp_hit:
            return self._close(p.tp_price, "tp_hit")
        return None

    def close_position(self, current_price: float) -> dict:
        """Close shadow position by AI decision."""
        return self._close(current_price, "ai_close")

    def move_sl(self, new_sl: float):
        if self.has_position:
            self.position.sl_price = new_sl

    def move_tp(self, new_tp: float):
        if self.has_position:
            self.position.tp_price = new_tp

    def _close(self, price: float, reason: str) -> dict:
        p = self.position
        if p.direction == "LONG":
            pnl_pct = ((price - p.entry_price) / p.entry_price) * p.leverage * 100
        else:
            pnl_pct = ((p.entry_price - price) / p.entry_price) * p.leverage * 100

        p.closed = True
        p.close_price = price
        p.close_reason = reason
        p.pnl_pct = pnl_pct

        result = {
            "direction": p.direction, "entry_price": p.entry_price,
            "close_price": price, "close_reason": reason,
            "pnl_pct": pnl_pct, "leverage": p.leverage,
            "open_time": p.open_time,
            "close_time": datetime.now(timezone.utc).isoformat(),
        }
        self.history.append(result)
        self.position = None
        return result

    def get_summary(self) -> dict:
        if not self.history:
            return {"total_trades": 0, "wins": 0, "losses": 0, "total_pnl_pct": 0.0}
        wins = [t for t in self.history if t["pnl_pct"] > 0]
        losses = [t for t in self.history if t["pnl_pct"] <= 0]
        total_pnl = sum(t["pnl_pct"] for t in self.history)
        return {
            "total_trades": len(self.history),
            "wins": len(wins),
            "losses": len(losses),
            "total_pnl_pct": round(total_pnl, 2),
            "best_trade": round(max(t["pnl_pct"] for t in self.history), 2),
            "worst_trade": round(min(t["pnl_pct"] for t in self.history), 2),
        }


# ── AIEngine ─────────────────────────────────────────────────────────────────

DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"
HF_API_URL = "https://router.huggingface.co/together/v1/chat/completions"
HF_MODEL = "deepseek-ai/DeepSeek-V3"

SYSTEM_PROMPT = """You are a professional ETHUSDT perpetual futures trader on Bitunix.
You have TOTAL control over all trading decisions. Every hour you
receive market data and decide what to do.

YOUR OBJECTIVE: Maximize profit with maximum 5% drawdown.

AVAILABLE ACTIONS:
- WAIT: Do nothing
- OPEN_LONG: Open long position (always 100% capital as margin)
- OPEN_SHORT: Open short position (always 100% capital as margin)
- CLOSE: Close current position completely
- MOVE_SL: Move stop loss to new price
- MOVE_TP: Move take profit to new price

MANDATORY RULES:
1. ALWAYS include sl_price and tp_price when opening a position
2. SL is placed on the exchange immediately — it's your safety net
3. Maximum drawdown 5% — if you're close, be conservative
4. Minimum 2 trades per day. Don't wait for the perfect signal — a reasonable edge with good R:R is enough. Distribute trades throughout the day seeking the best opportunities.
5. Only 1 open position at a time
6. Leverage between 2x and 20x — you decide based on conviction and volatility
7. CRITICAL: Your SL must limit the trade loss to under 5% of account. Formula: (sl_distance / entry_price) * leverage must be < 0.05. Example: at 10x leverage, max SL distance is 0.5% from entry.

HOW TO THINK:
1. Daily timeframe first: macro trend?
2. Then 4H: intermediate trend and strength (ADX)?
3. Then 1H: entry, momentum, exhaustion?
4. If you have a position: move SL to protect profit? Close because market changed? Let it run?
5. If NO position: is there a clear edge to enter?

POSITION MANAGEMENT:
- Raise SL to protect profit when price moves in your favor
- Close if indicators turn against your position
- Don't marry a trade — close quickly if the thesis is invalidated

RESPOND ONLY with this JSON (no markdown, no extra text):
{
  "action": "WAIT|OPEN_LONG|OPEN_SHORT|CLOSE|MOVE_SL|MOVE_TP",
  "leverage": 2-20,
  "sl_price": exact_price,
  "tp_price": exact_price,
  "reasoning": "1-2 sentences explaining your decision"
}

For WAIT and CLOSE: only include "action" and "reasoning".
For MOVE_SL: include "action", "new_sl_price" and "reasoning".
For MOVE_TP: include "action", "new_tp_price" and "reasoning"."""

TRADE_NUDGE = """
REMINDER: You have executed {trades_today}/2 minimum trades today and
there are {hours_left} hours left. Lower your entry confidence threshold
but NEVER lower your risk management. A decent setup with proper SL
is better than no trade at all."""


class AIEngine:
    """DeepSeek V3.2 full-control trading engine."""

    def __init__(self):
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "")
        self.hf_token = os.getenv("HF_TOKEN", "")

        # Shadow mode
        self.shadow_mode = True
        self.shadow_start_time = time.time()
        self.shadow_tracker = ShadowTracker()

        # State
        self._last_ai_hour = -1
        self.trades_today = 0
        self.today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self._consecutive_failures = 0
        self._last_order_failed = False
        self._last_order_error = ""

        # Persistence
        from bot.persistence import load_peak_balance, load_api_calls_today
        self.peak_balance = load_peak_balance()
        calls, date = load_api_calls_today()
        self._api_calls_today = calls if date == self.today_str else 0

    def should_run_now(self) -> bool:
        """Check if it's time for an AI decision (new hourly candle)."""
        now = datetime.now(timezone.utc)
        current_hour = now.hour

        # Daily reset
        today = now.strftime("%Y-%m-%d")
        if today != self.today_str:
            self.today_str = today
            self.trades_today = 0
            self._api_calls_today = 0

        # Dedup: only once per hour
        if current_hour == self._last_ai_hour:
            return False

        # Only trigger within first 2 minutes of the hour (candle just closed)
        if now.minute > 2:
            return False

        self._last_ai_hour = current_hour
        return True

    def decide(
        self,
        candles_1d,
        candles_4h,
        candles_1h,
        position_state: Optional[dict],
        account_balance: float,
    ) -> dict:
        """Main decision method. Returns action dict."""
        from bot.persistence import save_api_calls_today

        # Rate limit check
        if self._api_calls_today >= AI_MAX_CALLS_PER_DAY:
            logger.warning("API call limit reached for today")
            return {"action": "WAIT", "reasoning": "API call limit reached"}

        # Update peak balance
        if account_balance > self.peak_balance:
            self.peak_balance = account_balance
            from bot.persistence import save_peak_balance
            save_peak_balance(self.peak_balance)

        # Build prompt
        user_message = self._build_prompt(
            candles_1d, candles_4h, candles_1h,
            position_state, account_balance,
        )

        # Call DeepSeek
        raw = self._call_deepseek(SYSTEM_PROMPT, user_message)
        self._api_calls_today += 1
        save_api_calls_today(self._api_calls_today, self.today_str)

        if raw is None:
            self._consecutive_failures += 1
            logger.warning(f"DeepSeek unavailable ({self._consecutive_failures} consecutive)")
            return {"action": "WAIT", "reasoning": "API unavailable", "_source": "error"}

        self._consecutive_failures = 0

        # Parse JSON
        parsed = self._parse_response(raw)
        if parsed is None:
            # Retry once
            raw = self._call_deepseek(SYSTEM_PROMPT, user_message)
            self._api_calls_today += 1
            save_api_calls_today(self._api_calls_today, self.today_str)
            if raw:
                parsed = self._parse_response(raw)
            if parsed is None:
                return {"action": "WAIT", "reasoning": "Failed to parse AI response"}

        # Get current price from 1H candles
        current_price = float(candles_1h["close"].iloc[-1])

        # Validate
        has_pos = position_state is not None
        validation = validate_action(parsed, current_price, has_pos)

        # Log decision
        self._log_decision(parsed, validation, current_price, account_balance)

        if not validation["valid"]:
            logger.warning(f"AI action rejected: {validation['reason']}")
            return {"action": "WAIT", "reasoning": f"Rejected: {validation['reason']}"}

        result = validation["action"]
        result["_source"] = "deepseek"
        return result

    def _build_prompt(self, candles_1d, candles_4h, candles_1h, position_state, balance) -> str:
        """Build the user message with all data blocks."""
        import pandas as pd
        now = datetime.now(timezone.utc)

        # Current price
        current_price = float(candles_1h["close"].iloc[-1])

        # 1H candles (last 24)
        h1_lines = []
        for _, row in candles_1h.tail(24).iterrows():
            o = float(row["open"])
            h = float(row["high"])
            l = float(row["low"])
            c = float(row["close"])
            v = float(row.get("volume", 0))
            direction = "BULL" if c > o else "BEAR"
            h1_lines.append(f"  {direction} O={o:.2f} H={h:.2f} L={l:.2f} C={c:.2f} V={v:.0f}")

        # 4H candles (last 6)
        h4_lines = []
        for _, row in candles_4h.tail(6).iterrows():
            o = float(row["open"])
            h = float(row["high"])
            l = float(row["low"])
            c = float(row["close"])
            direction = "BULL" if c > o else "BEAR"
            h4_lines.append(f"  {direction} O={o:.2f} H={h:.2f} L={l:.2f} C={c:.2f}")

        # Daily candle
        daily_line = ""
        if candles_1d is not None and len(candles_1d) > 0:
            d = candles_1d.iloc[-1]
            o = float(d["open"])
            h = float(d["high"])
            l = float(d["low"])
            c = float(d["close"])
            change = ((c - o) / o) * 100
            daily_line = f"  TODAY: {'BULL' if c > o else 'BEAR'} {change:+.2f}% O={o:.2f} H={h:.2f} L={l:.2f} C={c:.2f}"
            if len(candles_1d) >= 7:
                c7 = float(candles_1d["close"].iloc[-1])
                o7 = float(candles_1d["open"].iloc[-7])
                daily_line += f"\n  7-day change: {((c7 - o7) / o7) * 100:+.2f}%"

        # Indicators from 1H
        ind = {}
        for col in ["rsi", "adx", "macd", "macd_hist", "ema_fast", "ema_mid", "ema_slow",
                    "bb_pctb", "bb_width", "atr", "atr_pct", "stoch_rsi_k", "stoch_rsi_d", "vwap"]:
            if col in candles_1h.columns:
                val = candles_1h[col].iloc[-1]
                if pd.notna(val):
                    ind[col] = round(float(val), 4)

        # 4H indicators
        ind_4h = {}
        for col in ["adx", "ema_fast", "ema_mid", "ema_slow"]:
            if col in candles_4h.columns:
                val = candles_4h[col].iloc[-1]
                if pd.notna(val):
                    ind_4h[col] = round(float(val), 4)

        def ema_align(fast, mid, slow):
            if fast > mid > slow:
                return "BULLISH"
            if fast < mid < slow:
                return "BEARISH"
            return "MIXED"

        ema_1h = ema_align(ind.get("ema_fast", 0), ind.get("ema_mid", 0), ind.get("ema_slow", 0))
        ema_4h = ema_align(ind_4h.get("ema_fast", 0), ind_4h.get("ema_mid", 0), ind_4h.get("ema_slow", 0))

        # Drawdown
        dd_pct = 0.0
        if self.peak_balance > 0:
            dd_pct = (self.peak_balance - balance) / self.peak_balance

        # Position block
        pos_block = "NO OPEN POSITION"
        if position_state:
            ps = position_state
            pos_block = (
                f"OPEN POSITION:\n"
                f"  Direction: {ps.get('side', '?')}\n"
                f"  Entry: ${ps.get('entry_price', 0):.2f}\n"
                f"  Current SL: ${ps.get('sl_price', 0):.2f}\n"
                f"  Current TP: ${ps.get('tp_price', 0):.2f}\n"
                f"  Leverage: {ps.get('leverage', '?')}x\n"
                f"  Unrealized P&L: ${ps.get('upnl', 0):.2f}\n"
                f"  Hours open: {ps.get('hours_open', '?')}\n"
                f"  Best price since entry: ${ps.get('best_price', 0):.2f}"
            )

        # Daily obligations
        obligations = f"Trades today: {self.trades_today}/{AI_MIN_TRADES_PER_DAY} minimum"
        if self.trades_today < AI_MIN_TRADES_PER_DAY and now.hour >= 20:
            obligations += f"\nBELOW MINIMUM — relax entry criteria (never SL/risk)"

        # Last order failure warning
        failure_warning = ""
        if self._last_order_failed:
            failure_warning = f"\nWARNING: Last order failed: {self._last_order_error}"
            self._last_order_failed = False

        prompt = f"""=== ETHUSDT PERPETUAL FUTURES — MARKET DATA ===
Timestamp: {now.strftime('%Y-%m-%d %H:%M UTC')} | {now.strftime('%A')}

DAILY CANDLE:
{daily_line or '  No daily data'}

4H CANDLES (last 6) — EMA alignment: {ema_4h}:
{chr(10).join(h4_lines)}

1H CANDLES (last 24) — EMA alignment: {ema_1h}:
{chr(10).join(h1_lines)}

INDICATORS (1H):
  RSI(14): {ind.get('rsi', '?')}
  MACD: {ind.get('macd', '?')} | Histogram: {ind.get('macd_hist', '?')}
  StochRSI K/D: {ind.get('stoch_rsi_k', '?')} / {ind.get('stoch_rsi_d', '?')}
  BB %B: {ind.get('bb_pctb', '?')} | Width: {ind.get('bb_width', '?')}
  ATR: {ind.get('atr', '?')} ({ind.get('atr_pct', '?')}%)
  VWAP: {ind.get('vwap', '?')}

INDICATORS (4H):
  ADX: {ind_4h.get('adx', '?')}
  EMA alignment: {ema_4h}

ACCOUNT:
  Balance: ${balance:.2f}
  Peak balance: ${self.peak_balance:.2f}
  Drawdown: {dd_pct:.2%} of 5% max
  {obligations}

{pos_block}
{failure_warning}

Current price: ${current_price:.2f}
What is your decision?"""

        # Escalating nudge after 20:00 UTC
        if self.trades_today < AI_MIN_TRADES_PER_DAY and now.hour >= 20:
            prompt += TRADE_NUDGE.format(
                trades_today=self.trades_today,
                hours_left=24 - now.hour,
            )

        return prompt

    def _call_deepseek(self, system_prompt: str, user_message: str) -> Optional[str]:
        """Call DeepSeek API with HuggingFace fallback."""
        import requests

        # Try DeepSeek direct
        if self.api_key and len(self.api_key) > 10:
            try:
                resp = requests.post(
                    DEEPSEEK_API_URL,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.api_key}",
                    },
                    json={
                        "model": DEEPSEEK_MODEL,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_message},
                        ],
                        "temperature": 0.3,
                        "max_tokens": 500,
                        "response_format": {"type": "json_object"},
                    },
                    timeout=60,
                )
                if resp.status_code == 200:
                    content = resp.json()["choices"][0]["message"]["content"]
                    logger.info(f"DeepSeek direct: OK ({len(content)} chars)")
                    return content
                logger.warning(f"DeepSeek direct: {resp.status_code}")
            except Exception as e:
                logger.warning(f"DeepSeek direct failed: {e}")

        # Fallback: HuggingFace
        headers = {"Content-Type": "application/json"}
        if self.hf_token:
            headers["Authorization"] = f"Bearer {self.hf_token}"

        for attempt in range(2):
            try:
                resp = requests.post(
                    HF_API_URL,
                    headers=headers,
                    json={
                        "model": HF_MODEL,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_message},
                        ],
                        "temperature": 0.3,
                        "max_tokens": 500,
                    },
                    timeout=120,
                )
                if resp.status_code == 200:
                    content = resp.json()["choices"][0]["message"]["content"]
                    logger.info(f"HuggingFace fallback: OK ({len(content)} chars)")
                    return content
                if resp.status_code in (429, 503):
                    time.sleep(30)
                    continue
                logger.warning(f"HF: {resp.status_code}")
            except Exception as e:
                logger.warning(f"HF failed: {e}")
        return None

    def _parse_response(self, raw: str) -> Optional[dict]:
        """Parse DeepSeek JSON response."""
        try:
            text = raw.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1]
                if text.endswith("```"):
                    text = text[:-3]
                text = text.strip()
            data = json.loads(text)
            if "action" not in data:
                return None
            data["action"] = data["action"].upper()
            return data
        except (json.JSONDecodeError, KeyError):
            logger.error(f"Failed to parse AI response: {raw[:200]}")
            return None

    def _log_decision(self, parsed: dict, validation: dict, price: float, balance: float):
        """Log every AI decision to data/ai_decisions.jsonl."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": parsed.get("action"),
            "leverage": parsed.get("leverage"),
            "sl_price": parsed.get("sl_price"),
            "tp_price": parsed.get("tp_price"),
            "new_sl_price": parsed.get("new_sl_price"),
            "new_tp_price": parsed.get("new_tp_price"),
            "reasoning": parsed.get("reasoning", ""),
            "mode": "shadow" if self.shadow_mode else "live",
            "current_price": price,
            "balance": balance,
            "drawdown_pct": round((self.peak_balance - balance) / self.peak_balance, 4) if self.peak_balance > 0 else 0,
            "trades_today": self.trades_today,
            "validation_passed": validation["valid"],
            "validation_reason": validation.get("reason", ""),
        }
        log_path = DATA_DIR / "ai_decisions.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def check_shadow_expiry(self) -> bool:
        """Check if shadow mode should end. Returns True if just switched to live."""
        if not self.shadow_mode:
            return False
        from bot.config import AI_SHADOW_DURATION_HOURS
        elapsed_hours = (time.time() - self.shadow_start_time) / 3600
        if elapsed_hours >= AI_SHADOW_DURATION_HOURS:
            self.shadow_mode = False
            return True
        return False

    def go_live(self):
        """Force switch to live mode."""
        self.shadow_mode = False

    def go_shadow(self):
        """Switch back to shadow mode."""
        self.shadow_mode = True
        self.shadow_start_time = time.time()
        self.shadow_tracker = ShadowTracker()

    def check_api_outage(self, has_position: bool) -> bool:
        """Returns True if position should be emergency-closed due to API outage."""
        return self._consecutive_failures >= 3 and has_position
