"""
Telegram Bot Module V3 — Notifications + Command Handler.

Features:
  - Trade signal, execution, close notifications
  - /start, /stop, /pause commands via polling
  - Periodic status reports every 4 hours
  - Circuit breaker alerts
"""
import logging
import threading
import time
from typing import Optional, Callable, Dict
from datetime import datetime, timezone

import requests

from bot.config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID
from bot.strategy import TradeSignal, Signal

logger = logging.getLogger(__name__)


class TelegramBot:
    """Telegram bot with notifications and command polling."""

    API_BASE = "https://api.telegram.org/bot{token}"

    def __init__(
        self,
        token: str = TELEGRAM_TOKEN,
        chat_id: str = TELEGRAM_CHAT_ID,
    ):
        self.token = token
        self.chat_id = chat_id
        self.base_url = self.API_BASE.format(token=token)
        self._offset = 0
        self._polling = False
        self._poll_thread: Optional[threading.Thread] = None

        # Command callbacks — set by the bot orchestrator
        self.on_stop: Optional[Callable] = None
        self.on_pause: Optional[Callable] = None
        self.on_start: Optional[Callable] = None
        self.on_status: Optional[Callable] = None
        self.on_optimize: Optional[Callable] = None
        self.on_regime: Optional[Callable] = None
        self.on_ai: Optional[Callable] = None
        self.on_config: Optional[Callable] = None
        self.on_golive: Optional[Callable] = None
        self.on_shadow: Optional[Callable] = None

        # Anti-spam: track last messages to avoid duplicates
        self._last_messages: Dict[str, float] = {}  # hash -> timestamp
        self._spam_cooldown = 300  # 5 minutes between identical messages

    # ── Send message ──────────────────────────────────────

    def send(self, text: str, parse_mode: str = "HTML", force: bool = False) -> bool:
        """Send message. Deduplicates identical messages within 5 min cooldown."""
        # Anti-spam check (skip for forced/command responses)
        if not force:
            msg_hash = str(hash(text[:100]))  # Hash first 100 chars
            now = time.time()
            last_sent = self._last_messages.get(msg_hash, 0)
            if now - last_sent < self._spam_cooldown:
                logger.debug("Telegram spam filter: duplicate message suppressed")
                return True  # Pretend it was sent
            self._last_messages[msg_hash] = now
            # Clean old entries (keep last 50)
            if len(self._last_messages) > 50:
                sorted_msgs = sorted(self._last_messages.items(), key=lambda x: x[1])
                self._last_messages = dict(sorted_msgs[-50:])
        return self._do_send(text, parse_mode)

    def _do_send(self, text: str, parse_mode: str = "HTML") -> bool:
        if not self.token or not self.chat_id:
            logger.warning("Telegram not configured — skipping notification")
            return False
        try:
            resp = requests.post(
                f"{self.base_url}/sendMessage",
                json={"chat_id": self.chat_id, "text": text, "parse_mode": parse_mode},
                timeout=10,
            )
            if resp.status_code == 200 and resp.json().get("ok"):
                return True
            logger.error(f"Telegram send error: {resp.text}")
            return False
        except Exception as e:
            logger.error(f"Telegram send failed: {e}")
            return False

    # ── Command Polling ───────────────────────────────────

    def start_polling(self):
        """Start polling for Telegram commands in a background thread."""
        if self._polling:
            return
        self._polling = True
        self._poll_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._poll_thread.start()
        logger.info("Telegram command polling started")

    def stop_polling(self):
        self._polling = False
        if self._poll_thread:
            self._poll_thread.join(timeout=5)

    def _poll_loop(self):
        while self._polling:
            try:
                resp = requests.get(
                    f"{self.base_url}/getUpdates",
                    params={"offset": self._offset, "timeout": 5, "allowed_updates": '["message"]'},
                    timeout=10,
                )
                if resp.status_code != 200:
                    time.sleep(2)
                    continue

                data = resp.json()
                if not data.get("ok"):
                    time.sleep(2)
                    continue

                for update in data.get("result", []):
                    self._offset = update["update_id"] + 1
                    msg = update.get("message", {})
                    text = msg.get("text", "").strip()
                    chat_id = str(msg.get("chat", {}).get("id", ""))

                    # Only accept commands from our configured chat
                    if chat_id != self.chat_id:
                        continue

                    self._handle_command(text)

            except Exception as e:
                logger.error(f"Telegram poll error: {e}")
                time.sleep(5)

    def _handle_command(self, text: str):
        cmd = text.lower().split()[0] if text else ""

        if cmd == "/stop":
            self.send("\U0001F6D1 <b>BOT STOPPING...</b>\nCerrando posiciones y apagando.")
            if self.on_stop:
                self.on_stop()

        elif cmd == "/pause":
            self.send("\U000023F8 <b>BOT PAUSED</b>\nNo se abriran nuevas posiciones.\nUsa /start para reanudar.")
            if self.on_pause:
                self.on_pause()

        elif cmd == "/start":
            self.send("\U000025B6 <b>BOT RESUMED</b>\nBuscando senales de nuevo.")
            if self.on_start:
                self.on_start()

        elif cmd == "/status":
            if self.on_status:
                self.on_status()
            else:
                self.send("\U0001F4CA Bot activo, sin info de estado disponible.")

        elif cmd == "/optimize":
            if self.on_optimize:
                self.on_optimize()
            else:
                self.send("\U0001F9EC Optimizacion no disponible")

        elif cmd == "/regime":
            if self.on_regime:
                self.on_regime()
            else:
                self.send("\U0001F30D Regime detection no disponible")

        elif cmd == "/ai":
            if self.on_ai:
                self.on_ai()
            else:
                self.send("\U0001F916 AI Advisor no disponible")

        elif cmd == "/config":
            if self.on_config:
                self.on_config()
            else:
                self.send("\U0001F527 Config no disponible")

        elif cmd == "/golive":
            if self.on_golive:
                self.on_golive()
            else:
                self.send("AI Engine no disponible")

        elif cmd == "/shadow":
            if self.on_shadow:
                self.on_shadow()
            else:
                self.send("AI Engine no disponible")

        elif cmd.startswith("/"):
            self.send(
                "\U0001F4CB <b>Comandos disponibles:</b>\n\n"
                "<b>Control:</b>\n"
                "/start — Reanudar trading\n"
                "/pause — Pausar (no abre trades)\n"
                "/stop — Apagar bot completamente\n\n"
                "<b>Info:</b>\n"
                "/status — Estado actual del bot\n"
                "/config — Config activa (SL/TP/Lev)\n"
                "/regime — Regimen de mercado actual\n\n"
                "<b>AI + Optimizacion:</b>\n"
                "/ai — Pedir analisis DeepSeek ahora\n"
                "/optimize — Forzar optimizacion Optuna\n\n"
                "<b>AI Engine:</b>\n"
                "/golive — Activar trading real (salir de shadow)\n"
                "/shadow — Volver a modo simulado\n"
            )

    # ── Formatted Notifications ───────────────────────────

    def notify_signal(self, signal: TradeSignal, symbol: str = "ETHUSDT"):
        if signal.direction == Signal.NEUTRAL:
            return

        emoji = "\U0001F7E2" if signal.direction == Signal.LONG else "\U0001F534"
        direction = signal.direction.value
        reasons_text = "\n".join(f"  - {r}" for r in signal.reasons[:8])

        msg = (
            f"{emoji} <b>SIGNAL: {direction} {symbol}</b>\n"
            f"{'=' * 30}\n"
            f"\U0001F4CA <b>Score:</b> {signal.score:.1f}/{signal.max_score:.0f} "
            f"({signal.confidence:.0%})\n"
            f"\U0001F4B5 <b>Entry:</b> ${signal.entry_price:,.2f}\n"
            f"\U0001F6D1 <b>Stop Loss:</b> ${signal.stop_loss:,.2f}\n"
            f"\U0001F3AF <b>TP:</b> ${signal.take_profit:,.2f}\n"
            f"\U0001F4C8 <b>R:R:</b> 1:{signal.risk_reward:.2f}\n"
            f"\U0001F4CA <b>ATR:</b> ${signal.atr:,.2f}\n"
            f"\U0001F30A <b>Trend:</b> {signal.trend.value}\n"
            f"{'=' * 30}\n"
            f"<b>Reasons:</b>\n{reasons_text}"
        )
        self.send(msg)

    def notify_order_executed(
        self, side: str, symbol: str, qty: float, price: float,
        sl: float, tp: float, margin: float,
        leverage: int = 0, signal_score: float = 0, max_score: float = 14,
    ):
        # R:R calculation
        risk = abs(price - sl) if sl else 0
        reward = abs(tp - price) if tp else 0
        rr = reward / risk if risk > 0 else 0

        # Leverage confidence tier
        if leverage >= 15:
            lev_tier = "EXCEPTIONAL"
        elif leverage >= 10:
            lev_tier = "HIGH"
        elif leverage >= 7:
            lev_tier = "MEDIUM"
        else:
            lev_tier = "LOW"

        msg = (
            f"\U00002705 <b>ORDER EXECUTED</b>\n"
            f"<b>Side:</b> {side} {symbol}\n"
            f"<b>Qty:</b> {qty:.4f}\n"
            f"<b>Price:</b> ${price:,.2f}\n"
            f"\U0001F6D1 <b>SL:</b> ${sl:,.2f}\n"
            f"\U0001F3AF <b>TP:</b> ${tp:,.2f}\n"
            f"<b>R:R:</b> {rr:.2f}:1\n"
            f"<b>Margin:</b> ${margin:,.2f}\n\n"
            f"\U0001F4CA <b>Signal:</b> {signal_score:.1f}/{max_score:.0f}\n"
            f"\U00002696 <b>Leverage:</b> {leverage}x ({lev_tier} confidence)"
        )
        self.send(msg)

    def notify_position_closed(
        self, side: str, symbol: str, pnl: float, pnl_pct: float, reason: str = "Signal",
    ):
        emoji = "\U0001F4B0" if pnl >= 0 else "\U0001F4A5"
        sign = "+" if pnl >= 0 else ""
        msg = (
            f"{emoji} <b>POSITION CLOSED</b>\n"
            f"<b>Side:</b> {side} {symbol}\n"
            f"<b>P&L:</b> {sign}${pnl:,.2f} ({sign}{pnl_pct:.2f}%)\n"
            f"<b>Reason:</b> {reason}"
        )
        self.send(msg)

    def notify_status_report(
        self,
        balance: float,
        pnl_today: float,
        pnl_week: float,
        trades_today: int,
        wins_today: int,
        is_paused: bool,
        has_position: bool,
        position_side: str = "",
        position_pnl: float = 0,
    ):
        status = "\U000023F8 PAUSED" if is_paused else "\U00002705 ACTIVE"
        sign_d = "+" if pnl_today >= 0 else ""
        sign_w = "+" if pnl_week >= 0 else ""
        wr = (wins_today / trades_today * 100) if trades_today > 0 else 0

        now = datetime.now(timezone.utc).strftime("%H:%M UTC")
        day_name = datetime.now(timezone.utc).strftime("%A")

        pos_line = ""
        if has_position:
            pos_sign = "+" if position_pnl >= 0 else ""
            pos_line = (
                f"\n\U0001F4C8 <b>Position:</b> {position_side} "
                f"({pos_sign}${position_pnl:,.2f})"
            )

        msg = (
            f"\U0001F4CA <b>STATUS REPORT</b> ({now})\n"
            f"{'=' * 30}\n"
            f"<b>State:</b> {status}\n"
            f"<b>Day:</b> {day_name}\n"
            f"\U0001F4B0 <b>Balance:</b> ${balance:,.2f}\n"
            f"\U0001F4C8 <b>P&L Today:</b> {sign_d}${pnl_today:,.2f}\n"
            f"\U0001F4C8 <b>P&L Week:</b> {sign_w}${pnl_week:,.2f}\n"
            f"\U0001F4CA <b>Trades Today:</b> {trades_today} (WR: {wr:.0f}%)"
            f"{pos_line}"
        )
        self.send(msg)

    def notify_error(self, error: str):
        msg = f"\U000026A0 <b>BOT ERROR</b>\n{error}"
        self.send(msg)

    def notify_circuit_breaker(self, reason: str):
        msg = (
            f"\U0001F6A8 <b>CIRCUIT BREAKER ACTIVATED</b>\n"
            f"<b>Reason:</b> {reason}\n"
            f"Trading paused to protect capital."
        )
        self.send(msg)

    def notify_position_monitor(
        self,
        side: str,
        symbol: str,
        entry_price: float,
        current_price: float,
        unrealized_pnl: float,
        tp_price: float,
        sl_price: float,
        qty: float,
        leverage: int,
    ):
        pnl_sign = "+" if unrealized_pnl >= 0 else ""
        pnl_emoji = "\U0001F7E2" if unrealized_pnl >= 0 else "\U0001F534"

        # Distance to TP and SL as percentage
        if entry_price > 0:
            if side == "BUY":
                dist_tp = (tp_price - current_price) / current_price * 100 if tp_price > 0 else 0
                dist_sl = (current_price - sl_price) / current_price * 100 if sl_price > 0 else 0
            else:
                dist_tp = (current_price - tp_price) / current_price * 100 if tp_price > 0 else 0
                dist_sl = (sl_price - current_price) / current_price * 100 if sl_price > 0 else 0
        else:
            dist_tp = dist_sl = 0

        msg = (
            f"{pnl_emoji} <b>POSITION MONITOR</b> — {side} {symbol}\n"
            f"{'=' * 30}\n"
            f"<b>Entry:</b> ${entry_price:,.2f}\n"
            f"<b>Current:</b> ${current_price:,.2f}\n"
            f"<b>Qty:</b> {qty:.3f} ({leverage}x)\n"
            f"\U0001F4B0 <b>uPnL:</b> {pnl_sign}${unrealized_pnl:,.2f}\n"
            f"\U0001F3AF <b>TP:</b> ${tp_price:,.2f} ({dist_tp:+.2f}%)\n"
            f"\U0001F6D1 <b>SL:</b> ${sl_price:,.2f} ({dist_sl:+.2f}%)"
        )
        self.send(msg)

