"""
Main Bot Orchestrator V3 — EthTop1 Full-Capital Swing.

Live trading loop:
  1. Fetches multi-timeframe candle data (4H/1H/15M)
  2. Applies indicators and generates signals
  3. Full-capital sizing with 3x leverage
  4. Day-of-week filter (skip Mondays by default)
  5. Circuit breaker protection
  6. Telegram commands: /start, /stop, /pause, /status
  7. Auto status report every 4 hours
"""
import time
import logging
import sys
import threading
from pathlib import Path
from typing import Optional, Dict
from datetime import datetime, timezone

import pandas as pd

from bot.config import (
    SYMBOL, MARGIN_COIN, LEVERAGE, MARGIN_MODE,
    TIMEFRAMES, INTERVAL_MAP, KLINE_LIMIT,
    LOOP_INTERVAL_SECONDS, PAPER_TRADING,
    LOG_LEVEL, LOG_DIR,
    TP1_CLOSE_PCT, SKIP_DAYS, SKIP_HOURS,
    STATUS_REPORT_INTERVAL_HOURS,
    ATR_SL_MULTIPLIER, ATR_TP1_MULTIPLIER,
    IS_COIN_M, get_param,
)
from bot.bitunix_client import BitunixClient
from bot.indicators import apply_all_indicators
from bot.strategy import StrategyEngine, Signal, TradeSignal
from bot.risk_manager import RiskManager
from bot.telegram_notifier import TelegramBot
from bot.optimizer import AutoOptimizer, HAS_OPTUNA


# ── Logging setup ───────────────────────────────────────
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "bot.log"),
    ],
)
logger = logging.getLogger("MainBot")

DAY_NAMES = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday",
             4: "Friday", 5: "Saturday", 6: "Sunday"}


class TradingBot:
    """Main trading bot orchestrator V3 — EthTop1."""

    def __init__(self):
        self.client = BitunixClient()
        self.strategy = StrategyEngine()
        self.risk_manager = RiskManager()
        self.telegram = TelegramBot()

        # State
        self.running = False
        self.paused = False
        self.current_position: Optional[Dict] = None
        self.account_balance: float = 0.0
        self.initial_balance: float = 0.0
        self.current_day: Optional[str] = None
        self.day_skip_notified: bool = False

        # Daily tracking
        self.pnl_today: float = 0.0
        self.pnl_week: float = 0.0
        self.trades_today: int = 0
        self.wins_today: int = 0
        self.week_start_balance: float = 0.0

        # Status report timer
        self.last_status_report: float = 0
        # Track TP/SL fix attempts to avoid spam
        self._tpsl_fixed_position_id: Optional[str] = None

        # Auto-optimizer
        self.optimizer = AutoOptimizer(bot_instance=self) if HAS_OPTUNA else None
        self.last_optimization_date: Optional[str] = None
        self._optimization_thread: Optional[threading.Thread] = None

        # Wire up Telegram commands
        self.telegram.on_stop = self._cmd_stop
        self.telegram.on_pause = self._cmd_pause
        self.telegram.on_start = self._cmd_start
        self.telegram.on_status = self._cmd_status
        self.telegram.on_optimize = self._cmd_optimize

    # ── Telegram Command Handlers ─────────────────────────

    def _cmd_stop(self):
        """Handle /stop — close positions and shut down."""
        logger.info("STOP command received via Telegram")
        self._close_all_positions()
        self.running = False

    def _cmd_pause(self):
        """Handle /pause — stop opening new trades but manage existing."""
        logger.info("PAUSE command received via Telegram")
        self.paused = True

    def _cmd_start(self):
        """Handle /start — resume trading."""
        logger.info("START command received via Telegram")
        self.paused = False

    def _cmd_status(self):
        """Handle /status — send current status."""
        position = self.check_open_positions()
        has_pos = position is not None
        pos_side = ""
        pos_pnl = 0.0
        if has_pos and position:
            pos_side = position.get("side", "?")
            pos_pnl = float(position.get("unrealizedPnl", position.get("pnl", 0)))

        self.telegram.notify_status_report(
            balance=self.account_balance,
            pnl_today=self.pnl_today,
            pnl_week=self.pnl_week,
            trades_today=self.trades_today,
            wins_today=self.wins_today,
            is_paused=self.paused,
            has_position=has_pos,
            position_side=pos_side,
            position_pnl=pos_pnl,
        )

    def _close_all_positions(self):
        """Close any open position before stopping."""
        try:
            positions = self.client.get_pending_positions(SYMBOL)
            if positions:
                for pos in (positions if isinstance(positions, list) else [positions]):
                    side = pos.get("side", "BUY")
                    qty = pos.get("qty", pos.get("positionSize", "0"))
                    self.client.close_position(SYMBOL, side, str(qty))
                    logger.info(f"Closed position: {side} {qty}")
                    self.telegram.notify_position_closed(
                        side, SYMBOL, 0, 0, "STOP command"
                    )
        except Exception as e:
            logger.error(f"Error closing positions on stop: {e}")

    # ── Data Fetching ─────────────────────────────────────

    def _parse_klines(self, raw_klines: list) -> pd.DataFrame:
        records = []
        for k in raw_klines:
            if isinstance(k, dict):
                records.append({
                    "timestamp": int(k.get("time", k.get("t", 0))),
                    "open": float(k.get("open", k.get("o", 0))),
                    "high": float(k.get("high", k.get("h", 0))),
                    "low": float(k.get("low", k.get("l", 0))),
                    "close": float(k.get("close", k.get("c", 0))),
                    "volume": float(k.get("quoteVol", k.get("baseVol", k.get("volume", k.get("b", 0))))),
                })
            elif isinstance(k, (list, tuple)) and len(k) >= 6:
                records.append({
                    "timestamp": int(k[0]),
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5]),
                })
        if not records:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = pd.DataFrame(records)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.set_index("timestamp").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        return df

    def fetch_candles(self, timeframe: str) -> pd.DataFrame:
        interval = INTERVAL_MAP.get(timeframe, timeframe)
        raw = self.client.get_klines(SYMBOL, interval, limit=KLINE_LIMIT)
        df = self._parse_klines(raw)
        if len(df) > 0:
            df = apply_all_indicators(df, include_smc=True)
        return df

    def update_balance(self) -> float:
        try:
            account = self.client.get_account(MARGIN_COIN)
            if isinstance(account, dict):
                self.account_balance = float(
                    account.get("available", account.get("availableBalance", 0))
                )
            elif isinstance(account, list) and len(account) > 0:
                self.account_balance = float(account[0].get("available", 0))
            if IS_COIN_M:
                logger.info(f"Balance: {self.account_balance:.6f} {MARGIN_COIN}")
            else:
                logger.info(f"Balance: {self.account_balance:,.2f} {MARGIN_COIN}")
        except Exception as e:
            logger.error(f"Failed to get balance: {e}")
        return self.account_balance

    def check_open_positions(self) -> Optional[Dict]:
        try:
            positions = self.client.get_pending_positions(SYMBOL)
            if positions:
                pos = positions[0] if isinstance(positions, list) else positions
                self.current_position = pos
                return pos
        except Exception as e:
            logger.error(f"Failed to check positions: {e}")
        self.current_position = None
        return None

    # ── Trade Execution ───────────────────────────────────

    def open_position(self, signal: TradeSignal) -> bool:
        try:
            sizing = self.risk_manager.calculate_position_size(
                signal, self.account_balance
            )
            if not sizing.is_valid:
                logger.warning(f"Position rejected: {sizing.rejection_reason}")
                return False

            side = "BUY" if signal.direction == Signal.LONG else "SELL"

            # Set leverage
            try:
                self.client.change_leverage(SYMBOL, LEVERAGE, MARGIN_COIN)
                logger.info(f"Leverage set to {LEVERAGE}x")
            except Exception as e:
                logger.warning(f"Leverage change failed: {e}")

            # Coin-M: qty is integer contracts; Linear: qty is ETH with 3 decimals
            qty_str = f"{int(sizing.quantity)}" if IS_COIN_M else f"{sizing.quantity:.3f}"
            tp_str = f"{signal.take_profit:.2f}"
            sl_str = f"{signal.stop_loss:.2f}"

            if PAPER_TRADING:
                logger.info(f"[PAPER] {side} {qty_str} {SYMBOL} SL={sl_str} TP={tp_str}")
                self.telegram.notify_signal(signal, SYMBOL)
                return True

            # Place market order (without TP/SL — Bitunix ignores them inline)
            result = self.client.place_order(
                symbol=SYMBOL, side=side, qty=qty_str,
                order_type="MARKET", trade_side="OPEN",
            )
            logger.info(f"Order placed: {result}")

            # Wait for position to appear, then set TP/SL separately
            order_id = result.get("orderId", "unknown")
            import time as _time
            _time.sleep(1)  # Give exchange time to fill

            # Find the position to get its positionId and REAL entry price
            pos_id = None
            real_entry = None
            pos_data = None
            for _retry in range(5):
                positions = self.client.get_pending_positions(SYMBOL)
                if positions:
                    pos_data = positions[0] if isinstance(positions, list) else positions
                    pos_id = pos_data.get("positionId", "")
                    real_entry = float(pos_data.get("avgOpenPrice", pos_data.get("entryPrice", 0)))
                    break
                _time.sleep(1)

            # Mark that we have a position open (prevent duplicate trades next cycle)
            if pos_data:
                self.current_position = pos_data

            if pos_id:
                # RECALCULATE TP/SL based on REAL entry price (not signal price)
                # Signal TP/SL are based on candle close, but market order fills at different price
                if real_entry and real_entry > 0:
                    atr = signal.atr
                    if side == "BUY":  # LONG
                        real_tp = real_entry + (atr * ATR_TP1_MULTIPLIER)
                        real_sl = real_entry - (atr * ATR_SL_MULTIPLIER)
                    else:  # SHORT
                        real_tp = real_entry - (atr * ATR_TP1_MULTIPLIER)
                        real_sl = real_entry + (atr * ATR_SL_MULTIPLIER)
                    tp_str = f"{real_tp:.2f}"
                    sl_str = f"{real_sl:.2f}"
                    logger.info(
                        f"Recalculated TP/SL from real entry ${real_entry:,.2f}: "
                        f"TP={tp_str} SL={sl_str} (signal was TP={signal.take_profit:.2f} SL={signal.stop_loss:.2f})"
                    )

                # Set TP and SL on the position
                try:
                    tpsl_result = self.client.place_tpsl_order(
                        symbol=SYMBOL,
                        position_id=pos_id,
                        tp_price=tp_str,
                        sl_price=sl_str,
                    )
                    logger.info(f"TP/SL set on position {pos_id}: TP={tp_str} SL={sl_str} -> {tpsl_result}")
                except Exception as e:
                    logger.error(f"Failed to set TP/SL: {e}")
                    self.telegram.notify_error(f"⚠️ TP/SL NOT SET: {e}")
                    # CRITICAL: If TP/SL fails, close the position immediately — too dangerous
                    try:
                        logger.warning("Closing position because TP/SL could not be set (unsafe)")
                        self.client.close_position(SYMBOL, side, qty_str)
                        self.telegram.notify_error("Position closed automatically — TP/SL failed")
                        self.current_position = None
                        return False
                    except Exception as close_err:
                        logger.error(f"CRITICAL: Could not close unprotected position: {close_err}")
                        self.telegram.notify_error(f"🚨 CRITICAL: Position open WITHOUT TP/SL and could not close: {close_err}")
            else:
                logger.error("Could not find position after order fill — TP/SL NOT SET")
                self.telegram.notify_error("Position not found after fill — TP/SL NOT SET")

            # Track position for management
            track_id = pos_id or order_id
            # Use real entry price for tracking if available
            entry_for_track = real_entry if (real_entry and real_entry > 0) else signal.entry_price
            tp_for_track = float(tp_str)
            sl_for_track = float(sl_str)

            self.risk_manager.init_trailing_stop(
                track_id, entry_for_track, sl_for_track,
                tp_for_track, tp_for_track,  # TP2 = TP1 (single target)
                side, signal.atr, sizing.quantity
            )

            self.telegram.notify_signal(signal, SYMBOL)
            self.telegram.notify_order_executed(
                side, SYMBOL, sizing.quantity, entry_for_track,
                sl_for_track, tp_for_track, sizing.margin_required
            )
            return True

        except Exception as e:
            error_msg = f"Failed to open position: {e}"
            logger.error(error_msg)
            self.telegram.notify_error(error_msg)
            return False

    def manage_position(self, current_price: float):
        """Handle position that was closed by exchange (TP/SL hit)."""
        # Called from run_once when had_position=True but check_open_positions()=None
        logger.info("Position closed by exchange (TP/SL hit)")

        # Try to get PnL from history
        pnl = 0.0
        try:
            history = self.client.get_history_positions(SYMBOL, limit=1)
            if history:
                last = history[0] if isinstance(history, list) else history
                pnl = float(last.get("realizedPnl", last.get("pnl", 0)))
        except Exception as e:
            logger.error(f"Failed to get trade history: {e}")

        # Update tracking
        self.pnl_today += pnl
        self.pnl_week += pnl
        self.trades_today += 1
        if pnl > 0:
            self.wins_today += 1

        self.risk_manager.record_trade(pnl)
        self.risk_manager.update_circuit_breaker(
            pnl, self.account_balance, is_loss=(pnl < 0)
        )

        reason = "Take Profit" if pnl >= 0 else "Stop Loss"
        pnl_pct = (pnl / self.account_balance * 100) if self.account_balance > 0 else 0
        self.telegram.notify_position_closed("", SYMBOL, pnl, pnl_pct, reason)

        # Clear trailing stops
        for pos_id in list(self.risk_manager.trailing_stops.keys()):
            self.risk_manager.remove_trailing_stop(pos_id)

        self.current_position = None
        self._tpsl_fixed_position_id = None  # Reset for next position

    # ── Optimization Commands ──────────────────────────────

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

    def _check_optimization_time(self):
        """Check if it's time for nightly optimization (3:00-5:00 AM UTC window).

        Retries every 15 min if position is open, until 5:00 AM UTC.
        """
        if not self.optimizer:
            return

        now_utc = datetime.now(timezone.utc)
        today_str = now_utc.strftime("%Y-%m-%d")

        # Already optimized today?
        if self.last_optimization_date == today_str:
            return

        # Window: 3:00 AM - 5:00 AM UTC (retries if position open)
        if now_utc.hour < 3 or now_utc.hour >= 5:
            return

        # Don't run if already running
        if self._optimization_thread and self._optimization_thread.is_alive():
            return

        # Don't run while in a position — will retry in ~15 min
        if self.current_position is not None:
            logger.debug("Optimization deferred — position open (will retry until 5 AM UTC)")
            return

        logger.info("Launching nightly optimization...")
        self.last_optimization_date = today_str
        self._optimization_thread = threading.Thread(
            target=self.optimizer.run_optimization,
            daemon=True,
            name="optimizer-nightly",
        )
        self._optimization_thread.start()

    # ── Periodic Status Report ────────────────────────────

    def _maybe_send_status(self):
        now = time.time()
        interval = STATUS_REPORT_INTERVAL_HOURS * 3600
        if now - self.last_status_report >= interval:
            self.last_status_report = now
            self._cmd_status()

    # ── Main Loop ─────────────────────────────────────────

    def run_once(self):
        try:
            now_utc = datetime.now(timezone.utc)
            today = now_utc.strftime("%Y-%m-%d")

            # Daily reset
            if today != self.current_day:
                self.risk_manager.reset_daily()
                self.current_day = today
                self.pnl_today = 0.0
                self.trades_today = 0
                self.wins_today = 0
                self.day_skip_notified = False

                # Weekly reset on Monday (even though we skip trading)
                if now_utc.weekday() == 0:
                    self.pnl_week = 0.0
                    self.week_start_balance = self.account_balance

            # Periodic status report
            self._maybe_send_status()

            # Check if nightly optimization should run
            self._check_optimization_time()

            # Check if bot is paused
            if self.paused:
                logger.debug("Bot is paused — skipping cycle")
                return

            # Circuit breaker check
            if not self.risk_manager.is_trading_allowed():
                logger.warning("Circuit breaker active — skipping cycle")
                return

            # Always check for open positions (even on skip days — could be from Friday)
            self.update_balance()
            had_position = self.current_position is not None
            position = self.check_open_positions()

            if position:
                df_15m = self.fetch_candles(TIMEFRAMES["entry"])
                if len(df_15m) > 0:
                    current_price = df_15m["close"].iloc[-1]
                    # Extract position details for monitoring
                    pos_side = position.get("side", "?")
                    entry_price = float(position.get("avgOpenPrice", position.get("entryPrice", 0)))
                    qty = float(position.get("qty", position.get("positionSize", 0)))
                    upnl = float(position.get("unrealizedPnl", position.get("pnl", 0)))
                    tp_price = float(position.get("tpPrice", 0) or 0)
                    sl_price = float(position.get("slPrice", 0) or 0)

                    # SAFETY: If position has no TP/SL, try to set them ONCE from ATR
                    pos_id_check = position.get("positionId", "")
                    if (tp_price == 0 or sl_price == 0) and entry_price > 0 and self._tpsl_fixed_position_id != pos_id_check:
                        self._tpsl_fixed_position_id = pos_id_check  # Mark as attempted
                        logger.warning(f"Position has NO TP/SL! Attempting to set from ATR...")
                        try:
                            df_for_atr = df_15m
                            if "atr" in df_for_atr.columns and len(df_for_atr) > 0:
                                atr = df_for_atr["atr"].iloc[-1]
                            else:
                                # Fallback: calculate ATR manually
                                atr = (df_for_atr["high"] - df_for_atr["low"]).rolling(14).mean().iloc[-1]

                            pos_id = position.get("positionId", "")
                            if pos_side == "BUY":
                                fix_tp = entry_price + (atr * ATR_TP1_MULTIPLIER)
                                fix_sl = entry_price - (atr * ATR_SL_MULTIPLIER)
                            else:
                                fix_tp = entry_price - (atr * ATR_TP1_MULTIPLIER)
                                fix_sl = entry_price + (atr * ATR_SL_MULTIPLIER)

                            # Validate: TP must be in right direction vs current price
                            tp_valid = (pos_side == "BUY" and fix_tp > current_price) or \
                                       (pos_side == "SELL" and fix_tp < current_price)
                            sl_valid = (pos_side == "BUY" and fix_sl < current_price) or \
                                       (pos_side == "SELL" and fix_sl > current_price)

                            fix_tp_str = f"{fix_tp:.2f}" if tp_valid else None
                            fix_sl_str = f"{fix_sl:.2f}" if sl_valid else None

                            if fix_tp_str or fix_sl_str:
                                tpsl_fix = self.client.place_tpsl_order(
                                    symbol=SYMBOL,
                                    position_id=pos_id,
                                    tp_price=fix_tp_str,
                                    sl_price=fix_sl_str,
                                )
                                logger.info(f"TP/SL FIXED on position {pos_id}: TP={fix_tp_str} SL={fix_sl_str} -> {tpsl_fix}")
                                self.telegram.send(
                                    f"🔧 <b>TP/SL auto-fixed</b>\n"
                                    f"TP: ${fix_tp:.2f}\nSL: ${fix_sl:.2f}"
                                )
                            else:
                                logger.warning(f"Cannot fix TP/SL: TP valid={tp_valid}, SL valid={sl_valid}")
                        except Exception as e:
                            logger.error(f"Failed to auto-fix TP/SL: {e}")

                    # Log monitoring info
                    if IS_COIN_M:
                        logger.info(
                            f"{SYMBOL} {pos_side} | Entry: ${entry_price:,.2f} | "
                            f"Price: ${current_price:,.2f} | uPnL: {upnl:.6f} {MARGIN_COIN} | "
                            f"Qty: {qty:.0f} contracts | TP: ${tp_price:,.2f} | SL: ${sl_price:,.2f}"
                        )
                    else:
                        logger.info(
                            f"{SYMBOL} {pos_side} | Entry: ${entry_price:,.2f} | "
                            f"Price: ${current_price:,.2f} | uPnL: {upnl:,.2f} {MARGIN_COIN} | "
                            f"TP: ${tp_price:,.2f} | SL: ${sl_price:,.2f}"
                        )

                    # Send Telegram monitor every status interval (reuse the 4h timer)
                    now = time.time()
                    interval = STATUS_REPORT_INTERVAL_HOURS * 3600
                    if now - self.last_status_report >= interval:
                        self.last_status_report = now
                        self.telegram.notify_position_monitor(
                            side=pos_side,
                            symbol=SYMBOL,
                            entry_price=entry_price,
                            current_price=current_price,
                            unrealized_pnl=upnl,
                            tp_price=tp_price,
                            sl_price=sl_price,
                            qty=qty,
                            leverage=LEVERAGE,
                        )
                return

            # If we had a position before but now it's gone → closed by exchange TP/SL
            if had_position:
                self.manage_position(0)
                return  # Don't open new trade same cycle — wait for next

            # Day-of-week filter: skip opening NEW trades on configured days
            active_skip_days = get_param("SKIP_DAYS", SKIP_DAYS)
            current_weekday = now_utc.weekday()
            if current_weekday in active_skip_days:
                if not self.day_skip_notified:
                    day_name = DAY_NAMES.get(current_weekday, str(current_weekday))
                    logger.info(f"Skip day: {day_name} — no new trades")
                    self.telegram.notify_day_skip(day_name)
                    self.day_skip_notified = True
                # Sleep longer on skip days without position (save API calls)
                self._skip_day_sleep = True
                return

            # Hour filter (UTC): skip low-volatility hours per optimizer
            active_skip_hours = get_param("SKIP_HOURS", SKIP_HOURS)
            current_hour_utc = now_utc.hour
            if current_hour_utc in active_skip_hours:
                logger.debug(f"Skip hour: {current_hour_utc}:00 UTC — no new trades")
                return

            # Fetch candle data for signal generation
            df_4h = self.fetch_candles(TIMEFRAMES["trend"])
            df_1h = self.fetch_candles(TIMEFRAMES["confirm"])
            df_15m = self.fetch_candles(TIMEFRAMES["entry"])

            if len(df_15m) < 60 or len(df_1h) < 30 or len(df_4h) < 10:
                logger.warning("Not enough candle data — skipping")
                return

            current_price = df_15m["close"].iloc[-1]
            logger.info(f"{SYMBOL} price: ${current_price:,.2f}")

            # Generate signal
            signal = self.strategy.generate_signal(df_4h, df_1h, df_15m)
            logger.info(
                f"Signal: {signal.direction.value} | "
                f"Score: {signal.score:.1f}/{signal.max_score:.0f} | "
                f"Trend: {signal.trend.value}"
            )

            if signal.is_valid:
                # Validate TP vs current price (avoid error 30026)
                if signal.direction == Signal.LONG and signal.take_profit <= current_price:
                    logger.warning(
                        f"Signal skipped: TP {signal.take_profit:.2f} <= price {current_price:.2f} (already past TP)"
                    )
                elif signal.direction == Signal.SHORT and signal.take_profit >= current_price:
                    logger.warning(
                        f"Signal skipped: TP {signal.take_profit:.2f} >= price {current_price:.2f} (already past TP)"
                    )
                else:
                    logger.info("VALID SIGNAL — Opening position")
                    for reason in signal.reasons:
                        logger.info(f"  > {reason}")
                    self.open_position(signal)

        except Exception as e:
            error_msg = f"Bot loop error: {e}"
            logger.error(error_msg, exc_info=True)
            self.telegram.notify_error(error_msg)

    def start(self):
        self.running = True
        self.paused = False
        self.last_status_report = time.time()

        logger.info("=" * 50)
        contract_type = "Coin-M (inverse)" if IS_COIN_M else "USDT-M (linear)"
        logger.info(f"  BITUNIX QUANT BOT V3 — EthTop1 [{contract_type}]")
        logger.info(f"  Symbol: {SYMBOL}")
        logger.info(f"  Margin: {MARGIN_COIN}")
        logger.info(f"  Leverage: {LEVERAGE}x")
        logger.info(f"  Mode: {'PAPER' if PAPER_TRADING else 'LIVE'}")
        active_skip_hours = get_param("SKIP_HOURS", SKIP_HOURS)
        skip_h_str = ", ".join(f"{h}:00" for h in sorted(active_skip_hours)) if active_skip_hours else "ninguna"
        logger.info(f"  Skip hours UTC: [{skip_h_str}]")
        logger.info("=" * 50)

        # Start Telegram command polling
        self.telegram.start_polling()

        # Get initial balance
        self.update_balance()
        self.initial_balance = self.account_balance
        self.week_start_balance = self.account_balance

        active_skip_h = get_param("SKIP_HOURS", SKIP_HOURS)
        skip_str = ", ".join(f"{h}:00" for h in sorted(active_skip_h)) if active_skip_h else "ninguna"
        bal_str = f"{self.account_balance:.6f} {MARGIN_COIN}" if IS_COIN_M else f"{self.account_balance:,.2f} {MARGIN_COIN}"
        self.telegram.send(
            f"\U0001F680 <b>Bot V3 EthTop1 Started [{contract_type}]</b>\n"
            f"<b>Symbol:</b> {SYMBOL}\n"
            f"<b>Margin:</b> {MARGIN_COIN}\n"
            f"<b>Leverage:</b> {LEVERAGE}x\n"
            f"<b>Mode:</b> {'PAPER' if PAPER_TRADING else 'LIVE'}\n"
            f"<b>Skip hours UTC:</b> [{skip_str}]\n"
            f"<b>Balance:</b> {bal_str}\n"
            f"\n<b>Comandos:</b>\n"
            f"/start — Reanudar\n"
            f"/pause — Pausar\n"
            f"/stop — Apagar\n"
            f"/status — Estado actual"
        )

        while self.running:
            self._skip_day_sleep = False
            try:
                self.run_once()
            except Exception as e:
                logger.error(f"Unhandled error: {e}", exc_info=True)
            # Sleep longer on skip days without open position
            sleep_time = 300 if self._skip_day_sleep else LOOP_INTERVAL_SECONDS
            time.sleep(sleep_time)

    def stop(self):
        self.running = False
        self.telegram.stop_polling()
        self.telegram.send("\U0001F534 <b>Bot V3 STOPPED</b>")
        self.client.close()
        logger.info("Bot stopped")


def main():
    bot = TradingBot()
    try:
        bot.start()
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt")
    finally:
        bot.stop()


if __name__ == "__main__":
    main()
