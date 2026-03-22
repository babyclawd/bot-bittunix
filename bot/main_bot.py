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
        # Track positions where TP/SL was successfully set at open
        # Bitunix doesn't return tpPrice/slPrice in position data,
        # so we must NEVER try to "fix" TP/SL — it can REMOVE the SL
        self._tpsl_confirmed_position_id: Optional[str] = None

        # Consecutive failure tracking — cooldown after 3 failures
        self._consecutive_failures: int = 0
        self._failure_cooldown_until: float = 0
        self._skip_day_sleep: bool = False

        # Auto-optimizer
        self.optimizer = AutoOptimizer(bot_instance=self) if HAS_OPTUNA else None
        self.last_optimization_date: Optional[str] = None
        self._optimization_thread: Optional[threading.Thread] = None

        # AI Advisor (DeepSeek V3.2) — runs at 00:00 UTC, 3h before Optuna
        self.last_ai_advisor_date: Optional[str] = None
        self._ai_advisor_thread: Optional[threading.Thread] = None

        # Wire up Telegram commands
        self.telegram.on_stop = self._cmd_stop
        self.telegram.on_pause = self._cmd_pause
        self.telegram.on_start = self._cmd_start
        self.telegram.on_status = self._cmd_status
        self.telegram.on_optimize = self._cmd_optimize
        self.telegram.on_regime = self._cmd_regime
        self.telegram.on_ai = self._cmd_ai
        self.telegram.on_config = self._cmd_config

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

            # ── VALIDATE TP/SL BEFORE SENDING ────────────────────────
            # Fetch live price to make sure TP is on the correct side
            try:
                ticker = self.client.get_ticker(SYMBOL)
                live_price = float(ticker.get("last", 0) or 0)
            except Exception:
                live_price = signal.entry_price

            tp_price = signal.take_profit
            sl_price = signal.stop_loss
            atr = signal.atr

            if side == "SELL":
                # SHORT: TP must be BELOW live price, SL must be ABOVE
                if tp_price >= live_price:
                    tp_price = live_price - (atr * get_param("ATR_TP1_MULTIPLIER", 1.3))
                    logger.warning(f"TP was above live price for SHORT — recalculated from live: TP={tp_price:.2f}")
                if sl_price <= live_price:
                    sl_price = live_price + (atr * get_param("ATR_SL_MULTIPLIER", 2.5))
            else:
                # LONG: TP must be ABOVE live price, SL must be BELOW
                if tp_price <= live_price:
                    tp_price = live_price + (atr * get_param("ATR_TP1_MULTIPLIER", 1.3))
                    logger.warning(f"TP was below live price for LONG — recalculated from live: TP={tp_price:.2f}")
                if sl_price >= live_price:
                    sl_price = live_price - (atr * get_param("ATR_SL_MULTIPLIER", 2.5))

            # Enforce minimum R:R of 0.8:1 (TP distance >= 80% of SL distance)
            tp_dist = abs(tp_price - live_price)
            sl_dist = abs(sl_price - live_price)
            if sl_dist > 0 and tp_dist / sl_dist < 0.8:
                tp_dist = sl_dist * 0.8
                if side == "SELL":
                    tp_price = live_price - tp_dist
                else:
                    tp_price = live_price + tp_dist
                logger.warning(f"R:R too low — adjusted TP to {tp_price:.2f} for min 0.8:1 ratio")

            tp_str = f"{tp_price:.2f}"
            sl_str = f"{sl_price:.2f}"

            if PAPER_TRADING:
                logger.info(f"[PAPER] {side} {qty_str} {SYMBOL} SL={sl_str} TP={tp_str}")
                self.telegram.notify_signal(signal, SYMBOL)
                return True

            # ── PLACE ORDER WITH TP/SL INLINE ──────────────────────────
            result = self.client.place_order(
                symbol=SYMBOL, side=side, qty=qty_str,
                order_type="MARKET", trade_side="OPEN",
                tp_price=tp_str,
                sl_price=sl_str,
            )
            logger.info(f"Order placed WITH TP/SL: {result} (TP={tp_str} SL={sl_str})")

            # Wait for position to appear to track it
            time.sleep(1)  # Give exchange time to fill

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
                time.sleep(1)

            # Mark position open (prevent duplicate trades next cycle)
            if pos_data:
                self.current_position = pos_data

            if pos_id:
                # Mark TP/SL as confirmed — NEVER try to "fix" it later
                self._tpsl_confirmed_position_id = pos_id

                # REFINE TP/SL if real entry differs from signal price
                # The inline TP/SL are based on signal price (candle close).
                # Real fill price may differ → adjust TP/SL to maintain correct ATR distances.
                if real_entry and real_entry > 0:
                    atr = signal.atr
                    if side == "BUY":
                        real_tp = real_entry + (atr * ATR_TP1_MULTIPLIER)
                        real_sl = real_entry - (atr * ATR_SL_MULTIPLIER)
                    else:
                        real_tp = real_entry - (atr * ATR_TP1_MULTIPLIER)
                        real_sl = real_entry + (atr * ATR_SL_MULTIPLIER)

                    new_tp_str = f"{real_tp:.2f}"
                    new_sl_str = f"{real_sl:.2f}"

                    # Only update if entry price differs significantly (> $0.50)
                    if abs(real_entry - signal.entry_price) > 0.50:
                        logger.info(
                            f"Refining TP/SL from real entry ${real_entry:,.2f}: "
                            f"TP={new_tp_str} SL={new_sl_str} (signal was TP={tp_str} SL={sl_str})"
                        )
                        try:
                            tpsl_result = self.client.place_tpsl_order(
                                symbol=SYMBOL,
                                position_id=pos_id,
                                tp_price=new_tp_str,
                                sl_price=new_sl_str,
                            )
                            logger.info(f"TP/SL refined on position {pos_id}: TP={new_tp_str} SL={new_sl_str} -> {tpsl_result}")
                            tp_str = new_tp_str
                            sl_str = new_sl_str
                        except Exception as e:
                            # Refinement failed but original TP/SL from inline order is still active
                            logger.warning(f"TP/SL refinement failed (original inline TP/SL still active): {e}")
                    else:
                        logger.info(
                            f"Entry ${real_entry:,.2f} close to signal ${signal.entry_price:,.2f} — "
                            f"keeping inline TP/SL (TP={tp_str} SL={sl_str})"
                        )
            else:
                logger.warning("Could not find position after order fill — inline TP/SL should still be active")

            # Track position for management
            order_id = result.get("orderId", "") if isinstance(result, dict) else ""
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
        self._tpsl_confirmed_position_id = None  # Reset for next position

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

    def _cmd_regime(self):
        """Handle /regime — show current market regime."""
        try:
            if not self.optimizer:
                self.telegram.send("Optimizer no disponible")
                return
            df = self.optimizer._download_candles()
            if df is None or len(df) < 100:
                self.telegram.send("No hay datos suficientes")
                return
            regime = self.optimizer._compute_regime_fingerprint(df)
            exh = regime.get('exhaustion_label', 'NEUTRAL')
            exh_emoji = {
                "SOBRECOMPRA": "\U0001F534", "SOBREVENTA": "\U0001F535",
                "ESTIRADO_BULL": "\U0001F7E0", "ESTIRADO_BEAR": "\U0001F7E3",
                "NEUTRAL": "\u2705",
            }.get(exh, "\u2705")
            self.telegram.send(
                f"\U0001F30D <b>REGIMEN DE MERCADO ACTUAL</b>\n"
                f"{'=' * 28}\n\n"
                f"Volatilidad: {regime['vol_label']}\n"
                f"Tendencia: {regime['trend_label']} (score: {regime['trend_score']:.2f})\n"
                f"Momentum: {regime['momentum_label']}\n"
                f"{exh_emoji} Estado: {exh}\n\n"
                f"RSI: {regime['rsi']:.1f}\n"
                f"ADX: {regime['adx']:.1f}\n"
                f"EMA slope: {regime['ema_slope']:+.6f}\n"
                f"ATR%: {regime['atr_pct']:.4f}\n"
                f"ExhaustionDir: {regime['exhaustion_dir']:.2f}"
            )
        except Exception as e:
            self.telegram.send(f"Error regime: {e}")

    def _cmd_ai(self):
        """Handle /ai — force AI analysis now."""
        if self._ai_advisor_thread and self._ai_advisor_thread.is_alive():
            self.telegram.send("\U0001F916 AI Advisor ya en curso...")
            return
        self.telegram.send("\U0001F916 Consultando DeepSeek V3...")
        self._ai_advisor_thread = threading.Thread(
            target=self._run_ai_advisor,
            daemon=True,
            name="ai-advisor-manual",
        )
        self._ai_advisor_thread.start()

    def _cmd_config(self):
        """Handle /config — show current active config."""
        from bot.config import get_all_optimizable, SKIP_DAYS, SKIP_HOURS, get_param, LEVERAGE
        params = get_all_optimizable()
        skip_h = list(get_param("SKIP_HOURS", SKIP_HOURS))
        skip_str = ", ".join(f"{h}:00" for h in sorted(skip_h)) if skip_h else "ninguna"

        # Check if using optimized config
        active_path = self.optimizer.active_config_path if self.optimizer else None
        source = "Optimizada" if (active_path and active_path.exists()) else "Default (EthTop1)"

        self.telegram.send(
            f"\U0001F527 <b>CONFIG ACTIVA</b> ({source})\n"
            f"{'=' * 28}\n\n"
            f"SL: {params.get('ATR_SL_MULTIPLIER', '?')} ATR\n"
            f"TP: {params.get('ATR_TP1_MULTIPLIER', '?')} ATR\n"
            f"Leverage: {get_param('LEVERAGE', LEVERAGE)}x\n"
            f"Min signal: {params.get('MIN_SIGNAL_SCORE', '?')}\n"
            f"Min RR: {params.get('MIN_RR_RATIO', '?')}\n"
            f"Skip horas UTC: [{skip_str}]\n"
            f"Skip dias: {list(get_param('SKIP_DAYS', SKIP_DAYS))}\n\n"
            f"Top pesos:\n"
            f"  EMA align: {params.get('WEIGHT_EMA_ALIGNMENT', '?')}\n"
            f"  ADX: {params.get('WEIGHT_ADX', '?')}\n"
            f"  RSI: {params.get('WEIGHT_RSI', '?')}\n"
            f"  MACD: {params.get('WEIGHT_MACD_POSITIVE', '?')}\n"
            f"  StochRSI: {params.get('WEIGHT_STOCHRSI_BOUNCE', '?')}"
        )

    def _check_ai_advisor_time(self):
        """Check if it's time for AI advisor (00:00-01:00 AM UTC window).

        Runs DeepSeek V3.2 analysis 3h before Optuna so results are ready.
        """
        if not self.optimizer:
            return

        now_utc = datetime.now(timezone.utc)
        today_str = now_utc.strftime("%Y-%m-%d")

        # Already ran today?
        if self.last_ai_advisor_date == today_str:
            return

        # Window: 00:00 - 01:00 UTC
        if now_utc.hour != 0:
            return

        # Don't run if already running
        if self._ai_advisor_thread and self._ai_advisor_thread.is_alive():
            return

        logger.info("Launching AI Strategy Advisor (DeepSeek V3.2)...")
        self.last_ai_advisor_date = today_str
        self._ai_advisor_thread = threading.Thread(
            target=self._run_ai_advisor,
            daemon=True,
            name="ai-advisor-nightly",
        )
        self._ai_advisor_thread.start()

    def _run_ai_advisor(self):
        """Run AI advisor and store results for Optuna to use at 03:00."""
        try:
            from bot.ai_advisor import AIStrategyAdvisor
            from bot.indicators import apply_all_indicators
            from bot.config import get_all_optimizable, SKIP_DAYS, SKIP_HOURS, get_param

            advisor = AIStrategyAdvisor()
            if not advisor.is_available:
                logger.warning("DeepSeek API key not configured — AI advisor skipped")
                return

            # Download fresh data for analysis
            df = self.optimizer._download_candles()
            if df is None or len(df) < 100:
                logger.error("Not enough data for AI analysis")
                return

            # Compute regime
            regime = self.optimizer._compute_regime_fingerprint(df)

            # Get current params
            current_cfg = get_all_optimizable()
            current_cfg["SKIP_DAYS"] = list(get_param("SKIP_DAYS", SKIP_DAYS))
            current_cfg["SKIP_HOURS"] = list(get_param("SKIP_HOURS", SKIP_HOURS))

            # Run analysis
            df_recent = apply_all_indicators(df.tail(100).copy(), include_smc=False)
            analysis = advisor.analyze_market(
                regime=regime,
                recent_candles=df_recent,
                current_params=current_cfg,
            )

            # Store for Optuna to use at 03:00
            self.optimizer._ai_suggestions = analysis
            self.optimizer._last_regime = regime

            # Send to Telegram
            if hasattr(self, "telegram"):
                self.telegram.send(advisor.format_for_telegram(analysis))

            logger.info(
                f"AI Advisor complete: bias={analysis['bias']}, "
                f"confidence={analysis['confidence']}%, source={analysis['source']}"
            )

        except Exception as e:
            logger.error(f"AI Advisor failed: {e}", exc_info=True)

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

        logger.info("Launching nightly optimization (Optuna + AI merge)...")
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

            # Check if AI advisor should run (00:00 UTC)
            self._check_ai_advisor_time()
            # Check if nightly optimization should run (03:00 UTC)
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

                    # NOTE: Bitunix API does NOT return tpPrice/slPrice in position data.
                    # TP/SL are set at open (line ~302) and confirmed via _tpsl_confirmed_position_id.
                    # DO NOT attempt to "fix" TP/SL here — sending sl=None REMOVES the stop loss!
                    pos_id_check = position.get("positionId", "")
                    if (tp_price == 0 or sl_price == 0) and self._tpsl_confirmed_position_id != pos_id_check:
                        # This is a position the bot didn't open (manual or from before restart)
                        # Only warn once, do NOT try to set TP/SL (could overwrite existing ones)
                        self._tpsl_confirmed_position_id = pos_id_check
                        logger.warning(
                            f"Position {pos_id_check} detected without TP/SL data from API. "
                            f"This is normal (Bitunix API limitation). "
                            f"If this position was opened by the bot, TP/SL were set at open."
                        )
                        self.telegram.send(
                            f"⚠️ <b>Posición detectada</b>\n"
                            f"ID: {pos_id_check}\n"
                            f"La API no devuelve TP/SL pero deberían estar puestos.\n"
                            f"Verifica en Bitunix manualmente."
                        )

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
                    # Check consecutive failure cooldown
                    if self._consecutive_failures >= 3 and time.time() < self._failure_cooldown_until:
                        remaining = int(self._failure_cooldown_until - time.time())
                        logger.warning(
                            f"In cooldown ({self._consecutive_failures} consecutive failures). "
                            f"Waiting {remaining}s before next attempt."
                        )
                    else:
                        if self._consecutive_failures >= 3:
                            self._consecutive_failures = 0  # Cooldown expired, reset
                        logger.info("VALID SIGNAL — Opening position")
                        for reason in signal.reasons:
                            logger.info(f"  > {reason}")
                        success = self.open_position(signal)
                        if success:
                            self._consecutive_failures = 0
                        else:
                            self._consecutive_failures += 1
                            if self._consecutive_failures >= 3:
                                self._failure_cooldown_until = time.time() + 300  # 5 min cooldown
                                logger.warning(
                                    f"3 consecutive failures — entering 5 min cooldown"
                                )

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
