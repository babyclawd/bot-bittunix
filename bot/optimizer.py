"""
Auto-Optimizer Module — Nightly Bayesian Optimization with Optuna.

Runs 300 trials each night at 3:00 AM UTC:
1. Downloads fresh 90d candle data
2. Splits into 70d train + 20d validation (walk-forward)
3. Optuna optimizes ~25 parameters on training data
4. Best config validated on out-of-sample data
5. If validation score > current score -> apply new config
6. Notifies via Telegram with before/after comparison
"""
import logging
import time
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import numpy as np

logger = logging.getLogger("Optimizer")

# Optuna import (graceful fallback)
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False
    logger.warning("Optuna not installed — auto-optimization disabled. Run: pip install optuna")


class AutoOptimizer:
    """Nightly Bayesian optimization of strategy parameters."""

    STUDY_NAME = "ethtop1_nightly"
    N_TRIALS = 300
    MIN_TRADES_VALIDATION = 15
    TRAIN_DAYS = 70
    VALIDATION_DAYS = 20
    TOTAL_DAYS = 90

    def __init__(self, bot_instance=None):
        self.bot = bot_instance
        self.project_root = Path(__file__).resolve().parent.parent
        self.db_path = self.project_root / "data" / "optuna_study.db"
        self.history_dir = self.project_root / "configs" / "history"
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self.active_config_path = self.project_root / "configs" / "active_optimized.json"
        self._running = False

        # Load persisted optimized config on startup
        self._load_persisted_config()

    # ── Persistence ────────────────────────────────────────

    def _load_persisted_config(self):
        """Load saved optimized config from disk and apply as hot-reload overrides."""
        if not self.active_config_path.exists():
            logger.info("No persisted optimized config — using defaults")
            return

        try:
            with open(self.active_config_path, "r") as f:
                params = json.load(f)

            from bot.config import set_param_overrides
            set_param_overrides(params)

            skip_h = params.get("SKIP_HOURS", [])
            skip_str = ", ".join(f"{h}:00" for h in sorted(skip_h)) if skip_h else "ninguna"
            logger.info(
                f"Loaded persisted config: SL={params.get('ATR_SL_MULTIPLIER')}, "
                f"TP={params.get('ATR_TP1_MULTIPLIER')}, Lev={params.get('LEVERAGE')}, "
                f"Skip hours UTC=[{skip_str}]"
            )
        except Exception as e:
            logger.error(f"Failed to load persisted config: {e}")

    def _persist_config(self, params: Dict):
        """Save optimized config to disk so it survives restarts."""
        try:
            serializable = {}
            for k, v in params.items():
                if isinstance(v, (list, tuple)):
                    serializable[k] = list(v)
                else:
                    serializable[k] = v

            with open(self.active_config_path, "w") as f:
                json.dump(serializable, f, indent=2)

            logger.info(f"Persisted optimized config to {self.active_config_path}")
        except Exception as e:
            logger.error(f"Failed to persist config: {e}")

    # ── Objective Function ──────────────────────────────────

    def _objective(self, trial, df_train: pd.DataFrame) -> float:
        """Single Optuna trial: suggest params, run backtest, return score."""
        from bot.backtester import Backtester

        # Suggest parameters
        params = self._suggest_params(trial)

        # Run backtest with these params on training data
        bt = Backtester(
            leverage=params.get("LEVERAGE", 3),
            config_overrides=params,
        )
        result = bt.run(df_train.copy())

        # Calculate composite score
        if result.total_trades < 5:
            return 0.0  # Not enough trades to be meaningful

        total_return_mult = result.final_capital / result.initial_capital
        win_rate_frac = result.win_rate / 100.0
        dd_penalty = 1.0 - (result.max_drawdown_pct / 100.0)
        dd_penalty = max(dd_penalty, 0.01)  # Avoid zero/negative

        score = total_return_mult * win_rate_frac * dd_penalty
        return score

    def _suggest_params(self, trial) -> Dict:
        """Let Optuna suggest all optimizable parameters."""
        params = {}

        # SL/TP — SL max 2.5 ATR (hard cap), TP flexible
        params["ATR_SL_MULTIPLIER"] = trial.suggest_float("ATR_SL_MULTIPLIER", 1.0, 2.5, step=0.1)
        params["ATR_TP1_MULTIPLIER"] = trial.suggest_float("ATR_TP1_MULTIPLIER", 0.5, 4.0, step=0.1)

        # Leverage — minimum 3x (hard floor)
        params["LEVERAGE"] = trial.suggest_int("LEVERAGE", 3, 10)
        params["MIN_RR_RATIO"] = trial.suggest_float("MIN_RR_RATIO", 0.1, 1.0, step=0.05)

        # Signal threshold
        params["MIN_SIGNAL_SCORE"] = trial.suggest_float("MIN_SIGNAL_SCORE", 4.0, 10.0, step=0.5)

        # Layer 1 weights (4H trend)
        params["WEIGHT_EMA_ALIGNMENT"] = trial.suggest_float("WEIGHT_EMA_ALIGNMENT", 0.0, 2.0, step=0.25)
        params["WEIGHT_ADX"] = trial.suggest_float("WEIGHT_ADX", 0.0, 2.0, step=0.25)
        params["WEIGHT_EMA_SLOPE"] = trial.suggest_float("WEIGHT_EMA_SLOPE", 0.0, 2.0, step=0.25)
        params["WEIGHT_PRICE_VS_EMA"] = trial.suggest_float("WEIGHT_PRICE_VS_EMA", 0.0, 2.0, step=0.25)

        # Layer 2 weights (1H confirmation)
        params["WEIGHT_MACD_POSITIVE"] = trial.suggest_float("WEIGHT_MACD_POSITIVE", 0.0, 2.0, step=0.25)
        params["WEIGHT_MACD_INCREASING"] = trial.suggest_float("WEIGHT_MACD_INCREASING", 0.0, 2.0, step=0.25)
        params["WEIGHT_RSI"] = trial.suggest_float("WEIGHT_RSI", 0.0, 2.0, step=0.25)
        params["WEIGHT_RSI_EXTREME"] = trial.suggest_float("WEIGHT_RSI_EXTREME", 0.0, 2.0, step=0.25)
        params["WEIGHT_BOLLINGER"] = trial.suggest_float("WEIGHT_BOLLINGER", 0.0, 2.0, step=0.25)
        params["WEIGHT_RSI_DIVERGENCE"] = trial.suggest_float("WEIGHT_RSI_DIVERGENCE", 0.0, 2.0, step=0.25)
        params["WEIGHT_BOS"] = trial.suggest_float("WEIGHT_BOS", 0.0, 2.0, step=0.25)

        # Layer 3 weights (15M entry)
        params["WEIGHT_STOCHRSI_BOUNCE"] = trial.suggest_float("WEIGHT_STOCHRSI_BOUNCE", 0.0, 3.0, step=0.25)
        params["WEIGHT_STOCHRSI_CROSS"] = trial.suggest_float("WEIGHT_STOCHRSI_CROSS", 0.0, 2.0, step=0.25)
        params["WEIGHT_STOCHRSI_TURN"] = trial.suggest_float("WEIGHT_STOCHRSI_TURN", 0.0, 2.0, step=0.25)
        params["WEIGHT_EMA_PULLBACK"] = trial.suggest_float("WEIGHT_EMA_PULLBACK", 0.0, 2.0, step=0.25)
        params["WEIGHT_VWAP"] = trial.suggest_float("WEIGHT_VWAP", 0.0, 2.0, step=0.25)
        params["WEIGHT_EMA_CROSS"] = trial.suggest_float("WEIGHT_EMA_CROSS", 0.0, 2.0, step=0.25)
        params["WEIGHT_MACD_15M"] = trial.suggest_float("WEIGHT_MACD_15M", 0.0, 2.0, step=0.25)
        params["WEIGHT_ORDER_BLOCKS"] = trial.suggest_float("WEIGHT_ORDER_BLOCKS", 0.0, 2.0, step=0.25)
        params["WEIGHT_MOMENTUM"] = trial.suggest_float("WEIGHT_MOMENTUM", 0.0, 2.0, step=0.25)
        params["WEIGHT_VOLUME"] = trial.suggest_float("WEIGHT_VOLUME", 0.0, 2.0, step=0.25)

        # NO SKIP_DAYS — opera todos los días
        params["SKIP_DAYS"] = []

        # SKIP_HOURS (UTC) — puede evitar 1 bloque de 4h de baja volatilidad
        # 6 bloques: 0-3, 4-7, 8-11, 12-15, 16-19, 20-23, o "NONE" (no skip)
        hour_blocks = {
            "NONE": [],
            "H_00_03": list(range(0, 4)),
            "H_04_07": list(range(4, 8)),
            "H_08_11": list(range(8, 12)),
            "H_12_15": list(range(12, 16)),
            "H_16_19": list(range(16, 20)),
            "H_20_23": list(range(20, 24)),
        }
        chosen_block = trial.suggest_categorical(
            "SKIP_HOUR_BLOCK",
            ["NONE", "H_00_03", "H_04_07", "H_08_11", "H_12_15", "H_16_19", "H_20_23"]
        )
        params["SKIP_HOURS"] = hour_blocks[chosen_block]

        return params

    # ── Data Download ───────────────────────────────────────

    def _download_candles(self) -> Optional[pd.DataFrame]:
        """Download/load 90 days of 15M candles."""
        try:
            from bot.bitunix_client import BitunixClient
            from bot.config import SYMBOL, INTERVAL_MAP
            from bot.indicators import apply_all_indicators

            client = BitunixClient()
            interval = INTERVAL_MAP.get("15m", "15")

            # Download fresh candles from API
            all_candles = []
            raw = client.get_klines(SYMBOL, interval, limit=1000)
            if raw:
                for k in raw:
                    if isinstance(k, dict):
                        all_candles.append({
                            "timestamp": int(k.get("time", k.get("t", 0))),
                            "open": float(k.get("open", k.get("o", 0))),
                            "high": float(k.get("high", k.get("h", 0))),
                            "low": float(k.get("low", k.get("l", 0))),
                            "close": float(k.get("close", k.get("c", 0))),
                            "volume": float(k.get("quoteVol", k.get("baseVol",
                                          k.get("volume", k.get("b", 0))))),
                        })

            # Build DataFrame from fresh data
            df_fresh = pd.DataFrame()
            if all_candles:
                df_fresh = pd.DataFrame(all_candles)
                df_fresh["timestamp"] = pd.to_datetime(df_fresh["timestamp"], unit="ms")
                df_fresh = df_fresh.set_index("timestamp").sort_index()
                df_fresh = df_fresh[~df_fresh.index.duplicated(keep="last")]

            # Load saved CSV for more history
            csv_path = self.project_root / "data" / "ETHUSDT_15m_90d.csv"
            if csv_path.exists():
                df_saved = pd.read_csv(csv_path, index_col=0, parse_dates=True)
                # Normalize timezones — remove tz info for consistency
                if df_saved.index.tz is not None:
                    df_saved.index = df_saved.index.tz_localize(None)
                if len(df_fresh) > 0:
                    if df_fresh.index.tz is not None:
                        df_fresh.index = df_fresh.index.tz_localize(None)
                    df = pd.concat([df_saved, df_fresh])
                    df = df[~df.index.duplicated(keep="last")].sort_index()
                else:
                    df = df_saved
            elif len(df_fresh) > 0:
                if df_fresh.index.tz is not None:
                    df_fresh.index = df_fresh.index.tz_localize(None)
                df = df_fresh
            else:
                logger.error("No candle data available")
                return None

            # Save updated data
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(csv_path)

            logger.info(f"Candle data: {len(df)} bars, {df.index[0]} to {df.index[-1]}")
            return df

        except Exception as e:
            logger.error(f"Failed to download candles: {e}")
            # Fallback: try loading saved CSV
            csv_path = self.project_root / "data" / "ETHUSDT_15m_90d.csv"
            if csv_path.exists():
                df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
                logger.info(f"Using saved data: {len(df)} bars")
                return df
            return None

    # ── Walk-Forward Split ──────────────────────────────────

    def _split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split into training (70d) and validation (20d) sets."""
        end = df.index[-1]
        val_start = end - timedelta(days=self.VALIDATION_DAYS)
        train_end = val_start - timedelta(minutes=15)  # No overlap

        df_train = df[df.index <= train_end]
        df_val = df[df.index >= val_start]

        logger.info(
            f"Walk-forward split: train={len(df_train)} bars "
            f"({df_train.index[0].strftime('%Y-%m-%d')} to {df_train.index[-1].strftime('%Y-%m-%d')}), "
            f"val={len(df_val)} bars ({df_val.index[0].strftime('%Y-%m-%d')} to {df_val.index[-1].strftime('%Y-%m-%d')})"
        )
        return df_train, df_val

    # ── Run Current Config Baseline ─────────────────────────

    def _run_baseline(self, df_val: pd.DataFrame) -> Tuple[float, Dict]:
        """Run backtest with current config on validation data."""
        from bot.backtester import Backtester
        from bot.config import get_all_optimizable, LEVERAGE, SKIP_DAYS, SKIP_HOURS, get_param

        current_params = get_all_optimizable()
        current_params["SKIP_DAYS"] = list(get_param("SKIP_DAYS", SKIP_DAYS))
        current_params["SKIP_HOURS"] = list(get_param("SKIP_HOURS", SKIP_HOURS))

        bt = Backtester(leverage=LEVERAGE, config_overrides=current_params)
        result = bt.run(df_val.copy())

        if result.total_trades < 1:
            score = 0.0
        else:
            total_return_mult = result.final_capital / result.initial_capital
            win_rate_frac = result.win_rate / 100.0
            dd_penalty = max(1.0 - (result.max_drawdown_pct / 100.0), 0.01)
            score = total_return_mult * win_rate_frac * dd_penalty

        metrics = {
            "return_pct": result.total_return_pct,
            "win_rate": result.win_rate,
            "max_dd": result.max_drawdown_pct,
            "trades": result.total_trades,
            "score": score,
        }
        logger.info(f"Baseline: score={score:.4f}, return={result.total_return_pct:+.1f}%, "
                     f"WR={result.win_rate:.1f}%, trades={result.total_trades}")
        return score, metrics

    # ── Save Config History ─────────────────────────────────

    def _save_config_snapshot(self, params: Dict, label: str = ""):
        """Save config to history."""
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")
        filename = f"{timestamp}_{label}.json" if label else f"{timestamp}.json"
        path = self.history_dir / filename

        serializable = {}
        for k, v in params.items():
            if isinstance(v, (list, tuple)):
                serializable[k] = list(v)
            else:
                serializable[k] = v

        with open(path, "w") as f:
            json.dump(serializable, f, indent=2)

        logger.info(f"Config snapshot saved: {path}")
        return path

    # ── Apply New Config ────────────────────────────────────

    def _apply_new_config(self, params: Dict):
        """Apply new parameters via hot-reload + persist to disk."""
        from bot.config import set_param_overrides
        set_param_overrides(params)
        self._persist_config(params)
        logger.info(f"New config applied via hot-reload + persisted ({len(params)} params)")

    # ── Telegram Notification ───────────────────────────────

    def _notify_results(self, old_metrics: Dict, new_metrics: Dict, new_params: Dict, applied: bool):
        """Send optimization results to Telegram."""
        if not self.bot or not hasattr(self.bot, "telegram"):
            return

        if applied:
            from bot.config import get_all_optimizable, SKIP_DAYS, SKIP_HOURS, get_param
            old_params = get_all_optimizable()
            old_params["SKIP_DAYS"] = list(get_param("SKIP_DAYS", SKIP_DAYS))
            old_params["SKIP_HOURS"] = list(get_param("SKIP_HOURS", SKIP_HOURS))

            changes = []
            key_params = ["ATR_SL_MULTIPLIER", "ATR_TP1_MULTIPLIER", "LEVERAGE", "MIN_SIGNAL_SCORE"]
            for k in key_params:
                old_val = old_params.get(k, "?")
                new_val = new_params.get(k, "?")
                if old_val != new_val:
                    if isinstance(old_val, float):
                        changes.append(f"   {k}: {old_val:.1f} -> {new_val:.1f}")
                    else:
                        changes.append(f"   {k}: {old_val} -> {new_val}")

            old_skip_h = old_params.get("SKIP_HOURS", [])
            new_skip_h = new_params.get("SKIP_HOURS", [])
            if old_skip_h != new_skip_h:
                old_str = ", ".join(f"{h}:00" for h in sorted(old_skip_h)) or "ninguna"
                new_str = ", ".join(f"{h}:00" for h in sorted(new_skip_h)) or "ninguna"
                changes.append(f"   Skip horas UTC: [{old_str}] -> [{new_str}]")

            changes_text = "\n".join(changes) if changes else "   (cambios menores en pesos)"

            msg = (
                f"\U0001F9EC <b>AUTO-OPTIMIZACION COMPLETADA</b>\n"
                f"{'=' * 30}\n\n"
                f"\U0001F4CA <b>Validacion ({self.VALIDATION_DAYS}d, {self.N_TRIALS} trials):</b>\n"
                f"   Retorno: {old_metrics['return_pct']:+.1f}% -> {new_metrics['return_pct']:+.1f}%\n"
                f"   WR: {old_metrics['win_rate']:.1f}% -> {new_metrics['win_rate']:.1f}%\n"
                f"   MaxDD: {old_metrics['max_dd']:.1f}% -> {new_metrics['max_dd']:.1f}%\n"
                f"   Score: {old_metrics['score']:.3f} -> {new_metrics['score']:.3f}\n\n"
                f"\U0001F527 <b>Cambios aplicados:</b>\n"
                f"{changes_text}"
            )
        else:
            msg = (
                f"\U0001F9EC <b>OPTIMIZACION NOCTURNA</b>\n"
                f"{'=' * 30}\n\n"
                f"\u2705 Config actual sigue siendo optima\n"
                f"   Score actual: {old_metrics['score']:.3f}\n"
                f"   Mejor encontrado: {new_metrics['score']:.3f}\n"
                f"   Trades validacion: {new_metrics['trades']}\n"
                f"   Sin cambios aplicados"
            )

        self.bot.telegram.send(msg)

    # ── Reconstruct params from best trial ──────────────────

    def _params_from_trial(self, best_trial) -> Dict:
        """Reconstruct params dict from Optuna best trial."""
        params = {}
        for key, value in best_trial.params.items():
            if key.startswith("SKIP_"):
                continue  # Handle hour blocks separately
            params[key] = value

        # No SKIP_DAYS — opera todos los días
        params["SKIP_DAYS"] = []

        # Reconstruct SKIP_HOURS from single chosen block
        hour_blocks = {
            "NONE": [],
            "H_00_03": list(range(0, 4)),
            "H_04_07": list(range(4, 8)),
            "H_08_11": list(range(8, 12)),
            "H_12_15": list(range(12, 16)),
            "H_16_19": list(range(16, 20)),
            "H_20_23": list(range(20, 24)),
        }
        chosen_block = best_trial.params.get("SKIP_HOUR_BLOCK", "NONE")
        params["SKIP_HOURS"] = hour_blocks.get(chosen_block, [])

        return params

    # ── Main Optimization Run ───────────────────────────────

    def run_optimization(self):
        """Execute full nightly optimization cycle."""
        if not HAS_OPTUNA:
            logger.error("Optuna not installed — skipping optimization")
            return

        if self._running:
            logger.warning("Optimization already running — skipping")
            return

        self._running = True
        start_time = time.time()
        logger.info("=" * 50)
        logger.info("  NIGHTLY AUTO-OPTIMIZATION STARTED")
        logger.info(f"  Trials: {self.N_TRIALS}")
        logger.info(f"  Train: {self.TRAIN_DAYS}d / Validation: {self.VALIDATION_DAYS}d")
        logger.info("=" * 50)

        try:
            # 1. Download fresh data
            logger.info("Step 1/5: Downloading candle data...")
            df = self._download_candles()
            if df is None or len(df) < 1000:
                logger.error(f"Insufficient data for optimization ({0 if df is None else len(df)} bars)")
                return

            # 2. Split data
            logger.info("Step 2/5: Splitting train/validation data...")
            df_train, df_val = self._split_data(df)
            if len(df_train) < 500 or len(df_val) < 100:
                logger.error(f"Not enough data after split (train={len(df_train)}, val={len(df_val)})")
                return

            # 3. Baseline score
            logger.info("Step 3/5: Running baseline backtest...")
            baseline_score, baseline_metrics = self._run_baseline(df_val)

            # 4. Optuna optimization
            logger.info(f"Step 4/5: Running {self.N_TRIALS} Optuna trials on training data...")
            storage = f"sqlite:///{self.db_path}"
            study = optuna.create_study(
                study_name=self.STUDY_NAME,
                storage=storage,
                direction="maximize",
                load_if_exists=True,
            )

            study.optimize(
                lambda trial: self._objective(trial, df_train),
                n_trials=self.N_TRIALS,
                show_progress_bar=False,
                n_jobs=1,  # Sequential — thread safety with config overrides
            )

            best_params = self._params_from_trial(study.best_trial)
            logger.info(f"Best trial score (train): {study.best_value:.4f}")
            logger.info(f"Best params: SL={best_params.get('ATR_SL_MULTIPLIER')}, "
                         f"TP={best_params.get('ATR_TP1_MULTIPLIER')}, "
                         f"Lev={best_params.get('LEVERAGE')}, "
                         f"SkipHours={best_params.get('SKIP_HOURS', [])}")

            # 5. Validate best config on out-of-sample data
            logger.info("Step 5/5: Validating on out-of-sample data...")
            from bot.backtester import Backtester

            bt_val = Backtester(
                leverage=best_params.get("LEVERAGE", 3),
                config_overrides=best_params,
            )
            val_result = bt_val.run(df_val.copy())

            # Calculate validation score
            if val_result.total_trades < self.MIN_TRADES_VALIDATION:
                logger.warning(
                    f"Best config: {val_result.total_trades} trades in validation "
                    f"(min {self.MIN_TRADES_VALIDATION}) — keeping current config"
                )
                new_metrics = {
                    "return_pct": val_result.total_return_pct,
                    "win_rate": val_result.win_rate,
                    "max_dd": val_result.max_drawdown_pct,
                    "trades": val_result.total_trades,
                    "score": 0.0,
                }
                self._notify_results(baseline_metrics, new_metrics, best_params, applied=False)
                return

            val_return_mult = val_result.final_capital / val_result.initial_capital
            val_wr_frac = val_result.win_rate / 100.0
            val_dd_penalty = max(1.0 - (val_result.max_drawdown_pct / 100.0), 0.01)
            val_score = val_return_mult * val_wr_frac * val_dd_penalty

            new_metrics = {
                "return_pct": val_result.total_return_pct,
                "win_rate": val_result.win_rate,
                "max_dd": val_result.max_drawdown_pct,
                "trades": val_result.total_trades,
                "score": val_score,
            }

            logger.info(
                f"Validation: score={val_score:.4f} vs baseline={baseline_score:.4f}, "
                f"return={val_result.total_return_pct:+.1f}%, WR={val_result.win_rate:.1f}%, "
                f"DD={val_result.max_drawdown_pct:.1f}%, trades={val_result.total_trades}"
            )

            # 6. Apply if better
            if val_score > baseline_score:
                logger.info("NEW CONFIG IS BETTER — applying!")
                from bot.config import get_all_optimizable, SKIP_DAYS, SKIP_HOURS, get_param
                old_params = get_all_optimizable()
                old_params["SKIP_DAYS"] = list(get_param("SKIP_DAYS", SKIP_DAYS))
                old_params["SKIP_HOURS"] = list(get_param("SKIP_HOURS", SKIP_HOURS))
                self._save_config_snapshot(old_params, "before_optimization")

                self._apply_new_config(best_params)
                self._save_config_snapshot(best_params, "after_optimization")

                self._notify_results(baseline_metrics, new_metrics, best_params, applied=True)
            else:
                logger.info("Current config is still optimal — no changes")
                self._notify_results(baseline_metrics, new_metrics, best_params, applied=False)

            elapsed = (time.time() - start_time) / 60
            logger.info(f"Optimization completed in {elapsed:.1f} minutes")
            logger.info("=" * 50)

        except Exception as e:
            logger.error(f"Optimization failed: {e}", exc_info=True)
            if self.bot and hasattr(self.bot, "telegram"):
                self.bot.telegram.notify_error(f"Optimization failed: {e}")
        finally:
            self._running = False
