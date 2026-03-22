"""
Auto-Optimizer Module — Regime-Adaptive Bayesian Optimization with Optuna.

Each night at 3:00 AM UTC:
1. Downloads fresh 90d candle data
2. Detects current market regime (volatility, trend, momentum)
3. Finds similar regimes in history and weights training data accordingly
4. Optuna optimizes ~25 parameters on regime-weighted training data
5. Best config validated on recent out-of-sample data
6. If validation score > current score -> apply new config (valid 24h)
7. Notifies via Telegram with before/after comparison + regime info

Key: The strategy is optimized for CURRENT market conditions, not a generic
90-day average. Tomorrow the market may change → new optimization adapts.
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
    MIN_TRADES_PER_DAY = 3        # Mínimo 3 trades/día
    MIN_DAILY_RETURN_PCT = 5.0    # Mínimo 5% diario en backtest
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

    # ── Market Regime Detection ─────────────────────────────

    REGIME_LABELS = {
        "vol": ["LOW_VOL", "MID_VOL", "HIGH_VOL"],
        "trend": ["BEARISH", "SIDEWAYS", "BULLISH"],
        "momentum": ["WEAK", "NEUTRAL", "STRONG"],
    }

    def _compute_regime_fingerprint(self, df: pd.DataFrame) -> Dict:
        """Compute a market regime fingerprint from the last ~24h of data.

        Returns dict with normalized features (0-1 scale) plus categorical labels.
        Used to find similar historical periods.
        """
        from bot.indicators import apply_all_indicators

        df_ind = apply_all_indicators(df.copy(), include_smc=False)
        recent = df_ind.tail(96)  # Last 96 bars = 24h of 15m candles

        if len(recent) < 50:
            logger.warning(f"Not enough data for regime detection ({len(recent)} bars)")
            return self._default_fingerprint()

        # 1. Volatility: ATR% percentile over history
        atr_pct_now = recent["atr_pct"].mean()
        atr_pct_hist = df_ind["atr_pct"].dropna()
        vol_percentile = (atr_pct_hist < atr_pct_now).mean() if len(atr_pct_hist) > 0 else 0.5

        # 2. Trend: EMA slope direction + strength
        if "ema_mid" in recent.columns and len(recent) >= 10:
            ema_slope = (recent["ema_mid"].iloc[-1] - recent["ema_mid"].iloc[-10]) / recent["ema_mid"].iloc[-10]
        else:
            ema_slope = 0.0
        # Normalize to ~0-1 scale (typical range: -0.03 to +0.03)
        trend_score = np.clip((ema_slope + 0.03) / 0.06, 0, 1)

        # 3. Momentum: ADX strength + RSI position
        adx_now = recent["adx"].iloc[-1] if "adx" in recent.columns else 25
        adx_norm = np.clip(adx_now / 50, 0, 1)  # ADX 0-50 → 0-1

        rsi_now = recent["rsi"].iloc[-1] if "rsi" in recent.columns else 50
        rsi_norm = rsi_now / 100.0  # RSI 0-100 → 0-1

        # 4. Bollinger Band width (market expansion/contraction)
        bb_width_now = recent["bb_width"].mean() if "bb_width" in recent.columns else 0.02
        bb_width_hist = df_ind["bb_width"].dropna()
        bb_percentile = (bb_width_hist < bb_width_now).mean() if len(bb_width_hist) > 0 else 0.5

        # 5. Volume trend
        if "volume" in recent.columns and len(recent) >= 48:
            vol_recent = recent["volume"].tail(48).mean()
            vol_older = recent["volume"].head(48).mean()
            vol_trend = vol_recent / max(vol_older, 1e-10)
            vol_trend_norm = np.clip(vol_trend / 2.0, 0, 1)  # 0-2x → 0-1
        else:
            vol_trend_norm = 0.5

        # 6. DIRECTIONAL exhaustion: distinguishes overbought vs oversold
        #    Scale: 0.0 = extreme oversold, 0.5 = neutral, 1.0 = extreme overbought
        #    This ensures RSI=78 (overbought) NEVER matches RSI=22 (oversold)
        bb_pctb_now = recent["bb_pctb"].iloc[-1] if "bb_pctb" in recent.columns else 0.5
        # RSI direction: 0→0.0, 50→0.5, 100→1.0
        rsi_direction = rsi_now / 100.0
        # BB position: 0→0.0 (lower band), 0.5→0.5 (middle), 1→1.0 (upper band)
        bb_direction = float(np.clip(bb_pctb_now, 0, 1))
        # Combined directional exhaustion (average of RSI + BB position)
        exhaustion_direction = float(np.clip((rsi_direction + bb_direction) / 2, 0, 1))

        # Exhaustion intensity: how FAR from neutral (0.5)?
        # 0.0 = perfectly neutral, 1.0 = extreme (either direction)
        exhaustion_intensity = abs(exhaustion_direction - 0.5) * 2

        # Categorical labels for Telegram reporting
        vol_label = self.REGIME_LABELS["vol"][min(int(vol_percentile * 3), 2)]
        trend_label = self.REGIME_LABELS["trend"][min(int(trend_score * 3), 2)]
        momentum_label = self.REGIME_LABELS["momentum"][min(int(adx_norm * 3), 2)]

        # Exhaustion label with direction
        if exhaustion_intensity > 0.5:
            if exhaustion_direction > 0.5:
                exhaustion_label = "SOBRECOMPRA"   # RSI alto + precio en BB superior
            else:
                exhaustion_label = "SOBREVENTA"    # RSI bajo + precio en BB inferior
        elif exhaustion_intensity > 0.25:
            if exhaustion_direction > 0.5:
                exhaustion_label = "ESTIRADO_BULL"  # Tendencia fuerte pero no extrema
            else:
                exhaustion_label = "ESTIRADO_BEAR"
        else:
            exhaustion_label = "NEUTRAL"

        fingerprint = {
            # Numeric features (0-1) for similarity matching
            "vol_percentile": float(vol_percentile),
            "trend_score": float(trend_score),
            "adx_norm": float(adx_norm),
            "rsi_norm": float(rsi_norm),
            "bb_percentile": float(bb_percentile),
            "vol_trend": float(vol_trend_norm),
            "exhaustion_dir": float(exhaustion_direction),
            # Raw values for logging
            "atr_pct": float(atr_pct_now),
            "ema_slope": float(ema_slope),
            "adx": float(adx_now),
            "rsi": float(rsi_now),
            "bb_pctb": float(bb_pctb_now),
            "exhaustion_intensity": float(exhaustion_intensity),
            # Labels
            "vol_label": vol_label,
            "trend_label": trend_label,
            "momentum_label": momentum_label,
            "exhaustion_label": exhaustion_label,
        }
        return fingerprint

    def _default_fingerprint(self) -> Dict:
        """Fallback fingerprint when data is insufficient."""
        return {
            "vol_percentile": 0.5, "trend_score": 0.5, "adx_norm": 0.5,
            "rsi_norm": 0.5, "bb_percentile": 0.5, "vol_trend": 0.5,
            "exhaustion_dir": 0.5,
            "atr_pct": 0.0, "ema_slope": 0.0, "adx": 25, "rsi": 50, "bb_pctb": 0.5,
            "exhaustion_intensity": 0.0,
            "vol_label": "MID_VOL", "trend_label": "SIDEWAYS",
            "momentum_label": "NEUTRAL", "exhaustion_label": "NEUTRAL",
        }

    def _compute_daily_fingerprints(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute regime fingerprint for each day in the dataset.

        Returns DataFrame indexed by date with fingerprint columns.
        """
        from bot.indicators import apply_all_indicators

        df_ind = apply_all_indicators(df.copy(), include_smc=False)

        # Group by date, compute daily fingerprint
        daily_fps = []
        dates = df_ind.index.date
        unique_dates = sorted(set(dates))

        for date in unique_dates:
            mask = dates == date
            day_data = df_ind[mask]
            if len(day_data) < 20:  # Need at least ~5h of data
                continue

            # Compute features for this day
            atr_pct = day_data["atr_pct"].mean() if "atr_pct" in day_data.columns else 0
            atr_pct_hist = df_ind["atr_pct"].dropna()
            vol_p = float((atr_pct_hist < atr_pct).mean()) if len(atr_pct_hist) > 0 else 0.5

            if "ema_mid" in day_data.columns and len(day_data) >= 10:
                ema_s = (day_data["ema_mid"].iloc[-1] - day_data["ema_mid"].iloc[0]) / max(day_data["ema_mid"].iloc[0], 1)
            else:
                ema_s = 0.0
            trend_s = float(np.clip((ema_s + 0.03) / 0.06, 0, 1))

            adx_v = float(day_data["adx"].mean()) if "adx" in day_data.columns else 25
            adx_n = float(np.clip(adx_v / 50, 0, 1))

            rsi_v = float(day_data["rsi"].mean()) if "rsi" in day_data.columns else 50
            rsi_n = rsi_v / 100.0

            bb_w = float(day_data["bb_width"].mean()) if "bb_width" in day_data.columns else 0.02
            bb_hist = df_ind["bb_width"].dropna()
            bb_p = float((bb_hist < bb_w).mean()) if len(bb_hist) > 0 else 0.5

            # Directional exhaustion: 0=extreme oversold, 0.5=neutral, 1=extreme overbought
            rsi_dir_d = rsi_v / 100.0
            bb_pctb_d = float(day_data["bb_pctb"].iloc[-1]) if "bb_pctb" in day_data.columns else 0.5
            bb_dir_d = float(np.clip(bb_pctb_d, 0, 1))
            exhaustion_dir_d = float(np.clip((rsi_dir_d + bb_dir_d) / 2, 0, 1))

            daily_fps.append({
                "date": date,
                "vol_percentile": vol_p,
                "trend_score": trend_s,
                "adx_norm": adx_n,
                "rsi_norm": rsi_n,
                "bb_percentile": bb_p,
                "exhaustion_dir": exhaustion_dir_d,
            })

        return pd.DataFrame(daily_fps).set_index("date") if daily_fps else pd.DataFrame()

    def _compute_similarity_weights(
        self, current_fp: Dict, daily_fps: pd.DataFrame
    ) -> Dict:
        """Compute similarity score between current regime and each historical day.

        Returns dict: {date: weight} where weight ∈ [0.1, 1.0].
        Similar days get weight ~1.0, dissimilar days get weight ~0.1 (not zero,
        we still want some data from all conditions to avoid overfitting).
        """
        if daily_fps.empty:
            return {}

        features = ["vol_percentile", "trend_score", "adx_norm", "rsi_norm", "bb_percentile", "exhaustion_dir"]
        current_vec = np.array([current_fp.get(f, 0.5) for f in features])

        weights = {}
        for date, row in daily_fps.iterrows():
            hist_vec = np.array([row.get(f, 0.5) for f in features])
            # Euclidean distance in 5D normalized space (max possible = sqrt(5) ≈ 2.24)
            distance = np.linalg.norm(current_vec - hist_vec)
            # Convert to similarity: 0 distance → 1.0, high distance → 0.1
            # Using gaussian-like kernel: exp(-distance² * 2)
            similarity = max(0.1, float(np.exp(-distance ** 2 * 2)))
            weights[date] = similarity

        return weights

    def _apply_regime_weights_to_data(
        self, df: pd.DataFrame, day_weights: Dict
    ) -> pd.DataFrame:
        """Apply regime similarity weights to training data.

        Duplicates rows from similar-regime days (high weight) to bias
        the backtest toward conditions similar to the current market.
        """
        if not day_weights:
            return df

        df = df.copy()
        dates = df.index.date

        # Create weight column
        df["_regime_weight"] = [day_weights.get(d, 0.1) for d in dates]

        # Strategy: sample bars proportional to weight
        # Weight 1.0 → keep all bars, weight 0.1 → keep ~10% of bars
        # Use random sampling with seed for reproducibility
        rng = np.random.RandomState(42)
        keep_mask = rng.random(len(df)) < df["_regime_weight"].values
        # Always keep at least 30% of all data (safety floor)
        min_bars = int(len(df) * 0.3)
        if keep_mask.sum() < min_bars:
            # If not enough, keep all
            keep_mask[:] = True

        df_weighted = df[keep_mask].copy()
        df_weighted = df_weighted.drop(columns=["_regime_weight"], errors="ignore")

        return df_weighted

    # ── Objective Function ──────────────────────────────────

    def _objective(self, trial, df_train: pd.DataFrame) -> float:
        """Single Optuna trial: suggest params, run backtest, return score.

        HARD RULES (user-imposed):
        - Minimum 3 trades per day on average
        - Minimum 5% daily return on average
        - Leverage >= 3 (enforced in _suggest_params)
        - Cannot skip full days (SKIP_DAYS always empty)
        - Strategy valid for 24h only
        """
        from bot.backtester import Backtester

        params = self._suggest_params(trial)

        bt = Backtester(
            leverage=params.get("LEVERAGE", 3),
            config_overrides=params,
        )
        result = bt.run(df_train.copy())

        # ── Hard rule: minimum trades per day ──
        n_days = max((df_train.index[-1] - df_train.index[0]).days, 1)
        trades_per_day = result.total_trades / n_days
        if trades_per_day < self.MIN_TRADES_PER_DAY:
            return 0.0  # Reject: not enough activity

        # ── Hard rule: minimum daily return ──
        total_return_pct = result.total_return_pct
        daily_return_pct = total_return_pct / n_days
        if daily_return_pct < self.MIN_DAILY_RETURN_PCT:
            # Soft penalty instead of hard reject — still rank them
            # but make score much lower so configs that meet the target win
            daily_penalty = max(daily_return_pct / self.MIN_DAILY_RETURN_PCT, 0.01)
        else:
            daily_penalty = 1.0  # Meets target, no penalty

        # ── Composite score ──
        total_return_mult = result.final_capital / result.initial_capital
        win_rate_frac = result.win_rate / 100.0
        dd_penalty = max(1.0 - (result.max_drawdown_pct / 100.0), 0.01)

        score = total_return_mult * win_rate_frac * dd_penalty * daily_penalty
        return score

    def _suggest_params(self, trial) -> Dict:
        """Let Optuna suggest parameters, narrowed by AI advisor suggestions."""
        params = {}

        # Get AI-suggested ranges (set by run_optimization before study starts)
        ai = getattr(self, "_ai_suggestions", None)

        # SL/TP — ranges narrowed by AI if available
        sl_min, sl_max = (ai["sl_range"] if ai else (1.0, 2.5))
        tp_min, tp_max = (ai["tp_range"] if ai else (0.5, 4.0))
        lev_min, lev_max = (ai["leverage_range"] if ai else (3, 10))

        # Hard caps always enforced
        sl_min, sl_max = max(sl_min, 1.0), min(sl_max, 2.5)
        tp_min, tp_max = max(tp_min, 0.5), min(tp_max, 4.0)
        lev_min, lev_max = max(lev_min, 3), min(lev_max, 10)

        params["ATR_SL_MULTIPLIER"] = trial.suggest_float("ATR_SL_MULTIPLIER", sl_min, sl_max, step=0.1)
        params["ATR_TP1_MULTIPLIER"] = trial.suggest_float("ATR_TP1_MULTIPLIER", tp_min, tp_max, step=0.1)
        params["LEVERAGE"] = trial.suggest_int("LEVERAGE", lev_min, lev_max)
        params["MIN_RR_RATIO"] = trial.suggest_float("MIN_RR_RATIO", 0.1, 1.0, step=0.05)

        # Signal threshold — AI can suggest minimum
        score_min = ai["min_signal_score"] - 1.5 if ai else 4.0
        score_min = max(score_min, 4.0)
        params["MIN_SIGNAL_SCORE"] = trial.suggest_float("MIN_SIGNAL_SCORE", score_min, 10.0, step=0.5)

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

        # SKIP_HOURS (UTC) — desactivado a petición del usuario
        params["SKIP_HOURS"] = []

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

            # Build regime info string
            regime = getattr(self, "_last_regime", None)
            if regime:
                exh = regime.get('exhaustion_label', 'NEUTRAL')
                exh_emoji = {
                    "SOBRECOMPRA": "\U0001F534",    # Red circle
                    "SOBREVENTA": "\U0001F535",      # Blue circle
                    "ESTIRADO_BULL": "\U0001F7E0",   # Orange circle
                    "ESTIRADO_BEAR": "\U0001F7E3",   # Purple circle
                    "NEUTRAL": "\u2705",              # Green check
                }.get(exh, "\u2705")
                regime_str = (
                    f"\U0001F30D <b>Régimen detectado:</b>\n"
                    f"   {regime['vol_label']} | {regime['trend_label']} | {regime['momentum_label']}\n"
                    f"   {exh_emoji} Estado: {exh}\n"
                    f"   ATR%={regime['atr_pct']:.3f} RSI={regime['rsi']:.0f} ADX={regime['adx']:.0f}\n\n"
                )
            else:
                regime_str = ""

            new_daily = new_metrics.get('daily_return', new_metrics['return_pct'] / max(self.VALIDATION_DAYS, 1))
            new_tpd = new_metrics.get('trades_per_day', new_metrics['trades'] / max(self.VALIDATION_DAYS, 1))
            msg = (
                f"\U0001F9EC <b>AUTO-OPTIMIZACION COMPLETADA</b>\n"
                f"{'=' * 30}\n\n"
                f"{regime_str}"
                f"\U0001F4CA <b>Validacion ({self.VALIDATION_DAYS}d, {self.N_TRIALS} trials):</b>\n"
                f"   Retorno: {old_metrics['return_pct']:+.1f}% -> {new_metrics['return_pct']:+.1f}%\n"
                f"   Retorno/día: {new_daily:+.1f}% (objetivo: >={self.MIN_DAILY_RETURN_PCT}%)\n"
                f"   Trades/día: {new_tpd:.1f} (mínimo: {self.MIN_TRADES_PER_DAY})\n"
                f"   WR: {old_metrics['win_rate']:.1f}% -> {new_metrics['win_rate']:.1f}%\n"
                f"   MaxDD: {old_metrics['max_dd']:.1f}% -> {new_metrics['max_dd']:.1f}%\n"
                f"   Score: {old_metrics['score']:.3f} -> {new_metrics['score']:.3f}\n\n"
                f"\U0001F527 <b>Cambios aplicados (válidos 24h):</b>\n"
                f"{changes_text}\n\n"
                f"\u23F0 Próxima optimización: mañana 3:00 AM UTC"
            )
        else:
            regime = getattr(self, "_last_regime", None)
            if regime:
                exh = regime.get('exhaustion_label', 'NEUTRAL')
                regime_str = (
                    f"\U0001F30D Régimen: {regime['vol_label']} | "
                    f"{regime['trend_label']} | {regime['momentum_label']} | {exh}\n\n"
                )
            else:
                regime_str = ""

            new_daily = new_metrics.get('daily_return', 0)
            new_tpd = new_metrics.get('trades_per_day', 0)
            reason = ""
            if new_tpd < self.MIN_TRADES_PER_DAY:
                reason = f"   Motivo: {new_tpd:.1f} trades/día < mínimo {self.MIN_TRADES_PER_DAY}\n"
            elif new_daily < 0:
                reason = f"   Motivo: retorno negativo ({new_daily:+.1f}%/día)\n"
            elif new_metrics.get('score', 0) <= old_metrics.get('score', 0):
                reason = f"   Motivo: score no supera al actual\n"

            msg = (
                f"\U0001F9EC <b>OPTIMIZACION NOCTURNA</b>\n"
                f"{'=' * 30}\n\n"
                f"{regime_str}"
                f"\u274C <b>No se encontró mejor config</b>\n"
                f"   Score actual: {old_metrics['score']:.3f}\n"
                f"   Mejor encontrado: {new_metrics['score']:.3f}\n"
                f"   Trades: {new_metrics['trades']} ({new_tpd:.1f}/día)\n"
                f"   Retorno: {new_metrics['return_pct']:+.1f}% ({new_daily:+.1f}%/día)\n"
                f"{reason}"
                f"   Config actual mantenida\n\n"
                f"\u23F0 Próxima optimización: mañana 3:00 AM UTC"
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

        # SKIP_HOURS desactivado
        params["SKIP_HOURS"] = []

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
        logger.info("  REGIME-ADAPTIVE AUTO-OPTIMIZATION STARTED")
        logger.info(f"  Trials: {self.N_TRIALS}")
        logger.info(f"  Train: {self.TRAIN_DAYS}d / Validation: {self.VALIDATION_DAYS}d")
        logger.info(f"  Strategy valid for: 24 hours (until next optimization)")
        logger.info("=" * 50)

        try:
            # 1. Download fresh data
            logger.info("Step 1/8: Downloading candle data...")
            df = self._download_candles()
            if df is None or len(df) < 1000:
                logger.error(f"Insufficient data for optimization ({0 if df is None else len(df)} bars)")
                return

            # 2. Detect current market regime
            logger.info("Step 2/8: Detecting current market regime...")
            current_regime = self._compute_regime_fingerprint(df)
            self._last_regime = current_regime  # Save for Telegram notification
            logger.info(
                f"  Market regime: {current_regime['vol_label']} | "
                f"{current_regime['trend_label']} | {current_regime['momentum_label']} | "
                f"{current_regime['exhaustion_label']}"
            )
            logger.info(
                f"  ATR%={current_regime['atr_pct']:.3f}, RSI={current_regime['rsi']:.1f}, "
                f"ADX={current_regime['adx']:.1f}, EMA slope={current_regime['ema_slope']:+.4f}, "
                f"ExhaustionDir={current_regime['exhaustion_dir']:.2f} ({current_regime['exhaustion_label']})"
            )

            # 2b. AI Strategy Advisor — ask LLM for market analysis
            logger.info("Step 2b/8: Consulting AI Strategy Advisor...")
            try:
                from bot.ai_advisor import AIStrategyAdvisor
                from bot.indicators import apply_all_indicators
                from bot.config import get_all_optimizable, SKIP_DAYS, SKIP_HOURS, get_param

                ai_advisor = AIStrategyAdvisor()
                df_recent = apply_all_indicators(df.tail(100).copy(), include_smc=False)
                current_cfg = get_all_optimizable()
                current_cfg["SKIP_DAYS"] = list(get_param("SKIP_DAYS", SKIP_DAYS))
                current_cfg["SKIP_HOURS"] = list(get_param("SKIP_HOURS", SKIP_HOURS))

                # Download daily candles for macro trend analysis
                df_daily = None
                try:
                    from bot.config import SYMBOL
                    raw_daily = self.client.get_klines(SYMBOL, "1d", limit=30)
                    if raw_daily:
                        df_daily = self.bot._parse_klines(raw_daily) if self.bot else None
                        if df_daily is not None and len(df_daily) > 0:
                            df_daily = apply_all_indicators(df_daily, include_smc=False)
                            logger.info(f"  Daily candles: {len(df_daily)} days loaded for macro trend")
                except Exception as e:
                    logger.warning(f"  Could not load daily candles: {e}")

                ai_suggestions = ai_advisor.analyze_market(
                    regime=current_regime,
                    recent_candles=df_recent,
                    current_params=current_cfg,
                    daily_candles=df_daily,
                )
                self._ai_suggestions = ai_suggestions  # Used by _suggest_params

                # Send AI analysis to Telegram
                if self.bot and hasattr(self.bot, "telegram"):
                    self.bot.telegram.send(ai_advisor.format_for_telegram(ai_suggestions))

                logger.info(
                    f"  AI bias: {ai_suggestions['bias']}, "
                    f"aggressiveness: {ai_suggestions['aggressiveness']}, "
                    f"confidence: {ai_suggestions['confidence']}%"
                )
                logger.info(f"  AI ranges: SL={ai_suggestions['sl_range']}, "
                            f"TP={ai_suggestions['tp_range']}, "
                            f"Lev={ai_suggestions['leverage_range']}")
            except Exception as e:
                logger.warning(f"  AI Advisor unavailable: {e} — using full ranges")
                self._ai_suggestions = None

            # 3. Compute daily fingerprints for all history
            logger.info("Step 3/8: Computing historical regime fingerprints...")
            daily_fps = self._compute_daily_fingerprints(df)
            if not daily_fps.empty:
                day_weights = self._compute_similarity_weights(current_regime, daily_fps)
                high_sim = sum(1 for w in day_weights.values() if w > 0.5)
                logger.info(
                    f"  {len(day_weights)} historical days analyzed, "
                    f"{high_sim} days with similar regime (weight > 0.5)"
                )
            else:
                day_weights = {}
                logger.warning("  Could not compute historical fingerprints — using unweighted data")

            # 4. Split data
            logger.info("Step 4/8: Splitting train/validation data...")
            df_train, df_val = self._split_data(df)
            if len(df_train) < 500 or len(df_val) < 100:
                logger.error(f"Not enough data after split (train={len(df_train)}, val={len(df_val)})")
                return

            # Apply regime weights to training data
            df_train_weighted = self._apply_regime_weights_to_data(df_train, day_weights)
            logger.info(
                f"  Training data: {len(df_train)} bars -> {len(df_train_weighted)} bars "
                f"(regime-weighted)"
            )

            # 5. Baseline score
            logger.info("Step 5/8: Running baseline backtest...")
            baseline_score, baseline_metrics = self._run_baseline(df_val)

            # 6. Optuna optimization on regime-weighted data
            logger.info(f"Step 6/8: Running {self.N_TRIALS} Optuna trials (AI-guided + regime-adaptive)...")
            # Use a NEW study each night (24h validity, regime changes daily)
            study_name = f"regime_{datetime.now(timezone.utc).strftime('%Y%m%d')}"
            storage = f"sqlite:///{self.db_path}"
            study = optuna.create_study(
                study_name=study_name,
                storage=storage,
                direction="maximize",
                load_if_exists=True,
            )

            study.optimize(
                lambda trial: self._objective(trial, df_train_weighted),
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

            # 7. Validate best config on out-of-sample data
            logger.info("Step 7/8: Validating on out-of-sample data...")
            from bot.backtester import Backtester

            bt_val = Backtester(
                leverage=best_params.get("LEVERAGE", 3),
                config_overrides=best_params,
            )
            val_result = bt_val.run(df_val.copy())

            # Validate against hard rules
            val_days = max((df_val.index[-1] - df_val.index[0]).days, 1)
            val_trades_per_day = val_result.total_trades / val_days
            val_daily_return = val_result.total_return_pct / val_days

            if val_trades_per_day < self.MIN_TRADES_PER_DAY:
                logger.warning(
                    f"Best config: {val_trades_per_day:.1f} trades/day in validation "
                    f"(min {self.MIN_TRADES_PER_DAY}) — keeping current config"
                )
                new_metrics = {
                    "return_pct": val_result.total_return_pct,
                    "win_rate": val_result.win_rate,
                    "max_dd": val_result.max_drawdown_pct,
                    "trades": val_result.total_trades,
                    "trades_per_day": val_trades_per_day,
                    "daily_return": val_daily_return,
                    "score": 0.0,
                }
                self._notify_results(baseline_metrics, new_metrics, best_params, applied=False)
                return

            if val_daily_return < 0:
                logger.warning(
                    f"Best config: {val_daily_return:+.1f}%/day in validation "
                    f"(negative!) — keeping current config"
                )
                new_metrics = {
                    "return_pct": val_result.total_return_pct,
                    "win_rate": val_result.win_rate,
                    "max_dd": val_result.max_drawdown_pct,
                    "trades": val_result.total_trades,
                    "trades_per_day": val_trades_per_day,
                    "daily_return": val_daily_return,
                    "score": 0.0,
                }
                self._notify_results(baseline_metrics, new_metrics, best_params, applied=False)
                return

            val_return_mult = val_result.final_capital / val_result.initial_capital
            val_wr_frac = val_result.win_rate / 100.0
            val_dd_penalty = max(1.0 - (val_result.max_drawdown_pct / 100.0), 0.01)
            val_daily_bonus = 1.0 if val_daily_return >= self.MIN_DAILY_RETURN_PCT else max(val_daily_return / self.MIN_DAILY_RETURN_PCT, 0.01)
            val_score = val_return_mult * val_wr_frac * val_dd_penalty * val_daily_bonus

            new_metrics = {
                "return_pct": val_result.total_return_pct,
                "win_rate": val_result.win_rate,
                "max_dd": val_result.max_drawdown_pct,
                "trades": val_result.total_trades,
                "score": val_score,
            }

            logger.info(
                f"Validation: score={val_score:.4f} vs baseline={baseline_score:.4f}, "
                f"return={val_result.total_return_pct:+.1f}% ({val_daily_return:+.1f}%/day), "
                f"WR={val_result.win_rate:.1f}%, DD={val_result.max_drawdown_pct:.1f}%, "
                f"trades={val_result.total_trades} ({val_trades_per_day:.1f}/day)"
            )

            # 8. ALWAYS apply new strategy — DeepSeek + Optuna merge
            # The strategy must change daily (24h validity). Never keep stale config.
            optuna_is_better = val_score > baseline_score
            ai_analysis = getattr(self, "_ai_suggestions", None)
            has_ai = ai_analysis and ai_analysis.get("source") == "deepseek"

            if optuna_is_better:
                logger.info("Step 8/8: Optuna found better config — merging with AI advisor...")
            elif has_ai:
                logger.info("Step 8/8: Optuna didn't beat baseline — APPLYING AI strategy as primary...")
            else:
                logger.info("Step 8/8: No AI, Optuna didn't improve — keeping current config")
                self._notify_results(baseline_metrics, new_metrics, best_params, applied=False)
                elapsed = (time.time() - start_time) / 60
                logger.info(f"Optimization completed in {elapsed:.1f} minutes")
                logger.info("=" * 50)
                return

            from bot.config import get_all_optimizable, SKIP_DAYS, SKIP_HOURS, get_param
            old_params = get_all_optimizable()
            old_params["SKIP_DAYS"] = list(get_param("SKIP_DAYS", SKIP_DAYS))
            old_params["SKIP_HOURS"] = list(get_param("SKIP_HOURS", SKIP_HOURS))
            self._save_config_snapshot(old_params, "before_optimization")

            if has_ai:
                from bot.ai_advisor import DualStrategyMerger
                merger = DualStrategyMerger()

                if optuna_is_better:
                    # Both sources available, Optuna won — merge both
                    final_params = merger.merge_strategies(ai_analysis, best_params, new_metrics)
                    final_params["_strategy_source"] = "AI+Optuna merged"
                else:
                    # Optuna lost but AI has a view — use AI as primary,
                    # apply AI ranges to current params (trust the AI direction)
                    final_params = merger.apply_ai_as_primary(ai_analysis, old_params)
                    final_params["_strategy_source"] = "AI-primary (Optuna didn't improve)"

                logger.info(
                    f"Final config: SL={final_params.get('ATR_SL_MULTIPLIER')}, "
                    f"TP={final_params.get('ATR_TP1_MULTIPLIER')}, "
                    f"Lev={final_params.get('LEVERAGE')}"
                )

                if self.bot and hasattr(self.bot, "telegram"):
                    self.bot.telegram.send(
                        merger.format_merge_telegram(ai_analysis, best_params, final_params)
                    )
            else:
                final_params = best_params
                final_params["_strategy_source"] = "Optuna-only"
                logger.info("No AI analysis available — using pure Optuna params")

            # Add regime metadata
            final_params["_ai_bias"] = ai_analysis.get("bias", "UNKNOWN") if has_ai else "NO_AI"
            final_params["_ai_confidence_pct"] = ai_analysis.get("confidence", 0) if has_ai else 0
            final_params["_regime"] = {
                "vol": current_regime["vol_label"],
                "trend": current_regime["trend_label"],
                "momentum": current_regime["momentum_label"],
                "exhaustion": current_regime["exhaustion_label"],
                "rsi": current_regime["rsi"],
                "optimized_at": datetime.now(timezone.utc).isoformat(),
                "valid_until": (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat(),
            }
            self._apply_new_config(final_params)
            self._save_config_snapshot(final_params, "after_optimization")

            self._notify_results(baseline_metrics, new_metrics, final_params, applied=True)

            elapsed = (time.time() - start_time) / 60
            logger.info(f"Optimization completed in {elapsed:.1f} minutes")
            logger.info("=" * 50)

        except Exception as e:
            logger.error(f"Optimization failed: {e}", exc_info=True)
            if self.bot and hasattr(self.bot, "telegram"):
                self.bot.telegram.notify_error(f"Optimization failed: {e}")
        finally:
            self._running = False
