"""
Hybrid Multi-Timeframe Strategy Engine V2 — Multi-Target Precision Swing.

Signal Generation Logic:
════════════════════════

LAYER 1 — TREND (4H timeframe):
  - EMA alignment: fast > mid > slow = BULLISH
  - ADX > 20: confirms trending (not ranging)
  - EMA slope: confirms trend momentum

LAYER 2 — CONFIRMATION (1H timeframe):
  - MACD histogram confirms momentum direction
  - RSI in healthy zone (not exhausted)
  - Bollinger Band position within trend
  - RSI divergence (V2 enhancement)
  - SMC Break of Structure confirms institutional flow

LAYER 3 — ENTRY (15M timeframe):
  - Stochastic RSI crossing from oversold/overbought
  - Price at EMA pullback zone OR VWAP zone
  - MACD histogram turning in trend direction
  - Volume confirmation
  - Momentum score confirmation
  - SMC confluence (Order Block / FVG)

SCORING: Each condition adds weighted points.
  High threshold ensures only high-confidence trades.

V2 CHANGES:
  - Multi-target TP (TP1 at 1.0 ATR, TP2 at 2.5 ATR)
  - Tighter SL at 1.5 ATR
  - VWAP as entry/exit filter
  - RSI divergence scoring
  - Momentum score threshold
"""
import numpy as np
import pandas as pd
import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple
from enum import Enum

from bot.config import (
    RSI_OVERBOUGHT, RSI_OVERSOLD, RSI_UPPER_FILTER, RSI_LOWER_FILTER,
    MIN_RR_RATIO, ATR_SL_MULTIPLIER,
    ATR_TP1_MULTIPLIER, ATR_TP2_MULTIPLIER,
    TP1_CLOSE_PCT, TP2_CLOSE_PCT,
    ADX_TREND_THRESHOLD,
    STOCH_RSI_OVERSOLD, STOCH_RSI_OVERBOUGHT,
    get_param,
)
from bot.indicators import apply_all_indicators

logger = logging.getLogger(__name__)


class Signal(Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    NEUTRAL = "NEUTRAL"


class TrendState(Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    RANGING = "RANGING"


@dataclass
class TradeSignal:
    """Represents a trading signal with multi-target context."""
    direction: Signal = Signal.NEUTRAL
    score: float = 0.0
    max_score: float = 14.0  # Increased max for V2 indicators
    entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0     # TP1 (primary)
    take_profit_2: float = 0.0   # TP2 (extended)
    tp1_close_pct: float = TP1_CLOSE_PCT
    tp2_close_pct: float = TP2_CLOSE_PCT
    atr: float = 0.0
    trend: TrendState = TrendState.RANGING
    reasons: list = field(default_factory=list)
    timestamp: Optional[pd.Timestamp] = None
    momentum: float = 0.0

    @property
    def confidence(self) -> float:
        return self.score / self.max_score if self.max_score > 0 else 0

    @property
    def risk_reward(self) -> float:
        """R:R based on TP1 (conservative estimate)."""
        if self.stop_loss == 0 or self.entry_price == 0:
            return 0
        risk = abs(self.entry_price - self.stop_loss)
        reward = abs(self.take_profit - self.entry_price)
        return reward / risk if risk > 0 else 0

    @property
    def risk_reward_blended(self) -> float:
        """Blended R:R considering both TPs."""
        if self.stop_loss == 0 or self.entry_price == 0:
            return 0
        risk = abs(self.entry_price - self.stop_loss)
        reward_tp1 = abs(self.take_profit - self.entry_price) * self.tp1_close_pct
        reward_tp2 = abs(self.take_profit_2 - self.entry_price) * self.tp2_close_pct
        blended = (reward_tp1 + reward_tp2) / risk if risk > 0 else 0
        return blended

    @property
    def is_valid(self) -> bool:
        return (
            self.direction != Signal.NEUTRAL
            and self.score >= 7.0
            and self.risk_reward >= MIN_RR_RATIO
        )


class StrategyEngine:
    """
    Multi-timeframe hybrid strategy V2 with multi-target TP.
    Designed for swing trading with 70%+ win rate and strong PnL.
    """

    SCORE_THRESHOLD = 7.0  # Minimum score to trade (out of 14)

    def __init__(self):
        self.last_signal: Optional[TradeSignal] = None

    # ── Layer 1: Trend Analysis (4H) ────────────────────────

    def _analyze_trend(self, df_4h: pd.DataFrame) -> Tuple[TrendState, float, list]:
        """Determine market trend from 4H timeframe with ADX confirmation."""
        score = 0.0
        reasons = []
        last = df_4h.iloc[-1]

        ema_f = last["ema_fast"]
        ema_m = last["ema_mid"]
        ema_s = last["ema_slow"]
        adx = last.get("adx", 0)

        # EMA alignment
        if ema_f > ema_m > ema_s:
            trend = TrendState.BULLISH
            score += get_param("WEIGHT_EMA_ALIGNMENT", 1.5)
            reasons.append("4H EMA bullish alignment (8>21>50)")
        elif ema_f < ema_m < ema_s:
            trend = TrendState.BEARISH
            score += get_param("WEIGHT_EMA_ALIGNMENT", 1.5)
            reasons.append("4H EMA bearish alignment (8<21<50)")
        else:
            trend = TrendState.RANGING
            reasons.append("4H EMAs tangled — ranging market")
            return trend, score, reasons

        # ADX trend strength — CRITICAL filter
        if adx and adx > ADX_TREND_THRESHOLD:
            score += get_param("WEIGHT_ADX", 1.5)
            reasons.append(f"4H ADX {adx:.1f} confirms strong trend")
        elif adx and adx > 15:
            score += get_param("WEIGHT_ADX", 1.5) * 0.33
            reasons.append(f"4H ADX {adx:.1f} moderate trend")
        else:
            # Weak trend — downgrade to ranging
            trend = TrendState.RANGING
            reasons.append(f"4H ADX {adx:.1f} too weak — skip")
            return trend, score, reasons

        # EMA slope confirmation
        slope = last.get("ema_slow_slope", 0)
        if slope and trend == TrendState.BULLISH and slope > 0:
            score += get_param("WEIGHT_EMA_SLOPE", 0.5)
            reasons.append(f"4H EMA50 slope positive ({slope:.3f}%)")
        elif slope and trend == TrendState.BEARISH and slope < 0:
            score += get_param("WEIGHT_EMA_SLOPE", 0.5)
            reasons.append(f"4H EMA50 slope negative ({slope:.3f}%)")

        # Price position relative to EMAs
        if trend == TrendState.BULLISH and last["close"] > ema_s:
            score += get_param("WEIGHT_PRICE_VS_EMA", 0.5)
            reasons.append("4H price above EMA50")
        elif trend == TrendState.BEARISH and last["close"] < ema_s:
            score += get_param("WEIGHT_PRICE_VS_EMA", 0.5)
            reasons.append("4H price below EMA50")

        return trend, score, reasons

    # ── Trend Override: Detect reversals using 1H ──────────

    def _check_trend_override(
        self, df_1h: pd.DataFrame, df_4h: pd.DataFrame, trend_4h: TrendState
    ) -> Tuple[TrendState, list]:
        """
        Check if 1H timeframe contradicts 4H trend → detect reversals faster.

        Uses HYSTERESIS to prevent ping-pong between BULLISH/BEARISH:
        - First override: needs >= 4 signals (hard to change)
        - Maintain override: needs >= 3 signals (easy to stay)
        This prevents the BULLISH→BEARISH→BULLISH flip every bar.

        Returns: (possibly_overridden_trend, reasons)
        """
        reasons = []
        last_1h = df_1h.iloc[-1]
        last_4h = df_4h.iloc[-1]

        ema_f_1h = last_1h["ema_fast"]
        ema_m_1h = last_1h["ema_mid"]
        ema_s_1h = last_1h["ema_slow"]
        macd_hist_1h = last_1h.get("macd_hist", 0) or 0
        rsi_1h = last_1h.get("rsi", 50)
        price = last_1h["close"]

        di_plus = last_4h.get("plus_di", 50)
        di_minus = last_4h.get("minus_di", 50)

        # Hysteresis: harder to flip (4), easier to maintain (3)
        already_overridden = getattr(self, "_trend_overridden", False)
        threshold = 3 if already_overridden else 4

        if trend_4h == TrendState.BULLISH:
            override_score = 0
            if ema_f_1h < ema_m_1h:
                override_score += 1
                reasons.append("1H EMA8<21")
            if ema_f_1h < ema_s_1h:
                override_score += 1
                reasons.append("1H EMA8<50")
            if macd_hist_1h < 0:
                override_score += 1
                reasons.append(f"1H MACD neg")
            if rsi_1h < 40:
                override_score += 1
                reasons.append(f"1H RSI {rsi_1h:.0f}")
            if price < ema_s_1h:
                override_score += 1
                reasons.append("price<EMA50")
            if di_plus and di_minus and di_minus > di_plus:
                override_score += 1
                reasons.append("DI->DI+")

            if override_score >= threshold:
                reasons.insert(0, f"OVERRIDE BULL→BEAR ({override_score}/6, thr={threshold})")
                self._trend_overridden = True
                return TrendState.BEARISH, reasons
            else:
                self._trend_overridden = False

        elif trend_4h == TrendState.BEARISH:
            override_score = 0
            if ema_f_1h > ema_m_1h:
                override_score += 1
                reasons.append("1H EMA8>21")
            if ema_f_1h > ema_s_1h:
                override_score += 1
                reasons.append("1H EMA8>50")
            if macd_hist_1h > 0:
                override_score += 1
                reasons.append(f"1H MACD pos")
            if rsi_1h > 60:
                override_score += 1
                reasons.append(f"1H RSI {rsi_1h:.0f}")
            if price > ema_s_1h:
                override_score += 1
                reasons.append("price>EMA50")
            if di_plus and di_minus and di_plus > di_minus:
                override_score += 1
                reasons.append("DI+>DI-")

            if override_score >= threshold:
                reasons.insert(0, f"OVERRIDE BEAR→BULL ({override_score}/6, thr={threshold})")
                self._trend_overridden = True
                return TrendState.BULLISH, reasons
            else:
                self._trend_overridden = False

        return trend_4h, []  # No override — keep 4H trend

    # ── Layer 2: Confirmation (1H) ──────────────────────────

    def _analyze_confirmation(
        self, df_1h: pd.DataFrame, trend: TrendState
    ) -> Tuple[float, list]:
        """Confirm trend with 1H MACD, RSI, BB, divergence and SMC."""
        score = 0.0
        reasons = []
        last = df_1h.iloc[-1]

        # MACD confirmation — most important 1H signal
        macd_hist = last.get("macd_hist", 0)
        macd_hist_prev = last.get("macd_hist_prev", 0)
        if macd_hist and macd_hist_prev:
            if trend == TrendState.BULLISH:
                if macd_hist > 0:
                    score += get_param("WEIGHT_MACD_POSITIVE", 1.0)
                    reasons.append("1H MACD histogram positive")
                if macd_hist > macd_hist_prev:
                    score += get_param("WEIGHT_MACD_INCREASING", 0.5)
                    reasons.append("1H MACD histogram increasing")
            elif trend == TrendState.BEARISH:
                if macd_hist < 0:
                    score += get_param("WEIGHT_MACD_POSITIVE", 1.0)
                    reasons.append("1H MACD histogram negative")
                if macd_hist < macd_hist_prev:
                    score += get_param("WEIGHT_MACD_INCREASING", 0.5)
                    reasons.append("1H MACD histogram decreasing")

        # RSI momentum (healthy zone, not exhausted)
        rsi = last["rsi"]
        if trend == TrendState.BULLISH:
            if 40 < rsi < RSI_UPPER_FILTER:
                score += get_param("WEIGHT_RSI", 0.5)
                reasons.append(f"1H RSI {rsi:.1f} in healthy bullish zone")
            elif rsi <= RSI_OVERSOLD + 5:
                score += get_param("WEIGHT_RSI_EXTREME", 1.0)
                reasons.append(f"1H RSI {rsi:.1f} oversold — reversal opportunity")
        elif trend == TrendState.BEARISH:
            if RSI_LOWER_FILTER < rsi < 60:
                score += get_param("WEIGHT_RSI", 0.5)
                reasons.append(f"1H RSI {rsi:.1f} in healthy bearish zone")
            elif rsi >= RSI_OVERBOUGHT - 5:
                score += get_param("WEIGHT_RSI_EXTREME", 1.0)
                reasons.append(f"1H RSI {rsi:.1f} overbought — reversal opportunity")

        # Bollinger Band position
        bb_pctb = last.get("bb_pctb", 0.5)
        if bb_pctb:
            if trend == TrendState.BULLISH and 0.3 < bb_pctb < 0.8:
                score += get_param("WEIGHT_BOLLINGER", 0.5)
                reasons.append(f"1H BB %B {bb_pctb:.2f} — room to run up")
            elif trend == TrendState.BEARISH and 0.2 < bb_pctb < 0.7:
                score += get_param("WEIGHT_BOLLINGER", 0.5)
                reasons.append(f"1H BB %B {bb_pctb:.2f} — room to run down")

        # V2: RSI divergence (high value signal)
        rsi_bull_div = last.get("rsi_bull_div", False)
        rsi_bear_div = last.get("rsi_bear_div", False)
        if trend == TrendState.BULLISH and rsi_bull_div:
            score += get_param("WEIGHT_RSI_DIVERGENCE", 1.0)
            reasons.append("1H bullish RSI divergence detected")
        elif trend == TrendState.BEARISH and rsi_bear_div:
            score += get_param("WEIGHT_RSI_DIVERGENCE", 1.0)
            reasons.append("1H bearish RSI divergence detected")

        # SMC: Break of Structure
        if trend == TrendState.BULLISH and last.get("bos", 0) == 1:
            score += get_param("WEIGHT_BOS", 0.5)
            reasons.append("1H bullish Break of Structure")
        elif trend == TrendState.BEARISH and last.get("bos", 0) == -1:
            score += get_param("WEIGHT_BOS", 0.5)
            reasons.append("1H bearish Break of Structure")

        return score, reasons

    # ── Layer 3: Entry (15M) ────────────────────────────────

    def _analyze_entry(
        self, df_15m: pd.DataFrame, trend: TrendState
    ) -> Tuple[Signal, float, list, Dict]:
        """Find precise entry on 15M with multi-target system."""
        score = 0.0
        reasons = []
        direction = Signal.NEUTRAL
        last = df_15m.iloc[-1]
        prev = df_15m.iloc[-2] if len(df_15m) >= 2 else last
        entry_data = {}

        price = last["close"]
        ema_m = last["ema_mid"]
        ema_s = last["ema_slow"]
        atr = last["atr"]
        stoch_k = last.get("stoch_rsi_k", 50)
        stoch_d = last.get("stoch_rsi_d", 50)
        prev_stoch_k = prev.get("stoch_rsi_k", 50)
        prev_stoch_d = prev.get("stoch_rsi_d", 50)
        vwap = last.get("vwap", price)
        momentum = last.get("momentum_score", 0)

        if trend == TrendState.BULLISH:
            direction = Signal.LONG

            # Stochastic RSI crossing up from oversold — key timing signal
            if stoch_k < 50 and stoch_k > prev_stoch_k:
                if prev_stoch_k <= STOCH_RSI_OVERSOLD + 10:
                    score += get_param("WEIGHT_STOCHRSI_BOUNCE", 2.0)
                    reasons.append(f"15M StochRSI bouncing from oversold ({stoch_k:.0f})")
                elif stoch_k > stoch_d and prev_stoch_k <= prev_stoch_d:
                    score += get_param("WEIGHT_STOCHRSI_CROSS", 1.5)
                    reasons.append(f"15M StochRSI K crossed above D ({stoch_k:.0f}>{stoch_d:.0f})")
                else:
                    score += get_param("WEIGHT_STOCHRSI_TURN", 0.5)
                    reasons.append(f"15M StochRSI turning up ({stoch_k:.0f})")

            # Pullback to EMA zone
            ema_zone_top = ema_m * 1.003
            ema_zone_bot = ema_s * 0.997
            if ema_zone_bot <= price <= ema_zone_top:
                score += get_param("WEIGHT_EMA_PULLBACK", 1.0)
                reasons.append("15M price in EMA pullback zone (bullish)")

            # V2: VWAP support for longs
            if vwap and price >= vwap * 0.998 and price <= vwap * 1.005:
                score += get_param("WEIGHT_VWAP", 0.5)
                reasons.append(f"15M price near VWAP support ({vwap:.2f})")

            # EMA fast crossing up
            if prev["ema_fast"] <= prev["ema_mid"] and last["ema_fast"] > last["ema_mid"]:
                score += get_param("WEIGHT_EMA_CROSS", 0.5)
                reasons.append("15M EMA8 crossed above EMA21")

            # MACD histogram turning positive on 15M
            macd_h = last.get("macd_hist", 0)
            macd_h_prev = last.get("macd_hist_prev", 0)
            if macd_h and macd_h_prev and macd_h > macd_h_prev and macd_h > 0:
                score += get_param("WEIGHT_MACD_15M", 0.5)
                reasons.append("15M MACD histogram positive & increasing")

            # Order Block confluence
            ob_top = last.get("ob_bull_top", np.nan)
            ob_bot = last.get("ob_bull_bottom", np.nan)
            if not np.isnan(ob_top) and not np.isnan(ob_bot):
                if ob_bot <= price <= ob_top:
                    score += get_param("WEIGHT_ORDER_BLOCKS", 0.5)
                    reasons.append("15M price in bullish Order Block")

            # V2: Momentum confirmation
            if momentum > 20:
                score += get_param("WEIGHT_MOMENTUM", 0.5)
                reasons.append(f"15M momentum bullish ({momentum:.0f})")

            # Multi-Target SL/TP (V2)
            entry_data["sl"] = price - (atr * get_param("ATR_SL_MULTIPLIER", 2.5))
            entry_data["tp1"] = price + (atr * get_param("ATR_TP1_MULTIPLIER", 1.3))
            entry_data["tp2"] = price + (atr * ATR_TP2_MULTIPLIER)

        elif trend == TrendState.BEARISH:
            direction = Signal.SHORT

            # Stochastic RSI crossing down from overbought
            if stoch_k > 50 and stoch_k < prev_stoch_k:
                if prev_stoch_k >= STOCH_RSI_OVERBOUGHT - 10:
                    score += get_param("WEIGHT_STOCHRSI_BOUNCE", 2.0)
                    reasons.append(f"15M StochRSI dropping from overbought ({stoch_k:.0f})")
                elif stoch_k < stoch_d and prev_stoch_k >= prev_stoch_d:
                    score += get_param("WEIGHT_STOCHRSI_CROSS", 1.5)
                    reasons.append(f"15M StochRSI K crossed below D ({stoch_k:.0f}<{stoch_d:.0f})")
                else:
                    score += get_param("WEIGHT_STOCHRSI_TURN", 0.5)
                    reasons.append(f"15M StochRSI turning down ({stoch_k:.0f})")

            # Pullback to EMA zone
            ema_zone_bot = ema_m * 0.997
            ema_zone_top = ema_s * 1.003
            if ema_zone_bot <= price <= ema_zone_top:
                score += get_param("WEIGHT_EMA_PULLBACK", 1.0)
                reasons.append("15M price in EMA pullback zone (bearish)")

            # V2: VWAP resistance for shorts
            if vwap and price <= vwap * 1.002 and price >= vwap * 0.995:
                score += get_param("WEIGHT_VWAP", 0.5)
                reasons.append(f"15M price near VWAP resistance ({vwap:.2f})")

            # EMA fast crossing down
            if prev["ema_fast"] >= prev["ema_mid"] and last["ema_fast"] < last["ema_mid"]:
                score += get_param("WEIGHT_EMA_CROSS", 0.5)
                reasons.append("15M EMA8 crossed below EMA21")

            # MACD histogram turning negative
            macd_h = last.get("macd_hist", 0)
            macd_h_prev = last.get("macd_hist_prev", 0)
            if macd_h and macd_h_prev and macd_h < macd_h_prev and macd_h < 0:
                score += get_param("WEIGHT_MACD_15M", 0.5)
                reasons.append("15M MACD histogram negative & decreasing")

            # Order Block confluence
            ob_top = last.get("ob_bear_top", np.nan)
            ob_bot = last.get("ob_bear_bottom", np.nan)
            if not np.isnan(ob_top) and not np.isnan(ob_bot):
                if ob_bot <= price <= ob_top:
                    score += get_param("WEIGHT_ORDER_BLOCKS", 0.5)
                    reasons.append("15M price in bearish Order Block")

            # V2: Momentum confirmation
            if momentum < -20:
                score += get_param("WEIGHT_MOMENTUM", 0.5)
                reasons.append(f"15M momentum bearish ({momentum:.0f})")

            # Multi-Target SL/TP (V2)
            entry_data["sl"] = price + (atr * get_param("ATR_SL_MULTIPLIER", 2.5))
            entry_data["tp1"] = price - (atr * get_param("ATR_TP1_MULTIPLIER", 1.3))
            entry_data["tp2"] = price - (atr * ATR_TP2_MULTIPLIER)

        # Volume confirmation
        rel_vol = last.get("rel_volume", 1.0)
        if rel_vol and rel_vol > 1.1:
            score += get_param("WEIGHT_VOLUME", 0.5)
            reasons.append(f"15M volume above average ({rel_vol:.1f}x)")

        entry_data["atr"] = atr
        entry_data["price"] = price
        entry_data["momentum"] = momentum

        return direction, score, reasons, entry_data

    # ── Master Signal Generator ─────────────────────────────

    def _analyze_trend_1h(self, df_1h: pd.DataFrame) -> Tuple[TrendState, float, list]:
        """
        Fallback trend detection using 1H when 4H is RANGING.
        Less reliable than 4H but keeps the bot active during transitions.
        Score is reduced (×0.6) to reflect lower confidence.
        """
        score = 0.0
        reasons = []
        last = df_1h.iloc[-1]

        ema_f = last["ema_fast"]
        ema_m = last["ema_mid"]
        ema_s = last["ema_slow"]
        adx = last.get("adx", 0)
        rsi = last.get("rsi", 50)
        macd_hist = last.get("macd_hist", 0) or 0

        # Count bearish/bullish signals on 1H
        bull_signals = 0
        bear_signals = 0

        # EMA alignment
        if ema_f > ema_m > ema_s:
            bull_signals += 2
        elif ema_f < ema_m < ema_s:
            bear_signals += 2
        elif ema_f > ema_m:
            bull_signals += 1
        elif ema_f < ema_m:
            bear_signals += 1

        # MACD direction
        if macd_hist > 0:
            bull_signals += 1
        elif macd_hist < 0:
            bear_signals += 1

        # RSI bias
        if rsi > 55:
            bull_signals += 1
        elif rsi < 45:
            bear_signals += 1

        # Price vs EMA50
        if last["close"] > ema_s:
            bull_signals += 1
        elif last["close"] < ema_s:
            bear_signals += 1

        # Need at least 3 signals in one direction
        min_signals = 3
        confidence_mult = 0.6  # Reduced confidence vs 4H

        # Hysteresis: to FLIP direction, need margin of 2+ signals
        # To MAINTAIN current direction, just need min_signals
        prev_1h = getattr(self, "_1h_trend_state", TrendState.RANGING)
        margin_to_flip = 2  # Must beat opposite by 2 to change direction

        new_trend = TrendState.RANGING
        if bull_signals >= min_signals and bull_signals > bear_signals:
            if prev_1h == TrendState.BULLISH or (bull_signals - bear_signals) >= margin_to_flip:
                new_trend = TrendState.BULLISH
        if bear_signals >= min_signals and bear_signals > bull_signals:
            if prev_1h == TrendState.BEARISH or (bear_signals - bull_signals) >= margin_to_flip:
                new_trend = TrendState.BEARISH

        self._1h_trend_state = new_trend
        trend = new_trend

        if trend == TrendState.BULLISH:
            score = get_param("WEIGHT_EMA_ALIGNMENT", 1.5) * confidence_mult
            reasons.append(f"1H FALLBACK: bullish ({bull_signals} vs {bear_signals} signals)")
            if adx and adx > ADX_TREND_THRESHOLD:
                score += get_param("WEIGHT_ADX", 1.5) * confidence_mult
                reasons.append(f"1H ADX {adx:.1f} confirms trend")
        elif trend == TrendState.BEARISH:
            score = get_param("WEIGHT_EMA_ALIGNMENT", 1.5) * confidence_mult
            reasons.append(f"1H FALLBACK: bearish ({bear_signals} vs {bull_signals} signals)")
            if adx and adx > ADX_TREND_THRESHOLD:
                score += get_param("WEIGHT_ADX", 1.5) * confidence_mult
                reasons.append(f"1H ADX {adx:.1f} confirms trend")
        else:
            reasons.append(f"1H also ranging (bull={bull_signals} bear={bear_signals})")

        return trend, score, reasons

    def generate_signal(
        self,
        df_4h: pd.DataFrame,
        df_1h: pd.DataFrame,
        df_15m: pd.DataFrame,
    ) -> TradeSignal:
        """Generate a trading signal by combining all three timeframes."""
        signal = TradeSignal()
        signal.timestamp = df_15m.index[-1] if isinstance(df_15m.index, pd.DatetimeIndex) else None

        # Layer 1: Trend (4H)
        trend, trend_score, trend_reasons = self._analyze_trend(df_4h)
        signal.trend = trend
        signal.score += trend_score
        signal.reasons.extend(trend_reasons)

        # ── FALLBACK: If 4H is RANGING, try 1H as trend source ──
        # This prevents the bot from going dead for hours during transitions
        if trend == TrendState.RANGING:
            trend_1h, score_1h, reasons_1h = self._analyze_trend_1h(df_1h)
            if trend_1h != TrendState.RANGING:
                trend = trend_1h
                signal.trend = trend
                signal.score += score_1h
                signal.reasons.extend(reasons_1h)
                # Log only on change
                prev_fallback = getattr(self, "_last_fallback_trend", None)
                if prev_fallback != trend:
                    logger.info(f"1H FALLBACK: RANGING -> {trend.value}")
                    self._last_fallback_trend = trend
            else:
                signal.reasons.extend(reasons_1h)
                signal.direction = Signal.NEUTRAL
                self.last_signal = signal
                return signal

        # ── Trend Override: Check if 1H contradicts 4H ──
        # This catches reversals HOURS faster than waiting for 4H EMAs to flip
        overridden_trend, override_reasons = self._check_trend_override(df_1h, df_4h, trend)
        if overridden_trend != trend:
            # Only log when trend actually CHANGES from last cycle (not every bar)
            prev_override = getattr(self, "_last_overridden_trend", None)
            if prev_override != overridden_trend:
                logger.info(f"TREND OVERRIDE: {trend.value} → {overridden_trend.value}")
            self._last_overridden_trend = overridden_trend
            signal.reasons.extend(override_reasons)
            trend = overridden_trend
            signal.trend = trend
        else:
            self._last_overridden_trend = None

        # Layer 2: Confirmation (1H)
        confirm_score, confirm_reasons = self._analyze_confirmation(df_1h, trend)
        signal.score += confirm_score
        signal.reasons.extend(confirm_reasons)

        # Layer 3: Entry (15M)
        direction, entry_score, entry_reasons, entry_data = self._analyze_entry(
            df_15m, trend
        )
        signal.score += entry_score
        signal.reasons.extend(entry_reasons)
        signal.direction = direction

        # Populate SL/TP (V2: multi-target)
        if direction != Signal.NEUTRAL and entry_data:
            signal.entry_price = entry_data.get("price", 0)
            signal.stop_loss = entry_data.get("sl", 0)
            signal.take_profit = entry_data.get("tp1", 0)      # TP1
            signal.take_profit_2 = entry_data.get("tp2", 0)    # TP2
            signal.atr = entry_data.get("atr", 0)
            signal.momentum = entry_data.get("momentum", 0)

        # Final validation
        min_score = get_param("MIN_SIGNAL_SCORE", self.SCORE_THRESHOLD)
        if signal.score < min_score:
            signal.direction = Signal.NEUTRAL
            signal.reasons.append(
                f"SKIP: Score {signal.score:.1f}/{signal.max_score} below threshold {min_score}"
            )
        elif direction != Signal.NEUTRAL and signal.risk_reward < get_param("MIN_RR_RATIO", MIN_RR_RATIO):
            signal.reasons.append(
                f"SKIP: R:R {signal.risk_reward:.2f} below minimum {MIN_RR_RATIO}"
            )
            signal.direction = Signal.NEUTRAL

        self.last_signal = signal
        return signal
