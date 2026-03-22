"""
AI Strategy Advisor — DeepSeek V3.2 market analysis for daily optimization.

Runs at 00:00 UTC (3h before Optuna at 03:00 UTC):
1. Sends current market data + regime + indicators to DeepSeek V3.2
2. DeepSeek analyzes: bias (long/short/neutral), aggressiveness, parameter ranges
3. Results stored and used by Optuna at 03:00 to narrow search space
4. Both strategies compared and merged into final daily strategy

The AI provides the "intuition" (market context, pattern recognition).
Optuna provides the "precision" (exact parameter optimization via backtest).
Together they create the best possible 24h strategy.
"""
import json
import logging
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Optional, List

import pandas as pd
import numpy as np

logger = logging.getLogger("AIAdvisor")

# DeepSeek API endpoint
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"  # V3.2 unified model

# HuggingFace Inference API (free fallback via Together provider)
HF_API_URL = "https://router.huggingface.co/together/v1/chat/completions"
HF_MODEL = "deepseek-ai/DeepSeek-V3"  # DeepSeek V3 on HF free tier


class AIStrategyAdvisor:
    """Consults DeepSeek V3.2 for market analysis and strategy suggestions."""

    # Hard rules (same as Optuna)
    MIN_LEVERAGE = 3
    MAX_SL_ATR = 2.5
    MIN_TRADES_PER_DAY = 3
    MIN_DAILY_RETURN_PCT = 5.0

    def __init__(self):
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "")
        self.hf_token = os.getenv("HF_TOKEN", "")
        self.project_root = Path(__file__).resolve().parent.parent
        self.history_dir = self.project_root / "data" / "ai_advisor_history"
        self.history_dir.mkdir(parents=True, exist_ok=True)

    @property
    def is_available(self) -> bool:
        """Available if DeepSeek key exists OR HF free tier (no token needed)."""
        return bool(self.api_key and len(self.api_key) > 10) or True  # HF free always available

    # ── Build prompt with market data ───────────────────────

    def _build_market_summary(
        self,
        regime: Dict,
        recent_candles: pd.DataFrame,
        current_params: Dict,
        daily_candles: Optional[pd.DataFrame] = None,
    ) -> str:
        """Build a concise market summary for the AI, including daily timeframe."""
        # Price action summary
        if len(recent_candles) > 0:
            close = recent_candles["close"]
            high = recent_candles["high"]
            low = recent_candles["low"]

            price_now = float(close.iloc[-1])
            price_24h_ago = float(close.iloc[0]) if len(close) > 96 else float(close.iloc[0])
            price_change_pct = ((price_now - price_24h_ago) / price_24h_ago) * 100

            high_24h = float(high.tail(96).max())
            low_24h = float(low.tail(96).min())
            range_pct = ((high_24h - low_24h) / low_24h) * 100

            # Last 5 candles detail
            last_5 = recent_candles.tail(5)
            candle_detail = []
            for _, row in last_5.iterrows():
                o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
                direction = "BULL" if c > o else "BEAR"
                body_pct = abs(c - o) / o * 100
                candle_detail.append(f"  {direction} body={body_pct:.2f}% O={o:.2f} H={h:.2f} L={l:.2f} C={c:.2f}")
        else:
            price_now = price_change_pct = range_pct = 0
            high_24h = low_24h = 0
            candle_detail = ["  No data"]

        # ── DAILY TIMEFRAME (macro trend) ──
        daily_section = ""
        if daily_candles is not None and len(daily_candles) >= 3:
            daily_detail = []
            last_days = daily_candles.tail(7)
            for idx, row in last_days.iterrows():
                o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
                direction = "BULL" if c > o else "BEAR"
                change_pct = ((c - o) / o) * 100
                date_str = idx.strftime('%m-%d') if hasattr(idx, 'strftime') else str(idx)[:10]
                daily_detail.append(f"  {date_str}: {direction} {change_pct:+.2f}% O={o:.2f} C={c:.2f} H={h:.2f} L={l:.2f}")

            # Calculate multi-day trend (current close vs open N days ago)
            current_close = float(daily_candles["close"].iloc[-1])
            open_3d = float(daily_candles["open"].iloc[-3]) if len(daily_candles) >= 3 else float(daily_candles["open"].iloc[0])
            change_3d = ((current_close - open_3d) / open_3d) * 100

            open_7d = float(daily_candles["open"].iloc[-7]) if len(daily_candles) >= 7 else float(daily_candles["open"].iloc[0])
            change_7d = ((current_close - open_7d) / open_7d) * 100

            # Daily EMA alignment if available
            daily_ema_str = ""
            if "ema_fast" in daily_candles.columns:
                d_ef = float(daily_candles["ema_fast"].iloc[-1])
                d_em = float(daily_candles["ema_mid"].iloc[-1])
                d_es = float(daily_candles["ema_slow"].iloc[-1])
                if d_ef > d_em > d_es:
                    daily_ema_str = "BULLISH (fast > mid > slow)"
                elif d_ef < d_em < d_es:
                    daily_ema_str = "BEARISH (fast < mid < slow)"
                else:
                    daily_ema_str = f"MIXED (fast={d_ef:.0f} mid={d_em:.0f} slow={d_es:.0f})"

            # Include today's intraday change (daily candle not closed yet)
            today_open = float(daily_candles["open"].iloc[-1])
            today_current = price_now if price_now > 0 else float(daily_candles["close"].iloc[-1])
            today_change = ((today_current - today_open) / today_open) * 100

            daily_section = f"""
DAILY TIMEFRAME (MACRO TREND - THIS IS THE MOST IMPORTANT DATA):
  TODAY (in progress): {today_change:+.2f}% (open={today_open:.2f}, current={today_current:.2f})
  3-day change: {change_3d:+.2f}%
  7-day change: {change_7d:+.2f}%
  Daily EMA alignment: {daily_ema_str}
  Last 7 daily candles:
{chr(10).join(daily_detail)}
  WARNING: If 3-day change is negative (e.g. -5% or worse), the macro trend is BEARISH.
  In a bearish macro, bias MUST be SHORT unless there are extreme oversold signals (RSI<25).
"""

        # Indicators from recent candles
        indicators = {}
        for col in ["rsi", "adx", "macd", "ema_fast", "ema_mid", "ema_slow", "bb_pctb", "bb_width",
                     "atr", "atr_pct", "stoch_rsi_k", "stoch_rsi_d", "vwap"]:
            if col in recent_candles.columns:
                val = recent_candles[col].iloc[-1]
                if pd.notna(val):
                    indicators[col] = round(float(val), 4)

        # EMA alignment (15m)
        ema_f = indicators.get("ema_fast", 0)
        ema_m = indicators.get("ema_mid", 0)
        ema_s = indicators.get("ema_slow", 0)
        if ema_f > ema_m > ema_s:
            ema_alignment = "BULLISH (fast > mid > slow)"
        elif ema_f < ema_m < ema_s:
            ema_alignment = "BEARISH (fast < mid < slow)"
        else:
            ema_alignment = "MIXED (no clear alignment)"

        summary = f"""
=== ETHUSDT PERPETUAL FUTURES - MARKET DATA ===
Timestamp: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}

PRICE ACTION (last 24h):
  Current price: ${price_now:.2f}
  24h change: {price_change_pct:+.2f}%
  24h range: ${low_24h:.2f} - ${high_24h:.2f} ({range_pct:.2f}%)
{daily_section}
LAST 5 CANDLES (15min):
{chr(10).join(candle_detail)}

REGIME DETECTION (our system):
  Volatility: {regime.get('vol_label', '?')} (percentile: {regime.get('vol_percentile', 0):.2f})
  Trend: {regime.get('trend_label', '?')} (score: {regime.get('trend_score', 0):.2f})
  Momentum: {regime.get('momentum_label', '?')} (ADX norm: {regime.get('adx_norm', 0):.2f})
  Exhaustion: {regime.get('exhaustion_label', '?')} (direction: {regime.get('exhaustion_dir', 0.5):.2f}, 0=oversold, 1=overbought)
  EMA slope: {regime.get('ema_slope', 0):+.6f}

KEY INDICATORS (15min):
  RSI(14): {indicators.get('rsi', '?')}
  ADX: {indicators.get('adx', '?')}
  MACD: {indicators.get('macd', '?')}
  StochRSI K/D: {indicators.get('stoch_rsi_k', '?')} / {indicators.get('stoch_rsi_d', '?')}
  BB %B: {indicators.get('bb_pctb', '?')} (>1=above upper, <0=below lower)
  BB Width: {indicators.get('bb_width', '?')}
  ATR%: {indicators.get('atr_pct', '?')}
  EMA alignment (15m): {ema_alignment}
  VWAP: {indicators.get('vwap', '?')}

CURRENT STRATEGY PARAMETERS:
  SL: {current_params.get('ATR_SL_MULTIPLIER', '?')} ATR
  TP: {current_params.get('ATR_TP1_MULTIPLIER', '?')} ATR
  Leverage: {current_params.get('LEVERAGE', '?')}x
  Min signal score: {current_params.get('MIN_SIGNAL_SCORE', '?')}
  Skip hours UTC: {current_params.get('SKIP_HOURS', [])}
"""
        return summary

    def _build_system_prompt(self) -> str:
        return """You are an elite crypto quant trader. You trade ETHUSDT perpetual futures with leverage.
Your strategy runs for the NEXT 24 HOURS only. Tomorrow you get new data and can change everything.

CRITICAL THINKING PROCESS:
1. Look at the DAILY TIMEFRAME first - this is the macro trend. If daily shows -9% in 3 days, the macro trend is BEARISH. Period.
2. Look at 4H and 1H for entry timing
3. Look at 15M for precise entries
4. The DAILY trend overrides lower timeframes for bias direction
5. Find what happened historically when indicators looked like this - what worked?

MANDATORY REQUIREMENTS (your strategy MUST satisfy ALL of these):
- Minimum 3 trades per day (you MUST suggest parameters that generate at least 3 trades)
- Each trade must target minimum 1% profit (TP must be wide enough for 1%+ moves with leverage)
- Leverage >= 3x (minimum, can go higher for strong trends)
- SL <= 2.5 ATR (maximum, tighter is better for high leverage)
- Must trade ALL days (no skip days allowed)
- Can skip specific UTC hours for low-volatility periods

HOW TO ENSURE 3+ TRADES/DAY:
- Use min_signal_score between 4.0 and 6.5 (lower = more trades, not below 4.0)
- Don't skip too many hours (max 4 consecutive hours skip)
- Use ATR_TP <= 2.0 so trades close faster and new ones can open
- If market is trending strongly, lower min_signal_score to catch more moves

HOW TO ENSURE 1%+ PER TRADE:
- With 3x leverage: need 0.33% price move minimum (TP >= 0.8 ATR usually)
- With 5x leverage: need 0.20% price move (TP >= 0.5 ATR usually)
- With 10x leverage: need 0.10% price move (TP >= 0.3 ATR usually)
- Prefer higher leverage + tighter TP for faster trades when trending

DIRECTION LOGIC:
- DAILY trend is bearish (multiple red days)? -> bias SHORT, period
- DAILY trend is bullish (multiple green days)? -> bias LONG, period
- RSI > 70 + overbought? -> SHORT (reversal)
- RSI < 30 + oversold? -> LONG (reversal)
- Ranging market? -> NEUTRAL with tighter parameters

You MUST respond in EXACTLY this JSON format (no markdown, no other text):
{
  "analysis": "2-3 sentence analysis focusing on daily macro trend + what you expect next 24h",
  "bias": "LONG" or "SHORT" or "NEUTRAL",
  "bias_strength": 0.0 to 1.0,
  "aggressiveness": "CONSERVATIVE" or "MODERATE" or "AGGRESSIVE",
  "confidence": 0 to 100,
  "sl_range": [min, max],
  "tp_range": [min, max],
  "leverage_range": [min, max],
  "min_signal_score": 4.0 to 6.5,
  "skip_hours_suggestion": [],
  "key_levels": {"support": price, "resistance": price},
  "reasoning": "Why these parameters guarantee 3+ trades/day with 1%+ each based on daily trend and history"
}"""

    # ── Call DeepSeek API ───────────────────────────────────

    def _call_deepseek(self, system_prompt: str, user_message: str) -> Optional[str]:
        """Call DeepSeek V3.2 API, with HuggingFace free fallback."""
        import requests

        # Try DeepSeek direct API first
        if self.api_key and len(self.api_key) > 10:
            result = self._try_deepseek_direct(system_prompt, user_message)
            if result is not None:
                return result
            logger.warning("DeepSeek direct API failed — trying HuggingFace free tier...")

        # Fallback: HuggingFace free Inference API (DeepSeek V3 model)
        return self._try_huggingface(system_prompt, user_message)

    def _try_deepseek_direct(self, system_prompt: str, user_message: str) -> Optional[str]:
        """Try DeepSeek's own API."""
        import requests

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": DEEPSEEK_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "temperature": 0.3,
            "max_tokens": 1500,
            "response_format": {"type": "json_object"},
        }

        try:
            response = requests.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=60)
            if response.status_code == 200:
                content = response.json()["choices"][0]["message"]["content"]
                logger.info(f"DeepSeek direct: OK ({len(content)} chars)")
                return content
            else:
                logger.warning(f"DeepSeek direct: {response.status_code} — {response.text[:150]}")
                return None
        except Exception as e:
            logger.warning(f"DeepSeek direct failed: {e}")
            return None

    def _try_huggingface(self, system_prompt: str, user_message: str) -> Optional[str]:
        """Try HuggingFace free Inference API with DeepSeek V3 model."""
        import requests

        headers = {"Content-Type": "application/json"}
        if self.hf_token:
            headers["Authorization"] = f"Bearer {self.hf_token}"

        payload = {
            "model": HF_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "temperature": 0.3,
            "max_tokens": 1500,
        }

        for attempt in range(3):
            try:
                response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=120)

                if response.status_code == 200:
                    data = response.json()
                    content = data["choices"][0]["message"]["content"]
                    logger.info(f"HuggingFace DeepSeek V3: OK ({len(content)} chars)")
                    return content
                elif response.status_code == 429:
                    logger.warning(f"HF rate limited — waiting 30s (attempt {attempt + 1}/3)")
                    time.sleep(30)
                elif response.status_code == 503:
                    logger.warning(f"HF model loading — waiting 60s (attempt {attempt + 1}/3)")
                    time.sleep(60)
                else:
                    logger.error(f"HF API error {response.status_code}: {response.text[:200]}")
                    # Try next attempt
                    time.sleep(5)

            except requests.exceptions.Timeout:
                logger.warning(f"HF timeout (attempt {attempt + 1}/3)")
                time.sleep(10)
            except Exception as e:
                logger.error(f"HF call failed: {e}")
                return None

        return None

    # ── Parse AI response ───────────────────────────────────

    def _parse_response(self, raw_response: str) -> Optional[Dict]:
        """Parse and validate DeepSeek JSON response."""
        try:
            # Clean response - sometimes wrapped in markdown code blocks
            text = raw_response.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1]  # Remove first line
                if text.endswith("```"):
                    text = text[:-3]
                text = text.strip()

            data = json.loads(text)

            # Validate required fields
            required = ["bias", "sl_range", "tp_range", "leverage_range", "min_signal_score"]
            for field in required:
                if field not in data:
                    logger.error(f"Missing field in AI response: {field}")
                    return None

            # Enforce hard rules
            sl_range = data["sl_range"]
            tp_range = data["tp_range"]
            lev_range = data["leverage_range"]

            data["sl_range"] = [max(sl_range[0], 0.5), min(sl_range[1], self.MAX_SL_ATR)]
            data["tp_range"] = [max(tp_range[0], 0.3), min(tp_range[1], 5.0)]
            data["leverage_range"] = [max(lev_range[0], self.MIN_LEVERAGE), min(lev_range[1], 15)]
            data["min_signal_score"] = max(min(data["min_signal_score"], 9.0), 4.0)

            # Normalize bias
            data["bias"] = data.get("bias", "NEUTRAL").upper()
            if data["bias"] not in ("LONG", "SHORT", "NEUTRAL"):
                data["bias"] = "NEUTRAL"

            data["confidence"] = max(0, min(100, int(data.get("confidence", 50))))
            data["bias_strength"] = max(0.0, min(1.0, float(data.get("bias_strength", 0.5))))

            return data

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse AI response as JSON: {e}")
            logger.debug(f"Raw response: {raw_response[:500]}")
            return None

    # ── Main analysis function ──────────────────────────────

    def analyze_market(
        self,
        regime: Dict,
        recent_candles: pd.DataFrame,
        current_params: Dict,
        daily_candles: Optional[pd.DataFrame] = None,
    ) -> Dict:
        """
        Ask DeepSeek V3.2 to analyze the market and suggest strategy parameters.

        Returns dict with:
        - bias: LONG/SHORT/NEUTRAL
        - bias_strength: 0-1
        - aggressiveness: CONSERVATIVE/MODERATE/AGGRESSIVE
        - confidence: 0-100
        - sl_range: [min, max]
        - tp_range: [min, max]
        - leverage_range: [min, max]
        - min_signal_score: float
        - analysis: str
        - reasoning: str
        - source: "deepseek" or "fallback"
        """
        if not self.is_available:
            logger.warning("DeepSeek API key not configured - using fallback analysis")
            return self._fallback_analysis(regime)

        # Build prompt
        system_prompt = self._build_system_prompt()
        market_summary = self._build_market_summary(regime, recent_candles, current_params, daily_candles)

        user_message = f"""Analyze this market data and suggest the optimal strategy for the next 24 hours.

{market_summary}

Remember: respond ONLY with the JSON object, no other text."""

        # Call DeepSeek
        logger.info("Calling DeepSeek V3.2 for market analysis...")
        raw_response = self._call_deepseek(system_prompt, user_message)

        if raw_response is None:
            logger.warning("DeepSeek unavailable - using fallback analysis")
            return self._fallback_analysis(regime)

        # Parse response
        parsed = self._parse_response(raw_response)
        if parsed is None:
            logger.warning("Failed to parse DeepSeek response - using fallback")
            return self._fallback_analysis(regime)

        parsed["source"] = "deepseek"
        parsed["raw_response"] = raw_response

        # Save to history
        self._save_analysis(parsed, regime)

        logger.info(
            f"DeepSeek analysis: bias={parsed['bias']} (strength={parsed['bias_strength']:.1f}), "
            f"confidence={parsed['confidence']}%, "
            f"aggressiveness={parsed.get('aggressiveness', '?')}"
        )

        return parsed

    # ── Fallback (no API key) ───────────────────────────────

    def _fallback_analysis(self, regime: Dict) -> Dict:
        """Rule-based fallback when DeepSeek is unavailable."""
        exhaustion_dir = regime.get("exhaustion_dir", 0.5)
        trend_score = regime.get("trend_score", 0.5)
        vol_percentile = regime.get("vol_percentile", 0.5)
        rsi = regime.get("rsi", 50)

        # Determine bias from regime
        if exhaustion_dir > 0.75:  # Overbought
            bias = "SHORT"
            bias_strength = min((exhaustion_dir - 0.5) * 2, 1.0)
        elif exhaustion_dir < 0.25:  # Oversold
            bias = "LONG"
            bias_strength = min((0.5 - exhaustion_dir) * 2, 1.0)
        elif trend_score > 0.65:
            bias = "LONG"
            bias_strength = (trend_score - 0.5) * 2
        elif trend_score < 0.35:
            bias = "SHORT"
            bias_strength = (0.5 - trend_score) * 2
        else:
            bias = "NEUTRAL"
            bias_strength = 0.3

        # Aggressiveness from volatility
        if vol_percentile > 0.7:
            aggressiveness = "CONSERVATIVE"
            sl_range = [1.8, 2.5]
            tp_range = [1.5, 3.0]
            lev_range = [3, 5]
        elif vol_percentile < 0.3:
            aggressiveness = "AGGRESSIVE"
            sl_range = [1.0, 1.5]
            tp_range = [0.8, 2.0]
            lev_range = [5, 10]
        else:
            aggressiveness = "MODERATE"
            sl_range = [1.2, 2.0]
            tp_range = [1.0, 2.5]
            lev_range = [3, 7]

        return {
            "bias": bias,
            "bias_strength": bias_strength,
            "aggressiveness": aggressiveness,
            "confidence": 40,  # Low confidence for rule-based
            "sl_range": sl_range,
            "tp_range": tp_range,
            "leverage_range": lev_range,
            "min_signal_score": 6.0,
            "skip_hours_suggestion": [],
            "analysis": f"Fallback analysis (no AI): regime={regime.get('trend_label')}, "
                        f"exhaustion={regime.get('exhaustion_label')}, RSI={rsi:.0f}",
            "reasoning": "Rule-based fallback - DeepSeek API not available",
            "source": "fallback",
        }

    # ── Save analysis history ───────────────────────────────

    def _save_analysis(self, analysis: Dict, regime: Dict):
        """Save analysis to disk for audit trail."""
        try:
            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")
            filename = f"{timestamp}_deepseek_analysis.json"
            path = self.history_dir / filename

            save_data = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "regime": {k: v for k, v in regime.items()
                           if not isinstance(v, (np.floating, np.integer))},
                "analysis": {k: v for k, v in analysis.items() if k != "raw_response"},
            }

            # Convert numpy types
            def convert(obj):
                if isinstance(obj, (np.floating, np.float64, np.float32)):
                    return float(obj)
                elif isinstance(obj, (np.integer, np.int64, np.int32)):
                    return int(obj)
                return obj

            with open(path, "w") as f:
                json.dump(save_data, f, indent=2, default=convert)

            logger.info(f"AI analysis saved: {path}")
        except Exception as e:
            logger.error(f"Failed to save AI analysis: {e}")

    # ── Telegram formatting ─────────────────────────────────

    def format_for_telegram(self, analysis: Dict) -> str:
        """Format AI analysis for Telegram notification."""
        source = analysis.get("source", "?")
        source_label = "DeepSeek V3.2" if source == "deepseek" else "Fallback (reglas)"

        bias = analysis.get("bias", "?")
        bias_emoji = {
            "LONG": "\U0001F7E2", "SHORT": "\U0001F534", "NEUTRAL": "\u26AA"
        }.get(bias, "\u2753")

        agg = analysis.get("aggressiveness", "?")
        agg_emoji = {
            "CONSERVATIVE": "\U0001F6E1", "MODERATE": "\u2696", "AGGRESSIVE": "\u26A1"
        }.get(agg, "?")

        confidence = analysis.get("confidence", 0)
        conf_bar = "\u2588" * (confidence // 10) + "\u2591" * (10 - confidence // 10)

        sl_r = analysis.get("sl_range", [0, 0])
        tp_r = analysis.get("tp_range", [0, 0])
        lev_r = analysis.get("leverage_range", [0, 0])

        analysis_text = analysis.get("analysis", "No analysis available")
        reasoning = analysis.get("reasoning", "")

        # Key levels if available
        key_levels = analysis.get("key_levels", {})
        levels_str = ""
        if key_levels:
            support = key_levels.get("support", "?")
            resistance = key_levels.get("resistance", "?")
            levels_str = f"\n\U0001F4CD Soporte: ${support} | Resistencia: ${resistance}"

        skip_hours = analysis.get("skip_hours_suggestion", [])
        skip_str = ", ".join(f"{h}:00" for h in sorted(skip_hours)) if skip_hours else "ninguna"

        msg = (
            f"\U0001F916 <b>AI STRATEGY ADVISOR ({source_label})</b>\n"
            f"{'=' * 30}\n\n"
            f"{bias_emoji} <b>Bias: {bias}</b> (fuerza: {analysis.get('bias_strength', 0):.0%})\n"
            f"{agg_emoji} Agresividad: {agg}\n"
            f"\U0001F4CA Confianza: [{conf_bar}] {confidence}%\n"
            f"{levels_str}\n\n"
            f"\U0001F4DD <b>Analisis:</b>\n{analysis_text}\n\n"
            f"\U0001F527 <b>Rangos sugeridos para Optuna:</b>\n"
            f"   SL: {sl_r[0]:.1f} - {sl_r[1]:.1f} ATR\n"
            f"   TP: {tp_r[0]:.1f} - {tp_r[1]:.1f} ATR\n"
            f"   Leverage: {lev_r[0]}x - {lev_r[1]}x\n"
            f"   Min signal: {analysis.get('min_signal_score', '?')}\n"
            f"   Skip horas: [{skip_str}]\n\n"
            f"\U0001F4AC <b>Razonamiento:</b>\n{reasoning[:300]}"
        )

        return msg


class DualStrategyMerger:
    """
    Merges AI advisor strategy with Optuna-optimized strategy.

    Flow:
    00:00 UTC -> AI Advisor runs (DeepSeek V3.2 analysis)
    03:00 UTC -> Optuna runs (300 trials, AI-guided ranges)
    03:00+ UTC -> Merge: compare both, create final strategy

    If both agree -> high confidence, use aggressive params
    If they disagree -> use more conservative params, lower leverage
    """

    def merge_strategies(
        self,
        ai_analysis: Dict,
        optuna_params: Dict,
        optuna_metrics: Dict,
    ) -> Dict:
        """
        Compare AI and Optuna strategies, merge into final params.

        Logic:
        - If AI bias matches Optuna's best direction -> boost confidence
        - If they disagree -> reduce leverage, widen SL, increase min signal score
        - Final params are a weighted blend favoring Optuna (backtest-proven)
          but adjusted by AI confidence
        """
        final_params = dict(optuna_params)  # Start from Optuna's backtest-proven params

        ai_bias = ai_analysis.get("bias", "NEUTRAL")
        ai_confidence = ai_analysis.get("confidence", 50) / 100.0
        ai_aggressiveness = ai_analysis.get("aggressiveness", "MODERATE")
        ai_source = ai_analysis.get("source", "fallback")

        # If AI is just fallback rules, trust Optuna 100%
        if ai_source == "fallback":
            final_params["_merge_note"] = "AI unavailable - using pure Optuna"
            return final_params

        # Weight: how much to trust AI vs Optuna
        # Optuna always has base weight (backtest-proven), AI adjusts
        ai_weight = ai_confidence * 0.3  # Max 30% influence from AI

        # Blend key parameters
        optuna_sl = optuna_params.get("ATR_SL_MULTIPLIER", 2.0)
        optuna_tp = optuna_params.get("ATR_TP1_MULTIPLIER", 1.5)
        optuna_lev = optuna_params.get("LEVERAGE", 3)

        ai_sl_mid = sum(ai_analysis.get("sl_range", [1.5, 2.0])) / 2
        ai_tp_mid = sum(ai_analysis.get("tp_range", [1.0, 2.5])) / 2
        ai_lev_mid = sum(ai_analysis.get("leverage_range", [3, 7])) / 2

        # Blend parameters
        final_params["ATR_SL_MULTIPLIER"] = round(
            optuna_sl * (1 - ai_weight) + ai_sl_mid * ai_weight, 1
        )
        final_params["ATR_TP1_MULTIPLIER"] = round(
            optuna_tp * (1 - ai_weight) + ai_tp_mid * ai_weight, 1
        )
        final_params["LEVERAGE"] = max(
            3,
            round(optuna_lev * (1 - ai_weight) + ai_lev_mid * ai_weight)
        )

        # If AI says CONSERVATIVE and Optuna is aggressive -> reduce risk
        if ai_aggressiveness == "CONSERVATIVE" and optuna_lev > 7:
            final_params["LEVERAGE"] = max(3, optuna_lev - 2)
            final_params["_merge_note"] = "AI says CONSERVATIVE - reduced leverage"

        # If AI has high confidence in a direction, slightly boost min signal
        if ai_confidence > 0.7 and ai_bias != "NEUTRAL":
            current_min = optuna_params.get("MIN_SIGNAL_SCORE", 6.0)
            final_params["MIN_SIGNAL_SCORE"] = min(current_min + 0.5, 10.0)

        # Enforce hard caps
        final_params["ATR_SL_MULTIPLIER"] = min(final_params["ATR_SL_MULTIPLIER"], 2.5)
        final_params["ATR_TP1_MULTIPLIER"] = min(final_params["ATR_TP1_MULTIPLIER"], 4.0)
        final_params["LEVERAGE"] = max(final_params["LEVERAGE"], 3)
        final_params["SKIP_DAYS"] = []  # Never skip days

        # Add metadata
        final_params["_strategy_source"] = "AI+Optuna merged"
        final_params["_ai_bias"] = ai_bias
        final_params["_ai_confidence_pct"] = int(ai_confidence * 100)
        if "_merge_note" not in final_params:
            final_params["_merge_note"] = "AI y Optuna combinados"

        logger.info(
            f"Strategy merged: AI bias={ai_bias} ({ai_confidence:.0%}), "
            f"SL={final_params['ATR_SL_MULTIPLIER']}, "
            f"TP={final_params['ATR_TP1_MULTIPLIER']}, "
            f"Lev={final_params['LEVERAGE']}"
        )

        return final_params

    def apply_ai_as_primary(
        self,
        ai_analysis: Dict,
        current_params: Dict,
    ) -> Dict:
        """
        When Optuna doesn't beat baseline, apply AI strategy as primary.
        DeepSeek's analysis drives the key parameters directly.
        """
        final_params = dict(current_params)

        ai_bias = ai_analysis.get("bias", "NEUTRAL")
        ai_confidence = ai_analysis.get("confidence", 50) / 100.0

        # Use AI's suggested ranges — take the midpoint
        ai_sl_range = ai_analysis.get("sl_range", [1.5, 2.0])
        ai_tp_range = ai_analysis.get("tp_range", [1.0, 2.5])
        ai_lev_range = ai_analysis.get("leverage_range", [3, 7])
        ai_min_signal = ai_analysis.get("min_signal_score", 5.5)
        ai_skip_hours = ai_analysis.get("skip_hours_suggestion", [])

        # Apply AI ranges directly (midpoint)
        final_params["ATR_SL_MULTIPLIER"] = round(sum(ai_sl_range) / 2, 1)
        final_params["ATR_TP1_MULTIPLIER"] = round(sum(ai_tp_range) / 2, 1)
        final_params["LEVERAGE"] = max(3, round(sum(ai_lev_range) / 2))
        final_params["MIN_SIGNAL_SCORE"] = round(ai_min_signal, 1)
        final_params["SKIP_HOURS"] = ai_skip_hours

        # Enforce hard caps
        final_params["ATR_SL_MULTIPLIER"] = min(final_params["ATR_SL_MULTIPLIER"], 2.5)
        final_params["ATR_TP1_MULTIPLIER"] = min(final_params["ATR_TP1_MULTIPLIER"], 4.0)
        final_params["LEVERAGE"] = max(final_params["LEVERAGE"], 3)
        final_params["SKIP_DAYS"] = []  # Never skip days

        # If AI has high confidence, be more aggressive
        if ai_confidence > 0.7:
            final_params["LEVERAGE"] = max(final_params["LEVERAGE"], round(ai_lev_range[1]))
            final_params["MIN_SIGNAL_SCORE"] = min(ai_min_signal - 0.5, 5.0)  # Lower bar = more trades

        final_params["_ai_bias"] = ai_bias
        final_params["_ai_confidence_pct"] = int(ai_confidence * 100)
        final_params["_merge_note"] = f"AI-primary: Optuna didn't improve, applying DeepSeek {ai_bias} strategy"

        logger.info(
            f"AI as primary: bias={ai_bias} ({ai_confidence:.0%}), "
            f"SL={final_params['ATR_SL_MULTIPLIER']}, "
            f"TP={final_params['ATR_TP1_MULTIPLIER']}, "
            f"Lev={final_params['LEVERAGE']}, "
            f"MinSignal={final_params['MIN_SIGNAL_SCORE']}"
        )

        return final_params

    def format_merge_telegram(
        self,
        ai_analysis: Dict,
        optuna_params: Dict,
        final_params: Dict,
    ) -> str:
        """Format merged strategy comparison for Telegram."""
        ai_bias = ai_analysis.get("bias", "?")
        ai_conf = ai_analysis.get("confidence", 0)

        msg = (
            f"\U0001F91D <b>ESTRATEGIA FINAL (AI + Optuna)</b>\n"
            f"{'=' * 30}\n\n"
            f"\U0001F916 DeepSeek dice: {ai_bias} ({ai_conf}% confianza)\n"
            f"\U0001F9EC Optuna optimizado: SL={optuna_params.get('ATR_SL_MULTIPLIER')}, "
            f"TP={optuna_params.get('ATR_TP1_MULTIPLIER')}, "
            f"Lev={optuna_params.get('LEVERAGE')}x\n\n"
            f"\u2705 <b>Parametros finales (validos 24h):</b>\n"
            f"   SL: {final_params.get('ATR_SL_MULTIPLIER')} ATR\n"
            f"   TP: {final_params.get('ATR_TP1_MULTIPLIER')} ATR\n"
            f"   Leverage: {final_params.get('LEVERAGE')}x\n"
            f"   Min signal: {final_params.get('MIN_SIGNAL_SCORE')}\n"
            f"   Skip hours: {final_params.get('SKIP_HOURS', [])}\n\n"
            f"\U0001F4AC {final_params.get('_merge_note', 'AI y Optuna combinados')}\n"
            f"\u23F0 Proxima revision: manana 00:00 UTC"
        )
        return msg
