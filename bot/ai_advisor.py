"""
AI Strategy Advisor — Uses HuggingFace LLM to analyze market conditions
and suggest strategy parameters for the next 24h.

Works alongside Optuna:
1. AI analyzes current market data + indicators + regime
2. AI suggests: bias (long/short/neutral), aggressiveness, key levels
3. Those suggestions narrow Optuna's search space
4. Optuna optimizes the exact numbers within AI's guidance

Free tier: HuggingFace Inference API (no token required, rate limited)
"""
import logging
import json
import os
from typing import Dict, Optional, Tuple

logger = logging.getLogger("AIAdvisor")

# Try HuggingFace hub first, fallback to raw requests
try:
    from huggingface_hub import InferenceClient
    HAS_HF = True
except ImportError:
    HAS_HF = False

import requests


class AIStrategyAdvisor:
    """Consults an LLM to analyze market and suggest strategy direction."""

    # Models to try (requires free HF token from https://huggingface.co/settings/tokens)
    CHAT_MODELS = [
        "mistralai/Mixtral-8x7B-Instruct-v0.1",
        "meta-llama/Meta-Llama-3-8B-Instruct",
        "microsoft/Phi-3-mini-4k-instruct",
        "google/gemma-2-2b-it",
    ]

    def __init__(self):
        self.hf_token = os.getenv("HF_TOKEN", None)
        self._client = None
        if HAS_HF and self.hf_token:
            self._client = InferenceClient(token=self.hf_token)
        elif not self.hf_token:
            logger.warning(
                "HF_TOKEN not set - AI advisor disabled. "
                "Get free token: https://huggingface.co/settings/tokens "
                "and add HF_TOKEN=hf_xxx to .env"
            )

    def analyze_market(
        self,
        regime: Dict,
        recent_candles: "pd.DataFrame",
        current_params: Dict,
    ) -> Dict:
        """
        Ask AI to analyze market and suggest strategy adjustments.

        Args:
            regime: Current regime fingerprint (from optimizer)
            recent_candles: Last 96 bars (24h) of 15m candles with indicators
            current_params: Current strategy parameters

        Returns:
            Dict with AI suggestions:
            - bias: "LONG", "SHORT", or "NEUTRAL"
            - aggressiveness: "conservative", "moderate", "aggressive"
            - sl_range: (min, max) ATR multiplier
            - tp_range: (min, max) ATR multiplier
            - leverage_range: (min, max)
            - skip_hours: suggested hours to avoid
            - reasoning: text explanation
            - confidence: 0-100
        """
        try:
            prompt = self._build_prompt(regime, recent_candles, current_params)
            response = self._query_llm(prompt)

            if response:
                suggestions = self._parse_response(response)
                logger.info(
                    f"AI Advisor: bias={suggestions['bias']}, "
                    f"aggressiveness={suggestions['aggressiveness']}, "
                    f"confidence={suggestions['confidence']}%"
                )
                logger.info(f"AI Reasoning: {suggestions['reasoning'][:200]}")
                return suggestions
            else:
                logger.warning("AI Advisor: no response, using defaults")
                return self._default_suggestions()

        except Exception as e:
            logger.error(f"AI Advisor failed: {e}")
            return self._default_suggestions()

    def _build_prompt(
        self,
        regime: Dict,
        df: "pd.DataFrame",
        current_params: Dict,
    ) -> str:
        """Build a structured prompt with market data for the LLM."""
        import numpy as np

        last = df.iloc[-1]
        first = df.iloc[0]

        # Price action summary
        price_now = last["close"]
        price_24h_ago = first["close"]
        price_change_pct = (price_now - price_24h_ago) / price_24h_ago * 100
        high_24h = df["high"].max()
        low_24h = df["low"].min()
        range_pct = (high_24h - low_24h) / low_24h * 100

        # Key indicators
        rsi = last.get("rsi", 50)
        macd_hist = last.get("macd_hist", 0)
        adx = last.get("adx", 25)
        bb_pctb = last.get("bb_pctb", 0.5)
        atr = last.get("atr", 0)
        atr_pct = last.get("atr_pct", 0)

        # EMA positions
        ema_fast = last.get("ema_fast", price_now)
        ema_mid = last.get("ema_mid", price_now)
        ema_slow = last.get("ema_slow", price_now)

        # Volume
        vol_avg = df["volume"].mean()
        vol_last = df["volume"].iloc[-6:].mean()  # Last 1.5h
        vol_ratio = vol_last / vol_avg if vol_avg > 0 else 1.0

        # Trend structure
        ema_alignment = "BULLISH" if ema_fast > ema_mid > ema_slow else \
                        "BEARISH" if ema_fast < ema_mid < ema_slow else "MIXED"

        # Recent momentum (last 4h = 16 bars)
        recent_16 = df.tail(16)
        momentum_4h = (recent_16["close"].iloc[-1] - recent_16["close"].iloc[0]) / recent_16["close"].iloc[0] * 100

        # Candle pattern: consecutive bullish/bearish
        closes = df["close"].tail(12).values
        diffs = [1 if closes[i] > closes[i-1] else -1 for i in range(1, len(closes))]
        consecutive_up = 0
        consecutive_down = 0
        for d in reversed(diffs):
            if d == 1:
                consecutive_up += 1
            else:
                break
        for d in reversed(diffs):
            if d == -1:
                consecutive_down += 1
            else:
                break

        # Regime info
        vol_label = regime.get("vol_label", "MID_VOL")
        trend_label = regime.get("trend_label", "SIDEWAYS")
        exhaustion_label = regime.get("exhaustion_label", "NEUTRAL")
        momentum_label = regime.get("momentum_label", "NEUTRAL")

        # Current config summary
        current_sl = current_params.get("ATR_SL_MULTIPLIER", 2.5)
        current_tp = current_params.get("ATR_TP1_MULTIPLIER", 1.3)
        current_lev = current_params.get("LEVERAGE", 3)

        prompt = f"""You are a professional crypto trading strategist. Analyze the following ETHUSDT market data and suggest optimal strategy parameters for the NEXT 24 HOURS.

## Current Market Data (15-minute timeframe, last 24h)
- Price now: ${price_now:.2f}
- 24h change: {price_change_pct:+.2f}%
- 24h range: ${low_24h:.2f} - ${high_24h:.2f} ({range_pct:.2f}% range)
- Last 4h momentum: {momentum_4h:+.2f}%
- Consecutive bullish candles: {consecutive_up}
- Consecutive bearish candles: {consecutive_down}

## Technical Indicators
- RSI(14): {rsi:.1f} {"(OVERBOUGHT)" if rsi > 70 else "(OVERSOLD)" if rsi < 30 else "(neutral)"}
- MACD Histogram: {macd_hist:.4f} {"(bullish)" if macd_hist > 0 else "(bearish)"}
- ADX: {adx:.1f} {"(strong trend)" if adx > 25 else "(weak/no trend)"}
- Bollinger %B: {bb_pctb:.2f} {"(above upper)" if bb_pctb > 1 else "(below lower)" if bb_pctb < 0 else ""}
- ATR: ${atr:.2f} ({atr_pct:.3f}% of price)
- Volume ratio (recent vs avg): {vol_ratio:.2f}x

## EMA Structure
- EMA8: ${ema_fast:.2f}
- EMA21: ${ema_mid:.2f}
- EMA50: ${ema_slow:.2f}
- Alignment: {ema_alignment}
- Price vs EMA50: {"ABOVE" if price_now > ema_slow else "BELOW"} (distance: {abs(price_now - ema_slow):.2f})

## Market Regime
- Volatility: {vol_label}
- Trend: {trend_label}
- Momentum: {momentum_label}
- Exhaustion: {exhaustion_label}

## Current Strategy Config
- SL: {current_sl} ATR, TP: {current_tp} ATR, Leverage: {current_lev}x

## Rules (MUST follow)
- Leverage minimum: 3x
- SL maximum: 2.5 ATR
- Must trade every day (no skip days)
- Minimum 3 trades per day
- Target: 5% daily return minimum

## Your Task
Analyze this data and respond in EXACTLY this JSON format (no other text):
{{
    "bias": "LONG" or "SHORT" or "NEUTRAL",
    "aggressiveness": "conservative" or "moderate" or "aggressive",
    "sl_min": 1.0,
    "sl_max": 2.5,
    "tp_min": 0.8,
    "tp_max": 3.0,
    "leverage_min": 3,
    "leverage_max": 7,
    "skip_hours_utc": [],
    "min_signal_score_suggestion": 6.0,
    "confidence": 70,
    "reasoning": "Brief explanation of why this strategy for next 24h"
}}"""
        return prompt

    def _query_llm(self, prompt: str) -> Optional[str]:
        """Query HuggingFace Inference API using chat_completion."""
        if not self._client:
            logger.warning("No HF client available (need HF_TOKEN)")
            return None

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a professional crypto trading analyst. "
                    "You analyze technical indicators and market data. "
                    "Always respond with valid JSON only, no other text."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        for model in self.CHAT_MODELS:
            try:
                response = self._client.chat_completion(
                    messages=messages,
                    model=model,
                    max_tokens=500,
                    temperature=0.3,
                )
                if response and response.choices:
                    text = response.choices[0].message.content
                    if text:
                        logger.info(f"AI response from {model} ({len(text)} chars)")
                        return text

            except Exception as e:
                logger.warning(f"Model {model} failed: {e}")
                continue

        # Fallback: raw HTTP if chat_completion fails for all models
        if self.hf_token:
            for model in self.CHAT_MODELS:
                try:
                    url = f"https://api-inference.huggingface.co/models/{model}"
                    headers = {"Authorization": f"Bearer {self.hf_token}"}
                    payload = {
                        "inputs": prompt,
                        "parameters": {
                            "max_new_tokens": 500,
                            "temperature": 0.3,
                            "return_full_text": False,
                        },
                    }
                    resp = requests.post(url, json=payload, headers=headers, timeout=90)
                    if resp.status_code == 200:
                        data = resp.json()
                        if isinstance(data, list) and len(data) > 0:
                            text = data[0].get("generated_text", "")
                            if text:
                                logger.info(f"AI response from {model} (raw API)")
                                return text
                    else:
                        logger.warning(f"Model {model} HTTP {resp.status_code}")
                except Exception as e:
                    logger.warning(f"Model {model} raw API failed: {e}")
                    continue

        return None

    def _parse_response(self, response: str) -> Dict:
        """Parse LLM response into structured suggestions."""
        try:
            # Find JSON in response (LLM might add extra text)
            json_start = response.find("{")
            json_end = response.rfind("}") + 1

            if json_start >= 0 and json_end > json_start:
                json_str = response[json_start:json_end]
                data = json.loads(json_str)

                # Validate and sanitize
                bias = data.get("bias", "NEUTRAL").upper()
                if bias not in ("LONG", "SHORT", "NEUTRAL"):
                    bias = "NEUTRAL"

                aggressiveness = data.get("aggressiveness", "moderate").lower()
                if aggressiveness not in ("conservative", "moderate", "aggressive"):
                    aggressiveness = "moderate"

                return {
                    "bias": bias,
                    "aggressiveness": aggressiveness,
                    "sl_range": (
                        max(float(data.get("sl_min", 1.0)), 1.0),
                        min(float(data.get("sl_max", 2.5)), 2.5),
                    ),
                    "tp_range": (
                        max(float(data.get("tp_min", 0.5)), 0.5),
                        min(float(data.get("tp_max", 4.0)), 4.0),
                    ),
                    "leverage_range": (
                        max(int(data.get("leverage_min", 3)), 3),
                        min(int(data.get("leverage_max", 10)), 10),
                    ),
                    "skip_hours": data.get("skip_hours_utc", []),
                    "min_signal_score": float(data.get("min_signal_score_suggestion", 7.0)),
                    "confidence": min(max(int(data.get("confidence", 50)), 0), 100),
                    "reasoning": str(data.get("reasoning", "No reasoning provided")),
                }

        except (json.JSONDecodeError, ValueError, KeyError) as e:
            logger.warning(f"Failed to parse AI response: {e}")

        # If parsing fails, try to extract bias from text
        response_lower = response.lower()
        if "short" in response_lower and "bearish" in response_lower:
            bias = "SHORT"
        elif "long" in response_lower and "bullish" in response_lower:
            bias = "LONG"
        else:
            bias = "NEUTRAL"

        return {
            **self._default_suggestions(),
            "bias": bias,
            "reasoning": response[:300] if response else "Parse failed",
        }

    def _default_suggestions(self) -> Dict:
        """Default suggestions when AI is unavailable."""
        return {
            "bias": "NEUTRAL",
            "aggressiveness": "moderate",
            "sl_range": (1.0, 2.5),
            "tp_range": (0.5, 4.0),
            "leverage_range": (3, 10),
            "skip_hours": [],
            "min_signal_score": 7.0,
            "confidence": 0,
            "reasoning": "AI unavailable — using full parameter ranges",
        }

    def format_for_telegram(self, suggestions: Dict) -> str:
        """Format AI suggestions for Telegram notification."""
        bias_emoji = {
            "LONG": "\U0001F7E2",    # Green
            "SHORT": "\U0001F534",   # Red
            "NEUTRAL": "\u26AA",     # White
        }
        agg_emoji = {
            "conservative": "\U0001F6E1\uFE0F",  # Shield
            "moderate": "\u2696\uFE0F",           # Balance
            "aggressive": "\u26A1",               # Lightning
        }

        bias = suggestions["bias"]
        agg = suggestions["aggressiveness"]
        conf = suggestions["confidence"]
        sl_r = suggestions["sl_range"]
        tp_r = suggestions["tp_range"]
        lev_r = suggestions["leverage_range"]
        skip = suggestions.get("skip_hours", [])
        skip_str = ", ".join(f"{h}:00" for h in sorted(skip)) if skip else "ninguna"

        return (
            f"\U0001F916 <b>AI STRATEGY ADVISOR</b>\n"
            f"{'=' * 28}\n\n"
            f"{bias_emoji.get(bias, '')} Sesgo: <b>{bias}</b>\n"
            f"{agg_emoji.get(agg, '')} Agresividad: <b>{agg}</b>\n"
            f"\U0001F3AF Confianza: {conf}%\n\n"
            f"\U0001F4CA <b>Rangos sugeridos:</b>\n"
            f"   SL: {sl_r[0]:.1f} - {sl_r[1]:.1f} ATR\n"
            f"   TP: {tp_r[0]:.1f} - {tp_r[1]:.1f} ATR\n"
            f"   Leverage: {lev_r[0]}x - {lev_r[1]}x\n"
            f"   Skip hours: {skip_str}\n\n"
            f"\U0001F4AC <b>Razonamiento:</b>\n"
            f"   {suggestions['reasoning'][:300]}\n"
        )
