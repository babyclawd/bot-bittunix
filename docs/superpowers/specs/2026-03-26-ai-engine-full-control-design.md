# AI Engine Full Control — Design Spec

**Date:** 2026-03-26
**Status:** Draft
**Author:** Claude + Aitor

## Summary

Replace the indicator-based scoring strategy with DeepSeek V3.2 as the sole trading decision-maker. The AI receives market data every 1H and returns exact trading instructions (open, close, move SL/TP, or wait). The bot executes those instructions on Bitunix.

## Goals

- DeepSeek has **full control** over all trading decisions: direction, entry, SL, TP, leverage, timing
- No trading hour restrictions, no day-of-week filters — AI decides 24/7
- Minimum 2 trades per day (enforced via prompt, not code)
- Maximum drawdown 5% of peak account balance (hard stop, enforced by code)
- Shadow mode for first 24h (logs decisions without executing), then auto-switches to live
- All notifications via Telegram

## Architecture

### Decision Flow (every 1H)

```
Hourly candle closes
  -> Fetch candles: 1D, 4H, 1H
  -> Calculate indicators on each timeframe
  -> Build prompt with full context (price, indicators, account, position)
  -> Call DeepSeek V3.2 API (fallback: HuggingFace free tier)
  -> Parse JSON response
  -> Validate action (sanity checks)
  -> If SHADOW mode: log + Telegram notification
  -> If LIVE mode: execute on Bitunix via existing client
```

### Main Loop (every 30s, unchanged interval)

```
run_once():
  1. check_max_drawdown() -> if >= 5% -> FULL STOP + Telegram alert
  2. If position open -> verify SL still active on exchange
  3. If 1H candle just closed (minute == 00 or 01):
       -> ai_engine.decide() -> execute or shadow-log
  4. Check shadow timer -> if 24h passed -> switch to LIVE
  5. Process Telegram commands
```

## New File: `bot/ai_engine.py`

The brain of the system. Responsibilities:

### Class: `AIEngine`

**Constructor:**
- Loads DeepSeek API key from env
- Initializes shadow mode state
- Tracks daily trade count
- Tracks peak balance for drawdown calculation

**Method: `decide(candles_1d, candles_4h, candles_1h, position_state, account_state) -> Dict`**

1. Builds market data block from candles + indicators
2. Builds account state block (balance, DD, trades today)
3. Builds position block (if any open position)
4. Calls DeepSeek with system prompt + data
5. Parses and validates JSON response
6. Returns validated action dict

**Method: `_build_prompt(market_data, account_state, position_state) -> str`**

Constructs the user message with all data blocks.

**Method: `_call_deepseek(system_prompt, user_message) -> Optional[str]`**

Reuses existing DeepSeek + HuggingFace fallback logic from `ai_advisor.py`.

**Method: `_validate_action(action, current_price, account_balance) -> Dict`**

Sanity checks:
- SL price must be on correct side of entry (below for LONG, above for SHORT)
- SL distance cannot exceed 5% of entry price (prevents catastrophic loss)
- TP price must be on correct side of entry
- Leverage must be between 2x and 20x
- Cannot open position if one already exists
- Cannot close/move SL/TP if no position exists
- If validation fails -> returns WAIT with error reason

**Method: `_track_shadow_trade(action, current_price) -> None`**

Saves shadow trade to `data/shadow_trades.json`.

**Method: `get_shadow_summary() -> str`**

Calculates simulated P&L from shadow trades for the summary message.

### System Prompt

```
You are a professional ETHUSDT perpetual futures trader on Bitunix.
You have TOTAL control over all trading decisions. Every hour you
receive market data and decide what to do.

YOUR OBJECTIVE: Maximize profit with maximum 5% drawdown.

AVAILABLE ACTIONS:
- WAIT: Do nothing
- OPEN_LONG: Open long position (100% capital as margin)
- OPEN_SHORT: Open short position (100% capital as margin)
- CLOSE: Close current position completely
- MOVE_SL: Move stop loss to new price
- MOVE_TP: Move take profit to new price

MANDATORY RULES:
1. ALWAYS include sl_price and tp_price when opening a position
2. SL is placed on the exchange immediately — it's your safety net
3. Maximum drawdown 5% — if you're close, be conservative
4. Minimum 2 trades per day. Don't wait for the perfect signal — a
   reasonable edge with good R:R is enough. If you have 0 trades
   late in the day, relax your entry criteria (never your SL or risk)
5. Only 1 open position at a time
6. Leverage between 2x and 20x — you decide based on conviction and volatility

HOW TO THINK:
1. Daily timeframe first: macro trend?
2. Then 4H: intermediate trend and strength (ADX)?
3. Then 1H: entry, momentum, exhaustion?
4. If you have a position: move SL to protect profit? Close because
   market changed? Let it run?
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
For MOVE_TP: include "action", "new_tp_price" and "reasoning".
```

### Data Blocks Sent to DeepSeek

**Block 1 — Price & Candles:**
- Current price
- Last 24 hourly candles (OHLCV)
- Last 6 candles of 4H
- Last daily candle + 7-day trend

**Block 2 — Technical Indicators (calculated by us):**
- EMA 8/21/50 on 4H and 1H
- RSI(14) on 1H
- MACD + histogram on 1H
- ADX on 4H
- StochRSI K/D on 1H
- Bollinger Bands %B and width on 1H
- ATR on 1H
- VWAP on 1H

**Block 3 — Account State:**
- Current balance
- Peak balance
- Current drawdown: X% of 5% max
- Today's P&L
- Last 10 trades (direction, result, duration)

**Block 4 — Open Position (if any):**
- Direction (LONG/SHORT)
- Entry price, current SL, current TP
- Leverage
- Unrealized P&L
- Hours open
- Best price since entry

**Block 5 — Daily Obligations:**
- Trades executed today: X of 2 minimum
- Current UTC hour
- Day of week

## Shadow Mode

### Activation
- Enabled by default on first boot (`AI_SHADOW_MODE = True`)
- Duration: 24 hours from bot start
- Auto-transitions to LIVE after 24h

### During Shadow
- All DeepSeek calls happen normally
- Decisions are logged to `data/shadow_trades.json`
- Each decision sent to Telegram with "SHADOW" prefix
- No orders placed on Bitunix
- Shadow trades track simulated outcomes using subsequent price data

### Shadow Summary (at transition to LIVE)
- Total shadow trades
- Win/loss count
- Simulated P&L percentage
- Sent to Telegram before going live

### Telegram Commands
- `/golive` — Force switch to live mode before 24h
- `/shadow` — Switch back to shadow mode

## Safety Rails

### Max Drawdown 5% (Hard Stop)
- Checked every 30s (every main loop cycle)
- `drawdown = (peak_balance - current_balance) / peak_balance`
- If >= 0.05: close any open position, stop bot completely
- Telegram alert: "DRAWDOWN 5% REACHED — BOT STOPPED"
- Does NOT auto-restart. Requires manual restart or `/golive`

### Action Validation (every AI response)
- SL on wrong side of entry -> reject, WAIT
- SL distance > 5% of entry -> reject, WAIT
- Leverage outside 2-20 -> clamp to range
- Invalid JSON -> retry once, then WAIT
- DeepSeek API down -> WAIT (existing position keeps its exchange SL)

### Exchange SL Always Active
- Every OPEN_LONG/OPEN_SHORT immediately places SL on Bitunix
- Every 30s cycle verifies the SL order is still active
- If SL disappears (exchange issue), re-place it immediately

## Config Changes (`bot/config.py`)

```python
# AI Engine
AI_ENGINE_ENABLED = True
AI_SHADOW_MODE = True
AI_SHADOW_DURATION_HOURS = 24
AI_MIN_TRADES_PER_DAY = 2
AI_MAX_DRAWDOWN_PCT = 0.05        # 5% hard stop
AI_MAX_LEVERAGE = 20
AI_MIN_LEVERAGE = 2
```

## Files Changed

| File | Change |
|------|--------|
| `bot/ai_engine.py` | **NEW** — AI decision engine |
| `bot/main_bot.py` | Replace strategy calls with ai_engine calls, remove hour/day filters, add shadow mode logic, add `/golive` `/shadow` commands, add 5% DD hard stop |
| `bot/config.py` | Add AI_ENGINE config block, remove TRADING_HOUR_* usage for AI mode |
| `bot/risk_manager.py` | Add `check_max_drawdown()` method |

## Files NOT Changed

| File | Reason |
|------|--------|
| `bot/strategy.py` | Kept for backtester compatibility |
| `bot/indicators.py` | Still used — calculates indicators for DeepSeek |
| `bot/bitunix_client.py` | Still used — executes orders |
| `bot/backtester.py` | Unrelated to live AI engine |
| `bot/optimizer.py` | Kept but no longer auto-runs (AI replaces Optuna for live) |
| `bot/ai_advisor.py` | Superseded by ai_engine.py but kept for reference |
| `bot/telegram_notifier.py` | Unchanged, new commands added in main_bot.py |

## Cost Estimate

- ~1500 tokens input + ~200 tokens output per call
- 24 calls/day (every 1H)
- DeepSeek pricing: $0.14/M input, $0.28/M output
- **Daily cost: ~$0.08-0.12**

## Risks

1. **DeepSeek quality**: LLM may hallucinate bad trades. Mitigated by 5% DD hard stop and exchange SL.
2. **API downtime**: If DeepSeek and HF both fail, bot does WAIT. Existing position keeps exchange SL.
3. **Latency**: DeepSeek call takes 5-30s. Acceptable for 1H decision cycle.
4. **Prompt injection via market data**: Unlikely but possible if candle data contains anomalies. Mitigated by action validation.
