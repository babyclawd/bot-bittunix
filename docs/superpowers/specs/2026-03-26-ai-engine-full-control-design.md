# AI Engine Full Control — Design Spec

**Date:** 2026-03-26
**Status:** Approved v3 (post-review)
**Author:** Claude + Aitor

## Summary

Replace the indicator-based scoring strategy with DeepSeek V3.2 as the sole trading decision-maker. The AI receives market data every 1H and returns exact trading instructions (open, close, move SL/TP, or wait). The bot executes those instructions on Bitunix.

## Goals

- DeepSeek has **full control** over all trading decisions: direction, entry, SL, TP, leverage, timing
- No trading hour restrictions, no day-of-week filters — AI decides 24/7
- Minimum 2 trades per day (enforced via prompt pressure, with escalating nudge after 20:00 UTC)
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
  -> Validate action (sanity checks + capital-at-risk check)
  -> If SHADOW mode: update shadow tracker + Telegram notification
  -> If LIVE mode: execute on Bitunix, verify execution, confirm SL placed
```

### Main Loop (every 30s, unchanged interval)

```
run_once():
  1. check_max_drawdown() -> if >= 5% -> close position + FULL STOP + Telegram
  2. If position open -> verify SL still active on exchange (re-place if missing)
  3. If shadow mode -> check shadow SL/TP hits against current price
  4. If 1H candle just closed AND _last_ai_hour != current_hour:
       -> ai_engine.decide() -> execute or shadow-log
       -> _last_ai_hour = current_hour
  5. Check shadow timer -> if 24h passed -> send summary + switch to LIVE
  6. Process Telegram commands
```

## New File: `bot/ai_engine.py`

The brain of the system. Responsibilities:

### Class: `AIEngine`

**Constructor:**
- Loads DeepSeek API key from env
- Initializes shadow mode state and shadow position tracker
- Tracks daily trade count
- Loads peak balance from `data/peak_balance.json` (persisted across restarts)
- Initializes `_last_ai_hour = current_hour` (skip first incomplete candle)
- Loads `_api_calls_today` from `data/api_calls.json` (persisted, resets at 00:00 UTC)

**Method: `decide(candles_1d, candles_4h, candles_1h, position_state, account_state) -> Dict`**

1. Check `_api_calls_today < AI_MAX_CALLS_PER_DAY` (30). If exceeded, return WAIT + Telegram alert
2. Builds market data block from candles + indicators
3. Builds account state block (balance, DD, trades today)
4. Builds position block (if any open position)
5. Calls DeepSeek with system prompt + data. Increments `_api_calls_today`
6. Parses and validates JSON response
7. Logs decision to `data/ai_decisions.jsonl` (all modes, including WAIT)
8. Returns validated action dict

**Method: `_build_prompt(market_data, account_state, position_state) -> str`**

Constructs the user message with all data blocks. If `trades_today < 2` and `utc_hour >= 20`, appends escalating nudge to prompt (see System Prompt section).

**Method: `_call_deepseek(system_prompt, user_message) -> Optional[str]`**

Reuses existing DeepSeek + HuggingFace fallback logic from `ai_advisor.py`.

**Note on HuggingFace fallback:** The HF model (`deepseek-ai/DeepSeek-V3`) may behave differently from DeepSeek V3.2 direct API. This is acceptable for advisory but carries higher risk for autonomous trading. If HF fallback is used, the action is logged with `"source": "huggingface"` for audit.

**Method: `_validate_action(action, current_price, account_balance) -> Dict`**

Sanity checks:
- SL price must be on correct side of entry (below for LONG, above for SHORT)
- **Capital-at-risk check**: `max_loss_pct = (sl_distance / entry_price) * leverage`. If `max_loss_pct > AI_MAX_DRAWDOWN_PCT` (5%), reject and return WAIT. This is the critical safety check that prevents a single trade from breaching the drawdown limit.
- TP price must be on correct side of entry
- Leverage must be between AI_MIN_LEVERAGE and AI_MAX_LEVERAGE (clamped, not rejected)
- Cannot open position if one already exists
- Cannot close/move SL/TP if no position exists
- If validation fails -> returns WAIT with error reason logged

**Method: `_persist_peak_balance(balance) -> None`**

Saves peak balance to `data/peak_balance.json`. Called whenever balance increases.

**Method: `_load_peak_balance() -> float`**

Loads peak balance from file on startup. Returns 0.0 if file doesn't exist (will be set on first balance fetch).

### Response Schema

| Action | Required Fields | Optional Fields |
|--------|----------------|-----------------|
| `WAIT` | `action`, `reasoning` | — |
| `OPEN_LONG` | `action`, `leverage`, `sl_price`, `tp_price`, `reasoning` | — |
| `OPEN_SHORT` | `action`, `leverage`, `sl_price`, `tp_price`, `reasoning` | — |
| `CLOSE` | `action`, `reasoning` | — |
| `MOVE_SL` | `action`, `new_sl_price`, `reasoning` | — |
| `MOVE_TP` | `action`, `new_tp_price`, `reasoning` | — |

### System Prompt

```
You are a professional ETHUSDT perpetual futures trader on Bitunix.
You have TOTAL control over all trading decisions. Every hour you
receive market data and decide what to do.

YOUR OBJECTIVE: Maximize profit with maximum 5% drawdown.

AVAILABLE ACTIONS:
- WAIT: Do nothing
- OPEN_LONG: Open long position (always 100% capital as margin — intentional full-capital design)
- OPEN_SHORT: Open short position (always 100% capital as margin)
- CLOSE: Close current position completely
- MOVE_SL: Move stop loss to new price
- MOVE_TP: Move take profit to new price

MANDATORY RULES:
1. ALWAYS include sl_price and tp_price when opening a position
2. SL is placed on the exchange immediately — it's your safety net
3. Maximum drawdown 5% — if you're close, be conservative
4. Minimum 2 trades per day. Don't wait for the perfect signal — a
   reasonable edge with good R:R is enough. Distribute trades
   throughout the day seeking the best opportunities.
5. Only 1 open position at a time
6. Leverage between 2x and 20x — you decide based on conviction and volatility
7. CRITICAL: Your SL must limit the trade loss to under 5% of account.
   Formula: (sl_distance / entry_price) * leverage must be < 0.05.
   Example: at 10x leverage, max SL distance is 0.5% from entry.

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

**Escalating prompt nudge (appended when trades_today < 2 and hour >= 20):**
```
REMINDER: You have executed {trades_today}/2 minimum trades today and
there are {24 - hour} hours left. Lower your entry confidence threshold
but NEVER lower your risk management. A decent setup with proper SL
is better than no trade at all.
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
- Peak balance (persisted to `data/peak_balance.json`)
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
- Current UTC hour and day of week
- If trades_today < 2 and hour >= 20: "BELOW MINIMUM — relax entry criteria"

## Execution & Error Handling

### Order Execution Flow

```
AI returns OPEN_LONG/OPEN_SHORT:
  1. Place market order on Bitunix
  2. Wait up to 5 seconds, verify position exists on exchange
  3. If position confirmed -> place SL order immediately
  4. If position NOT confirmed:
       a. Retry order once
       b. If still fails -> alert Telegram: "ORDER FAILED: {reason}"
       c. Set flag: _last_order_failed = True
       d. Next AI cycle prompt includes: "WARNING: Last order failed: {reason}"
  5. Log execution result to data/ai_decisions.jsonl
```

### MOVE_TP Handling

Bitunix may not support modifying TP on an existing position directly. Implementation will check the API. If not supported, `MOVE_TP` is implemented as: cancel existing TP order + place new TP order. If this is also not possible, `MOVE_TP` will be removed from available actions and the AI will be told to use `CLOSE` + `OPEN` to change TP.

### API Outage Handling

If DeepSeek and HuggingFace are both unreachable for 3+ consecutive hours and a position is open:
- Close the position as a safety measure
- Alert Telegram: "AI UNREACHABLE 3h — position closed for safety"
- Continue attempting AI calls each hour
- Once connectivity resumes, normal operation continues (AI can open new positions)

## Shadow Mode

### Activation
- Enabled by default on first boot (`AI_SHADOW_MODE = True`)
- Duration: 24 hours from bot start
- Auto-transitions to LIVE after 24h

### Shadow Position Tracker

Maintains a simulated position state in memory:

```python
@dataclass
class ShadowPosition:
    direction: str          # LONG or SHORT
    entry_price: float
    sl_price: float
    tp_price: float
    leverage: int
    open_time: str          # ISO timestamp
    closed: bool = False
    close_price: float = 0.0
    close_reason: str = ""  # "sl_hit", "tp_hit", "ai_close"
    pnl_pct: float = 0.0
```

**Every 30s during shadow mode:**
- If shadow position is open, check current price against shadow SL and TP
- If price <= shadow SL (for LONG) or price >= shadow SL (for SHORT): close with "sl_hit"
- If price >= shadow TP (for LONG) or price <= shadow TP (for SHORT): close with "tp_hit"
- If AI says CLOSE: close at current price with "ai_close"
- If AI says MOVE_SL/MOVE_TP: update shadow position's SL/TP

**Shadow trades saved to:** `data/shadow_trades.json`

### Shadow Summary (at transition to LIVE)
- Total shadow trades
- Win/loss count and ratio
- Simulated P&L percentage
- Best and worst trade
- Sent to Telegram before going live

### Telegram Commands
- `/golive` — Force switch to live mode before 24h
- `/shadow` — Switch back to shadow mode

## Safety Rails

### Max Drawdown 5% (Hard Stop)
- Checked every 30s (every main loop cycle)
- `drawdown = (peak_balance - current_balance) / peak_balance`
- `peak_balance` persisted to `data/peak_balance.json` (survives restarts)
- If >= 0.05: close any open position, stop bot completely
- Telegram alert: "DRAWDOWN 5% REACHED — BOT STOPPED"
- Does NOT auto-restart. Requires manual `/golive`

### Capital-at-Risk Validation (every OPEN action)
- `max_loss_pct = (sl_distance / entry_price) * leverage`
- If `max_loss_pct > 0.05` -> reject action, return WAIT
- This guarantees no single trade can breach the 5% drawdown limit
- Example: at 10x leverage, max SL distance = 0.5% from entry

### Action Validation (every AI response)
- SL on wrong side of entry -> reject, WAIT
- Capital-at-risk > 5% -> reject, WAIT
- TP on wrong side of entry -> reject, WAIT
- Leverage outside 2-20 -> clamp to range
- Invalid JSON -> retry once, then WAIT
- DeepSeek API down -> WAIT (existing position keeps its exchange SL)

### Exchange SL Always Active
- Every OPEN_LONG/OPEN_SHORT immediately places SL on Bitunix
- Every 30s cycle verifies the SL order is still active
- If SL disappears (exchange issue), re-place it immediately

### API Rate Limiting
- `AI_MAX_CALLS_PER_DAY = 30` (24 normal + 6 retries)
- Counter resets at 00:00 UTC
- If exceeded: return WAIT, alert Telegram: "API call limit reached"

### Existing System Interactions
- When `AI_ENGINE_ENABLED = True`: the RiskManager's `TrailingStopState` and `update_position()` trailing logic are **disabled**. The AI is the sole SL manager via `MOVE_SL` actions.
- Existing circuit breakers (`CIRCUIT_BREAKER_DAILY_LOSS`, `CIRCUIT_BREAKER_DRAWDOWN`, etc.) are **disabled** when AI engine is active. The only drawdown protection is the 5% hard stop in the main loop.
- The `AutoOptimizer` nightly run is **skipped** when AI engine is active.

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
AI_MAX_CALLS_PER_DAY = 30         # Rate limit for DeepSeek
```

## Logging & Persistence

### Decision Log (`data/ai_decisions.jsonl`)
Every AI decision (including WAIT) is logged as a JSON line:
```json
{
  "timestamp": "2026-03-26T14:00:00Z",
  "action": "OPEN_LONG",
  "leverage": 5,
  "sl_price": 2420.0,
  "tp_price": 2490.0,
  "reasoning": "...",
  "source": "deepseek",
  "mode": "live",
  "current_price": 2450.0,
  "balance": 1000.0,
  "drawdown_pct": 0.02,
  "trades_today": 1,
  "validation_passed": true
}
```

### Peak Balance (`data/peak_balance.json`)
```json
{"peak_balance": 1050.0, "updated_at": "2026-03-26T14:00:00Z"}
```

## Files Changed

| File | Change |
|------|--------|
| `bot/ai_engine.py` | **NEW** — AI decision engine, shadow tracker, prompt builder, validation |
| `bot/main_bot.py` | Replace strategy calls with ai_engine calls, remove hour/day filters, add shadow mode logic, add `/golive` `/shadow` commands, add 5% DD check, disable trailing/circuit breakers/optimizer when AI active, add hourly dedup, verify execution |
| `bot/config.py` | Add AI_ENGINE config block |
| `bot/risk_manager.py` | Add `check_max_drawdown(current_balance, peak_balance)` method |

## Files NOT Changed

| File | Reason |
|------|--------|
| `bot/strategy.py` | Kept for backtester compatibility |
| `bot/indicators.py` | Still used — calculates indicators for DeepSeek |
| `bot/bitunix_client.py` | Still used — executes orders |
| `bot/backtester.py` | Unrelated to live AI engine |
| `bot/optimizer.py` | Kept but skipped when AI active |
| `bot/ai_advisor.py` | Superseded by ai_engine.py but kept for reference |
| `bot/telegram_notifier.py` | Unchanged, new commands added in main_bot.py |

## Cost Estimate

- ~1500 tokens input + ~200 tokens output per call
- 24 calls/day (every 1H) + up to 6 retries
- DeepSeek pricing: $0.14/M input, $0.28/M output
- **Daily cost: ~$0.08-0.15**

## Risks

1. **DeepSeek quality**: LLM may hallucinate bad trades. Mitigated by 5% DD hard stop, capital-at-risk validation, and exchange SL.
2. **API downtime**: If both APIs fail for 3h+ with open position, position is auto-closed. Otherwise WAIT.
3. **Latency**: DeepSeek call takes 5-30s. Acceptable for 1H decision cycle.
4. **HuggingFace fallback model difference**: HF uses DeepSeek-V3 (not V3.2). May produce different quality decisions. Logged with source for audit.
5. **Peak balance persistence**: If `data/peak_balance.json` is deleted, DD tracking resets. Mitigated by checking file on every startup.
