"""
Backtest Runner Script.

Downloads 3 months of 15-minute ETHUSDT data from Bitunix,
runs the hybrid multi-timeframe strategy, and generates a detailed report
with equity curve visualization.
"""
import sys
import time
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bot.config import (
    SYMBOL, INTERVAL_MAP, BACKTEST_INITIAL_CAPITAL,
    BACKTEST_DAYS, BACKTEST_COMMISSION, BACKTEST_SLIPPAGE, LEVERAGE,
)
from bot.bitunix_client import BitunixClient
from bot.backtester import Backtester, format_backtest_report
from bot.data_generator import generate_eth_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("Backtest")


def download_historical_data(
    client: BitunixClient,
    symbol: str = SYMBOL,
    days: int = BACKTEST_DAYS,
) -> pd.DataFrame:
    """
    Download historical 15-minute klines in batches.
    3 months of 15m = ~8,640 candles.
    """
    interval = INTERVAL_MAP["15m"]
    end_time = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_time = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)

    all_candles = []
    current_end = end_time
    batch_ms = 200 * 15 * 60 * 1000

    logger.info(f"Downloading {days} days of 15m data for {symbol}...")

    while current_end > start_time:
        batch_start = max(current_end - batch_ms, start_time)
        try:
            raw = client.get_klines(
                symbol=symbol, interval=interval,
                start_time=batch_start, end_time=current_end,
            )
            if not raw:
                logger.warning(f"Empty batch at {current_end}, stepping back")
                current_end = batch_start - 1
                continue

            for k in raw:
                if isinstance(k, dict):
                    all_candles.append({
                        "timestamp": int(k.get("t", k.get("time", 0))),
                        "open": float(k.get("o", k.get("open", 0))),
                        "high": float(k.get("h", k.get("high", 0))),
                        "low": float(k.get("l", k.get("low", 0))),
                        "close": float(k.get("c", k.get("close", 0))),
                        "volume": float(k.get("b", k.get("volume", k.get("q", 0)))),
                    })
                elif isinstance(k, (list, tuple)) and len(k) >= 6:
                    all_candles.append({
                        "timestamp": int(k[0]),
                        "open": float(k[1]),
                        "high": float(k[2]),
                        "low": float(k[3]),
                        "close": float(k[4]),
                        "volume": float(k[5]),
                    })

            logger.info(f"  Batch: {len(raw)} candles (total: {len(all_candles)})")
            current_end = batch_start - 1
            time.sleep(0.3)

        except Exception as e:
            logger.error(f"Batch download error: {e}")
            current_end = batch_start - 1
            time.sleep(1)

    if not all_candles:
        raise ValueError("No historical data downloaded!")

    df = pd.DataFrame(all_candles)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="last")]

    start_dt = datetime.now(timezone.utc) - timedelta(days=days)
    df = df[df.index >= pd.Timestamp(start_dt, tz="UTC").tz_localize(None)]

    logger.info(f"Total candles: {len(df)} ({df.index[0]} to {df.index[-1]})")
    return df


def generate_equity_chart(result, output_path: str):
    """Generate equity curve chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    equity = result.equity_curve
    if len(equity) == 0:
        return

    fig, axes = plt.subplots(3, 1, figsize=(14, 10),
                              gridspec_kw={"height_ratios": [3, 1, 1]})
    fig.suptitle("Backtest Results — Hybrid MTF Strategy (ETHUSDT)",
                 fontsize=14, fontweight="bold")

    # Equity Curve
    ax1 = axes[0]
    ax1.plot(equity.values, color="#2196F3", linewidth=1.2, label="Equity")
    ax1.axhline(y=result.initial_capital, color="gray",
                linestyle="--", alpha=0.5, label="Initial Capital")
    ax1.fill_between(range(len(equity)), result.initial_capital, equity.values,
                     where=equity.values >= result.initial_capital,
                     alpha=0.15, color="green")
    ax1.fill_between(range(len(equity)), result.initial_capital, equity.values,
                     where=equity.values < result.initial_capital,
                     alpha=0.15, color="red")
    ax1.set_ylabel("Equity (USDT)")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # Drawdown
    ax2 = axes[1]
    peak = equity.cummax()
    drawdown = (equity - peak) / peak * 100
    ax2.fill_between(range(len(drawdown)), 0, drawdown.values,
                     color="red", alpha=0.4)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(True, alpha=0.3)

    # Trade P&L
    ax3 = axes[2]
    if result.trades:
        pnls = [t.pnl for t in result.trades]
        colors = ["green" if p > 0 else "red" for p in pnls]
        ax3.bar(range(len(pnls)), pnls, color=colors, alpha=0.7)
        ax3.set_ylabel("Trade P&L (USDT)")
        ax3.set_xlabel("Trade #")
        ax3.axhline(y=0, color="gray", linewidth=0.5)
        ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Chart saved to {output_path}")


def run_backtest():
    """Main backtest execution."""
    logger.info("=" * 60)
    logger.info("  STARTING BACKTEST")
    logger.info(f"  Symbol: {SYMBOL}")
    logger.info(f"  Period: {BACKTEST_DAYS} days")
    logger.info(f"  Capital: ${BACKTEST_INITIAL_CAPITAL}")
    logger.info(f"  Commission: {BACKTEST_COMMISSION * 100:.3f}%")
    logger.info(f"  Slippage: {BACKTEST_SLIPPAGE * 100:.3f}%")
    logger.info(f"  Leverage: {LEVERAGE}x")
    logger.info("=" * 60)

    # Download data (with fallback to synthetic data)
    df = None
    try:
        client = BitunixClient()
        try:
            # Quick connectivity test first
            test_params = {"symbol": SYMBOL, "klineType": "15"}
            client._session.get(
                f"{client.base_url}/api/v1/futures/market/kline",
                params=test_params, timeout=5
            )
            df = download_historical_data(client)
        except Exception as e:
            logger.warning(f"API unreachable: {e}")
            raise
        finally:
            client.close()
    except Exception as e:
        logger.info("Falling back to synthetic ETH data for backtest...")
        df = generate_eth_data(days=BACKTEST_DAYS, seed=42)
        logger.info(f"Generated {len(df)} synthetic candles")

    # Save raw data
    data_dir = Path(__file__).resolve().parent / "data"
    data_dir.mkdir(exist_ok=True)
    csv_path = data_dir / f"{SYMBOL}_15m_{BACKTEST_DAYS}d.csv"
    df.to_csv(csv_path)
    logger.info(f"Data saved to {csv_path}")

    # Run backtest
    backtester = Backtester(
        initial_capital=BACKTEST_INITIAL_CAPITAL,
        commission=BACKTEST_COMMISSION,
        slippage=BACKTEST_SLIPPAGE,
        leverage=LEVERAGE,
    )
    result = backtester.run(df)

    # Print report
    report = format_backtest_report(result)
    print("\n" + report)

    # Save report
    report_path = data_dir / "backtest_report.txt"
    with open(report_path, "w") as f:
        f.write(report)

    # Generate chart
    chart_path = data_dir / "backtest_chart.png"
    try:
        generate_equity_chart(result, str(chart_path))
    except Exception as e:
        logger.warning(f"Chart generation failed: {e}")

    # Trade log
    if result.trades:
        trade_records = []
        for t in result.trades:
            trade_records.append({
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "side": t.side,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "qty": t.quantity,
                "pnl": t.pnl,
                "pnl_pct": t.pnl_pct,
                "exit_reason": t.exit_reason,
                "score": t.score,
            })
        trades_df = pd.DataFrame(trade_records)
        trades_path = data_dir / "backtest_trades.csv"
        trades_df.to_csv(trades_path, index=False)
        logger.info(f"Trade log saved to {trades_path}")

    return result


if __name__ == "__main__":
    result = run_backtest()
