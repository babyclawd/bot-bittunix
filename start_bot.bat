@echo off
title Bitunix Bot V3 - ETHUSDT
cd /d "%~dp0"
echo ========================================
echo   BITUNIX BOT V3 - EthTop1
echo   ETHUSDT Futures - 3x Leverage
echo   Margin: USDT (Linear)
echo   Skip: Mondays
echo ========================================
echo.
python -m bot.main_bot
pause
