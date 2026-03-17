"""
Entry point to start the live trading bot.
Usage: python run_bot.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bot.main_bot import main

if __name__ == "__main__":
    main()
