"""Backward-compatible entry point; all CLI logic now lives in main.py."""
from main import main, print_attempt

if __name__ == "__main__":
    raise SystemExit(main())
