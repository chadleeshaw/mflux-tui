#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["textual>=0.87", "textual-image[textual]>=0.8", "pillow"]
# ///
"""Run mflux-tui straight from a checkout: ./tui.py"""

from mflux_tui.tui import main

if __name__ == "__main__":
    main()
