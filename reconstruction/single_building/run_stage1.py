"""Compatibility entry point for the previous Stage 1 command."""

import sys
from pathlib import Path

if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from reconstruction.__main__ import main

    raise SystemExit(main(["single_building", *sys.argv[1:]]))
