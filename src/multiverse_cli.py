"""Top-level CLI launcher module for Multiverse of Madness."""

import sys
from multiverse_of_madness.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
