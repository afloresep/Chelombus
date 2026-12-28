"""Compatibility entry point for the installed cluster-ecfp4 command."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from chelombus._atlas.cli import main

    main(["cluster-ecfp4", *sys.argv[1:]])
