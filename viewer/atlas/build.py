"""Compatibility entry point. New code uses chelombus.NestedTMAP."""

from chelombus._atlas.cli import build, main

__all__ = ["build", "main"]

if __name__ == "__main__":
    main()
