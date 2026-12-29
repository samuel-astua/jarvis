"""Command line for the agent."""

import argparse
from collections.abc import Sequence
from importlib.metadata import version


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent", description="Talk to the agent.")
    parser.add_argument(
        "--version", action="version", version=f"agent {version('jarvis-agentic-harness')}"
    )
    parser.parse_args(argv)
    parser.print_help()
    return 0
