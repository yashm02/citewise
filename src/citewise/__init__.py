"""CiteWise: answers from your documents, with verified citations."""

__version__ = "0.1.0"


def main() -> None:
    import sys

    from citewise.cli import main as cli_main

    sys.exit(cli_main())
