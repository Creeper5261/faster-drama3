"""Local tools for a single-file Drama-3 GGUF."""

import argparse
from http.client import HTTPException

from . import _batch, _tools, models


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fd3", description=__doc__)
    commands = parser.add_subparsers(required=True)
    models.configure(commands)
    _tools.configure(commands)
    _batch.configure(commands)
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted\n")
    except (OSError, RuntimeError, ValueError, HTTPException) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
