"""Local tools for a single-file Drama-3 GGUF."""

import argparse
from http.client import HTTPException

from . import _batch, _tools, models


def diagnose(args):
    import json
    import platform
    from . import _native
    errors = {}
    result = dict(platform=platform.system(), arch=platform.machine(), python=platform.python_version())
    for name in ("fd3-inspect", "fd3-convert", "faster-drama3"):
        try:
            result[name] = models._tool(name)
        except OSError as exc:
            errors[name] = str(exc)
    try:
        result["abi"] = _native.load().fd3_version()
    except (AttributeError, OSError, RuntimeError) as exc:
        errors["abi"] = str(exc)
    result.update(ok=not errors, errors=errors)
    if args.json:
        print(json.dumps(result))
    else:
        for key, value in result.items():
            if key != "errors":
                print(key, value)
        for key, message in errors.items():
            print(key, message)
    return int(bool(errors))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fd3", description=__doc__)
    commands = parser.add_subparsers(required=True)
    doctor = commands.add_parser("doctor", help="Check the native ABI and tools offline")
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(handler=diagnose)
    models.configure(commands)
    _tools.configure(commands)
    _batch.configure(commands)
    args, remaining = parser.parse_known_args(argv)
    if args.handler is models.generate:
        args.options = remaining
    elif remaining:
        parser.error("unrecognized arguments: " + " ".join(remaining))
    try:
        return args.handler(args)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted\n")
    except (OSError, RuntimeError, ValueError, HTTPException) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
