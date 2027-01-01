"""Entry point: ``python -m cloudrun``. It never writes bytecode, so the vendor tree stays byte-equal."""

import os
import sys


def _run() -> int:
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    from cloudrun.cli import main

    return main()


if __name__ == "__main__":
    raise SystemExit(_run())
