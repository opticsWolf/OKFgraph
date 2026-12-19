"""Console-script shim delegating to the Rust CLI."""
from __future__ import annotations

import sys
from typing import Optional

from ._loader import load_native
from ._pdf import resolve_plugin

_native = load_native()


def main(argv: Optional[list[str]] = None) -> int:
    resolve_plugin()
    return int(_native.run_cli(list(sys.argv if argv is None else argv)))


if __name__ == "__main__":
    raise SystemExit(main())
