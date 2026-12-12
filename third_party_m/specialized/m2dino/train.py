"""Backward-compatible training entry point.

Prefer ``python tools/train.py`` after ``pip install -e .``.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from m2dino.engine.trainer import build_parser, main  # noqa: E402


if __name__ == "__main__":
    main(build_parser().parse_args())
