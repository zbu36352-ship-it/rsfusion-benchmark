"""Command-line evaluation entry point."""

from m2dino.engine.evaluator import build_parser, evaluate


if __name__ == "__main__":
    evaluate(build_parser().parse_args())
