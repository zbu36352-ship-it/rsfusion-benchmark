"""Command-line training entry point for an editable M2-DINO installation."""

from m2dino.engine.trainer import main


if __name__ == "__main__":
    from m2dino.engine.trainer import build_parser

    main(build_parser().parse_args())
