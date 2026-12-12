"""Compatibility launcher for WHU-OPT-SAR revision experiments.

Prefer ``python tools/train.py`` for new scripts. This wrapper only supplies
WHU-specific defaults while keeping all training logic in ``m2dino.engine``.
"""

from m2dino.engine.trainer import build_parser, main


if __name__ == "__main__":
    parser = build_parser()
    parser.set_defaults(
        dataset_type="multimodal",
        dataset_config="configs/datasets/whu_opt_sar.json",
        num_classes=8,
        img_size=512,
        num_epochs=100,
        save_dir="outputs/whu_opt_sar/full",
    )
    main(parser.parse_args())
