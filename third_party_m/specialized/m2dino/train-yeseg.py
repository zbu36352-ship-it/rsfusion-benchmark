"""Compatibility launcher for YESeg-OPT-SAR revision experiments."""

from m2dino.engine.trainer import build_parser, main


if __name__ == "__main__":
    parser = build_parser()
    parser.set_defaults(
        dataset_type="multimodal",
        dataset_config="configs/datasets/yeseg_opt_sar.json",
        num_classes=8,
        img_size=256,
        num_epochs=100,
        save_dir="outputs/yeseg_opt_sar/full",
    )
    main(parser.parse_args())
