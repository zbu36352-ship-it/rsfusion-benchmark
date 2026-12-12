from pathlib import Path


def test_core_package_files_exist():
    root = Path(__file__).resolve().parents[1]
    expected = [
        root / "src/m2dino/models/m2dino.py",
        root / "src/m2dino/models/adapters/hm3e.py",
        root / "src/m2dino/models/fusion/blocks.py",
        root / "src/m2dino/models/decode_heads/uper_head.py",
        root / "src/m2dino/engine/trainer.py",
        root / "src/m2dino/evaluation/metrics.py",
    ]
    assert all(path.is_file() for path in expected)
