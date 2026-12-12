"""Pair existing WHU RGB, NIR and labels using the registered WHU splits."""
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import tifffile
import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "manifests/whu_rgb_nir"
REPORT = ROOT / "reports/whu_rgb_nir_preparation/data_fingerprints.json"


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing prepared artifact differs: {path}")
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def main():
    template = yaml.safe_load((ROOT / "configs/unimodal/whu_rgb_seed100_b16.yaml").read_text())
    original = Path(template["data_fingerprint_manifest"]).read_bytes()
    if hashlib.sha256(original).hexdigest() != template["data_fingerprint_sha256"]:
        raise ValueError("Original WHU fingerprint index differs")
    old_files = json.loads(original)["files"]
    files, counts, manifests, split_hashes, csv_data = {}, {}, {}, {}, {}
    pixel_count, pixel_sum, pixel_sq_sum = 0, 0, 0
    expected = {"train": 4480, "val": 1120, "test": 1400}
    seen_ids, seen_scenes = set(), {}
    for split, count in expected.items():
        source = Path(template["manifests"][split]).read_bytes()
        if hashlib.sha256(source).hexdigest() != template["split_sha256"][split]:
            raise ValueError(f"Original WHU {split} manifest differs")
        rows = list(csv.DictReader(io.StringIO(source.decode("utf-8-sig"))))
        if len(rows) != count:
            raise ValueError(f"Unexpected WHU {split} sample count")
        for row in rows:
            scene = row["scene"].strip()
            if not scene or seen_scenes.setdefault(scene, split) != split or row["id"] in seen_ids:
                raise ValueError(f"Repeated ID or scene crossing splits: {row['id']}")
            seen_ids.add(row["id"])
            rgb = Path(row["opt"])
            nir = rgb.parent.parent / "nir" / rgb.name
            row["sar"], sar = str(nir), row["sar"]
            # The paired loader calls its auxiliary column "sar"; it reads NIR here.
            for key in ("opt", "label"):
                path = row[key]
                raw = Path(path).read_bytes()
                if hashlib.sha256(raw).hexdigest() != old_files[path]["sha256"]:
                    raise ValueError(f"Original RGB/label differs: {path}")
                files[path] = old_files[path]
            raw = nir.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest == old_files[sar]["sha256"]:
                raise ValueError(f"NIR file matches the old SAR file: {nir}")
            if str(nir) in files:
                raise ValueError(f"Repeated NIR path: {nir}")
            files[str(nir)] = {"sha256": digest, "bytes": len(raw)}
            image = tifffile.imread(io.BytesIO(raw))
            if image.shape != (512, 512) or image.dtype != np.uint8:
                raise ValueError(f"Expected uint8 512x512 single-band NIR: {nir}")
            if split == "train":
                histogram = np.bincount(image.ravel(), minlength=256)
                values = np.arange(256, dtype=np.int64)
                pixel_count += image.size
                pixel_sum += int(histogram @ values)
                pixel_sq_sum += int(histogram @ (values ** 2))
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=("id", "opt", "sar", "label", "scene"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        data = buffer.getvalue().encode()
        path = MANIFESTS / f"{split}.csv"
        csv_data[path] = data
        manifests[split] = str(path)
        counts[split] = {"samples": count, "scenes": sum(s == split for s in seen_scenes.values())}
        split_hashes[split] = hashlib.sha256(data).hexdigest()
        print(f"Verified {split}: {counts[split]}", flush=True)

    mean = pixel_sum / pixel_count
    variance = pixel_sq_sum / pixel_count - mean ** 2
    if variance <= 0:
        raise ValueError("NIR train variance must be positive")
    normalization = {"scale": 255., "mean": [mean / 255], "std": [variance ** .5 / 255]}
    report = {"files": files, "counts": counts, "nir_normalization": normalization,
              "nir_normalization_split": "train", "nir_normalization_pixels": pixel_count,
              "parent_split_sha256": template["split_sha256"], "split_sha256": split_hashes}
    report_data = (json.dumps(report, indent=2) + "\n").encode()
    config = {"manifests": manifests, "split_sha256": split_hashes,
              "data_fingerprint_manifest": str(REPORT),
              "data_fingerprint_sha256": hashlib.sha256(report_data).hexdigest(),
              "normalization": {"opt": template["normalization"]["opt"], "sar": normalization}}
    for path, data in csv_data.items():
        write_once(path, data)
    write_once(REPORT, report_data)
    write_once(ROOT / "configs/whu_rgb_nir/data.yaml", yaml.safe_dump(config, sort_keys=False).encode())
    print(json.dumps({"counts": counts, "nir_normalization": normalization}, indent=2))


if __name__ == "__main__":
    main()
