"""Evaluate the finalized revision boundary/thin-object metrics.

BR-Acc is accumulated over all valid pixels in the GT-defined boundary band.
Trimap intersections/unions are accumulated over the complete evaluation set
for each foreground class before macro-averaging class IoUs. Road IoU is also
globally accumulated. Legacy BF1/fragmentation utilities are available only
behind ``--legacy_metrics`` and are not the finalized paper metrics.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from m2dino.evaluation.topology_metrics import (
    boundary_region_counts,
    class_intersection_union,
    fragmentation_metrics,
    semantic_boundary_f1,
    trimap_intersection_union,
)


def load_mask(path: Path):
    return np.asarray(Image.open(path), dtype=np.int64)


def main(args):
    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)
    files = sorted(path for path in pred_dir.iterdir() if path.is_file() and (gt_dir / path.name).exists())
    if not files:
        raise FileNotFoundError("No paired prediction/GT masks were found.")

    br_correct = 0
    br_total = 0
    trimap_intersections = np.zeros(args.num_classes, dtype=np.int64)
    trimap_unions = np.zeros(args.num_classes, dtype=np.int64)
    road_intersection = 0
    road_union = 0
    bf1_values, frag_values = [], []
    for pred_path in files:
        pred = load_mask(pred_path)
        gt = load_mask(gt_dir / pred_path.name)
        correct, total = boundary_region_counts(
            pred,
            gt,
            width=args.br_width,
            ignore_classes=args.ignore_classes,
        )
        br_correct += correct
        br_total += total

        intersections, unions = trimap_intersection_union(
            pred,
            gt,
            args.num_classes,
            width=args.trimap_width,
            ignore_classes=args.ignore_classes,
        )
        trimap_intersections += intersections
        trimap_unions += unions

        if args.road_class is not None:
            intersection, union = class_intersection_union(pred, gt, args.road_class)
            road_intersection += intersection
            road_union += union

        if args.legacy_metrics:
            bf1, _ = semantic_boundary_f1(
                pred, gt, args.num_classes, tolerance=args.bf1_tolerance, ignore_classes=args.ignore_classes
            )
            bf1_values.append(bf1)
            if args.road_class is not None:
                detail = fragmentation_metrics(
                    pred == args.road_class,
                    gt == args.road_class,
                    match_tolerance=args.fragment_tolerance,
                )
                frag_values.append(detail["fragmentation_rate"])

    print(f"images={len(files)}")
    br_acc = br_correct / br_total if br_total else float("nan")
    print(f"BRAcc@{args.br_width}px={br_acc:.6f}")

    class_ious = []
    ignored = set(args.ignore_classes)
    for cls in range(args.num_classes):
        if cls in ignored or trimap_unions[cls] == 0:
            continue
        class_ious.append(trimap_intersections[cls] / trimap_unions[cls])
    print(f"TrimapIoU@{args.trimap_width}px={np.mean(class_ious) if class_ious else float('nan'):.6f}")

    if args.road_class is not None:
        road_iou = road_intersection / road_union if road_union else float("nan")
        print(f"RoadIoU(class={args.road_class})={road_iou:.6f}")

    if args.legacy_metrics:
        print(f"LegacyBF1@{args.bf1_tolerance}px={np.nanmean(bf1_values):.6f}")
        if args.road_class is not None:
            print(f"LegacyFragmentationRate={np.nanmean(frag_values):.6f}")
        print(
            "NOTE: LegacyBF1/LegacyFragmentationRate are reference utilities only; "
            "they are not the finalized revised-paper metrics."
        )


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--gt_dir", required=True)
    parser.add_argument("--num_classes", type=int, required=True)
    parser.add_argument("--road_class", type=int, default=None)
    parser.add_argument("--ignore_classes", type=int, nargs="*", default=[0])
    parser.add_argument("--br_width", type=int, default=2)
    parser.add_argument("--trimap_width", type=int, default=3)
    parser.add_argument("--legacy_metrics", action="store_true")
    parser.add_argument("--bf1_tolerance", type=int, default=2)
    parser.add_argument("--fragment_tolerance", type=int, default=2)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
