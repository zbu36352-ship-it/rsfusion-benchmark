"""Create validation from an author's TRAIN manifest at original-scene level."""
import argparse
import csv
import random
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--train-output', required=True)
    p.add_argument('--val-output', required=True)
    p.add_argument('--val-fraction', type=float, default=.2)
    p.add_argument('--seed', type=int, default=2026)
    args = p.parse_args()
    if not 0 < args.val_fraction < 1:
        p.error('val-fraction must lie in (0,1)')
    source = Path(args.input).resolve()
    with source.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows or any(not r.get('scene', '').strip() for r in rows):
        raise ValueError('Trustworthy scene IDs are required; random patch splitting forbidden')
    for r in rows:
        for key in ('opt', 'sar', 'label'):
            path = Path(r[key])
            r[key] = str(path.resolve() if path.is_absolute() else (source.parent / path).resolve())
    scenes = sorted({r['scene'] for r in rows})
    if len(scenes) < 2:
        raise ValueError('Need at least two source scenes')
    random.Random(args.seed).shuffle(scenes)
    count = min(len(scenes) - 1, max(1, round(len(scenes) * args.val_fraction)))
    val = set(scenes[:count])
    for filename, selected in [(args.train_output, [r for r in rows if r['scene'] not in val]),
                               (args.val_output, [r for r in rows if r['scene'] in val])]:
        path = Path(filename)
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(selected)
        print(path, len(selected))


if __name__ == '__main__':
    main()
