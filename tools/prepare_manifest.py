import argparse
import csv
import json
import re
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description='Pair files by stem and build a manifest; never creates a random patch split')
    p.add_argument('--opt', required=True)
    p.add_argument('--sar', required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--list', required=True, help='Author split file; one sample stem/name per line')
    p.add_argument('--output', required=True)
    p.add_argument('--scene-regex', help='Explicit ORIGINAL scene extraction regex; first capture group used. Do not invent scenes from patch IDs.')
    p.add_argument('--scene-map', help='JSON sample stem -> original scene id; preferred for PIE')
    args = p.parse_args()
    indices = {}
    for key in ('opt', 'sar', 'label'):
        folder = Path(getattr(args, key)).resolve()
        index = {}
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in {'.tif', '.tiff', '.png', '.jpg', '.jpeg'}:
                if f.stem in index:
                    raise ValueError(f'Duplicate stem: {f.stem}')
                index[f.stem] = str(f)
        indices[key] = index
    mapping = json.loads(Path(args.scene_map).read_text()) if args.scene_map else {}
    rows = []
    for line in Path(args.list).read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        if len(line.split()) != 1:
            raise ValueError('Split format must be one name per line; convert explicitly')
        stem = Path(line.strip()).stem
        scene = mapping.get(stem, '')
        if args.scene_regex:
            match = re.fullmatch(args.scene_regex, stem)
            if not match:
                raise ValueError(f'Cannot extract original scene for {stem}')
            scene = match.group(1)
        row = {'id': stem, 'scene': scene}
        for key, index in indices.items():
            if stem not in index:
                raise FileNotFoundError(f'{key} missing sample {stem}')
            row[key] = index[stem]
        rows.append(row)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'opt', 'sar', 'label', 'scene'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} paired samples -> {out}; no split changes')


if __name__ == '__main__':
    main()
