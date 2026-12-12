import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from rsbench.data import audit_splits, PairedDataset, write_json, verify_fingerprints


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    result = audit_splits(cfg['manifests'], cfg.get('strict_scene', True))
    result['all_raw_file_sha256']=verify_fingerprints(cfg)
    for split, path in cfg['manifests'].items():
        dataset = PairedDataset(path, cfg)
        for i in range(len(dataset)):
            dataset[i]
    result['all_samples_shape_channels_labels_finite'] = 'PASS'
    result['scope_limit'] = 'Does not establish true geospatial independence without trustworthy scene metadata; no near-duplicate detection'
    write_json(args.output, result)
    print(result)


if __name__ == '__main__':
    main()
