"""Record raw paired-file hashes for an already frozen experiment split."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import yaml
from rsbench.data import read_manifest,write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();cfg=yaml.safe_load(Path(args.config).read_text())
    if Path(args.output).exists():raise FileExistsError(args.output)
    files={}
    for split,manifest in cfg['manifests'].items():
        for row in read_manifest(manifest):
            for key in ['opt','sar','label']:
                path=Path(row[key])
                if str(path) not in files:files[str(path)]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}
        print(split,'fingerprinted',flush=True)
    write_json(args.output,{'files':files,'scope':'All paired raw TIFF files referenced by the frozen manifests'})


if __name__=='__main__':main()
