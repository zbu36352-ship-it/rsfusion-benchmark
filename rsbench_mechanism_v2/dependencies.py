"""Process-local isolated optional scan dependencies; never mutates the U venv."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
SITE=ROOT/'.mechanism_deps/site-packages'
MANIFEST=ROOT/'.mechanism_deps/dependency_manifest.json'


def activate_project_dependencies():
    if not SITE.is_dir():
        return dict(active=False,path=str(SITE),reason='isolated dependency directory absent')
    # Optional kernels must never replace the existing torch/numpy/torchvision.
    forbidden=[p.name for p in SITE.iterdir() if p.name.lower().split('-')[0] in
               {'torch','torchvision','torchaudio','numpy','timm','triton'}]
    if forbidden:
        raise RuntimeError('Isolated scan dependency directory shadows common stack: '+str(forbidden))
    records={}
    if MANIFEST.is_file():
        manifest=json.loads(MANIFEST.read_text())
        for key,source in manifest.get('sources',{}).items():
            for rel,entry in source.get('files',{}).items():
                p=ROOT/'.mechanism_deps/sources'/key/rel
                if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=entry['sha256']:
                    raise RuntimeError('Isolated kernel source identity mismatch: '+key+'/'+rel)
        for rel,digest in manifest.get('installed_files_sha256',{}).items():
            p=SITE/rel
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
                raise RuntimeError('Isolated dependency identity mismatch: '+rel)
            records[rel]=digest
    elif any(p.suffix=='.so' for p in SITE.iterdir()):
        raise RuntimeError('Isolated native kernels exist without dependency_manifest.json')
    unrecorded=[str(p.relative_to(SITE)) for p in SITE.rglob('*.so') if str(p.relative_to(SITE)) not in records]
    if unrecorded:
        raise RuntimeError('Unrecorded native scan binaries: '+str(unrecorded))
    if str(SITE) not in sys.path:
        # Append rather than override established common packages.
        sys.path.append(str(SITE))
    return dict(active=True,path=str(SITE),manifest=str(MANIFEST),verified_files=len(records))