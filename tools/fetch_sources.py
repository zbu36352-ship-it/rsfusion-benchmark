"""Fetch exact author implementations; store commits, original source, hashes, licenses."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'aff': ('YimianDai/open-aff', 'master', 'aff_pytorch/aff_net/fusion.py'),
    'cmx': ('huaaaliu/RGBX_Semantic_Segmentation', 'main', 'models/net_utils.py'),
    'asanet_layers': ('whu-pzhang/ASANet', 'main', 'src/layers.py'),
    'pad': ('RanFeng2/PAD', 'main', 'src/PAD_module.py'),
}


def get(url, timeout=20):
    return subprocess.check_output(['curl', '--connect-timeout', '8',
                                    '--max-time', str(timeout), '-fsSL', '-A', 'rsfusion-benchmark', url])


def main():
    folder = ROOT / 'third_party'
    folder.mkdir(exist_ok=True)
    manifest_path = folder / 'source_manifest.json'
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        for name, record in existing.items():
            if hashlib.sha256((folder / f'{name}.py').read_bytes()).hexdigest() != record['sha256']:
                raise RuntimeError(f'Source modified: {name}; review before replacing')
        print('Pinned source snapshot already present; unchanged')
        return
    manifest = {}
    for name, (repo, branch, file) in SOURCES.items():
        try:
            commit = json.loads(get(f'https://api.github.com/repos/{repo}/commits/{branch}', 12))['sha']
        except Exception:
            commit = None
        observed_head = commit
        source_path = folder / f'{name}.py'
        if source_path.exists():
            # Previously downloaded branch file is a reproducible byte snapshot,
            # but not proof that its bytes match the newly observed HEAD commit.
            data = source_path.read_bytes()
            commit = None
            url = f'https://raw.githubusercontent.com/{repo}/{branch}/{file}'
        else:
            url = f'https://raw.githubusercontent.com/{repo}/{commit or branch}/{file}'
            data = get(url)
        (folder / f'{name}.py').write_bytes(data)
        license_status = 'NOT_FOUND_OR_UNVERIFIED'
        for filename in ('LICENSE', 'LICENSE.md', 'LICENSE.txt'):
            try:
                text = get(f'https://raw.githubusercontent.com/{repo}/{commit or branch}/{filename}', 5)
                (folder / (name + '_LICENSE.txt')).write_bytes(text)
                license_status = 'FILE_SAVED_REVIEW_TERMS'
                break
            except Exception:
                continue
        manifest[name] = {'repo': repo, 'commit': commit, 'path': file, 'url': url,
                          'observed_head_commit_not_verified_against_snapshot': observed_head if not commit else None,
                          'snapshot_status': 'COMMIT_AND_SHA256' if commit else 'SHA256_SNAPSHOT_COMMIT_UNAVAILABLE',
                          'sha256': hashlib.sha256(data).hexdigest(), 'license': license_status}
        print(name, commit, flush=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
