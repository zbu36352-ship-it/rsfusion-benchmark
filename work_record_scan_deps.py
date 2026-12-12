from pathlib import Path
import shutil,json,hashlib
root=Path('/root/projects/rsfusion-benchmark');deps=root/'.mechanism_deps';site=deps/'site-packages'
shutil.copytree(root/'third_party_m/pyramid/dependencies/einops',site/'einops',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
def write():
    records={str(p.relative_to(site)):hashlib.sha256(p.read_bytes()).hexdigest() for p in site.rglob('*') if p.is_file() and p.suffix in ('.py','.so')}
    sources={p.parent.name:json.loads(p.read_text()) for p in (deps/'sources').glob('*/source_identity.json')}
    specialization=json.loads((deps/'build_mamba_fp32/build_specialization.json').read_text()) if (deps/'build_mamba_fp32/build_specialization.json').is_file() else None
    manifest=dict(mamba_build_specialization=specialization,scope='project-local optional scan dependency binaries',torch='2.8.0+cu128',python='3.12',cxx11abi=True,compiler='NVCC12.0',compile_arch='sm90 + compute90 PTX (driver JIT on SM120)',MAX_JOBS=1,installed_files_sha256=records,sources=sources,einops='0.8.1 existing project vendored package',old_venv_modified=False)
    (deps/'dependency_manifest.json').write_text(json.dumps(manifest,indent=2))
write()
print('MANIFEST_READY')