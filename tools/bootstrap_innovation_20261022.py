from pathlib import Path
import json,hashlib
root=Path('/root/projects/rsfusion-benchmark')
out=root/'reports/innovation_r18_fpn64_20261022';out.mkdir(parents=True,exist_ok=True)
old_dirs=['rsbench','rsbench_m','rsbench_mechanism','rsbench_mechanism_v2','rsbench_faithful','rsbench_faithful_v2','third_party','third_party_m','third_party_decision','rsbench_decision']
files={}
for name in old_dirs:
 for p in sorted((root/name).rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts and p.suffix not in {'.pyc','.pyo'}:
   files[p.relative_to(root).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
for p in root.joinpath('tools').glob('*.py'):
 files[p.relative_to(root).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
(out/'existing_source_before.json').write_text(json.dumps(files,indent=2))
pkg=root/'rsbench_innovation';pkg.mkdir(exist_ok=True)
(root/'tests_innovation').mkdir(exist_ok=True)
(pkg/'__init__.py').write_text('from .model import InnovationModel,build\n')
# Isolated audited runtime with original sources left intact.
s=(root/'rsbench_faithful_v2/runtime.py').read_text()
s=s.replace("('rsbench_faithful_v2','rsbench_mechanism'","('rsbench_innovation','third_party_innovation','rsbench_faithful_v2','rsbench_mechanism'")
s=s.replace("v2_cli=ROOT/'tools/faithful_v2_benchmark.py'","v2_cli=ROOT/'tools/innovation_benchmark.py'")
s=s.replace("faithful_cli=ROOT/'tools/faithful_benchmark.py'","faithful_cli=ROOT/'tools/faithful_v2_benchmark.py'")
s=s.replace("No training samples","No training samples")
s=s.replace("complete source objective","registered fusion-innovation objective")
s=s.replace("complete fusion gradients","fusion-innovation gradients")
(pkg/'runtime.py').write_text(s)
cli=(root/'tools/faithful_v2_benchmark.py').read_text().replace('rsbench_faithful_v2','rsbench_innovation').replace("'head':'paper_specific'","'head':'fpn64'")
cli=cli.replace('Paper-specific complete fusion transfers on standard dual ResNet18 with complete native supervision.','Fusion innovations only, on standard dual ResNet18 with the exact common FPN64.')
(root/'tools/innovation_benchmark.py').write_text(cli)
print('Snapshot',len(files),'existing files; new runtime/CLI written')

