import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rsbench_m.specialized import preflight
out={}
for method in ['mcf_mamba','msfmamba','m3amba','m2_dino','mobanet','mfnet']:
 c=json.loads(Path('configs/m_native',method+'_graph.yaml').read_text());out[method]=preflight(method,c['model'])
Path('reports/m_specialized_preflight.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v['blockers'] for k,v in out.items()},indent=2))
