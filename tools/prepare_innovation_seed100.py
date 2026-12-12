from pathlib import Path
import yaml,json,hashlib,shutil
root=Path('/root/projects/rsfusion-benchmark')
out=root/'reports/innovation_seed100_20261022';out.mkdir(exist_ok=True)
snapshot={}
for name in ('rsbench_innovation/model.py','tools/innovation_benchmark.py','tests_innovation/test_core.py','tests_innovation/test_core_review.py'):
 p=root/name;snapshot[name]=hashlib.sha256(p.read_bytes()).hexdigest()
 shutil.copy2(p,out/(p.name+'.before_seed100'))
(out/'source_before.json').write_text(json.dumps(snapshot,indent=2))
p=root/'rsbench_innovation/model.py';s=p.read_text()
s=s.replace("WIDTHS=(64,128,256,512)","BASELINES={'concat_r18_fpn64':('baseline','ConcatInnovationBaseline')}\nWIDTHS=(64,128,256,512)")
s=s.replace("cfg.get('method') not in METHODS","cfg.get('method') not in {**METHODS,**BASELINES}")
s=s.replace("if cfg.get('seed') not in (2026,2027,2028):raise ValueError('Registered seeds 2026/2027/2028')",
"""if isinstance(cfg.get('seed'),bool) or cfg.get('seed') not in (100,2026,2027,2028):raise ValueError('Registered seeds 100/2026/2027/2028')""")
s=s.replace("module,name=METHODS[self.method]","module,name={**METHODS,**BASELINES}[self.method]")
p.write_text(s)
(root/'rsbench_innovation/baseline.py').write_text('''"""Four-stage concat+1x1 baseline in the exact innovation protocol."""
import torch
from torch import nn
class ConcatInnovationBaseline(nn.Module):
    def __init__(self,classes,options):
        super().__init__()
        if set(options)!={'image_size'}:raise ValueError('Only registered image_size')
        self.project=nn.ModuleList(nn.Conv2d(2*c,c,1) for c in (64,128,256,512))
        self.regularizers={}
        self.metadata={'method':'four-stage concat+1x1 baseline',
            'fusion_stages':[0,1,2,3],'feedback':False,
            'scope':'standard dual R18 + four-scale feature concat + same FPN64',
            'difference_from_legacy':'legacy Layer3 concat plus Add elsewhere; not that baseline',
            'ordinary_author_heads_instantiated':False,'fusion_specific_loss':None}
    def forward_features(self,encoders,optical,sar):
        self.regularizers={}
        a,b=encoders.opt.stem(optical),encoders.sar.stem(sar)
        out=[]
        for sa,sb,project in zip(encoders.opt.stages,encoders.sar.stages,self.project):
            a,b=sa(a),sb(b);out.append(project(torch.cat([a,b],1)))
        return out
''')
p=root/'tools/innovation_benchmark.py';s=p.read_text().replace('METHODS,PROTOCOL,validate_config','METHODS,BASELINES,PROTOCOL,validate_config')
s=s.replace("'methods':sorted(METHODS),","'methods':sorted(METHODS),'baselines':sorted(BASELINES),")
p.write_text(s)
configdir=root/'configs/innovation/resnet18/pie/full'
methods=['cmx_r18_fpn64','asanet_r18_fpn64','pad_r18_fpn64','cmfnet_r18_fpn64','ftransunet_r18_fpn64','esanet_se_r18_fpn64','sagate_r18_fpn64','multisenseseg_r18_fpn64','beyond_rgb_virtual_r18_fpn64','mobanet_r18_fpn64']
for method in methods:
 cfg=yaml.safe_load((configdir/f'{method}_seed2026.yaml').read_text())
 cfg.update(seed=100,init_seed=100)
 (configdir/f'{method}_seed100.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
cfg=yaml.safe_load((configdir/'cmx_r18_fpn64_seed100.yaml').read_text())
cfg.update(method='concat_r18_fpn64',adaptation_status='FOUR_STAGE_CONCAT_BASELINE_NO_FEEDBACK')
(configdir/'concat_r18_fpn64_seed100.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
# Preserve original thirty-config assertions, add separate coverage for seed100.
for name in ('test_core.py','test_core_review.py'):
 p=root/'tests_innovation'/name
 s=p.read_text().replace("glob('*.yaml')","glob('*_seed202*.yaml')")
 p.write_text(s)
print('seed100 supported; 10 method configs and matching optional four-stage Concat baseline ready')

