import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,json,torch,yaml
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rsbench_innovation import runtime as rt
from rsbench_innovation.model import build
from rsbench_innovation.flops import measure,require_complete
root=Path(__file__).resolve().parents[1]
r=root/'runs/innovation_whu_after_mcanet_remaining4_seed100_b16_serial_20261026_133454_68016'
cfg=yaml.safe_load((r/'locked_configs/mfnet_r18_fpn64_seed100.yaml').read_text())
torch.set_num_threads(2)
s=torch.load(r/'full/mfnet_r18_fpn64/last.pt',map_location='cpu',weights_only=False)
print('completed_epochs',s['epoch_completed']+1,flush=True)
best=torch.load(r/'full/mfnet_r18_fpn64/best.pt',map_location='cpu',weights_only=False)
model=build(cfg).cuda();model.load_state_dict(best['model'],strict=True)
torch.use_deterministic_algorithms(True)
for i in range(3):
    result=measure(cfg,torch.device('cuda'),model)
    require_complete(result)
    print('STRICT_DETERMINISTIC_MEASUREMENT_PASS',i+1,result['GFLOPs_fusion'],result['unsupported_count'],flush=True)
