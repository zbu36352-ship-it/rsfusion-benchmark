import sys,json,hashlib,math
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
sys.path.insert(0,'/root/projects/rsfusion-benchmark/tools')
from gflops_extended_20261020 import ExpandedCounter
root=Path('/root/projects/rsfusion-benchmark')
report=root/'reports/gflops_complete_20261020'
checks=[]
def check(name,fn,expected):
 c=ExpandedCounter()
 with torch.inference_mode(),c:fn()
 assert not c.unknown,(name,c.unknown)
 assert abs(c.total-expected)<1e-5,(name,c.total,expected,c.ops)
 checks.append(dict(name=name,FLOPs=c.total,expected=expected))
x=torch.randn(1,3,8,8,device='cuda');weight=torch.randn(5,3,3,3,device='cuda');bias=torch.randn(5,device='cuda')
check('conv+bias',lambda:F.conv2d(x,weight,bias),2*1*5*6*6*3*9+1*5*6*6)
with torch.inference_mode(),FlopCounterMode(display=False) as builtin:F.conv2d(x,weight,None)
check('conv agrees independent PyTorch counter',lambda:F.conv2d(x,weight,None),builtin.get_total_flops())
a=torch.randn(2,3,4,device='cuda');b=torch.randn(2,4,7,device='cuda')
check('bmm',lambda:torch.bmm(a,b),2*2*3*7*4)
lw=torch.randn(7,4,device='cuda');lb=torch.randn(7,device='cuda')
check('linear+bias',lambda:F.linear(a,lw,lb),2*2*3*7*4+2*3*7)
check('stable softmax',lambda:torch.softmax(a,-1),4*a.numel()-6)
check('bilinear',lambda:F.interpolate(x,size=(16,16),mode='bilinear',align_corners=False),7*3*16*16)
check('adaptive max comparisons excluded',lambda:F.adaptive_max_pool2d(x,(1,1)),0)
check('layer normalization affine',lambda:F.layer_norm(a,(4,),torch.ones(4,device='cuda'),torch.zeros(4,device='cuda')),8*a.numel()+2*6)
z=torch.randn(1,3,8,8,device='cuda')
check('real FFT ortho estimate',lambda:torch.fft.rfft2(z,norm='ortho'),2.5*3*64*math.log2(64)+2*3*8*5)
jobs=json.loads((report/'jobs.json').read_text())
results=[json.loads((report/f'{j["host"]}_{j["method"]}.json').read_text()) for j in jobs]
assert len(results)==23
codehash=hashlib.sha256((root/'tools/gflops_extended_20261020.py').read_bytes()).hexdigest()
for r in results:
 assert not r['unhandled'],r['job']['display']
 assert r['counter_source_sha256']==codehash
 assert r['GPU_forward'] and r['FP32'] and r['batch']==1 and r['input_hw']==[256,256]
 assert r['GFLOPs_expanded_per_image']>0
baseline=json.loads(Path('/mnt/e/ChatGPT/2026-10-17/new-chat/work/decision_existing_source_before.json').read_text())
changed=[name for name,sha in baseline.items() if not (root/name).exists() or hashlib.sha256((root/name).read_bytes()).hexdigest()!=sha]
assert not changed,changed
audit=dict(unit_checks=checks,models_checked=len(results),all_observed_ops_classified=True,unhandled_count=0,
 fft_estimate_models=[r['job']['host']+':'+r['job']['method'] for r in results if r['FFT_estimated_GFLOPs']],
 untrained_architecture_models=[r['job']['host']+':'+r['job']['method'] for r in results if r['checkpoint_status']!='TRAINED_WEIGHTS'],
 original_source_files_unchanged=len(baseline),counter_source_sha256=codehash)
(report/'validation.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
Path('/mnt/e/ChatGPT/2026-10-17/new-chat/work/gflops_results.json').write_text(json.dumps(dict(results=results,validation=audit),ensure_ascii=False,indent=2))
print(json.dumps(audit,ensure_ascii=False,indent=2))
