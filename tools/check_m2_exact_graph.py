import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,json,time
from rsbench_m.specialized import build,load_exact_component
from pathlib import Path
torch.set_num_threads(2);torch.manual_seed(2026)
start=time.time();m=build('m2_dino',{'graph_only':True,'native_kwargs':{'num_classes':7}}).eval()
x=torch.randn(1,3,64,64);a=torch.randn(1,1,64,64)
y=m(x,a);loss=load_exact_component('m2_dino','M2DINOSegmentationLoss')()(y,torch.randint(7,(1,64,64)));loss.backward()
result={'method':'m2_dino','scope':'FULL upstream graph, random initialization, eval-mode forward + exact loss backward; structural only','input_shapes':[list(x.shape),list(a.shape)],'output_shape':list(y.shape),'finite':bool(torch.isfinite(y).all()),'loss':float(loss.detach()),'total_parameters':sum(p.numel() for p in m.parameters()),'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'seconds':time.time()-start,'frozen_patch_embed_grad':m.backbone.patch_embed.proj.weight.grad is None,'adapter_grad':sum(p.grad is not None for n,p in m.named_parameters() if 'hm3e_adapters' in n)}
Path('reports/m2_dino_exact_graphcheck.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
