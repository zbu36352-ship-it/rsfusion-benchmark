"""Same-session numerical source equivalence; never a paper-accuracy claim."""
import ast
import argparse
import hashlib
import json
import sys
from pathlib import Path
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rsbench.fusion import Fusion
from tools.audit_module_equivalence import Reference as ExistingReference

METHODS=['mean','concat','esanet_se','aff','iaff','phfnet_amf','cmx','asanet','sa_gate']


def independently_load(folder,filename,names,env=None):
    path=folder/(filename+'.pinned.py')
    namespace=dict(torch=torch,nn=nn,F=torch.nn.functional)
    namespace.update(env or {})
    tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace


class Reference(nn.Module):
    def __init__(self,name,c,folder):
        super().__init__();self.name=name
        if name=='concat':self.block=nn.Conv2d(2*c,c,1)
        elif name=='esanet_se':
            ns=independently_load(folder,'esanet_utils',['SqueezeAndExcitation'])
            cls=independently_load(folder,'esanet_fusion',['SqueezeAndExciteFusionAdd'],ns)
            self.block=cls['SqueezeAndExciteFusionAdd'](c)
        elif name=='phfnet_amf':
            ns=independently_load(folder,'phfnet_functions',['calc_mean_std','adaptive_instance_normalization'])
            cls=independently_load(folder,'phfnet',['NormInteraction'],ns)
            self.block=cls['NormInteraction'](c)
        elif name=='sa_gate':
            cls=independently_load(folder,'sagate',['FilterLayer','FSP','SAGate'])
            self.block=cls['SAGate'](c,c,reduction=16)
        elif name in {'aff','iaff','cmx','asanet'}:
            filename={'aff':'aff','iaff':'aff','cmx':'cmx','asanet':'asanet_layers'}[name]
            original=ExistingReference(name,c,folder/(filename+'.pinned.py'))
            self.block=original.block
            if hasattr(original,'rectify'):self.rectify=original.rectify
    def forward(self,a,b):
        if self.name in {'cmx','asanet'}:a,b=self.rectify(a,b)
        if self.name=='mean':z=(a+b)/2
        elif self.name=='concat':z=self.block(torch.cat((a,b),dim=1))
        elif self.name=='sa_gate':
            streams,z=self.block([a,b]);a,b=streams
        else:z=self.block(a,b)
        return a,b,z


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='reports/nine_config_setup/module_equivalence.json');args=p.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available():raise RuntimeError('CUDA verification required for current AMP protocol')
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    folder=ROOT/'reports/nine_config_setup/upstream_reference'
    manifest=json.loads((ROOT/'third_party/source_manifest.json').read_text())
    for name,r in manifest.items():
        exact=(folder/(name+'.pinned.py')).read_bytes()
        assert hashlib.sha256(exact).hexdigest()==r['sha256']
        assert exact==(ROOT/'third_party'/(name+'.py')).read_bytes()
    cases=[]
    for name in METHODS:
        for c,h,w in [(64,16,16),(128,8,8),(256,16,16),(512,4,4),(256,9,7)]:
            for train in [False,True]:
                for amp in [False,True]:
                    torch.manual_seed(2026)
                    actual=Fusion(name,c).cuda().train(train)
                    reference=Reference(name,c,folder).cuda().train(train)
                    reference.load_state_dict(actual.state_dict(),strict=True)
                    a=torch.randn(2,c,h,w,device='cuda',dtype=torch.float16 if amp else torch.float32,requires_grad=True)
                    b=torch.randn_like(a,requires_grad=True)
                    aa=a.detach().clone().requires_grad_();bb=b.detach().clone().requires_grad_()
                    with torch.autocast('cuda',enabled=amp):
                        x=actual(a,b);y=reference(aa,bb)
                        for u,v in zip(x,y):torch.testing.assert_close(u,v,atol=0,rtol=0)
                        loss=x[2].float().square().mean()+actual.aux_loss
                        ref_loss=y[2].float().square().mean()
                    loss.backward();ref_loss.backward()
                    for u,v in [(a.grad,aa.grad),(b.grad,bb.grad)]:
                        assert torch.isfinite(u).all();torch.testing.assert_close(u,v,atol=0,rtol=0)
                    unused=[]
                    expected_params=dict(reference.named_parameters())
                    assert set(dict(actual.named_parameters()))==set(expected_params)
                    for key,u in actual.named_parameters():
                        v=expected_params[key]
                        assert (u.grad is None)==(v.grad is None)
                        if u.grad is not None:
                            assert torch.isfinite(u.grad).all(),key
                            torch.testing.assert_close(u.grad,v.grad,atol=0,rtol=0)
                        else:unused.append(key)
                    assert all(name=='iaff' and '.global_att2.' in k for k in unused)
                    for key,u in actual.state_dict().items():torch.testing.assert_close(u,reference.state_dict()[key],atol=0,rtol=0)
                    cases.append(dict(method=name,channels=c,hw=[h,w],train=train,amp=amp,status='EXACT_MATCH',unused=unused))
                    del actual,reference,a,b,aa,bb,x,y,loss,ref_loss
        print(name,'20 source-equivalence cases passed',flush=True)
    output=ROOT/args.output;output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({'status':'PASS','scope':'Numerical forward/input+parameter gradients/BN buffers vs separately loaded pinned author AST; local self-check, not independent review or paper accuracy reproduction','case_count':len(cases),'source_sha256':{k:r['sha256'] for k,r in manifest.items()},'cases':cases},indent=2))


if __name__=='__main__':main()
