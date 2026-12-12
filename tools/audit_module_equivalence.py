"""Compare adapters against independently loaded commit-pinned author classes.

This establishes local equivalence for tested module configurations, not paper
architecture or accuracy reproduction. Never calls the audit wrapper prohibited
for in-session self-audits by ARS; this is a disclosed same-session code check.
"""
import argparse
import ast
import importlib.util
import hashlib
import sys
from pathlib import Path
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rsbench.fusion import Fusion
from rsbench.data import write_json


def source(path,name):
    if name=='asanet':
        tree=ast.parse(path.read_text())
        nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in {'SFM','CFM','MLP'}]
        from mmcv.cnn import ConvModule
        from mmcv.cnn.bricks.transformer import build_dropout
        namespace=dict(torch=torch,nn=nn,F=torch.nn.functional,ConvModule=ConvModule,build_dropout=build_dropout)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
        return type('IndependentSource',(),namespace)
    spec=importlib.util.spec_from_file_location('audit_reference_'+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class Reference(nn.Module):
    def __init__(self,name,c,pinned):
        super().__init__();self.name=name
        s=source(pinned,name)
        if name in {'aff','iaff'}:self.block=(s.AFF if name=='aff' else s.iAFF)(channels=c)
        elif name=='cmx':
            self.rectify=s.FeatureRectifyModule(c)
            self.block=s.FeatureFusionModule(c,num_heads=8)
        elif name=='asanet':self.rectify=s.SFM(c,reduction=16);self.block=s.CFM(c)
        elif name=='pad':self.block=s.PAD_module(c,penalty_weight=.1)
    def forward(self,a,b):
        aux=a.new_zeros(())
        if self.name in {'cmx','asanet'}:a,b=self.rectify(a,b)
        if self.name=='pad':
            # Compare to the declared benchmark FP32 precision adaptation.
            with torch.autocast(device_type=a.device.type,enabled=False):
                z=self.block(a.float(),b.float());aux=self.block.penalty_loss
            z=z.to(a.dtype)
        else:z=self.block(a,b)
        return a,b,z,aux


def main():
    p=argparse.ArgumentParser();p.add_argument('--sources',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();torch.set_num_threads(2)
    root=Path(__file__).resolve().parents[1];pinned=Path(args.sources)
    files={'aff':'aff','iaff':'aff','cmx':'cmx','asanet':'asanet_layers','pad':'pad'}
    hashes={}
    for name in set(files.values()):
        local=(root/'third_party'/f'{name}.py').read_bytes()
        exact=(pinned/f'{name}.pinned.py').read_bytes()
        assert local==exact,f'Source bytes differ: {name}'
        hashes[name]=hashlib.sha256(exact).hexdigest()
    cases=[]
    for name,filename in files.items():
        for c,h,w in [(64,16,16),(128,8,8),(256,4,4),(512,2,2),(256,9,7)]:
            for train in [False,True]:
                for amp in [False,True]:
                    torch.manual_seed(2026)
                    actual=Fusion(name,c).cuda().train(train)
                    expected=Reference(name,c,pinned/f'{filename}.pinned.py').cuda().train(train)
                    expected.load_state_dict(actual.state_dict(),strict=True)
                    a=torch.randn(2,c,h,w,device='cuda',dtype=torch.float16 if amp else torch.float32,requires_grad=True)
                    b=torch.randn_like(a,requires_grad=True)
                    aa=a.detach().clone().requires_grad_();bb=b.detach().clone().requires_grad_()
                    with torch.autocast('cuda',enabled=amp):
                        x=actual(a,b);y=expected(aa,bb)
                        for u,v in zip(x,y[:3]):torch.testing.assert_close(u,v,rtol=0,atol=0)
                        torch.testing.assert_close(actual.aux_loss,y[3],rtol=0,atol=0)
                        lx=x[2].float().square().mean()+actual.aux_loss
                        ly=y[2].float().square().mean()+y[3]
                    lx.backward();ly.backward()
                    for u,v in [(a.grad,aa.grad),(b.grad,bb.grad)]:
                        assert torch.isfinite(u).all()
                        torch.testing.assert_close(u,v,rtol=0,atol=0)
                    gradients={}
                    for (key,u),(key2,v) in zip(actual.named_parameters(),expected.named_parameters()):
                        assert key==key2 and (u.grad is None)==(v.grad is None)
                        if u.grad is not None:
                            assert torch.isfinite(u.grad).all(),key
                            torch.testing.assert_close(u.grad,v.grad,rtol=0,atol=0)
                        else:gradients[key]='AUTHOR_UNUSED'
                    for key,u in actual.state_dict().items():torch.testing.assert_close(u,expected.state_dict()[key],rtol=0,atol=0)
                    cases.append(dict(method=name,channels=c,hw=[h,w],train=train,amp=amp,status='EXACT_MATCH',unused=gradients))
                    del actual,expected,a,b,aa,bb,x,y,lx,ly
        print(name,'20 cases exact match',flush=True)
    write_json(args.output,dict(status='PASS',case_count=len(cases),source_sha256=hashes,cases=cases,
        scope='Exact outputs, input/parameter gradients, auxiliary losses and BN buffers at tested settings; not independent review or paper-level reproduction'))


if __name__=='__main__':main()
