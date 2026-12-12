"""CPU validation recurrence with chunk recomputation; production CUDA uses the pinned core ABI.
No approximation, finite window, state reset, or sequence truncation is introduced.
"""
import torch
from torch.nn import functional as F


def scan_chunk(u,delta,A,B,C,D,bias,initial,softplus):
    batch,channels,length=u.shape;groups=B.shape[1];width=channels//groups;n=A.shape[-1]
    uv=u.reshape(batch,groups,width,length)
    dt=delta.reshape(batch,groups,width,length)+bias.reshape(1,groups,width,1)
    if softplus:dt=F.softplus(dt)
    av=A.reshape(groups,width,n);state=initial;out=[]
    for i in range(length):
        step=dt[...,i]
        state=torch.exp(step.unsqueeze(-1)*av.unsqueeze(0))*state+step.unsqueeze(-1)*B[...,i].unsqueeze(2)*uv[...,i].unsqueeze(-1)
        out.append((state*C[...,i].unsqueeze(2)).sum(-1)+D.reshape(1,groups,width)*uv[...,i])
    return torch.stack(out,-1).reshape(batch,channels,length),state


class CPUScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx,u,delta,A,B,C,D,bias,softplus):
        if B.ndim==3:B=B.unsqueeze(1)
        if C.ndim==3:C=C.unsqueeze(1)
        batch,channels,length=u.shape;groups=B.shape[1]
        if C.shape[1]!=groups or channels%groups:raise ValueError('Grouped scan dimensions differ')
        state=u.new_zeros(batch,groups,channels//groups,A.shape[-1]);starts=[];values=[]
        for i in range(0,length,64):
            starts.append(state)
            y,state=scan_chunk(u[...,i:i+64],delta[...,i:i+64],A,B[...,i:i+64],C[...,i:i+64],D,bias,state,softplus);values.append(y)
        ctx.save_for_backward(u,delta,A,B,C,D,bias,torch.stack(starts));ctx.softplus=softplus
        return torch.cat(values,-1)
    @staticmethod
    def backward(ctx,dy):
        u,delta,A,B,C,D,bias,starts=ctx.saved_tensors
        du=torch.zeros_like(u);dd=torch.zeros_like(delta);da=torch.zeros_like(A);db=torch.zeros_like(B);dc=torch.zeros_like(C);dD=torch.zeros_like(D);dbias=torch.zeros_like(bias)
        carry=torch.zeros_like(starts[0])
        for j in range(len(starts)-1,-1,-1):
            i=j*64;stop=min(i+64,u.shape[-1])
            with torch.enable_grad():
                args=[x.detach().requires_grad_(True) for x in (u[...,i:stop],delta[...,i:stop],A,B[...,i:stop],C[...,i:stop],D,bias,starts[j])]
                y,last=scan_chunk(*args,ctx.softplus)
                grads=torch.autograd.grad((y,last),args,(dy[...,i:stop],carry))
            du[...,i:stop]=grads[0];dd[...,i:stop]=grads[1];da+=grads[2];db[...,i:stop]=grads[3];dc[...,i:stop]=grads[4];dD+=grads[5];dbias+=grads[6];carry=grads[7]
        return du,dd,da,db,dc,dD,dbias,None


def cpu_scan(u,delta,A,B,C,D,bias,softplus=True):
    squeeze_b=B.ndim==3;squeeze_c=C.ndim==3
    # Unsqueeze outside Function, so returned gradient dimensions always match.
    if squeeze_b:B=B.unsqueeze(1)
    if squeeze_c:C=C.unsqueeze(1)
    return CPUScan.apply(u,delta,A,B,C,D,bias,softplus)
