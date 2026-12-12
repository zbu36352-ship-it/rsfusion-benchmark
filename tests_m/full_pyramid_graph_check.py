import argparse,json,time,torch
from rsbench_m.pyramid import build
p=argparse.ArgumentParser();p.add_argument('method');p.add_argument('--backward',action='store_true');args=p.parse_args()
torch.set_num_threads(2)
torch.manual_seed(2026)
t=time.monotonic()
net=build(args.method,dict(in_channels=[3,1],num_classes=7,image_size=256,initialization='scratch_audit'))
a=torch.randn(1,3,256,256);b=torch.randn(1,1,256,256)
net.train() if args.backward else net.eval()
if args.backward:
 y=net(a,b)
 loss=torch.nn.functional.cross_entropy(y,torch.zeros(1,256,256,dtype=torch.long))
 loss.backward()
 assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
else:
 with torch.inference_mode(): y=net(a,b)
assert y.shape==(1,7,256,256) and torch.isfinite(y).all()
print(json.dumps(dict(method=args.method,shape=list(y.shape),params=sum(p.numel() for p in net.parameters()),seconds=time.monotonic()-t,backward=args.backward,metadata=net.audit_metadata)))
