"""Separate M-track entrypoint; no edits to U-track models or training runs."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch,yaml
from rsbench_m.registry import METHODS,preflight,build
from rsbench_m.protocol import validate_output,objective,profile


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--list',action='store_true');parser.add_argument('--config')
    parser.add_argument('--check',action='store_true');parser.add_argument('--backward',action='store_true');parser.add_argument('--profile',action='store_true')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu');parser.add_argument('--output')
    args=parser.parse_args()
    if args.list:
        print(json.dumps([{'id':m.id,'name':m.name,'task':m.task,'group':m.group} for m in METHODS.values()],ensure_ascii=False,indent=2));return
    if not args.config:parser.error('--config is required')
    cfg=yaml.safe_load(Path(args.config).read_text());report=preflight(cfg)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if not(args.check or args.profile):return
    if report['blockers']:raise RuntimeError('Preflight blocked; no approximate model is executed')
    torch.set_num_threads(2);torch.manual_seed(cfg.get('seed',2026))
    model=build(cfg).to(args.device)
    inputs=[torch.randn(*shape,device=args.device) for shape in cfg['input_shapes']]
    if args.profile:result=profile(cfg,model,inputs)
    else:
        model.train(args.backward)
        with torch.set_grad_enabled(args.backward):
            raw=model(*inputs);out=validate_output(cfg,raw,inputs[0].shape[0])
            result={'status':'GRAPH_CHECK_PASS','method':cfg['method'],'output_shape':list(out.shape),
                    'parameters':sum(p.numel() for p in model.parameters()),
                    'scope':'Synthetic structural execution only; not data readiness, trained benchmark or paper-score reproduction'}
            if args.backward:
                target=torch.randint(out.shape[1],(out.shape[0],)+tuple(out.shape[2:]),device=out.device)
                loss=objective(cfg,model,inputs,target,raw)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite native objective')
                loss.backward()
                grads=[p.grad for p in model.parameters() if p.grad is not None]
                if not grads or any(not torch.isfinite(g).all() for g in grads):raise RuntimeError('Missing or nonfinite native gradients')
                result['backward']=True;result['loss']=float(loss.detach());result['finite_gradient_tensors']=len(grads)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.output:
        path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():raise FileExistsError('Preserve prior evidence: '+str(path))
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
