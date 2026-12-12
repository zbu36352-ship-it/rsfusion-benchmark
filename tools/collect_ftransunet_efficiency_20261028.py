"""FTransUNet WHU partial-checkpoint efficiency only; no accuracy or training claims."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch,yaml
from rsbench_innovation import runtime as rt,flops
from rsbench_innovation.model import build
from collect_whu_sheet_metrics_20261027 import speed
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/innovation_whu_remaining5_reuse_pilot_seed100_b16_serial_20261025_204702_3436496/full/ftransunet_r18_fpn64'
OUT=ROOT/'reports/whu_excel_ftransunet_update_20261028'
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
cfg=yaml.safe_load((RUN/'config.json').read_text());cfg['label_map']={int(k):v for k,v in cfg['label_map'].items()}
assert cfg['method']=='ftransunet_r18_fpn64' and 'WHU' in cfg['dataset'] and cfg['seed']==100
locks=json.loads((RUN/'locks.json').read_text())
assert rt.digest(cfg)==locks['config_sha256']
state=torch.load(RUN/'best.pt',map_location='cpu',weights_only=False)
assert state['locks']==locks
current=rt.source_lock()
# The fusion implementation and shared encoder/head code have not changed.
for name,oldhash in locks['source']['files'].items():
    if name.startswith(('rsbench_innovation/pyramid.py','rsbench_mechanism/backbone.py','rsbench/model.py')):
        assert current['files'][name]==oldhash,name
rt.seed_all(100);model=build(cfg).cuda().eval()
assert rt.canonical(model.identity)==rt.canonical(state['identity'])
model.load_state_dict(state['model'],strict=True)
assert all(torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point())
print('Verified WHU checkpoint epoch',state['epoch'],'model identity matches; efficiency only',flush=True)
compute=flops.require_complete(flops.measure(cfg,torch.device('cuda'),model))
assert compute['protocol']=='UNIFIED_INFERENCE_FMA2_V1_20261021'
assert compute['input_shapes']==[[1,3,256,256],[1,1,256,256]]
compute.update(checkpoint_sha256=rt.file_sha(RUN/'best.pt'),weights='WHU best validation checkpoint after epoch1; not completed100epochs',ranking_eligible=False)
rt.write_json(OUT/'ftransunet_r18_fpn64_gflops.json',compute)
torch.manual_seed(100);a=torch.randn(1,3,256,256,device='cuda');b=torch.randn(1,1,256,256,device='cuda')
fp32=speed(model,a,b,False);amp=speed(model,a,b,True)
breakdown=model.parameter_breakdown()
result={'method':cfg['method'],'row':7,'GFLOPs_fusion':compute['GFLOPs_fusion'],
        'fusion_params_K':breakdown['fusion_and_interfaces']['params']/1000,
        'FP32':fp32,'AMP':amp,'metrics_percent':{},'receipt':None,
        'checkpoint':str(RUN/'best.pt'),'checkpoint_sha256':compute['checkpoint_sha256'],
        'weights_epoch':state['epoch'],'scope':'PARTIAL_TRAINING_CHECKPOINT_EFFICIENCY_ONLY',
        'accuracy_not_reported':True,'ranking_eligible':False,
        'parameter_breakdown':breakdown,'model_identity_matches':True,
        'training_source_sha256':locks['source']['sha256'],'measurement_source_sha256':current['sha256'],
        'formula_source_sha256':compute['formula_source_sha256'],
        'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,
        'measured_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
rt.write_json(OUT/'ftransunet_r18_fpn64.json',result);rt.write_json(OUT/'summary.json',[result])
print(json.dumps({k:result[k] for k in ['GFLOPs_fusion','fusion_params_K','weights_epoch']}),flush=True)
print('FP32 FPS',fp32['FPS'],'AMP FPS',amp['FPS'],flush=True)
