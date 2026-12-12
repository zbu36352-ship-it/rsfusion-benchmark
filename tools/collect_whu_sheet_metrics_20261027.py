"""Collect verified WHU seed100 test metrics, uniform fusion FLOPs and dual-precision FPS."""
import copy,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch,yaml
from rsbench_innovation import runtime as rt,flops
from rsbench_innovation.model import build
from rsbench_innovation.extended import ChunkedMCAM
import mcanet_fp32_recovery as recovery
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/whu_excel_update_20261027'
ROWS={'concat_r18_fpn64':3,'cmx_r18_fpn64':4,'pad_r18_fpn64':5,'asanet_r18_fpn64':6,
'esanet_se_r18_fpn64':8,'cmfnet_r18_fpn64':9,'sagate_r18_fpn64':10,
'multisenseseg_r18_fpn64':11,'mcanet_r18_fpn64':12,'whfnet_r18_fpn64':13,
'refnet_r18_fpn64':14,'mobanet_r18_fpn64':16,'m2dino_r18_fpn64':17}


def metrics_check(test):
    c=np.array(test['confusion_matrix'],dtype=np.float64)
    tp=np.diag(c);rows=c.sum(1);cols=c.sum(0);total=c.sum();union=rows+cols-tp
    valid=union>0
    oa=tp.sum()/total;pe=(rows*cols).sum()/total**2
    result={'OA':oa,'Kappa':(oa-pe)/(1-pe),'mIoU':(tp[valid]/union[valid]).mean(),
            'mF1':(2*tp[valid]/(rows[valid]+cols[valid])).mean()}
    for k,v in result.items():assert np.isclose(v,test[k],rtol=0,atol=1e-12),(k,v,test[k])
    return {k:float(v*100) for k,v in result.items()}


def speed(model,a,b,amp):
    with torch.inference_mode(),torch.autocast('cuda',enabled=amp,dtype=torch.float16):
        y=model(a,b)
        assert torch.isfinite(y).all(),'Nonfinite speed-check prediction'
        for _ in range(20):model(a,b)
        torch.cuda.synchronize()
        samples=[]
        for _ in range(100):
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start.record();model(a,b);end.record();end.synchronize()
            samples.append(start.elapsed_time(end))
    return {'precision':'AMP_FP16' if amp else 'FP32','FPS':1000/float(np.mean(samples)),
            'p50_ms':float(np.median(samples)),'timing_samples_ms':samples,'warmup':20,'repeats':100,
            'scope':'full model forward, GPU-resident inputs; excludes loading, H2D and preprocessing outside forward',
            'input_shapes':[list(a.shape),list(b.shape)],'batch':1,'TF32':False}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    current=rt.source_lock()
    candidates={}
    for receipt_path in sorted((ROOT/'runs').rglob('receipt.json')):
        try:
            receipt=json.loads(receipt_path.read_text());snapshot=json.loads((receipt_path.parent/'config.json').read_text())
        except (OSError,ValueError):continue
        if 'WHU' not in snapshot.get('dataset','') or receipt.get('scope')!='TRAINED_SHARED_BACKBONE_BENCHMARK':continue
        method=snapshot['method']
        if method not in ROWS or receipt.get('status')!='COMPLETED' or receipt.get('epochs_completed')!=100:continue
        assert snapshot['seed']==snapshot['init_seed']==100 and snapshot['microbatch']==16
        assert method not in candidates,'Ambiguous completed runs for '+method
        candidates[method]=(receipt_path,receipt)
    assert set(candidates)==set(ROWS),set(ROWS)-set(candidates)
    records=[];verified_data=None
    for method,row in sorted(ROWS.items(),key=lambda item:item[1]):
        saved=OUT/(method+'.json')
        if saved.exists():
            old=json.loads(saved.read_text())
            assert old['measurement_source_sha256']==current['sha256']
            records.append(old);print('REUSE',method,flush=True);continue
        receipt_path,receipt=candidates[method];run=receipt_path.parent
        cfg=yaml.safe_load((run/'config.json').read_text())
        cfg['label_map']={int(k):v for k,v in cfg['label_map'].items()}
        assert rt.digest(cfg)==receipt['config_sha256']
        assert receipt['data']==json.loads((run/'locks.json').read_text())['data']
        if verified_data is None:
            verified_data=rt.data_identity(cfg)
        assert receipt['data']==verified_data,'Data/preprocessing differs'
        best=run/'best.pt'
        assert rt.file_sha(best)==receipt['checkpoint_sha256']
        state=torch.load(best,map_location='cpu',weights_only=False)
        assert state['locks']['source']['sha256']==receipt['source_sha256']
        assert state['locks']['config_sha256']==receipt['config_sha256']
        metrics=metrics_check(receipt['test'])
        rt.seed_all(100);model=build(cfg).cuda().eval()
        assert rt.canonical(model.identity)==rt.canonical(state['identity']),'Model identity changed: '+method
        model.load_state_dict(state['model'],strict=True)
        assert all(torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point())
        changed=[k for k in sorted(set(state['locks']['source']['files'])|set(current['files']))
                 if state['locks']['source']['files'].get(k)!=current['files'].get(k)]
        allowed={'rsbench_innovation/FOUNDATION_ADAPTATIONS.md','rsbench_innovation/flops.py',
                 'rsbench_innovation/flops_ops.py','rsbench_innovation/foundation.py',
                 'rsbench_innovation/m2dino_paper.py','rsbench_innovation/model.py'}
        assert set(changed)<=allowed,changed
        assert state['locks']['source']['external_host_source']==current['external_host_source']
        if method=='mcanet_r18_fpn64':
            assert receipt['numerical_recovery']['policy']==recovery.POLICY
            policy=state['locks']['source']['numerical_recovery']
            assert policy['implementation_sha256']==rt.file_sha(Path(recovery.__file__))
            ChunkedMCAM.attend=staticmethod(recovery.fp32_attend)
        print('MEASURE',method,'row',row,flush=True)
        compute=flops.require_complete(flops.measure(cfg,torch.device('cuda'),model))
        assert compute['protocol']=='UNIFIED_INFERENCE_FMA2_V1_20261021'
        assert compute['input_shapes']==[[1,3,256,256],[1,1,256,256]]
        compute.update(checkpoint_sha256=receipt['checkpoint_sha256'],weights='verified best-validation checkpoint',
                       ranking_eligible=True,scope='TRAINED_STANDARD_INPUT_COMPUTE')
        if method=='mcanet_r18_fpn64':compute['numerical_recovery']=receipt['numerical_recovery']
        rt.write_json(OUT/(method+'_gflops.json'),compute)
        torch.manual_seed(100);a=torch.randn(1,3,256,256,device='cuda');b=torch.randn(1,1,256,256,device='cuda')
        fp32=speed(model,a,b,False);amp=speed(model,a,b,True)
        breakdown=model.parameter_breakdown()
        result={'method':method,'row':row,'receipt':str(receipt_path),'checkpoint_sha256':receipt['checkpoint_sha256'],
                'receipt_source_sha256':receipt['source_sha256'],'measurement_source_sha256':current['sha256'],
                'source_differences':changed,'model_identity_matches':True,'metrics_percent':metrics,
                'GFLOPs_fusion':compute['GFLOPs_fusion'],'formula_source_sha256':compute['formula_source_sha256'],
                'fusion_params_K':breakdown['fusion_and_interfaces']['params']/1000,
                'parameter_breakdown':breakdown,'FP32':fp32,'AMP':amp,
                'precision_recovery':receipt.get('numerical_recovery'),
                'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,
                'measured_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        rt.write_json(saved,result);records.append(result)
        print('DONE',method,'GFLOPs',result['GFLOPs_fusion'],'FP32 FPS',fp32['FPS'],'AMP FPS',amp['FPS'],flush=True)
        del model,state,a,b;gc.collect();torch.cuda.empty_cache()
    assert len({r['formula_source_sha256'] for r in records})==1,'Mixed formula revisions'
    rt.write_json(OUT/'summary.json',records)
    print('ALL_VERIFIED',len(records),'records',flush=True)

if __name__=='__main__':main()
