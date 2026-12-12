"""Extract NIR using frozen nDSM manifests; verify every pixel and preserve RGB/labels."""
import copy,csv,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import tifffile,yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'work'),str(ROOT/'tools')]
from prepare_potsdam_aamante import decode,Moments,sha,write_json,manifest
from potsdam_rgb_nir_adapter import ORDER,COHORT,install
from rsbench.data import read_manifest,audit_splits,verify_fingerprints,PairedDataset

def extract(a,x=None,y=None,size=512):
    nir=a[...,3]
    if x is None:return np.ascontiguousarray(nir)
    block=nir[y:y+size,x:x+size]
    out=np.zeros((size,size),np.uint8);out[:block.shape[0],:block.shape[1]]=block
    return out

def main():
    start=time.time();out=Path('/root/datasets/Potsdam_aamante/prepared_rgb_nir_v1')
    report=ROOT/'reports/potsdam_rgb_nir_preparation';md=ROOT/'manifests/potsdam_rgb_nir'
    cd=ROOT/'configs/innovation/resnet18/potsdam_rgb_nir/full'
    if any(p.exists() for p in [out,report,md,cd]):raise FileExistsError('NIR output already exists; no overwrite')
    report.mkdir();out.mkdir();md.mkdir();cd.mkdir(parents=True)
    base=yaml.safe_load((ROOT/'configs/potsdam_aamante.yaml').read_text())
    # Revalidate frozen nDSM inputs once before deriving the paired arm.
    assert verify_fingerprints(base)=='VERIFIED'
    source_audit=json.loads((ROOT/'reports/potsdam_preparation/source_audit.json').read_text())['files']
    source=Path('/root/datasets/Potsdam_aamante/source')
    stat=Moments(1);fingerprints={};counts={};sample_pairs=[];source_used={}
    previous=json.loads(Path(base['data_fingerprint_manifest']).read_text())['files']
    for split in ['train','val','test']:
        old=read_manifest(base['manifests'][split]);new=[];cache_scene=None;cache=None
        for i,row in enumerate(old):
            if split=='test':
                stem='potsdam_'+row['scene'];rel=f'Potsdam/test/RGBIR/{stem}.tif'
                if cache_scene!=stem:
                    raw=(source/rel).read_bytes();assert hashlib.sha256(raw).hexdigest()==source_audit[rel]['sha256']
                    cache,fmt=decode(raw);cache_scene=stem;source_used[rel]=source_audit[rel]['sha256']
                    assert cache.shape==(6000,6000,4) and cache.dtype==np.uint8
                a=cache;x,y=[int(t)*512 for t in row['id'].split('_')[-2:]]
                nir=extract(a,x,y)
                rgb=np.zeros((512,512,3),np.uint8);block=a[y:y+512,x:x+512][:,:,[1,2,0]]
                rgb[:block.shape[0],:block.shape[1]]=block
            else:
                rel=f"Potsdam/all_train/RGBIR/{row['id']}.tif";raw=(source/rel).read_bytes()
                assert hashlib.sha256(raw).hexdigest()==source_audit[rel]['sha256']
                a,fmt=decode(raw);source_used[rel]=source_audit[rel]['sha256']
                assert a.shape==(512,512,4) and a.dtype==np.uint8
                nir=extract(a);rgb=a[:,:,[1,2,0]]
            assert np.array_equal(rgb,tifffile.imread(row['opt'])),row['id']
            path=out/split/'nir'/(row['id']+'.tif');path.parent.mkdir(parents=True,exist_ok=True)
            tifffile.imwrite(path,nir,photometric='minisblack',metadata=None)
            assert np.array_equal(tifffile.imread(path),nir)
            nr=dict(row,sar=str(path));new.append(nr)
            for k in ['id','opt','label','scene']:assert nr[k]==row[k]
            for k in ['opt','label']:fingerprints[row[k]]=previous[row[k]]
            fingerprints[str(path)]={'sha256':sha(path),'bytes':path.stat().st_size}
            if split=='train':
                x,y=[int(t)*512 for t in row['id'].split('_')[-2:]]
                mask=np.zeros((512,512),bool);mask[:min(512,6000-y),:min(512,6000-x)]=True
                stat.add(nir,mask)
            if i%400==0:print(f'extract+pixel-verify {split} {i+1}/{len(old)}',flush=True)
        manifest(md/f'{split}.csv',new);counts[split]=len(new)
    assert counts=={'train':2736,'val':576,'test':2016} and stat.count==19*6000*6000
    fp=report/'data_fingerprints.json';write_json(fp,{'files':fingerprints,'scope':'NIR31 reused frozen RGB/labels plus extracted NIR'})
    fields=copy.deepcopy(base)
    for k in ['method','pretrained','fusion_stages','feedback','batch_size','freeze_encoder_bn','tuning_status']:fields.pop(k,None)
    fields.update(dataset='POTSDAM_AAMANTE_RGB_NIR',manifests={s:str(md/f'{s}.csv') for s in counts},normalization={'opt':base['normalization']['opt'],'sar':stat.result()},data_fingerprint_manifest=str(fp),data_fingerprint_sha256=sha(fp),split_sha256={s:sha(md/f'{s}.csv') for s in counts},auxiliary_modality='NIR_source_channel3_uint8',preparation_report=str(report/'READY.json'),experiment_cohort=COHORT,recipe_status='USER_WAIVED_PILOT',pilot_waiver={'authorization':'explicit_user_request','scope':COHORT,'reason':'User requested all31 seed100 full100 actualB16, skip pilot, queue after current experiments.'})
    dataset_keys=['dataset','manifests','normalization','data_fingerprint_manifest','data_fingerprint_sha256','split_sha256','auxiliary_modality','preparation_report','experiment_cohort','recipe_status','pilot_waiver']
    runtime=install();mapping=[]
    for m in ORDER:
        template=ROOT/f'configs/innovation/resnet18/potsdam/full/{m if m not in ["add","mean"] else "concat"}_r18_fpn64_seed100.yaml'
        cfg=yaml.safe_load(template.read_text());oldcfg=copy.deepcopy(cfg)
        for k in dataset_keys:cfg[k]=copy.deepcopy(fields[k])
        cfg['method']=m+'_r18_fpn64';cfg.pop('pilot_receipt',None)
        if m in ['add','mean']:cfg['adaptation_status']='FOUR_STAGE_'+m.upper()+'_BASELINE_NO_FEEDBACK'
        if m=='mrfs':cfg['mechanism']['input_normalization']=copy.deepcopy(cfg['normalization'])
        runtime.validate(cfg);assert runtime._prepare_training(cfg,False,True)==100
        target=cd/(cfg['method']+'_seed100.yaml');target.write_text(yaml.safe_dump(cfg,sort_keys=False))
        mapping.append({'name':m,'method':cfg['method'],'config':str(target),'ndsm_template':str(template),'ndsm_template_sha256':sha(template)})
    example=yaml.safe_load((cd/'concat_r18_fpn64_seed100.yaml').read_text())
    (ROOT/'configs/potsdam_rgb_nir.yaml').write_text(yaml.safe_dump(example,sort_keys=False))
    audit=audit_splits(fields['manifests'],True);assert verify_fingerprints(example)=='VERIFIED'
    for split in counts:
        ds=PairedDataset(fields['manifests'][split],example,False)
        for i in range(len(ds)):
            a,b,t,key=ds[i];assert tuple(a.shape)==(3,512,512) and tuple(b.shape)==(1,512,512) and tuple(t.shape)==(512,512)
            if i%600==0:print(f'loader-verify {split} {i+1}/{len(ds)}',flush=True)
    result=dict(status='READY',counts=counts,source_channel_zero_based=3,rgb_selection_zero_based=[1,2,0],all_rgb_pixels_match_existing_ndsm_arm=True,all_nir_pixels_verified=True,normalization=fields['normalization'],statistics_pixels=stat.count,statistics_scope='train19 original_extent; exclude synthetic padding; include real ignored-boundary inputs',scene_split_audit=audit,methods=mapping,source_files_sha256=source_used,training_started=False,elapsed_seconds=time.time()-start)
    write_json(report/'READY.json',result)
    print('READY NIR31 '+str(report/'READY.json'),flush=True)
if __name__=='__main__':main()
