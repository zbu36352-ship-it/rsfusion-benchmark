"""Independent full loader/fingerprint and split checks; never trains a model."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rsbench.data import PairedDataset, audit_splits, read_manifest, verify_fingerprints
from rsbench_innovation.model import validate_config
from prepare_potsdam_aamante import REVISION, VAL_SCENES, sha, write_json


def main():
    started=time.time()
    torch.set_num_threads(2)
    report_dir=ROOT/'reports'/'potsdam_preparation'
    ready=json.loads((report_dir/'READY.json').read_text())
    cfg=yaml.safe_load((ROOT/'configs'/'potsdam_aamante.yaml').read_text())
    assert cfg['dataset_revision']==REVISION
    assert cfg['classes']==6 and cfg['label_map']=={0:0,1:1,2:2,3:3,4:4,5:5,255:255}
    assert cfg['opt_channels']==3 and cfg['sar_channels']==1
    split_report=audit_splits(cfg['manifests'],True)
    assert split_report['counts']=={'train':2736,'val':576,'test':2016}
    assert verify_fingerprints(cfg)=='VERIFIED'
    hist={}
    for split,path in cfg['manifests'].items():
        ds=PairedDataset(path,cfg,train=False)
        values=np.zeros(6,np.int64); ignored=0
        for i in range(len(ds)):
            optical,height,target,key=ds[i]
            assert optical.shape==(3,512,512) and height.shape==(1,512,512)
            assert target.shape==(512,512)
            valid=target!=255
            values+=torch.bincount(target[valid],minlength=6).numpy()
            ignored+=int((~valid).sum())
            if i%500==0:print(f'loader {split}: {i+1}/{len(ds)}',flush=True)
        hist[split]={'class_counts':values.tolist(),'ignored':ignored}
    train_scenes={r['scene'] for r in read_manifest(cfg['manifests']['train'])}
    assert train_scenes.isdisjoint(VAL_SCENES) and len(train_scenes)==19
    assert {r['scene'] for r in read_manifest(cfg['manifests']['val'])}==VAL_SCENES
    assert len({r['scene'] for r in read_manifest(cfg['manifests']['test'])})==14
    statistics=json.loads((report_dir/'train_statistics.json').read_text())
    for split in hist:
        assert hist[split]['class_counts']==statistics['class_counts'][split]
        assert hist[split]['ignored']==statistics['ignored_pixels'][split]
    assert statistics['pixel_count']==19*6000*6000
    assert cfg['normalization']==statistics['normalization']
    # Test original-scene and tiled masks cover exactly the same valid pixels.
    from PIL import Image
    scene_rows=read_manifest(ROOT/'manifests'/'potsdam_aamante'/'test_scenes.csv')
    scene_hist=np.zeros(6,np.int64)
    for row in scene_rows:
        target=np.asarray(Image.open(row['label']))
        assert target.shape==(6000,6000)
        scene_hist+=np.bincount(target[target!=255],minlength=6)
    assert scene_hist.tolist()==hist['test']['class_counts']
    scene_fp=json.loads((report_dir/'test_scene_fingerprints.json').read_text())['files']
    for path,record in scene_fp.items():assert sha(path)==record['sha256']
    checked=[]
    for path in sorted((ROOT/'configs'/'innovation'/'resnet18'/'potsdam'/'full').glob('*.yaml')):
        item=yaml.safe_load(path.read_text())
        validate_config(item)
        assert item['manifests']==cfg['manifests']
        assert item['normalization']==cfg['normalization'] and item['label_map']==cfg['label_map']
        assert item['data_fingerprint_sha256']==cfg['data_fingerprint_sha256']
        assert item['split_sha256']==split_report['manifest_sha256']
        assert item['eval_mode']=='tiled_nonoverlap' and item['eval_tile_size']==256
        checked.append(str(path))
    assert len(checked)==17
    verification={'status':'PASS','all_default_manifest_files_sha256':'VERIFIED','all_5328_samples_existing_PairedDataset':'PASS','disjoint_original_scenes':'PASS','six_class_histograms_match':'PASS','test_tiling_valid_pixels_equal_14_original_scenes':'PASS','statistics_train_original_extent_pixels':statistics['pixel_count'],'test_scene_fingerprints':'PASS','innovation_configs_validated':len(checked),'class_histograms':hist,'training_started':False,'elapsed_seconds':time.time()-started}
    write_json(report_dir/'verification.json',verification)
    ready['status']='READY_DATA_ONLY_NO_TRAINING'
    ready['independent_verification']=str(report_dir/'verification.json')
    write_json(report_dir/'READY.json',ready)
    print(json.dumps(verification,indent=2),flush=True)


if __name__=='__main__':main()
