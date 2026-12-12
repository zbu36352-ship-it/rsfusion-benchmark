"""Prepare an explicit filename-region protocol without modifying raw TIFFs.

Region IDs come from filenames, not verified geospatial footprints. The author
split is archived separately; do not compare this protocol's accuracy to it.
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import tifffile
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsbench.data import audit_splits, write_json

PATTERN = re.compile(r'^(Pearl_River_Delta_(?:top|middle|bottom))_256size__(\d+)__(\d+)$')
CLASSES = ['backbroad', 'city', 'road', 'water', 'forest', 'farmland']


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'opt', 'sar', 'label', 'scene'])
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--project', required=True)
    parser.add_argument('--author-dataset-source', required=True)
    args = parser.parse_args()
    root, project = Path(args.root).resolve(), Path(args.project).resolve()
    outputs = [project/'manifests/pie_regions', project/'manifests/pie_author',
               project/'reports/pie_preparation', project/'configs/pie_regions.yaml']
    if any(p.exists() for p in outputs):
        raise FileExistsError('Preparation outputs already exist; review or choose a new project before regeneration')
    source = Path(args.author_dataset_source).read_bytes()
    # Fail closed if upstream class order or zero-label policy changes.
    assert b"'backbroad', 'city', 'road', 'water', 'forest'" in source
    assert b"'farmland'" in source and b'reduce_zero_label=False' in source
    indices = {key: {p.stem:p for p in (root/folder).iterdir() if p.suffix.lower() in {'.tif','.tiff'}}
               for key,folder in [('opt','rgb'),('sar','sar'),('label','label')]}
    stems = sorted(indices['opt'])
    if not stems or any(set(idx)!=set(stems) for idx in indices.values()):
        raise ValueError('Paired modality/label stems differ')
    official = {s:(root/f'{s}.txt').read_text(encoding='utf-8-sig').splitlines() for s in ['train','val']}
    if any(len(ids)!=len(set(ids)) for ids in official.values()):
        raise ValueError('Duplicate author split IDs')
    if set(official['train']) & set(official['val']) or set(official['train']) | set(official['val']) != set(stems):
        raise ValueError('Author splits overlap or do not cover exactly all samples')
    rows=[]
    for stem in stems:
        match=PATTERN.fullmatch(stem)
        if not match: raise ValueError(f'Unknown filename schema: {stem}')
        rows.append({'id':stem,'scene':match.group(1), **{k:str(idx[stem]) for k,idx in indices.items()}})
    counts=Counter(r['scene'] for r in rows)
    if len(counts)!=3: raise ValueError('Expected exactly three named regions')
    # Chosen solely by sample counts, before label statistics or model scores.
    ranked=sorted(counts, key=lambda k:(-counts[k],k))
    regions={'train':ranked[0], 'val':ranked[2], 'test':ranked[1]}
    splitrows={s:[r for r in rows if r['scene']==region] for s,region in regions.items()}
    split_of={r['id']:s for s,rs in splitrows.items() for r in rs}
    stats={}
    hist={s:np.zeros(6,dtype=np.int64) for s in regions}
    shapes={k:set() for k in indices}
    exact_seen={}
    duplicate_pairs=[]
    georeferenced=0
    # All files validated. Normalization accumulated only for final train rows.
    for n,row in enumerate(rows,1):
        digest=hashlib.sha256()
        arrays={}
        for key in indices:
            with tifffile.TiffFile(row[key]) as f:
                a=f.asarray()
                if key=='opt' and any(t in f.pages[0].tags for t in [33550,33922,34264]):georeferenced+=1
            expected=(256,256,3 if key=='opt' else 1)
            if a.shape!=expected or a.dtype!=np.uint8:raise ValueError(f'Unexpected {key} {a.shape}/{a.dtype}: {row["id"]}')
            shapes[key].add((a.shape,str(a.dtype)))
            arrays[key]=a
            digest.update(key.encode());digest.update(a.tobytes())
        label=arrays['label'][...,0]
        if label.max()>5:raise ValueError(f'Unknown label values in {row["id"]}')
        split=split_of[row['id']]
        hist[split]+=np.bincount(label.ravel(),minlength=6)
        fingerprint=digest.hexdigest()
        if fingerprint in exact_seen:
            other=exact_seen[fingerprint]
            duplicate_pairs.append([other,row['id']])
            if split_of[other]!=split:raise ValueError('Identical RGB/SAR/label triplet crosses split')
        exact_seen[fingerprint]=row['id']
        if split=='train':
            for key in ['opt','sar']:
                x=arrays[key].reshape(-1,arrays[key].shape[-1]).astype(np.float64)/255
                if key not in stats:stats[key]={'sum':np.zeros(x.shape[1]),'sq':np.zeros(x.shape[1]),'n':0}
                stats[key]['sum']+=x.sum(0);stats[key]['sq']+=(x*x).sum(0);stats[key]['n']+=len(x)
        if n%500==0:print(f'Validated {n}/{len(rows)} TIFF triplets',flush=True)
    norm={}
    for key,v in stats.items():
        mean=v['sum']/v['n'];std=np.sqrt(np.maximum(v['sq']/v['n']-mean*mean,0))
        if np.any(std<=0):raise ValueError('Constant training channel')
        norm[key]={'scale':255.0,'mean':mean.tolist(),'std':std.tolist()}
    manifests={s:str(project/f'manifests/pie_regions/{s}.csv') for s in regions}
    for s in regions:save_csv(Path(manifests[s]),splitrows[s])
    byid={r['id']:r for r in rows}
    for s,ids in official.items():save_csv(project/f'manifests/pie_author/{s}.csv',[byid[i] for i in ids])
    reportdir=project/'reports/pie_preparation';reportdir.mkdir(parents=True)
    shutil.copyfile(args.author_dataset_source, reportdir/'asanet_dataset.py.snapshot')
    audit=audit_splits(manifests,True)
    cfg=yaml.safe_load((project/'configs/pie.yaml').read_text())
    cfg.update(manifests=manifests,normalization=norm,label_map={i:i for i in range(6)},class_names=CLASSES,
               protocol='PIE_FILENAME_REGION_HOLDOUT_V1',strict_scene=True)
    (project/'configs/pie_regions.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
    report={'material_passport':{'mode':'run','artifact_type':'data_preparation','status':'VERIFIED_LOCAL_FILES',
            'input':str(root),'data_uploaded':False,'raw_data_modified':False},
            'protocol':cfg['protocol'],'regions':regions,'counts':{s:len(rs) for s,rs in splitrows.items()},
            'normalization_scope':'FINAL_TRAIN_ONLY','normalization':norm,'class_names_upstream':CLASSES,
            'class_zero_policy':'VALID_CLASS_NOT_IGNORED',
            'label_source_url':'https://github.com/whu-pzhang/ASANet/blob/main/src/dataset.py',
            'label_source_sha256':hashlib.sha256(source).hexdigest(),
            'author_split_counts':{s:len(ids) for s,ids in official.items()},
            'author_split_regions':{s:dict(Counter(byid[i]['scene'] for i in ids)) for s,ids in official.items()},
            'author_split_sha256':{s:hashlib.sha256((root/f'{s}.txt').read_bytes()).hexdigest() for s in official},
            'all_file_shapes':{k:[str(v) for v in vs] for k,vs in shapes.items()},
            'class_pixel_counts':{s:h.tolist() for s,h in hist.items()},
            'identical_triplet_pairs':duplicate_pairs,'rgb_files_with_georeferencing_tags':georeferenced,
            'split_audit':audit,'scope_limit':'Filename-region disjointness only; physical nonoverlap, adjacency, near duplicates and geographic generalization remain unverified. One region per split; not equivalent to official paper protocol.'}
    write_json(reportdir/'preparation.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
