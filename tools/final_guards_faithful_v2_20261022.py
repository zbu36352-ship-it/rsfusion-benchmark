from pathlib import Path
import yaml
root=Path('/root/projects/rsfusion-benchmark')
p=root/'rsbench_faithful_v2/model.py';s=p.read_text()
s=s.replace("    if cfg['method']=='esanet_full_r18':\n        w=", "    if cfg['method']!='esanet_full_r18' and any(k in cfg for k in ['class_weights','class_weight_policy','class_weights_record']):\n        raise ValueError('class weight options are only implemented for ESANet; cannot silently ignore')\n    if cfg['method']=='esanet_full_r18':\n        w=")
s=s.replace('value/max(denom,1)*weight','value/(denom if denom>0 else 1)*weight')
p.write_text(s)
p=root/'rsbench_faithful_v2/runtime.py';s=p.read_text()
s=s.replace('value/max(denominator[name],1)*weight','value/(denominator[name] if denominator[name]>0 else 1)*weight')
s=s.replace('totals[name]/max(counts[name],1)','totals[name]/(counts[name] if counts[name]>0 else 1)')
s=s.replace("    external['torchvision_version']=torchvision.__version__", """    from mmcv.cnn import ConvModule
    from mmengine.model import BaseModule
    import mmcv,mmengine
    external['mmcv_version']=mmcv.__version__
    external['mmengine_version']=mmengine.__version__
    for dependency,cls in [('mmcv_ConvModule',ConvModule),('mmengine_BaseModule',BaseModule),('torch_SyncBatchNorm',torch.nn.SyncBatchNorm)]:
        dependency_file=Path(inspect.getsourcefile(cls))
        external[dependency]={'path':str(dependency_file),'sha256':file_sha(dependency_file)}
    external['torchvision_version']=torchvision.__version__""")
s=s.replace("    validate(cfg)\n    if device.type!='cuda'", "    validate(cfg)\n    if size!=int(cfg.get('mechanism',{}).get('image_size',256)):\n        raise ValueError('Profile size differs from registered fixed fusion spatial contract; no implicit resolution adaptation')\n    if device.type!='cuda'")
p.write_text(s)
for p in (root/'configs/faithful_v2/resnet18/pie/full').glob('pad_paperloss*.yaml'):
 x=yaml.safe_load(p.read_text());x['amp']=False
 x['numerical_policy']='unaveraged paper Frobenius objective can be much larger; FP32 pilot required before any AMP recipe'
 p.write_text(yaml.safe_dump(x,sort_keys=False))
print('Exact weighted denominators, dependency locks, fixed-size profiling and paper-loss FP32 recipe registered')
