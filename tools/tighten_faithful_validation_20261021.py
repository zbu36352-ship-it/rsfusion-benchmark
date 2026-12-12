from pathlib import Path
root=Path('/root/projects/rsfusion-benchmark')
p=root/'rsbench_faithful/model.py';s=p.read_text()
s=s.replace("    forbidden={'fusion_stages','feedback','loss','extra_external_encoder'}\n    if any(k in cfg and cfg[k] not in (None,False) for k in forbidden):", "    forbidden={'fusion_stages','feedback','loss'}\n    if any(k in cfg and cfg[k] is not None for k in forbidden) or cfg.get('extra_external_encoder',False):")
s=s.replace("    if patch:\n        q=", "    if patch:\n        context=int(cfg.get('mechanism',{}).get('query_patch_size',size))\n        if context<64 or context%32:raise ValueError('Nondegenerate tokenizer requires patch multiple32 >=64')\n        if context!=size:raise ValueError('query_patch_size must equal registered image_size/train_crop')\n        q=")
p.write_text(s)
p=root/'tests_faithful/test_integration.py';s=p.read_text();s+='''

@pytest.mark.parametrize('flag', ['feedback','fusion_stages','loss'])
def test_false_legacy_switch_is_not_silently_ignored(flag):
    cfg=config('phf_full_r18');cfg[flag]=False
    with pytest.raises(ValueError,match='Legacy'):validate_config(cfg)

def test_query_context_must_match_registered_patch_size():
    cfg=config('mft_patch_r18');cfg['mechanism']['query_patch_size']=128
    with pytest.raises(ValueError,match='query_patch_size'):validate_config(cfg)
''';p.write_text(s)
print('Closed silent legacy options and mismatched patch context')
