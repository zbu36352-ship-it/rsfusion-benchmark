"""Explicit adaptation identities and compatibility; not native-paper rankings."""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Entry:
    id: str
    paper: str
    grade: str
    group: str
    backbone_support: tuple = ('swin_t','resnet18')
    task: str = 'segmentation'


CATALOG = {x.id:x for x in [
    Entry('rgb','single optical baseline','baseline','baseline'),
    Entry('sar','single SAR baseline','baseline','baseline'),
    Entry('mean','paired four-scale mean','baseline','baseline'),
    Entry('concat','paired four-scale concat1x1','baseline','baseline'),
    Entry('cmx','CMX FRM+FFM','A','stage_feedback'),
    Entry('asanet','ASANet SFM+CFM','A','stage_feedback'),
    Entry('sa_gate','SA-Gate','B','stage_feedback'),
    Entry('pad_struct','PAD no constraint','A','stage_readout'),
    Entry('pad_reg','PAD with source constraint','A','training_supplement'),
    Entry('cmf_ms4','CMFNet multiscale4','B','joint_pyramid'),
    Entry('ftrans_sff_mba','FTransUNet SFF+12layer bridge','B','stage_bridge'),
    Entry('phf_amf_iconvgru','PHFNet SE/AMF/iConvGRU','B','recurrent_pyramid'),
    Entry('mcf_mc_ss2d','MCF-Mamba eight-path','A','selective_scan'),
    Entry('msf_spatial','MSFMamba spatial subset','C','exploratory_scan'),
    Entry('m3_crossscan','M3amba crossscan without CLIP','C','exploratory_scan'),
    Entry('m2_hm3e_glm','M2-DINO adapted blocks/GLM','B','block_readout',('swin_t',)),
    Entry('moba_cpia_dgfm','MoBa released-code CPIA/DGFM','B','block_readout',('swin_t',)),
    Entry('mf_mmadapter','MFNet MMAdapter','B','block_readout',('swin_t',)),
    Entry('mf_mmlora','MFNet MMLoRA','B','block_readout',('swin_t',)),
    Entry('mft_query','MFT query patch transfer','C','patch_query',('swin_t','resnet18'),'patch_classification'),
]}


def validate_config(cfg):
    if cfg.get('protocol_version') == 'FAITHFUL_FUSION_R18_V1':
        from rsbench_faithful.model import validate_config as faithful_validate
        faithful_validate(cfg)
        return Entry(cfg['method'], 'complete fusion transfer with disclosed interfaces', 'adapted', 'paper_specific', ('resnet18',), cfg['task'])
    if cfg.get('method') not in CATALOG: raise ValueError('Unknown explicit mechanism identity')
    entry=CATALOG[cfg['method']]
    if cfg.get('backbone','swin_t') not in entry.backbone_support: raise ValueError('Method has no declared adapter for this backbone')
    task=cfg.get('task','segmentation')
    if task!=entry.task and not(entry.id in {'rgb','sar','mean','concat'} and task=='patch_classification'):
        raise ValueError('Task not compatible; dense and patch rankings are separate')
    if cfg.get('seed',2026) not in (2026,2027,2028): raise ValueError('Protocol seeds are 2026/2027/2028')
    if cfg.get('fusion_stages') is not None or cfg.get('feedback') is not None:
        raise ValueError('Legacy U switches are not a mechanism schedule; use explicit mechanism options')
    if cfg.get('training_group','full') not in ('full','frozen'): raise ValueError('Unknown training state')
    if cfg.get('purpose','graph_check') not in ('graph_check','benchmark'): raise ValueError('Unknown purpose')
    if task=='patch_classification' and cfg.get('label_scope')!='patch_center':
        raise ValueError('Patch comparison requires explicit patch_center label scope')
    if cfg.get('backbone_checkpoint') is None and cfg.get('purpose')!='graph_check':
        raise ValueError('Actual data benchmark needs pinned pretrained backbone')
    if cfg.get('loss_group')=='m2_sobel' and entry.id!='m2_hm3e_glm': raise ValueError('Named Sobel supplement restricted to M2 adaptation')
    if entry.id=='pad_reg' and cfg.get('loss_group')!='mechanism_regularized': raise ValueError('PAD-reg loss identity mismatch')
    if entry.id!='pad_reg' and cfg.get('loss_group')=='mechanism_regularized': raise ValueError('No other regularized training package certified')
    if cfg.get('mechanism',{}).get('mcrm') or cfg.get('loss_group')=='mcrm':
        if entry.id!='moba_cpia_dgfm' or cfg.get('loss_group')!='mcrm' or not cfg.get('mechanism',{}).get('mcrm'):
            raise ValueError('MCRM requires explicit MoBa method, loss_group=mcrm, and mcrm=true')
        opts=cfg.get('mechanism',{}).get('mcrm_options',{})
        if not opts.get('strict_balanced_batch',True):raise ValueError('Benchmark MCRM forbids silent no-mask batches')
        if int(int(cfg.get('microbatch',2))*float(opts.get('ratio',.25)))<2:
            raise ValueError('MCRM needs at least two selected samples per microbatch; default ratio requires microbatch8')
    allowed={'image_size'}
    options={
      'cmx':{'feedback','fusion_heads','heads'},'asanet':{'feedback'},'sa_gate':{'feedback'},
      'pad_struct':{'feedback'},'pad_reg':{'feedback'},
      'mcf_mc_ss2d':{'feedback','scan_backend'},'msf_spatial':{'feedback','scan_backend'},
      'm3_crossscan':{'feedback','scan_backend','forward_type'},
      'm2_hm3e_glm':{'rank','tasc_forward'},'moba_cpia_dgfm':{'code_variant','ratio','mcrm','mcrm_options'},
      'mf_mmlora':{'rank','alpha'},'mft_query':{'task'}}
    unexpected=set(cfg.get('mechanism',{}))-allowed-options.get(entry.id,set())
    if unexpected:raise ValueError('Unknown/ignored mechanism options: '+','.join(sorted(unexpected)))
    if cfg.get('optimizer','AdamW')!='AdamW':raise ValueError('Only declared AdamW runtime implemented')
    if cfg.get('scheduler','poly0.9_per_successful_update')!='poly0.9_per_successful_update':raise ValueError('Only declared poly update scheduler implemented')
    if cfg.get('head','FPN64')!='FPN64':raise ValueError('Fixed head cannot be replaced inside common table')
    if 'loss' in cfg:raise ValueError('Use explicit loss_group; arbitrary loss config is not executed')
    if cfg.get('extra_external_encoder',False):raise ValueError('External encoder not allowed in common-input table')
    return entry


def comparison_signature(cfg):
    import hashlib,json
    from pathlib import Path
    split={k:hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in cfg.get('manifests',{}).items()}
    keys=('dataset','task','label_scope','backbone','backbone_checkpoint','training_group','loss_group',
          'train_crop','microbatch','accumulation_steps','epochs','lr','weight_decay','normalization',
          'label_map','classes','data_fingerprint_sha256','amp','grad_clip','amp_init_scale','strict_scene',
          'pretrained_resource_group','extra_external_encoder','metric_scope','poly_power','eval_batch_size')
    value={k:cfg.get(k) for k in keys}
    if cfg.get('protocol_version') == 'FAITHFUL_FUSION_R18_V1':
        value.update(protocol_version=cfg['protocol_version'], head=cfg['head'],
                     query_sampling=cfg.get('query_sampling'), mechanism=cfg.get('mechanism'))
    value['actual_split_sha256']=split or cfg.get('split_sha256')
    value['initialization_policy']='fixed:'+str(cfg['init_seed']) if 'init_seed' in cfg else 'run_seed'
    value['optimizer']=cfg.get('optimizer','AdamW')
    value['scheduler']=cfg.get('scheduler','poly0.9_per_successful_update')
    value['augmentation']='paired_crop_hflip_vflip_per_sample_epoch_seed_v1'
    if cfg.get('protocol_version')=='FAITHFUL_FUSION_R18_V1' and cfg['method']=='mft_patch_r18':
        value['augmentation']='paired_full_tile_hflip_vflip_then_query_v1'
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
