import copy,json,gc
from pathlib import Path
import pytest,torch,yaml
from torch import nn
from rsbench.model import FPNHead
from rsbench_mechanism.backbone import state_hash
from rsbench_innovation.model import build,validate_config,METHODS
from rsbench_innovation import runtime

ROOT=Path(__file__).resolve().parents[1]
CONFIGS=ROOT/'configs/innovation/resnet18/pie/full'
def cfg(method='cmx_r18_fpn64',diagnostic=True):
    path=CONFIGS/f'{method}_seed2026.yaml'
    c=yaml.safe_load((path if path.exists() else CONFIGS/'cmx_r18_fpn64_seed2026.yaml').read_text())
    c['method']=method
    if method=='m2dino_r18_fpn64':c['fusion_variant']='PAPER_SPATIAL_GLM_V1'
    if method=='sigma_r18_fpn64':c['fusion_variant']='AUTHOR_CROMB_CONMB_CVSS12_R18_V1'
    if method=='asd_r18_fpn64':c['fusion_variant']='AUTHOR_SACM5_SDA_FLATTEN_V1'
    from rsbench_innovation.four_1031 import VARIANTS as OLD_VARIANTS
    from rsbench_innovation.frequency_1102 import VARIANTS as NEW_VARIANTS
    from rsbench_innovation.mamba2_1102 import VARIANTS as MAMBA2_VARIANTS
    VARIANTS={**OLD_VARIANTS,**NEW_VARIANTS,**MAMBA2_VARIANTS}
    if method.removesuffix('_r18_fpn64') in VARIANTS:c['fusion_variant']=VARIANTS[method.removesuffix('_r18_fpn64')]
    if diagnostic:c.update(purpose='graph_check',backbone_checkpoint=None,train_crop=64,mechanism={'image_size':64,**({'mcrm_ratio':1.} if method=='mobanet_r18_fpn64' else {})})
    if method=='mrfs_r18_fpn64':c['mechanism']['input_normalization']=copy.deepcopy(c['normalization'])
    if method in {'miefnet_r18_fpn64','msffnet_r18_fpn64','affnet_r18_fpn64'}:c.update(train_crop=256,eval_tile_size=256,mechanism={'image_size':256})
    return c

def test_all_thirty_configs_validate_and_common_conditions():
    paths=list(CONFIGS.glob('*_seed202*.yaml'));assert len(paths)==30
    sig=[]
    for p in paths:
        c=yaml.safe_load(p.read_text());validate_config(c)
        sig.append(runtime.executed_comparison_signature(c,{'splits':{'manifest_sha256':{}},'fingerprint_sha256':c['data_fingerprint_sha256']}))
    assert len(set(sig))==1

@pytest.mark.parametrize('change',[
 {'head':'paper_specific'}, {'fusion_stages':[2]}, {'feedback':False},
 {'loss_group':'paper_aux_ce'},{'task':'patch_classification'}, {'microbatch':1},
 {'train_tail_policy':'keep'}, {'extra_external_encoder':True},
 {'class_weights':[1]*6},{'mechanism':{'image_size':64,'unknown':True}},
 {'mechanism':{'image_size':64.5}}, {'train_crop':256}])
def test_reject_unimplemented_and_legacy_switches(change):
    c=cfg();c.update(change)
    with pytest.raises(ValueError):validate_config(c)

def test_mcrm_ratio_must_really_activate_both_modalities():
    c=cfg('mobanet_r18_fpn64')
    for value in (.25,.5,0,2,False):
        bad=copy.deepcopy(c);bad['mechanism']['mcrm_ratio']=value
        with pytest.raises(ValueError):validate_config(bad)

@pytest.mark.parametrize('method',sorted(METHODS))
def test_exact_common_head_and_no_author_prediction_modules(method):
    torch.set_num_threads(2);m=build(cfg(method))
    assert type(m.head) is FPNHead
    with torch.random.fork_rng():
        torch.manual_seed(2028);reference=FPNHead(6,64)
    assert state_hash(m.head)==state_hash(reference)
    assert m.head.predict.in_channels==256 and m.head.predict.out_channels==6
    assert not any(isinstance(x,FPNHead) for x in m.fusion.modules())
    prohibited={'UPerHead','FCNAuxHead','DecoderCup','SegmentationHead','DecoderHead','ASPP','_FCNHead','SourceDecoder'}
    assert not any(type(x).__name__ in prohibited for x in m.fusion.modules())
    # The fixed host contains all original BasicBlocks with original strides.
    for host in (m.encoders.opt,m.encoders.sar):
        assert [len(x) for x in host.stages]==[2,2,2,2]
        assert host.stages[3][0].conv1.stride==(2,2)
    assert sum(v['params'] for v in m.parameter_breakdown().values())==sum(p.numel() for p in m.parameters())
    del m;gc.collect()

def test_old_sources_unchanged():
    import hashlib
    before=json.loads((ROOT/'reports/innovation_r18_fpn64_20261022/existing_source_before.json').read_text())
    for name,sha in before.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha,name

def test_singleton_guard_before_bn_mutation():
    m=build(cfg());before=state_hash(m.encoders)
    with pytest.raises(ValueError):m(torch.randn(1,3,64,64),torch.randn(1,1,64,64))
    assert state_hash(m.encoders)==before

def test_train_tail_dropped_but_validation_preserved(monkeypatch):
    class D(torch.utils.data.Dataset):
        def __init__(self,*args,**kwargs):pass
        def __len__(self):return 3
        def __getitem__(self,i):return torch.zeros(3,64,64),torch.zeros(1,64,64),torch.zeros(64,64,dtype=torch.long),str(i)
    monkeypatch.setattr(runtime,'PairedDataset',D)
    c=cfg();c.update(workers=0,manifests={'train':'unused','val':'unused'})
    assert sum(len(t) for _,_,t,_ in runtime.make_loader(c,'train'))==2
    assert sum(len(t) for _,_,t,_ in runtime.make_loader(c,'val'))==3

def test_true_accumulated_main_and_sampleweighted_regularizer():
    class Toy(nn.Module):
        def __init__(self):super().__init__();self.w=nn.Parameter(torch.tensor(.4))
        def forward(self,a,b):return torch.stack((a[:,0]*self.w,-a[:,0]*self.w),1)
        def objective_denominators(self,t):return {'main':int((t!=255).sum()),'fusion':len(t)}
        def loss_components(self,y,t):
            ce=torch.nn.functional.cross_entropy(y,t,ignore_index=255,reduction='sum')
            return {'main':(ce,int((t!=255).sum()),1.),'fusion':(self.w.square()*len(t),len(t),1.)}
    a=torch.randn(6,1,2,2);b=torch.zeros_like(a);t=torch.zeros(6,2,2,dtype=torch.long);t[0]=255;t[3,0]=255
    loader=[(a[:2],b[:2],t[:2],None),(a[2:4],b[2:4],t[2:4],None),(a[4:],b[4:],t[4:],None)]
    left,right=Toy(),Toy();opt=torch.optim.SGD(left.parameters(),lr=.1)
    stats=runtime.train_epoch({'classes':2,'accumulation_steps':8,'amp':False,'grad_clip':None},left,loader,opt)
    opt2=torch.optim.SGD(right.parameters(),lr=.1)
    (torch.nn.functional.cross_entropy(right(a,b),t,ignore_index=255)+right.w.square()).backward();opt2.step()
    torch.testing.assert_close(left.w,right.w)
    assert stats['samples']==6 and stats['optimizer_steps']==1

def test_shared_head_mcrm_no_hard_pixels_zero_and_ignore_safe():
    # Loss-only fixture tests the exact full-model method without extra heads.
    m=object.__new__(__import__('rsbench_innovation.model',fromlist=['InnovationModel']).InnovationModel)
    nn.Module.__init__(m);m.config={'classes':2};m.method='mobanet_r18_fpn64'
    m.aux_loss=torch.tensor(0.,requires_grad=True);m.training=True
    y=torch.tensor([[[[3.,3.]],[[0.,0.]]]],requires_grad=True)
    m._aux_logits={'opt':y.clone(),'sar':y.clone()}
    target=torch.tensor([[[0,255]]])
    parts=m.loss_components(y,target)
    assert parts['fusion'][0].item()==0
    sum(v/(n if n else 1)*w for v,n,w in parts.values()).backward()
    assert torch.isfinite(y.grad).all()

