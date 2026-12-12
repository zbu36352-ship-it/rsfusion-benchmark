"""Author operator parity, topology, CMSS loss/masks, common recipes and counting oracles."""
import copy,math
from pathlib import Path
import numpy as np
import pytest,torch,yaml
from rsbench_innovation.mamba2_1102 import ScanBridge,declarations,mcf_source,CMSSPretrainer,VARIANTS,mamba1_class
from rsbench_innovation.model import build,validate_config
from rsbench_innovation.flops_ops import Counter
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)

def recipe(name,dataset='whu',side=None):
 c=yaml.safe_load((ROOT/f'configs/innovation/resnet18/{dataset}/full/{name}_r18_fpn64_seed100.yaml').read_text())
 if side:c.update(purpose='graph_check',backbone_checkpoint=None,train_crop=side,eval_tile_size=side,mechanism={'image_size':side},experiment_cohort='DIAGNOSTIC')
 return c

def reference(u,delta,A,B,C,D=None,z=None,delta_bias=None,delta_softplus=True,backend=None,return_last_state=False):
 # Independent mathematical recurrence, intentionally without production/custom-autograd bridge.
 if B.ndim==3:B=B.unsqueeze(1)
 if C.ndim==3:C=C.unsqueeze(1)
 batch,channels,length=u.shape;groups=B.shape[1];width=channels//groups
 dt=delta+delta_bias[None,:,None]
 if delta_softplus:dt=torch.nn.functional.softplus(dt)
 state=u.new_zeros(batch,channels,A.shape[-1]);outputs=[]
 for i in range(length):
  bt=B[...,i].repeat_interleave(width,dim=1);ct=C[...,i].repeat_interleave(width,dim=1)
  state=torch.exp(dt[...,i,None]*A[None])*state+dt[...,i,None]*bt*u[...,i,None]
  outputs.append((state*ct).sum(-1)+D[None]*u[...,i])
 out=torch.stack(outputs,-1)
 if z is not None:out=out*torch.nn.functional.silu(z)
 return out

@pytest.mark.parametrize('groups',[1,4,8])
def test_bridge_matches_independent_recurrence_and_all_gradients(groups):
 torch.manual_seed(100);bridge=ScanBridge();B,D,L,N=2,groups*2,9,3
 inputs=[torch.randn(B,D,L),torch.randn(B,D,L),-torch.rand(D,N),torch.randn(B,groups,N,L),torch.randn(B,groups,N,L),torch.randn(D),torch.randn(D)]
 left=[x.requires_grad_() for x in inputs];right=[x.detach().clone().requires_grad_() for x in inputs]
 a=bridge.scan(*left);b=reference(*right[:6],delta_bias=right[6]);torch.testing.assert_close(a,b)
 a.square().mean().backward();b.square().mean().backward()
 for x,y in zip(left,right):torch.testing.assert_close(x.grad,y.grad,rtol=1e-4,atol=1e-5)

def test_entire_mcf_module_matches_source_independent_scan_forward_and_gradients():
 bridge=ScanBridge();actual=mcf_source(bridge).MC_SS2D(d_model=16)
 native=declarations('mcfmamba','models/utils/_mcfmamba/fuionmamba.py',{'MC_SS2D'},{'mamba_init':mcf_source(bridge).mamba_init,'selective_scan_fn':reference}).MC_SS2D(d_model=16)
 native.load_state_dict(actual.state_dict());x=torch.randn(2,16,4,4,requires_grad=True);y=torch.randn_like(x,requires_grad=True);u=x.detach().clone().requires_grad_();v=y.detach().clone().requires_grad_()
 a=actual(x,y);b=native(u,v);torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-4)
 a.square().mean().backward();b.square().mean().backward()
 for l,r in [(x,u),(y,v),*zip(actual.parameters(),native.parameters())]:torch.testing.assert_close(l.grad,r.grad,atol=2e-5,rtol=1e-3)

def test_fmt_joint_mamba_direction_lengths_and_native_mamba1_parity():
 bridge=ScanBridge();Mamba=mamba1_class(bridge)
 src=declarations('fmtunet','model/resnet_skip.py',{'scan_joint_mamba','merge_joint_mamba','JointMambaFusion'},{'Mamba':Mamba})
 m=src.JointMambaFusion(16,step_size=2);lengths=[];handles=[mod.register_forward_pre_hook(lambda mod,args:lengths.append(args[0].shape[1])) for mod in m.mamba_layers]
 x=torch.randn(2,16,8,8,requires_grad=True);y=torch.randn_like(x,requires_grad=True);out=m(x,y);out.mean().backward()
 for h in handles:h.remove()
 assert lengths==[32,16,32,16];assert x.grad is not None and y.grad is not None
 # Canonical Mamba uses identical convolution/projection; replace only its recurrence for independent oracle.
 oracle=mamba1_class(reference)(d_model=16);oracle.load_state_dict(m.mamba_layers[0].state_dict())
 token=torch.randn(2,13,16,requires_grad=True);other=token.detach().clone().requires_grad_()
 a=m.mamba_layers[0](token);b=oracle(other);torch.testing.assert_close(a,b)
 a.square().mean().backward();b.square().mean().backward();torch.testing.assert_close(token.grad,other.grad)

def test_fmt_retains_native_gmm_depth_dimensions_mcab_and_optical_feedback():
 m=build(recipe('fmtunet',side=64)).eval();f=m.fusion
 assert len(f.smf)==4 and all(len(x.mamba_layers)==4 for x in f.smf)
 assert len(f.gmm.layer)==12
 assert [type(b).__name__ for b in f.gmm.layer]==['Block']*3+['HybridDeformableAttentionBlock']*6+['Block']*3
 assert f.gmm.layer[3].hybrid_attn.num_attention_heads==12
 assert f.gmm.layer[3].hidden_size==768
 assert len(f.mcab.msaa_modules)==3
 capture={};a=torch.randn(1,3,64,64);b=torch.randn(1,1,64,64)
 h1=f.smf[1].register_forward_hook(lambda mod,args,out:capture.__setitem__('smf1',out))
 h2=m.encoders.opt.stages[1].register_forward_pre_hook(lambda mod,args:capture.__setitem__('stage2in',args[0]))
 with torch.no_grad():out=m(a,b)
 h1.remove();h2.remove();assert capture['smf1'] is capture['stage2in'];assert out.shape==(1,7,64,64)

def test_cmss_complement_masks_source_loss_and_decoder_gradients():
 torch.manual_seed(100);np.random.seed(100);base=build(recipe('mcfmamba',side=64));model=CMSSPretrainer(base)
 a=torch.randn(2,3,64,64);b=torch.randn(2,1,64,64);out,loss,masks=model(a,b)
 torch.testing.assert_close(masks[0]+masks[1],torch.ones_like(masks[0]));assert masks[0].shape==(2,1,16,16)
 m1,m2=[m.repeat_interleave(4,2).repeat_interleave(4,3) for m in masks]
 Lmse=declarations('mcfmamba','modelers/_loss.py',{'Lmse'}).Lmse()
 expected=Lmse(out[:,:3]*m1,a*m1)+Lmse(out[:,3:]*m2,b*m2);torch.testing.assert_close(loss,expected)
 loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
 assert 'head' not in dict(model.named_modules())

@pytest.mark.parametrize('dataset',['whu','potsdam'])
@pytest.mark.parametrize('name',list(VARIANTS))
def test_common_recipes_and_explicit_variants(name,dataset):
 c=recipe(name,dataset);validate_config(c)
 assert (c['microbatch'],c['accumulation_steps'],c['seed'],c['epochs'],c['lr'])==(16,1,100,100,1e-4)
 c['fusion_variant']='UNLABELLED_APPROXIMATION'
 with pytest.raises(ValueError):validate_config(c)

def test_cmss_cannot_masquerade_as_same_budget_cohort():
 c=recipe('mcfmamba');c['cmss_pretraining']={'path':'not-a-real-checkpoint','sha256':'0'*64}
 with pytest.raises(ValueError):validate_config(c)
 from rsbench_innovation.cmss_1102 import prepare_finetune
 with pytest.raises((FileNotFoundError,ValueError)):prepare_finetune(recipe('mcfmamba'),'does-not-exist.pt')

def test_linear_upsample_reference_formula():
 x=torch.ones(2,3,4)
 with Counter() as counter:torch.nn.functional.interpolate(x,size=8,mode='linear',align_corners=False)
 result=counter.result();assert result['unsupported_count']==0
 assert sum(row['FLOPs'] for row in result['operator_ledger'])==3*(2*3*8)+2*2*8+4*8+1


def test_fmt_checkpointing_never_updates_decoder_batchnorm_twice():
 m=build(recipe('fmtunet',side=64));out=m(torch.randn(2,3,64,64),torch.randn(2,1,64,64))
 m.loss_from_logits(out,torch.zeros(2,64,64,dtype=torch.long)).backward()
 norms=[layer for layer in m.fusion.decoder.modules() if isinstance(layer,torch.nn.BatchNorm2d)]
 assert norms and all(int(layer.num_batches_tracked)==1 for layer in norms)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA parity runs only after existing training releases GPU')
@pytest.mark.parametrize('groups',[1,4,8])
def test_cuda_bridge_matches_reference_and_all_gradients(groups):
 bridge=ScanBridge();B,D,L,N=2,groups*2,11,16
 tensors=[torch.randn(B,D,L,device='cuda'),torch.randn(B,D,L,device='cuda'),-torch.rand(D,N,device='cuda'),torch.randn(B,groups,N,L,device='cuda'),torch.randn(B,groups,N,L,device='cuda'),torch.randn(D,device='cuda'),torch.randn(D,device='cuda')]
 if groups==1:tensors[3]=tensors[3].squeeze(1);tensors[4]=tensors[4].squeeze(1)
 x=[v.requires_grad_() for v in tensors];y=[v.detach().clone().requires_grad_() for v in tensors]
 a=bridge.scan(*x);b=reference(*y[:6],delta_bias=y[6]);torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-4)
 a.square().mean().backward();b.square().mean().backward()
 for left,right in zip(x,y):torch.testing.assert_close(left.grad,right.grad,rtol=1e-3,atol=1e-4)


def test_cmss_transfer_loads_encoder_and_fusion_but_keeps_common_head_initialization(tmp_path):
 from rsbench_innovation import runtime
 from rsbench_innovation.cmss_1102 import FORMAT,GROUP,VARIANT,train_signature
 from rsbench_mechanism.backbone import state_hash
 c=recipe('mcfmamba',side=64);base=build(c);expected_head=state_hash(base.head);pretrainer=CMSSPretrainer(base)
 with torch.no_grad():next(pretrainer.encoders.parameters()).add_(.25)
 # Synthetic serialization fixture ONLY: no training completion or accuracy receipt is produced.
 fixture={'format':FORMAT,'epoch_completed':99,'model':pretrainer.state_dict(),'synthetic_unit_test_fixture':True,
  'locks':{'source':runtime.source_lock(),'train_signature':train_signature(c),'data':runtime.data_identity(c)}}
 path=tmp_path/'synthetic_cmss_serialization_fixture.pt';torch.save(fixture,path)
 cfg=copy.deepcopy(c);cfg.update(cmss_pretraining={'path':str(path),'sha256':runtime.file_sha(path)},fusion_variant=VARIANT,pretrained_resource_group=GROUP,experiment_cohort='MCFMAMBA_CMSS100_THEN_CE100_EXTRA_BUDGET')
 transferred=build(cfg)
 assert state_hash(transferred.head)==expected_head
 assert state_hash(transferred.encoders)==state_hash(pretrainer.encoders)
 assert transferred.fusion.metadata['fusion_pretrained'] is True
 assert transferred.fusion.metadata['cmss_pretraining']['same_budget_main_cohort'] is False
