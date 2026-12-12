import copy
from pathlib import Path
import pytest
import torch
from torch.nn import functional as F
import yaml
from rsbench_innovation.five_1031 import MSE,boundary_targets,DCIFInnovation,WIDTHS
from rsbench_innovation.model import validate_config

torch.set_num_threads(2)
ROOT=Path(__file__).resolve().parents[1]


def test_mse_forward_and_all_gradients_independent_formula():
    torch.manual_seed(100);m=MSE(4).double()
    a=torch.randn(2,4,3,5,dtype=torch.double,requires_grad=True);b=torch.randn_like(a,requires_grad=True)
    x=torch.cat((a,b),1);pooled=x.sum((2,3))/15
    w=torch.sigmoid(F.linear(F.relu(F.linear(pooled,m.fc1.weight,m.fc1.bias)),m.fc2.weight,m.fc2.bias))
    ref=a+F.conv2d(x*w[:,:,None,None],m.reduce.weight,m.reduce.bias)
    actual=m(a,b);torch.testing.assert_close(actual,ref)
    args=(a,b,*m.parameters());weight=torch.randn_like(actual)
    ga=torch.autograd.grad((actual*weight).sum(),args,retain_graph=True)
    gb=torch.autograd.grad((ref*weight).sum(),args)
    for u,v in zip(ga,gb):torch.testing.assert_close(u,v)


@pytest.mark.parametrize('batch', [1, 2, 16])
def test_dcif_paper_paim_formula_gradients_and_sample_independence(batch):
    torch.manual_seed(100)
    m=DCIFInnovation(7,dict(image_size=256));block=m.interact[0].double()
    assert m.metadata['fusion_variant']=='PAPER_PAIM_SIGMOID_CHANNEL_SPLIT_V1'
    a=torch.randn(batch,64,3,5,dtype=torch.double,requires_grad=True);b=torch.randn_like(a,requires_grad=True)
    def weights(layer, descriptors):
        hidden=F.relu(F.conv2d(descriptors,layer.mlp[0].weight,layer.mlp[0].bias))
        return torch.sigmoid(F.conv2d(hidden,layer.mlp[2].weight,layer.mlp[2].bias))
    joint=torch.cat((a,b),1)
    wc=weights(block.channel_weights,torch.cat((joint.mean((2,3),keepdim=True),joint.amax((2,3),keepdim=True)),1))
    ws=weights(block.spatial_weights,torch.cat((joint.mean(1,keepdim=True),joint.amax(1,keepdim=True)),1))
    ca,cb=block.channel_weights(a,b)
    torch.testing.assert_close(ca,a*wc[:,:64]);torch.testing.assert_close(cb,b*wc[:,64:])
    sa,sb=block.spatial_weights(a,b)
    torch.testing.assert_close(sa,a*ws[:,:1]);torch.testing.assert_close(sb,b*ws[:,1:])
    assert (wc>0).all() and (wc<1).all() and wc.std()>0
    assert (ws>0).all() and (ws<1).all() and ws.std()>0
    def gate(layer,x,y):
        w=torch.sigmoid(F.conv2d(torch.cat((x,y),1),layer.gate[0].weight,layer.gate[0].bias))
        return x*w+y*(1-w)
    ref=gate(block.gfm,gate(block.gfm_op,a*wc[:,:64],a*ws[:,:1]),
                      gate(block.gfm_sar,b*wc[:,64:],b*ws[:,1:]))
    actual=block(a,b);torch.testing.assert_close(actual,ref)
    args=(a,b,*block.parameters());weight=torch.randn_like(actual)
    ga=torch.autograd.grad((actual*weight).sum(),args,retain_graph=True)
    gb=torch.autograd.grad((ref*weight).sum(),args)
    for u,v in zip(ga,gb):torch.testing.assert_close(u,v)
    grads=dict(zip(dict(block.named_parameters()),ga[2:]))
    for prefix in ('channel_weights.mlp.','spatial_weights.mlp.'):
        selected=[v for k,v in grads.items() if k.startswith(prefix)]
        assert selected and all(torch.isfinite(v).all() for v in selected)
        assert sum(v.abs().sum() for v in selected)>0
    # No sample's gates may depend on batch position or another sample's weights.
    order=torch.arange(batch-1,-1,-1)
    torch.testing.assert_close(block(a[order],b[order]),actual[order])
    for index in range(batch):
        torch.testing.assert_close(block(a[index:index+1],b[index:index+1]),actual[index:index+1])


def test_boundary_void_no_artificial_edges_or_empty_divide():
    t=torch.tensor([[[0,0,1],[0,255,1],[0,0,1]]])
    boundary,valid=boundary_targets(t)
    assert not valid[0,1,1] and not valid[0,1,0] and not valid[0,0,1]
    assert boundary[0,0,1] and boundary[0,0,2]
    e,v=boundary_targets(torch.zeros(2,3,5,dtype=torch.long))
    assert not e.any() and v.all()


@pytest.mark.parametrize('dataset',['whu','potsdam'])
def test_common_recipes_unchanged_except_method_and_status(dataset):
    d=ROOT/f'configs/innovation/resnet18/{dataset}/full'
    base=yaml.safe_load((d/'concat_r18_fpn64_seed100.yaml').read_text())
    for name in ('ddhrnet','catnet','dcifnet'):
        cfg=yaml.safe_load((d/f'{name}_r18_fpn64_seed100.yaml').read_text());validate_config(cfg)
        for key,value in base.items():
            if key not in {'method','recipe_status','adaptation_status'}:assert cfg[key]==value,(name,key)
        assert cfg['microbatch']==16 and cfg['accumulation_steps']==1 and cfg['seed']==cfg['init_seed']==100
        assert cfg['recipe_status']=='PILOT_REQUIRED'


def test_source_provenance_is_immutable():
    from rsbench_innovation.five_1031 import checked
    for name in ('ddhrnet','catnet','dcifnet'):assert len(checked(name)['commit'])==40


