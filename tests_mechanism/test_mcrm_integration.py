import copy
import torch
from rsbench_mechanism.model import build

def test_mcrm_shared_swin_train_and_inference_graph_are_separate():
    torch.set_num_threads(2)
    cfg=dict(method='moba_cpia_dgfm',backbone='swin_t',classes=6,purpose='graph_check',seed=2026,microbatch=8,loss_group='mcrm',mechanism={'code_variant':'released_dinov2_direct_prompt','mcrm':True})
    model=build(cfg)
    a=torch.randn(8,3,64,64);b=torch.randn(8,1,64,64)
    output=model(a,b)
    loss=model.loss_from_logits(output,torch.randint(0,6,(8,64,64)))
    loss.backward()
    assert torch.isfinite(loss)
    assert model.mcrm.opt_head.predict.weight.grad is not None
    assert model.mcrm.sar_head.predict.weight.grad is not None
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    controlcfg=copy.deepcopy(cfg);controlcfg['loss_group']='structure_ce';controlcfg['mechanism'].pop('mcrm')
    control=build(controlcfg).eval();model.eval()
    calls=[]
    handle=model.mcrm.opt_head.register_forward_hook(lambda *args:calls.append(True))
    with torch.no_grad():torch.testing.assert_close(model(a[:1],b[:1]),control(a[:1],b[:1]),rtol=0,atol=0)
    assert calls==[]
    handle.remove()
