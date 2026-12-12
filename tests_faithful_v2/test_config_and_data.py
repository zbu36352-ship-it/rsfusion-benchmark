from pathlib import Path
import pytest,torch,yaml
from rsbench_faithful_v2.model import validate_config,FaithfulModel

ROOT=Path(__file__).resolve().parents[1]
def cfg(name='pad_full_r18'):
    return yaml.safe_load((ROOT/f'configs/faithful_v2/resnet18/pie/full/{name}_seed2026.yaml').read_text())

def test_all_eighteen_registered_configs_validate():
    configs=list((ROOT/'configs/faithful_v2/resnet18/pie/full').glob('*.yaml'))
    assert len(configs)==18
    for p in configs:validate_config(yaml.safe_load(p.read_text()))

@pytest.mark.parametrize('key,value',[('train_tail_policy','keep_last'),('microbatch',1),('loss_group','structure_ce'),('classes',True)])
def test_no_silent_missing_loss_singleton_or_invalid_contract(key,value):
    c=cfg();c[key]=value
    with pytest.raises(ValueError):validate_config(c)

def test_explicit_tail_policy_is_executed_without_validation_sample_drop(monkeypatch):
    from rsbench_faithful_v2 import runtime
    class Data:
        def __len__(self):return 3
        def __getitem__(self,i):return torch.zeros(3,64,64),torch.zeros(1,64,64),torch.zeros(64,64,dtype=torch.long),str(i)
    monkeypatch.setattr(runtime,'PairedDataset',lambda *a,**k:Data())
    c=cfg();c['workers']=0
    train=runtime.make_loader(c,'train');val=runtime.make_loader(c,'val')
    assert train.drop_last and sum(len(batch[0]) for batch in train)==2
    assert not val.drop_last and sum(len(batch[0]) for batch in val)==3

def test_pretrained_all_host_tensors_preserved_after_fusion_construction():
    from rsbench_mechanism.backbone import EncoderPair
    c=cfg('cmx_full_r18');torch.set_num_threads(2)
    reference=EncoderPair('resnet18',c['init_seed'],c['backbone_checkpoint'])
    actual=FaithfulModel(c)
    for name,value in reference.state_dict().items():torch.testing.assert_close(actual.encoders.state_dict()[name],value,rtol=0,atol=0)
