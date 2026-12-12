"""Resume must preserve completed experiments and reject altered checkpoints."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('extra8_resume',ROOT/'tools/run_potsdam_extra8_serial.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
ORIGINAL=ROOT/'runs/potsdam_seed100_extra8_pilot1_full100_20261101_093337_138474'

class StoppedBeforeUnfinishedMethod(Exception): pass

@pytest.mark.parametrize('tampered',[False,True])
def test_resume_preserves_completed_without_launching_training(tmp_path,monkeypatch,capsys,tampered):
    items=module.load_items(ROOT)
    run=tmp_path/'runs'/ORIGINAL.name
    run.mkdir(parents=True)
    shutil.copy(ORIGINAL/'plan.json',run/'plan.json')
    for method,_,_ in items[:4]:
        target=run/'full'/method
        target.mkdir(parents=True)
        for name in ['receipt.json','config.json']:
            shutil.copy(ORIGINAL/'full'/method/name,target/name)
        if tampered and method==items[0][0]:
            (target/'best.pt').write_bytes(b'altered checkpoint')
        else:
            (target/'best.pt').symlink_to(ORIGINAL/'full'/method/'best.pt')
        (run/'configs').mkdir(exist_ok=True)
        shutil.copy(ORIGINAL/'configs'/f'{method}_seed100.yaml',run/'configs'/f'{method}_seed100.yaml')
        (run/'efficiency').mkdir(exist_ok=True)
        shutil.copy(ORIGINAL/'efficiency'/f'{method}_amp256.json',run/'efficiency'/f'{method}_amp256.json')
    monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(module,'load_items',lambda root:items)
    monkeypatch.setattr(module,'wait_installation',lambda:None)
    monkeypatch.setattr(module,'installation',lambda:{'status':'INSTALLED'})
    def forbidden(*args,**kwargs):
        pytest.fail('Completed method must not launch a training/profile process')
    monkeypatch.setattr(module.subprocess,'Popen',forbidden)
    from rsbench_innovation import runtime
    def stop(path,value):
        assert value['method']=='cfformer_r18_fpn64'
        assert len(value['completed'])==4
        raise StoppedBeforeUnfinishedMethod()
    monkeypatch.setattr(runtime,'write_json',stop)
    monkeypatch.setattr(sys,'argv',['extra8','--resume-run',str(run),'--cfformer-amp-init-scale','512'])
    with pytest.raises(AssertionError if tampered else StoppedBeforeUnfinishedMethod):
        module.main()
    if not tampered:
        assert capsys.readouterr().out.count('Preserved completed method:')==4
