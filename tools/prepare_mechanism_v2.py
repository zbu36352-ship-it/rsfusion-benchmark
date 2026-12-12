"""Generate a separate, explicitly versioned audit-revision experiment matrix."""
from pathlib import Path
import copy, hashlib, json, sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsbench_mechanism_v2.catalog import IMPLEMENTATION_VERSION, validate_config
from rsbench_mechanism_v2.runtime import _prepare_training

MAIN = ['rgb','sar','mean','concat','cmx','asanet','sa_gate','pad_struct','cmf_ms4','phf_amf_iconvgru']
CASES = [(m,m,'common_ce_package',{}) for m in MAIN] + [
    ('pad_reg','pad_reg','paired_loss_supplement',{}),
    ('mean_ln','mean_ln','normalization_control',{}),
    ('cmx_no_feedback','cmx','feedback_control',{'feedback':False}),
    ('asanet_no_feedback','asanet','feedback_control',{'feedback':False}),
    ('sa_gate_no_feedback','sa_gate','feedback_control',{'feedback':False}),
    ('phf_amf','phf_amf','recurrent_decoder_control',{}),
    ('cmf_cross_ms4','cmf_cross_ms4','cross_self_control',{}),
    ('cmx_micro4','cmx','physical_batch_sensitivity',{}),
    ('asanet_micro4','asanet','physical_batch_sensitivity',{}),
]


def main():
    jobs=[]
    for backbone in ('swin_t','resnet18'):
        for dataset in ('pie','whu'):
            for case,method,role,options in CASES:
                for seed in (2026,2027,2028):
                    original = ROOT/f'configs/mechanism/{backbone}/{dataset}/full/{method if method in MAIN or method=="pad_reg" else "mean"}_seed{seed}.yaml'
                    cfg=yaml.safe_load(original.read_text())
                    cfg.update(method=method, seed=seed, init_seed=2026,
                        implementation_version=IMPLEMENTATION_VERSION,
                        protocol_version='SHARED_BACKBONE_MECHANISM_V2',
                        comparison_scope='adapted_method_packages_not_native_paper_models',
                        experiment_case=case, experiment_role=role,
                        recipe_status='PILOT_REQUIRED',
                        recipe_validation_status='REVISED_GRAPH_REQUIRES_PILOT_NO_HPARAM_SEARCH',
                        hyperparameter_search_performed=False,
                        seed_scope='training stochasticity conditional on fixed initialization 2026',
                        bn_statistics_scope='physical_microbatch_not_gradient_accumulation',
                        loss_group='mechanism_regularized' if method=='pad_reg' else 'structure_ce')
                    cfg['mechanism']={'image_size':256,**options}
                    if method=='cmx':cfg['mechanism']['fusion_heads']=[1,2,4,8]
                    if role=='physical_batch_sensitivity':
                        cfg.update(microbatch=4,accumulation_steps=4)
                    validate_config(cfg)
                    assert _prepare_training(cfg,True)==1
                    dest=ROOT/f'configs/mechanism_v2/{backbone}/{dataset}/{case}_seed{seed}.yaml'
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    text=yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False)
                    if dest.exists() and dest.read_text()!=text:
                        raise FileExistsError(f'Refusing to overwrite changed V2 config: {dest}')
                    dest.write_text(text)
                    jobs.append(dict(backbone=backbone,dataset=dataset,case=case,method=method,role=role,seed=seed,
                        config=str(dest.relative_to(ROOT)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    report=dict(implementation_version=IMPLEMENTATION_VERSION,status='PILOT_REQUIRED_TRAINING_NOT_STARTED',
        main_ce_methods=MAIN,configurations_per_backbone_dataset=len(CASES),seeds=[2026,2027,2028],
        fixed_initialization_seed=2026,total_jobs=len(jobs),mamba_included=False,
        main_claim='adapted method packages under a shared host, not isolated operator superiority',
        recipe='100epoch AdamW 1e-4; effective16, physical2 except explicit micro4 controls; requires pilot',jobs=jobs)
    out=ROOT/'reports/mechanism_v2';out.mkdir(parents=True,exist_ok=True)
    (out/'plan.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='jobs'},indent=2))


if __name__=='__main__':main()
