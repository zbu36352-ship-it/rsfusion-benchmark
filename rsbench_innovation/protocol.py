"""Fixed host/head/data recipe; retain method-specific adaptation identity separately."""
import hashlib,json
from rsbench_mechanism.catalog import comparison_signature as original
def comparison_signature(cfg):
    # Only common conditions identify a comparison cohort. Method/loss details
    # remain auditable in config and model identity, rather than disguising
    # innovation-specific training as the same objective.
    from .metrics import METRIC_PROTOCOL
    from .flops_ops import PROTOCOL as FLOPS_PROTOCOL, FORMULA_REVISION
    common={k:cfg.get(k) for k in ['protocol_version','head','backbone','task','label_scope',
        'fusion_interface_widths','microbatch','effective_batch_size','train_tail_policy','epochs','lr','weight_decay','amp','eval_mode','eval_tile_size','experiment_cohort']}
    common.update(metric_protocol=METRIC_PROTOCOL,gflops_protocol=FLOPS_PROTOCOL,gflops_formula_revision=FORMULA_REVISION)
    return hashlib.sha256(json.dumps({'base':original(cfg),'common_conditions':common},sort_keys=True).encode()).hexdigest()
