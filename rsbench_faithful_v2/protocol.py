"""V2 comparison scope includes the complete objective and normalization choices."""
import copy
from rsbench_mechanism.catalog import comparison_signature as old_signature

def comparison_signature(cfg):
    import hashlib,json
    base=old_signature(cfg)
    choices={k:cfg.get(k) for k in ['protocol_version','head','loss_group','mechanism','class_weight_policy','class_weights','class_weights_record']}
    return hashlib.sha256(json.dumps({'base':base,'complete_graph_contract':choices},sort_keys=True).encode()).hexdigest()
