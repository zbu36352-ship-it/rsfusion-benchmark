# M track native source graphs

Read reports/m_track_audit/AUDIT.md before treating this as a benchmark. Seven source graphs have CPU forward/backward evidence; seven are blocked. No trained accuracy or GPU efficiency results are included.

```
.venv/bin/python tools/m_benchmark.py --list
.venv/bin/python tools/m_benchmark.py --config configs/m_native/cmx_graph.yaml --check --backward --device cpu
.venv/bin/python -m pytest tests_m -q
```

Graph configs are diagnostics, not training-ready configs. Keep native placement, feedback, norms, decoder, losses and pretrained identity. Never reuse U's R18/FPN as an unlabelled replacement. Loss/step and dataset adapters for all fourteen are not completed. No long training was launched.

Training seeds remain 2026,2027,2028. Compare only compatible task/data/modalities/resolution/pretraining/metric scopes. See engine.comparison_signature. Unresolved paper/source conflicts and full-text gaps remain blockers for strict paper reproduction.
