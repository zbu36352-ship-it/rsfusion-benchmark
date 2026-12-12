# Innovation benchmark accuracy and GFLOPs contract

Accuracy protocol: `DATASET_CONFUSION_MACRO_UNION_POSITIVE_V1`.

GFLOPs protocol: `UNIFIED_INFERENCE_FMA2_V1_20261021`.

Formula appendix: `INNOVATION_FORMULA_APPENDIX_V1_20261024`.

## Accuracy

Accumulate one integer confusion matrix over the complete evaluated split, after
stitching nonoverlapping tiles. Rows are ground truth, columns predictions. Ignore
target 255; the WHU loader maps original 0 and 255 to this ignore index. No per-image
or per-batch averaging of scores.

Let `M` be this matrix, `t_i=M_ii`, `r_i=sum_j M_ij`, `c_i=sum_j M_ji`,
`N=sum_ij M_ij`. Valid classes have `r_i+c_i-t_i>0`: a false-positive-only class is
included, a class absent from both target and prediction is excluded.

- `mIoU = mean_valid(t_i / (r_i+c_i-t_i))`.
- `mF1 = mean_valid(2*t_i / (r_i+c_i))`.
- `OA = sum_i t_i / N`.
- `p_e = sum_i r_i*c_i / N^2`; `Kappa = (OA-p_e)/(1-p_e)`.

All values use fractional units, not percent. Kappa may be negative. When `p_e=1`,
Kappa is undefined: JSON null, empty CSV field, and an explicit status. An evaluation
with no valid pixels is an error. Per-class IoU/F1 and the confusion matrix are saved.

## GFLOPs scope and execution

Only each method's fusion-module GFLOPs are counted and exported (`GFLOPs_fusion`).
No encoder, FPN-head or full-model GFLOPs fields are produced.

- RGB `[1,3,256,256]`, SAR `[1,1,256,256]`; synthetic normal reference inputs,
  seed100, with SHA256 of actual input bytes recorded.
- `eval()`, `inference_mode()`, FP32 parameters and inputs, autocast disabled,
  CUDA matmul and cuDNN TF32 disabled. The original flags and model mode are restored.
- One multiply plus one add is 2 FLOPs, including in matrix/conv dot products.
  Bias is counted explicitly. Divide total FLOPs by `B*10^9`.
- The actual forward supplies real features, including feedback when required. Only
  fusion operations are counted. Registered ResNet18 and FPN64 arithmetic is skipped
  by the counter. Fusion includes adapters, fusion refinements and frequency encoders.
- PAD's explicitly identified auxiliary MSE and its scalar loss-only descendants are excluded; MSE used as prediction arithmetic remains counted.
  Other actually computed inference intermediates remain included, even if discarded.
- CPU wavelet arithmetic is included; memory transfers and label metrics are excluded.
- No backward, training loss, optimizer or training-only modality supervision is counted.
- Standard GFLOPs describe one 256 tile. A 512 nonoverlapping prediction uses four
  such forwards. The exported fusion GFLOPs use only the standard256 tile reference.

## Formula appendix

Notation: `E` output elements (or input elements for reductions), `R` reduction
groups, `P=B*Ho*Wo`, `C` channels, `K` contracted width/kernel length.

| Operation | Reference floating arithmetic |
|---|---|
| Real add/sub/mul/div/neg/abs/reciprocal | 1 per output element |
| Scalar special functions exp/log/log1p/sqrt/sin/cos/tanh/erf/atan2 etc. | 1 per real scalar function |
| rsqrt | sqrt + reciprocal = 2 per element |
| Integer power p>0 | binary exponentiation: floor(log2 p)+popcount(p)-1 multiplies; p=0 costs0; p<0 adds reciprocal |
| Real noninteger power | 1 scalar-function unit per element |
| Matrix contraction / binary einsum | 2*output_elements*contracted_size; bias and explicit scaling extra |
| Grouped convolution | 2*B*Ho*Wo*Co*(Ci/groups)*kernel_area + bias elements |
| Sum / mean | E-R / E |
| Centered variance / std | 4E / 4E+R |
| Cumulative sum | q-1 additions per vector |
| LN/GN/input-stat IN | 5E+3R + E if gamma + E if beta |
| RMSNorm | 3E+3R+E if gamma |
| Eval running-stat BN/IN | 2E+3C+C if gamma+C if beta; affine case2E+5C |
| Stable softmax / log-softmax | 4E-R / 4E |
| Sigmoid / SiLU | 4E / 5E |
| GELU erf / tanh approximation | 5E / 9E |
| LeakyReLU / PReLU | E, full candidate multiply independent of sign |
| Softplus beta1 | exp + log1p = 2E; nonunit beta adds2E |
| Average/adaptive average pool | q per exact participating window; adaptive overlaps count separately |
| L2 vector norm | square + sum + sqrt = 2E; normalization divide counted separately |
| Bilinear resize | 7E + 6P + coordinate work |
| Bilinear grid sample, zero/border padding | 7E+6P + (6P+2 if align_corners else8P+2) |
| Attention | QK + score scaling + softmax + AV + actually present floating bias; projections separate |
| Scatter/index add | 1 addition per actual source update, plus nonunit alpha |

Resize coordinate work is `2*(Ho+Wo)+2` with align_corners, otherwise
`4*(Ho+Wo)+2`, shared across batch/channels. A degenerate output axis of length1
with align_corners uses constant coordinate zero. Interpolation weights are shared
across channels, not across positions. Unsupported interpolation variants must be
given a separate rule rather than treated as bilinear.

Complex arithmetic is expanded to real arithmetic: add/sub2, mul6, complex MAC8,
complex divisor division11, real-times-complex2, magnitude4, angle1, physical
conjugation1, polar4, complex exp5. Logical conjugate/real-imag views are memory
operations. Actual dispatched expressions are retained; no algebraic replacement
of a complex-exp expression with a shorter polar expression.

FFT is a theoretical estimate per observed primitive: C2C `5*N*log2(N)`, R2C/C2R
`2.5*N*log2(N)` per transform, multiplied by batch/channel multiplicity. Inverse real
transforms use full real output length. Declared normalization adds one operation
per real output scalar, two per complex output. Public composite FFT and its child
primitives are never both counted. Peripheral abs/angle/weighting count separately.

REF-Net opaque scan uses a declared serial mathematical reference, not the author's
different 9BDLN convention:

`8*B*D*L*N + (bias + 2*softplus + 2*skip + 6*gate)*B*D*L`.

Here each flag is0/1; current core has no internal gate. Four scan directions are
already inside D. Projection, A=-exp(A_logs), normalization and CrossMerge additions
are counted separately through ATen. Exactly16 native scan calls are checked for
the registered four-stage REF adapter.

WHFNet CPU PyWavelets is audited explicitly. Even-sized Haar DWT uses separable FIR
FMA2 `8*B*C*H*W`. IDWT sums `2*K*M` per active filter and each synthesis stage;
`None` filters are omitted, explicit zero arrays retained. The source performs LL-only
and high reconstructions (respectively3E and8E) and normalizes BOTH results. Per-channel
nonconstant minmax normalization costs `3q+1`; min/max comparisons and uint8 casts cost0.
SAR abs+epsilon+log1p costs3E. Expected counts are DWT2, IDWT4, normalization4, SAR
preprocessing1 for batch1 paired input; mismatches fail measurement.

Comparison, selection, ReLU, max pool, nearest sampling, indexing, shape changes,
concatenation, copies, allocation, casts, integer operations, rounding and memory
views are excluded from floating arithmetic. Accumulating index operations are
arithmetic and cannot be excluded as ordinary indexing.

These are reference-work conventions; a special-function unit is not a hardware
instruction or the same runtime cost as addition. FFT, wavelet and scan estimates
are labeled in the operator ledger.

## Failure policy and reproducibility

Every observed operator records name, module/group, input/output shapes and dtypes,
calls, formula/status and FLOPs. Unapproved operators yield `unsupported_count>0`,
`GFLOPs_fusion=null`, and a nonzero CLI exit. Partial sums are
diagnostic only. Formal run completion requires a complete report. Outside-ATen
coverage is source-specific and explicitly audited; zero unknown ATen operators
alone is not a proof of all hardware instruction coverage.

Record metric/formula protocol, counter and source hashes, config SHA, checkpoint
SHA when available, input SHA, PyTorch/CUDA versions and comparison signature.
Historical results are not silently rewritten under the new definitions.

## Saved outputs and use

Formal training writes these into its existing run directory:

- `test_metrics.json`: held-out test four metrics, per-class statistics, confusion matrix.
- `gflops.json`: fusion-only GFLOPs and fusion operator ledger.
- `benchmark_summary.json` and `benchmark_summary.csv`: one row per trained run.
- `receipt.json`: compact GFLOPs metadata and test metrics, attached to checkpoint identity.
- `history.json`: validation metrics each epoch; best checkpoint still chosen by validation mIoU.

Pilot never evaluates the held-out test split; its GFLOPs remain structural compute.
The existing serial seed100 batch16 training command automatically uses these outputs.

Architecture-only measurement (no training, accuracy or ranked trained-weight claim):

```bash
cd /root/projects/rsfusion-benchmark
.venv/bin/python tools/innovation_benchmark.py --flops \
  --config configs/innovation/resnet18/whu/full/refnet_r18_fpn64_seed100.yaml \
  --device cuda --output reports/refnet_gflops.json
```

Verified trained profiling keeps the existing `--profile --checkpoint --receipt`
entry and now attaches GFLOPs separately from AMP/FP32 timing. Reports under
`reports/innovation_metrics_flops_20261024/` are structural verification, not accuracy
results and not a completed formal training run.
