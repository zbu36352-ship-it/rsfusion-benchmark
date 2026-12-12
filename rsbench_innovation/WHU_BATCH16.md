# WHU-OPT-SAR actual batch16 innovation benchmark

Cohort: WHU_INNOVATION_BATCH16_V1. Host protocol remains
INNOVATION_R18_FPN64_HOSTWIDTH_CSE_V2; cohort, batch, evaluation policy,
source and configuration hashes distinguish this experiment from PIE.

## Five-layer contract

| Layer | Contract |
|---|---|
| Input | Existing WHU source-scene holdout:4480 train/1120 val/1400 test tiles; RGB3/SAR1; training-only WHU normalization. Raw0/255 ignored;1..7 map to0..6. Paired256 crop/horizontal/vertical flips. |
| Model | Independent ImageNet R18 pair; original blocks/strides; interface channels64/128/256/512 at strides4/8/16/32; same FPN64 and same initialization within init_seed group. Fusion/interface parameters start from scratch. |
| Training | Full host/fusion/head training; actual local batch16; accumulation1;100 epochs; AdamW1e-4,wd0.01;poly0.9;clip1;AMP1024. Common valid-pixel CE plus declared innovation-specific objectives. |
| Execution | Same runtime and deterministic per-sample/epoch base augmentation; source/data/config locks; successful-update schedule; epoch-boundary recovery; separate pilot and full training. No synthetic fallback or automatic microbatch reduction. |
| Output | One7-class full-resolution final prediction.512 validation/test tiles evaluated as four nonoverlapping256 model calls stitched in original positions. No image resizing, cropping away pixels, or test-time augmentation. Best validation mIoU selects checkpoint; pilot never predicts test. |

56 recipes live in configs/innovation/resnet18/whu/full/:13 fusion methods plus
concat baseline, each with seeds100/2026/2027/2028. init_seed100 for seed100;
init_seed2026 for seeds2026/2027/2028, preserving the prior initialization
policy. Old PIE configurations and existing runs are preserved.
All new recipes remain PILOT_REQUIRED. Readiness checks do not unlock full runs.
With4480 training samples, batch16 gives280 optimizer updates per epoch.

## New method provenance and adaptation boundaries

### REF-Net

Author source TINYWAI/REF_Net commit960b882494bd1bf8b53d0770b9dc537ad38053ad,
DOI10.1109/TGRS.2025.3591926. Source DiffShareMamba/ResBlock/VSS operators are
extracted from SHA-pinned files. Retain shared and difference state-space
branches, fused top-down refinement, difference-guided MSIE modality paths,
and two auxiliary modality CEs with coefficient0.005 each.

The original innovative MDF/MSIE feature decoder paths are retained as part
of the transferred fusion method. Four R18 stages replace five source scales;
source internal decoder width128 is retained behind input projections.
Four output projections restore the common host interface. Main and both
modality pyramids reuse the same output projections and same FPN64 object.
MSIE feature refinements and auxiliary FPN calls run only during training.
Original separate class heads are omitted. The fixed common head is therefore
an explicit supervision adaptation, not native model equivalence.

The release config uses v3noz/oflex. This adapter explicitly uses source
v2noz/core with the existing hash-verified selective_scan_cuda_core binary and
FP32 scan island. Four directions, state dimension1, expansion2, MLP4 and
drop_path0.1 remain. A small independent state recurrence verifies core outputs
and all input/parameter gradients. This is not a claim of oflex bitwise or
performance equivalence. VSS activation checkpointing is enabled during
training only; batch16 is never split. CPU forward fails without a substitute.

### MCANet

DOI10.1016/j.jag.2021.102638. No verified author model implementation was found.
This method is explicitly an unofficial-reference MCANet mechanism transfer,
using yisun98/SOLC commit60847a376506248ef17eb538e91c3253cc80b791 standalone MCAM.
SOLC's README calls it unofficial and its full model comments MCAM out.
Our named variant explicitly activates low/high MCAM at C1/C4. The different
Ray010221 axis-only implementation is retained only as audit evidence and
is never imported by the adapter.

MCAM keeps full flattened spatial attention, separate modality softmax maps,
map product, both value aggregations, output product and source output
projection. Query-row chunking128 and checkpoint recomputation retain every
key and the same algebra; no spatial downsampling or approximation occurs.
An oracle compares outputs and all gradients with the unmodified SOLC class
on rectangular features. The standalone source zero output-projection
initialization is retained. Q/K/V gradients may initially be zero until the
projection receives an update.

Low/high modality and attention features are concatenated and projected to
host widths; C2/C3 use modality means. The common FPN replaces original
low/high segmentation decoding and ASPP. Original RGBN is replaced by the
common RGB3 input. Do not report this as verified original-paper reproduction.

### WHFNet

Author source XD-MG/WHFNet commit eff95556b727627015d46b2d3676bdd4bdf9fee8,
DOI10.1109/TGRS.2026.3662689. Retain source Haar DWT/IDWT, optical nonlog and
SAR abs/log1p paths, channelwise minmax uint8 quantization, two trainable
frequency encoders and four CMI/SFFM source classes. The SAR frequency input
is1 channel; source uses3 replicated channels. Widths follow the common host.

The source high-frequency preprocessing is CPU PyWavelets and nondifferentiable;
we preserve it instead of inventing a differentiable wavelet alternative.
Raw image gradients still flow through R18, frequency encoder parameters are
trainable, and its preprocessing/transfer costs remain inside model forward.
PyWavelets1.10.0 is installed in the existing venv and recorded in source locks.

The released WHU configuration supplies two modality auxiliary CEs weighted
0.3 each. No independent structural-distance loss is supplied in the repository.
Retain those two modality supervision terms via the same FPN64 on CMI modality
pyramids. This changes deepest-only separate FCN supervision to four-level
shared-head supervision; ordinary intermediate0.4 CE is omitted. Heterogeneous
Swin/ConvNeXt host advantages are not inherited by the dualR18 adaptation.

## Other methods and measurement

Old10 fusion methods and concat have same WHU batch/evaluation recipes.
MoBa's original masking ratio0.25 is restored at actualB16; it selects4 samples
and can activate both modalities. PAD keeps its declared release amplitude
objective. Method-specific training mechanisms and costs remain disclosed.

Efficiency profile remains trained full-model batch1 at registered256 input,
20 warmups and100 repeats. It must not be presented as full512 tiled-image
throughput. Actual16 training changes BN and masking statistics relative to
microbatch2 plus accumulation8; those results must remain separate cohorts.

Readiness evidence and backups: reports/innovation_whu_batch16_20261024/.
Check records are real single updates and validation shapes, not convergence,
pilot completion, ranked accuracy or trained latency evidence. No100-epoch
run is launched by this implementation.
