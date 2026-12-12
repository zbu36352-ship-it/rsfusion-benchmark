# Innovation fusion adapters: host-width / CSE V2

Protocol: INNOVATION_R18_FPN64_HOSTWIDTH_CSE_V2.

All adapters consume the standard dual-ResNet18 host pyramid, channels
[64,128,256,512], strides [4,8,16,32], and return the same shapes to the
unchanged common FPN64. Internal learned embeddings are method-specific,
not additional host stages. All 41 current configs declare the host widths.

- CMX uses host widths and heads [1,2,4,8] (64 channels/head).
- ASANet and PAD use host widths directly. Stage input, feedback and readout
  channel interfaces are identities; no MiT/ConvNeXt width expansions remain.
- FTransUNet token embeddings accept 512 channels directly; the unnecessary
  512->1024 projections are removed. Internal hidden768/12-head fusion remains.
- The other adapters already use host-scale widths. Their early experts,
  prompt bottlenecks and internal matching dimensions are not four-scale widths.

## CMFNet CSE transfer

The paper uses four CMTrans/MCATrans scales plus a deeper CSE fusion (Sec. III-C,
Eq. 8; DOI 10.1109/JSTARS.2022.3165005). V2 retains all four transformer readouts
and restores CSE with the SHA-pinned author's attention factory:
two independent GAP -> Conv1x1(C,C) -> sigmoid gates, followed by
opt*gate_opt(opt) + sar*gate_sar(sar). There is no SE bottleneck reduction.

The four-stage host cannot provide the original fifth VGG stage. The explicit
bridge is maxpool2 on each raw C4 feature (512 channels, logical stride64),
CSE fusion, then bilinear upsampling to stride32 and addition to the deepest
raw+enhanced readout. The other three readouts are unchanged. This restores
the CSE mechanism and its path into prediction without modifying the host,
adding another image encoder, or replacing the common head. It does not
reproduce VGG5 convolutions, native spatial geometry or the SegNet decoder.

## Version and validation

V1 configs/checkpoints/receipts are not V2 evidence. Old run directories,
reports and author sources are preserved. Updated configs require a new pilot
before new full training. No training is automatically launched by this change.
PAD's declared release amplitude objective and MoBa's masking/shared-head
adaptation remain unchanged; this revision changes widths and restores CSE.

Run: .venv/bin/python -m pytest tests_innovation -q.

## WHU actual batch16 extension

Three additional methods (REF-Net, explicitly unofficial-reference MCANet,
WHFNet) are registered.56 new WHU recipes cover all13 fusion methods plus
concat, four seeds, actual local batch16 and accumulation1. Explicit256-tile
stitching evaluates full512 WHU images. See [WHU_BATCH16.md](WHU_BATCH16.md)
for the five-layer contract, source provenance and supervision adaptations.
Old PIE recipes remain a separate microbatch2/accumulation8 cohort.
