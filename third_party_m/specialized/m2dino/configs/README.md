# Configs

`configs/datasets/` contains dataset metadata used by the training/evaluation
entry points. Experiment outputs should not be stored in this directory.

The current revision experiments use the generic registered multimodal loader:

- `WHU-OPT-SAR`: `configs/datasets/whu_opt_sar.json`
- `YESeg-OPT-SAR`: `configs/datasets/yeseg_opt_sar.json`

For the paper, WHU uses the fixed 5,600/1,400 train/validation assignment and
YESeg uses the fixed 2,026/205 train/validation assignment; neither prepared
package has a separate test subset.  Background is a valid training label and
is excluded from the reported foreground mIoU through `eval_ignore_classes`.

The historical village-organized DW loader / `dw9c_19c.json` metadata are
retained only for provenance and engineering compatibility. They do **not**
define the private paper DW9c protocol, which uses a fixed random 5,190/1,023
train/validation split and the nine evaluation classes Other, Greenhouse,
Farmland, Garden, Forest, Water, Road, Building, and Lake. The raw private
split and its label-ID mapping are not released.

New reviewer ablations should be expressed as command arguments or dedicated
experiment configs rather than by copying and editing `train.py`.
