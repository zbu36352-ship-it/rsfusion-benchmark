from paddleseg.datasets import Dataset, RGBSDataset
import paddle
from paddleseg.core import train
from paddleseg.models.losses import *
import paddleseg.transforms as T
import numpy as np
import paddleslim as slim
from paddleslim.analysis import dygraph_flops
from paddleseg.models.segformer import DCIFNet

model = DCIFNet(num_classes=7) # ours
opt = False  

pre = 'SAR'   
data_root = '/root/workspace/DATA/whu/listtxt'

if not opt:
    pre = 'SAR'
    train_path=f'{data_root}/trainSAR_list.txt'
    val_path=f'{data_root}/valSAR_list.txt'
else:
    if pre == 'opt':
        train_path=f'{data_root}/train_list.txt'
        val_path=f'{data_root}/val_list.txt'
    else:
        train_path=f'{data_root}/trainM_list.txt'
        val_path=f'{data_root}/valM_list.txt'

SAVE_DIR = f'whu_{pre}_20250110_adamw_dual_seg'

transforms = [
    T.Normalize()
]

if pre == 'M':
    train_dataset = RGBSDataset(  # 多模态输入
        dataset_root='',
        transforms=transforms,
        file_path=train_path,
        num_classes=7,
        mode='train'
    )
    val_dataset = RGBSDataset(
        dataset_root='',
        transforms=transforms,
        file_path=val_path,
        num_classes=7,
        mode='val'
    )
else:
    train_dataset = Dataset(  # 单模态输入
        dataset_root='',
        transforms=transforms,
        train_path=train_path,
        num_classes=7,
        mode='train'
    )
    val_dataset = Dataset(
        dataset_root='',
        transforms=transforms,
        val_path=val_path,
        num_classes=7,
        mode='val'
    )

batch_size = 2
epoch = 100
base_lr = 6e-5
total_step = epoch * len(train_dataset) // batch_size
print('total step is {}'.format(total_step))
lr = paddle.optimizer.lr.PolynomialDecay(base_lr, power=0.9, decay_steps=total_step, end_lr=0)

optimizer = paddle.optimizer.AdamW(lr, beta1=0.9, beta2=0.999, parameters=model.parameters(), weight_decay=0.01)

losses = {}
losses['types'] = [CrossEntropyLoss()]
losses['coef'] = [1]

train(
    model=model,
    train_dataset=train_dataset,
    val_dataset=val_dataset,
    optimizer=optimizer,
    save_dir=f'output_whu/{SAVE_DIR}',
    iters=total_step,
    batch_size=batch_size,
    save_interval=total_step // epoch * 2,
    log_iters=total_step // epoch // 2,
    losses=losses,
    use_vdl=True,
    num_workers=16,
    keep_checkpoint_max=2)
