import torch


class SegmentationMetrics:
    def __init__(self, classes, device='cpu'):
        self.cm = torch.zeros(classes, classes, dtype=torch.int64, device=device)
    def update(self, logits, target):
        c = len(self.cm)
        pred = logits.argmax(1)
        mask = target != 255
        self.cm += torch.bincount((target[mask] * c + pred[mask]).flatten(), minlength=c * c).reshape(c, c)
    def compute(self):
        cm = self.cm.double()
        tp = cm.diag()
        union = cm.sum(0) + cm.sum(1) - tp
        iou = tp / union.clamp_min(1)
        f1 = 2 * tp / (cm.sum(0) + cm.sum(1)).clamp_min(1)
        present = union > 0
        support = cm.sum(1)
        precision = tp / cm.sum(0).clamp_min(1)
        recall = tp / support.clamp_min(1)
        return {'mIoU': iou[present].mean().item() if present.any() else None,
                'mF1': f1[present].mean().item() if present.any() else None,
                'OA': (tp.sum() / cm.sum()).item() if cm.sum() else None,
                'class_IoU': [x.item() if p else None for x, p in zip(iou, present)],
                'class_F1': [x.item() if p else None for x, p in zip(f1, present)],
                'class_precision': [x.item() if p else None for x, p in zip(precision, cm.sum(0) > 0)],
                'class_recall': [x.item() if p else None for x, p in zip(recall, support > 0)],
                'class_support': support.long().cpu().tolist(),
                'macro_average_policy': 'union-positive classes; ignore_index=255',
                'confusion_matrix': self.cm.cpu().tolist()}
