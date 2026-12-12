"""Dataset-level confusion statistics; values are fractions, never percentages."""
import torch

METRIC_PROTOCOL = 'DATASET_CONFUSION_MACRO_UNION_POSITIVE_V1'


class Confusion:
    def __init__(self, classes, ignore_index=255):
        self.classes = classes
        self.ignore_index = ignore_index
        self.matrix = torch.zeros(classes, classes, dtype=torch.int64)

    def update(self, logits, target):
        prediction = logits.argmax(1)
        if prediction.shape != target.shape:
            raise ValueError('Prediction and target shapes differ')
        y = target.detach().cpu().reshape(-1)
        p = prediction.detach().cpu().reshape(-1)
        valid = y != self.ignore_index
        y, p = y[valid], p[valid]
        if ((y < 0) | (y >= self.classes)).any():
            raise ValueError('Unmapped target class')
        if ((p < 0) | (p >= self.classes)).any():
            raise ValueError('Prediction class outside configured classes')
        self.matrix += torch.bincount(y*self.classes+p, minlength=self.classes**2).reshape(self.classes, self.classes)

    def compute(self):
        m = self.matrix.double()
        tp, support, predicted = m.diag(), m.sum(1), m.sum(0)
        union = support + predicted - tp
        valid = union > 0
        total = int(self.matrix.sum())
        if not total:
            raise ValueError('No valid evaluation pixels')
        iou = tp / union.clamp_min(1)
        f1 = 2*tp / (support+predicted).clamp_min(1)
        # Integer arithmetic avoids cancellation in the degenerate p_e=1 case.
        expected_numerator = sum(int(a)*int(b) for a, b in zip(self.matrix.sum(1), self.matrix.sum(0)))
        denominator = total**2 - expected_numerator
        kappa = (int(self.matrix.diag().sum())*total-expected_numerator)/denominator if denominator else None
        return {
            'mIoU': float(iou[valid].mean()), 'mF1': float(f1[valid].mean()),
            'Kappa': kappa, 'OA': float(tp.sum()/total),
            'Kappa_status': 'DEFINED' if denominator else 'UNDEFINED_EXPECTED_AGREEMENT_ONE',
            'class_IoU': [float(v) if keep else None for v, keep in zip(iou, valid)],
            'class_F1': [float(v) if keep else None for v, keep in zip(f1, valid)],
            'valid_class_ids': valid.nonzero().flatten().tolist(), 'valid_pixels': total,
            'ignore_index': self.ignore_index, 'confusion_matrix': self.matrix.tolist(),
            'confusion_orientation': 'rows=ground_truth; columns=prediction',
            'macro_policy': 'union-positive classes; absent in both target and prediction excluded',
            'metric_protocol': METRIC_PROTOCOL, 'metric_unit': 'fraction',
        }
