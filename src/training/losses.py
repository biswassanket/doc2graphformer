import numpy as np
import torch
from sklearn.utils import class_weight


def compute_crossentropy_loss(scores: torch.Tensor, labels: torch.Tensor):
    targets = labels.detach().cpu().numpy()
    classes = np.unique(targets)
    weights = np.zeros(scores.shape[1], dtype=np.float32)
    weights[classes] = class_weight.compute_class_weight(
        class_weight="balanced", classes=classes, y=targets
    )
    return torch.nn.functional.cross_entropy(
        scores, labels, weight=torch.as_tensor(weights, device=scores.device)
    )
