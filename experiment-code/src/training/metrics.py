from typing import Tuple

import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
)


def get_f1(logits: torch.Tensor, labels: torch.Tensor, per_class=False) -> tuple:
    """Returns Macro and Micro F1-score for given logits / labels.

    Args:
        logits (torch.Tensor): model prediction logits
        labels (torch.Tensor): target labels

    Returns:
        tuple: macro-f1 and micro-f1
    """
    _, indices = torch.max(logits, dim=1)
    indices = indices.cpu().detach().numpy()
    labels = labels.cpu().detach().numpy()
    if not per_class:
        return f1_score(labels, indices, average="macro"), f1_score(
            labels, indices, average="micro"
        )
    else:
        return precision_recall_fscore_support(labels, indices, average=None)[
            2
        ].tolist()


def get_binary_accuracy_and_f1(
    classes, labels: torch.Tensor, per_class=False
) -> Tuple[float, list]:

    correct = torch.sum(classes.flatten() == labels)
    accuracy = correct.item() * 1.0 / len(labels)
    classes = classes.detach().cpu().numpy()
    labels = labels.cpu().numpy()

    if not per_class:
        f1 = f1_score(labels, classes, average="macro"), f1_score(
            labels, classes, average="micro"
        )
    else:
        f1 = precision_recall_fscore_support(labels, classes, average=None)[2].tolist()

    return accuracy, f1


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Accuracy of the model.

    Args:
        logits (torch.Tensor): model prediction logits
        labels (torch.Tensor): target labels

    Returns:
        float: accuracy
    """
    _, indices = torch.max(logits, dim=1)
    correct = torch.sum(indices == labels)
    return correct.item() * 1.0 / len(labels)


def compute_auc_mc(scores, labels):
    scores = scores.detach().cpu().numpy()
    labels = F.one_hot(labels, num_classes=scores.shape[1]).cpu().numpy()
    return average_precision_score(labels, scores)
