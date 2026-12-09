from argparse import ArgumentParser
from typing import Tuple
import json
import torch
from datetime import datetime

from src.paths import CHECKPOINTS, RESULTS


class EarlyStopping:
    """Early stop for training purposes, looking at validation loss."""

    def __init__(self, model, name="", metric="loss", patience=50):
        """Constructor.

        Args:
            model (DGLModel): graph or batch of graphs
            name (str): name for weights.
            metric (str): set the stopper, following loss ['loss'] or accuracy ['acc'] on validation
            patience (int, optional): if validation do not improve after 'patience' iters, it stops training. Defaults to 50.
        """
        self.patience = patience
        self.counter = 0
        self.best_score = None
        self.early_stop = "improved"
        self.model = model
        self.metric = metric
        e = datetime.now()
        if name == "":
            self.name = f'{e.strftime("%Y%m%d-%H%M")}'
        else:
            self.name = name

    def step(self, score: float) -> str:
        """It does a step of the stopper. If metric does not encrease after a while, it stops the training.

        Args:
            score (float) : metric / value to keep track of.

        Returns
            A status used by traning to do things.
        """

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint()
            return "improved"

        if self.metric == "loss":
            if score > self.best_score:
                self.counter += 1
                print(f"    !- Stop Counter {self.counter} / {self.patience}")
                self.early_stop = "not-improved"
                if self.counter >= self.patience:
                    self.early_stop = "stop"
            else:
                print(
                    f"    !- Validation LOSS decreased from {self.best_score} -> {score}"
                )
                self.best_score = score
                self.save_checkpoint()
                self.counter = 0
                self.early_stop = "improved"

        elif self.metric == "acc":
            if score <= self.best_score:
                self.counter += 1
                print(f"    !- Stop Counter {self.counter} / {self.patience}")
                self.early_stop = "not-improved"
                if self.counter >= self.patience:
                    self.early_stop = "stop"
            else:
                print(
                    f"    !- Validation ACCURACY increased from {self.best_score} -> {score}"
                )
                self.best_score = score
                self.save_checkpoint()
                self.counter = 0
                self.early_stop = "improved"

        else:
            raise Exception(
                "EarlyStopping Error: metric provided not valid. Select between loss or acc"
            )

        return self.early_stop

    def save_checkpoint(self) -> None:
        """Saves model when validation acc increase."""
        torch.save(self.model.state_dict(), CHECKPOINTS / f"{self.name}.pt")


def save_test_results(filename: str, infos: dict) -> None:
    """Save test results.

    Args:
        filename (str): name of the file to save results of experiments
        infos (dict): what to save in the json file about training
    """
    results = RESULTS / (filename + ".json")

    with open(results, "w") as f:
        json.dump(infos, f)
    return


def get_device(value: int) -> str:
    """Either to use cpu or gpu (and which one)."""
    if value < 0:
        return "cpu"
    else:
        return "cuda:{}".format(value)


def get_features(args: ArgumentParser) -> Tuple[str, str]:
    """Return description of the features used in the experiment

    Args:
        args (ArgumentParser) : your ArgumentParser
    """
    feat_n = ""
    feat_e = "false"

    if args.add_geom:
        feat_n += "geom-"
    if args.add_embs:
        feat_n += "text-"
    if args.add_visual:
        feat_n += "visual-"
    if args.add_eweights:
        feat_e = "true"

    return feat_n, feat_e


def load_weights(model, path, device):
    weights = torch.load(path, map_location=device, weights_only=True)
    expected = weights["backbone.embedding.weight"].shape[1]
    actual = model.backbone.embedding.in_features
    if expected != actual:
        raise ValueError(
            f"{path} expects {expected} node features, but the selected "
            f"feature settings produce {actual}. Use the matching feature extractor."
        )
    model.load_state_dict(weights)
