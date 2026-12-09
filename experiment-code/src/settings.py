import argparse
from pathlib import Path

from src.utils import get_config

XFUND_LANGS = ("fr", "es", "de", "it", "pt", "zh", "ja")


def parse_args(argv=None, mode="train"):
    base = get_config("base", overrides=False)
    parser = argparse.ArgumentParser(description="Doc2GraphFormer")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train", dest="mode", action="store_const", const="train")
    modes.add_argument("--test", dest="mode", action="store_const", const="test")
    modes.add_argument(
        "--inference", dest="mode", action="store_const", const="inference"
    )
    modes.add_argument("--init", dest="mode", action="store_const", const="init")
    parser.set_defaults(mode=mode)
    parser.add_argument(
        "--dataset",
        "--src-data",
        dest="src_data",
        choices=("FUNSD", "XFUND"),
        default=base.LOADER.src_data,
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--model", choices=("e2e", "edge"), default="e2e")
    parser.add_argument("--gpu", type=int, default=-1)
    parser.add_argument("--lang", choices=("en", *XFUND_LANGS))
    parser.add_argument("--encoder", default="microsoft/layoutlmv3-base")
    parser.add_argument("--weights", "-w", nargs="+")
    parser.add_argument("--docs", nargs="+")
    parser.add_argument(
        "--add-geom",
        "-addG",
        action=argparse.BooleanOptionalAction,
        default=base.FEATURES.add_geom,
        help="include node geometry",
    )
    parser.add_argument(
        "--add-embs",
        "-addT",
        action=argparse.BooleanOptionalAction,
        default=base.FEATURES.add_embs,
        help="include LayoutLMv3 text inputs",
    )
    parser.add_argument(
        "--add-visual",
        "-addV",
        action=argparse.BooleanOptionalAction,
        default=base.FEATURES.add_visual,
        help="include LayoutLMv3 visual inputs",
    )
    parser.add_argument(
        "--add-eweights",
        "-addE",
        action=argparse.BooleanOptionalAction,
        default=base.FEATURES.add_eweights,
        help="compute edge features stored on the graph",
    )
    for flag in ("epochs", "seed", "batch-size", "layers", "heads"):
        parser.add_argument(f"--{flag}", type=int)
    for flag in ("lr", "dropout"):
        parser.add_argument(f"--{flag}", type=float)
    args = parser.parse_args(argv)
    args.test = args.mode == "test"

    if args.lang and ((args.src_data == "FUNSD") != (args.lang == "en")):
        parser.error("--lang must be en for FUNSD or one of the XFUND language codes")
    if args.add_embs != args.add_visual:
        parser.error(
            "the LayoutLMv3 feature path requires text and visual inputs together"
        )
    if not (args.add_geom or args.add_embs):
        parser.error("enable geometry or LayoutLMv3 features")
    if args.mode in ("test", "inference") and not args.weights:
        parser.error("--weights is required for testing and inference")
    if args.mode == "inference" and (not args.docs or len(args.weights) != 1):
        parser.error("--inference requires --docs and one weights file")
    if args.batch_size is not None and (
        args.mode != "train" or args.src_data != "XFUND" or args.model != "e2e"
    ):
        parser.error("--batch-size applies only to XFUND joint training")
    for name in ("batch_size", "epochs", "layers", "heads", "lr"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.dropout is not None and not 0 <= args.dropout < 1:
        parser.error("--dropout must be in [0, 1)")
    model = get_config("model", overrides=False)
    heads = model.num_heads if args.heads is None else args.heads
    if model.hidden_dim % heads:
        parser.error("--heads must divide the model width")
    if args.mode == "train" and args.src_data == "XFUND" and args.model == "e2e":
        train = get_config("train", overrides=False)
        for name in ("mini_batch_size", "accumulation_steps"):
            value = getattr(train, name, None)
            if name == "mini_batch_size" and args.batch_size is not None:
                value = args.batch_size
            if value is not None and (type(value) is not int or value <= 0):
                parser.error(
                    f"{name} in configs/train.yaml must be a positive integer or null"
                )
    return args
