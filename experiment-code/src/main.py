from src import paths
from src.settings import parse_args
from src.utils import configure, project_tree


def main(argv=None, mode="train"):
    args = parse_args(argv, mode)
    paths.set_paths(args.data_dir, args.checkpoint_dir)
    configure(args)
    project_tree()

    if args.mode == "init":
        from src.data.download import get_data

        return get_data(args.src_data)
    if args.mode == "inference":
        from src.inference import inference

        paths.INFERENCE.mkdir(parents=True, exist_ok=True)
        return inference(args.weights, args.docs, args.gpu)
    if args.seed is not None:
        import torch

        torch.manual_seed(args.seed)

    if args.src_data == "XFUND":
        from src.training.xfund import train_xfund

        return train_xfund(args)

    from src.training.funsd import train_funsd

    return train_funsd(args)


if __name__ == "__main__":
    main()
