# Doc2GraphFormer

Graph-based semantic entity recognition and relation extraction for document images.

## Overview

Souparni Mazumder, Sanket Biswas, Aniket Pal, Alloy Das, Umapada Pal, Josep Llados Canet

## Requirements and installation

Use Python 3.12. Install PyTorch and DGL for the same CUDA version. The
smoke tests used Torch 2.4.0, torchvision 0.19.0, and DGL 2.4.0 with CUDA 12.4.

```bash
conda create -n doc2graphformer python=3.12 pip
conda activate doc2graphformer
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install /path/to/dgl-2.4.0+cu124-cp312-cp312-linux_x86_64.whl
python -m pip install -r requirements.txt
```

Use a DGL 2.4.0 CUDA 12.4 wheel built for your GPU architecture. The wheel
host was unavailable during validation, so we built the graph runtime from
the [DGL v2.4.0 source](https://github.com/dmlc/dgl/tree/v2.4.0) with CUDA
12.4 and set the wheel version to `2.4.0+cu124` in
`python/dgl/_ffi/libinfo.py`. The project uses DGL graph operations and
does not require GraphBolt or DGL Sparse.

## Data

Download [FUNSD](https://guillaumejaume.github.io/FUNSD/) and
[XFUND](https://github.com/doc-analysis/XFUND/releases/tag/v1.0).
Use `python train.py --init --dataset FUNSD` to download FUNSD with the
adjusted annotations, or `python train.py --init --dataset XFUND` for XFUND.

```text
data/
  FUNSD/
    training_data/{adjusted_annotations,images}/
    testing_data/{adjusted_annotations,images}/
  XFUND/
    training_data/<lang>/{annotations,images}/
    testing_data/<lang>/{annotations,images}/
```

Put each XFUND language's `<lang>.train.json` in the training annotations
directory and `<lang>.val.json` in the testing annotations directory.

## Training

```bash
python train.py --dataset FUNSD --gpu 0
python train.py --dataset XFUND --lang fr --gpu 0
```

FUNSD batches whole folds. By default, joint XFUND training also batches
the whole fold and takes one optimizer step per epoch, following Doc2Graph.
To use mini-batches or gradient accumulation, set `mini_batch_size` and
`accumulation_steps` in `configs/train.yaml`. Either can be set independently.
`--batch-size` overrides `mini_batch_size`. Results from other settings may differ.

## Testing

Give a weights filename under `checkpoints/` or an absolute path. Use the same
feature and architecture settings as training. The historical 1,752-feature
FUNSD checkpoint requires its original spaCy and U-Net inputs. The
LayoutLMv3 path with node geometry produces 772 features.

```bash
python test.py --dataset FUNSD --weights funsd-layoutlmv3.pt
python train.py --inference --docs document.png --weights funsd-layoutlmv3.pt
```

## Flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `--train`, `--test`, `--inference`, `--init` | Train in `train.py`, test in `test.py` | Run mode |
| `--dataset`, `--src-data` | FUNSD | FUNSD or XFUND |
| `--lang` | English for FUNSD, seven languages for joint XFUND, Spanish for XFUND RE-only | Dataset language |
| `--model` | `e2e` | Joint semantic entity recognition and relation extraction. Use `edge` for relation extraction alone. |
| `--gpu` | `-1` | CPU or CUDA device index |
| `--data-dir`, `--checkpoint-dir` | `data/`, `checkpoints/` | Local input and model paths |
| `--encoder` | `microsoft/layoutlmv3-base` | LayoutLMv3 checkpoint |
| `--add-geom` | On | Node geometry |
| `--add-embs`, `--add-visual` | On | Enable LayoutLMv3 Text, Visual, and Layout together |
| `--add-eweights` | On | Store relative edge features on graphs |
| `--seed`, `--epochs`, `--lr` | 42, 100000, 0.001 | Split seed, epoch limit, and learning rate |
| `--batch-size` | Whole fold when `mini_batch_size` is unset | Override XFUND joint mini-batch size |
| `--layers`, `--heads`, `--dropout` | 4, 8, 0.1 | Graphformer settings |
| `--weights`, `--docs` | Unset | Checkpoints for testing and document paths for inference |

## Results

| Dataset | Semantic Entity Recognition F1 | Relation Extraction F1 |
| --- | --- | --- |
| FUNSD | — | — |
| XFUND (Chinese, French) | — | — |

## Citation

```bibtex
@inproceedings{doc2graphformer,
  title = {Doc2GraphFormer: Bridging Structured Graph Learning with Transformer Attention for Efficient Document Understanding},
  author = {TODO},
  booktitle = {ICDAR},
  year = {2025}
}
```

## License

MIT. The data, graph, training, and U-Net code draws on
[Doc2Graph](https://github.com/andreagemelli/doc2graph) by Andrea Gemelli and
coauthors. The original copyright notice is in [LICENSE](LICENSE).
