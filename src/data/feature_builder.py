from typing import Tuple
import torch
from tqdm import tqdm
from PIL import Image
from transformers import AutoProcessor, LayoutLMv3Model

from src.data.utils import to_bin, polar, get_histogram
from src.utils import get_config


def normalize_box_layoutlm(box, size):
    """
    Normalize a bounding box (x0,y0,x1,y1) to LayoutLMv3 coordinates.
    LayoutLMv3 expects integer coordinates scaled to 1000.
    """
    width, height = size
    return [
        int(box[0] / width * 1000),
        int(box[1] / height * 1000),
        int(box[2] / width * 1000),
        int(box[3] / height * 1000),
    ]


class FeatureBuilder:
    def __init__(self, d: str = "cpu"):
        """FeatureBuilder constructor using LayoutLMv3 for unified text, layout, and visual features.

        Args:
            d (str): device identifier, e.g. 'cpu' or 'cuda:0'
        """
        self.cfg_preprocessing = get_config("base")
        self.device = d
        self.add_geom = self.cfg_preprocessing.FEATURES.add_geom
        self.add_hist = self.cfg_preprocessing.FEATURES.add_hist
        # Instead of separate embedders, we combine text and visual features
        self.add_layoutlm = (
            self.cfg_preprocessing.FEATURES.add_embs
            or self.cfg_preprocessing.FEATURES.add_visual
        )
        self.add_eweights = self.cfg_preprocessing.FEATURES.add_eweights
        self.num_polar_bins = self.cfg_preprocessing.FEATURES.num_polar_bins

        if self.add_layoutlm:
            encoder = getattr(
                self.cfg_preprocessing.FEATURES, "encoder", "microsoft/layoutlmv3-base"
            )
            # Initialize LayoutLMv3 processor with apply_ocr=False to allow providing bounding boxes
            self.processor = AutoProcessor.from_pretrained(encoder, apply_ocr=False)
            self.model = LayoutLMv3Model.from_pretrained(encoder).to(self.device)

        # Function to normalize box coordinates for geometry features (using float values)
        self.sg = lambda rect, s: [
            rect[0] / s[0],
            rect[1] / s[1],
            rect[2] / s[0],
            rect[3] / s[1],
        ]

    def add_features(self, graphs: list, features: dict) -> Tuple[list, int]:
        """
        Add features to provided graphs. For each graph, features from geometry, histogram, and
        a unified LayoutLMv3 embedding (covering text, layout, and visual) are computed and concatenated.
        Also computes edge features if configured.

        Args:
            graphs (list): list of DGLGraphs
            features (dict): dictionary with keys:
                             - 'paths': list of image file paths
                             - 'boxs': list of lists of bounding boxes ([x0,y0,x1,y1])
                             - 'texts': list of lists of text strings per box

        Returns:
            Tuple[list, int]: a list of chunk dimensions and its length.
        """
        chunks = []  # To store dimensions of each modality in the final feature vector

        for id, g in enumerate(tqdm(graphs, desc="adding features")):
            # Open image and determine its size
            img_path = features["paths"][id]
            img = Image.open(img_path)
            size = img.size  # (width, height)

            # Prepare a list of feature vectors (one per bounding box/node)
            feats = [[] for _ in range(len(features["boxs"][id]))]
            # Geometry features: normalized bounding boxes (using float normalization)
            geom = [self.sg(box, size) for box in features["boxs"][id]]
            if self.add_geom:
                for idx, box in enumerate(features["boxs"][id]):
                    feats[idx].extend(self.sg(box, size))
                chunks.append(4)

            # Histogram features computed from text (assumed to return 4 numbers per node)
            if self.add_hist:
                histograms = get_histogram(features["texts"][id])
                for idx, hist in enumerate(histograms):
                    feats[idx].extend(hist)
                chunks.append(4)

            # Unified modality using LayoutLMv3 (text, layout, and visual)
            if self.add_layoutlm:
                texts = features["texts"][id]
                boxes = [
                    normalize_box_layoutlm(box, size) for box in features["boxs"][id]
                ]

                if len(texts) == 0:
                    print("WARNING: No texts found for image", img_path)
                    continue

                encoded_inputs = self.processor(
                    images=img.convert("RGB"),
                    text=texts,
                    boxes=boxes,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )

                for k, v in encoded_inputs.items():
                    if isinstance(v, torch.Tensor):
                        encoded_inputs[k] = v.to(self.device)

                with torch.no_grad():
                    outputs = self.model(**encoded_inputs)

                hidden_states = outputs.last_hidden_state.squeeze(0)
                hidden_dim = hidden_states.shape[-1]

                doc_embedding = hidden_states.mean(dim=0)

                for idx in range(len(texts)):
                    feats[idx].extend(doc_embedding.cpu().tolist())

            # Edge features computation (using polar coordinates and binning)
            if self.add_eweights:
                u, v = g.edges()
                srcs, dsts = u.tolist(), v.tolist()
                distances = []
                angles = []
                for pair in zip(srcs, dsts):
                    dist, angle = polar(
                        features["boxs"][id][pair[0]], features["boxs"][id][pair[1]]
                    )
                    distances.append(dist)
                    angles.append(angle)
                m = max(distances) if distances else 1
                polar_coordinates = to_bin(distances, angles, self.num_polar_bins)
                g.edata["feat"] = polar_coordinates
            else:
                distances = [0.0 for _ in range(g.number_of_edges())]
                m = 1

            # Assign node features
            g.ndata["geom"] = torch.tensor(geom, dtype=torch.float32)
            g.ndata["feat"] = torch.tensor(feats, dtype=torch.float32)

            # Compute and assign edge weights
            distances = torch.tensor(
                [(1 - d / m) for d in distances], dtype=torch.float32
            )
            tresh_dist = torch.where(
                distances > 0.9,
                torch.full_like(distances, 0.1),
                torch.zeros_like(distances),
            )
            g.edata["weights"] = tresh_dist

            # Compute normalization factor per node
            norm = []
            num_nodes = len(features["boxs"][id]) - 1
            for n in range(num_nodes + 1):
                neigs = torch.count_nonzero(
                    tresh_dist[n * num_nodes : (n + 1) * num_nodes]
                ).tolist()
                try:
                    norm.append([1.0 / neigs])
                except Exception:
                    norm.append([1.0])
            g.ndata["norm"] = torch.tensor(norm, dtype=torch.float32)

        return chunks, len(chunks)

    def get_info(self):
        print(
            f"-> LayoutLMv3 feats (text, layout, visual): {self.add_layoutlm}\n"
            f"-> Geom feats: {self.add_geom}\n"
            f"-> Histogram feats: {self.add_hist}\n"
            f"-> Edge weights: {self.add_eweights}\n"
        )
