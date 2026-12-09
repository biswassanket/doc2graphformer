import json
import os
from typing import List

import torch
import dgl
from tqdm import tqdm
from PIL import Image
import easyocr

from src.data.utils import polar
from src.utils import get_config


def label_edges(form, sources, targets):
    ids = {item["id"]: index for index, item in enumerate(form)}
    links = {
        (ids[source], ids[target])
        for item in form
        for source, target in item.get("linking", ())
        if source in ids and target in ids
    }
    return ["pair" if edge in links else "none" for edge in zip(sources, targets)]


class GraphBuilder:

    def __init__(self):
        self.cfg = get_config("base")
        self.edge_type = self.cfg.GRAPHS.edge_type
        self.node_granularity = self.cfg.GRAPHS.node_granularity

    # PUBLIC API

    def get_graph(self, src_path, src_data: str, lang: str = None):
        """
        src_path can be:
            - dataset root (str)
            - list of image paths

        src_data options:
            "FUNSD"  - uses adjusted_annotations/ subfolder, form[] structure
            "XFUND"  - uses annotations/{lang}.train.json, document[] structure
            "CUSTOM" - single image via EasyOCR
        """

        # If list of images → treat as image input
        if isinstance(src_path, list):
            return self.__fromIMG(src_path)

        if src_data == "FUNSD":
            return self.__fromFUNSD(src_path)
        elif src_data == "XFUND":
            return self.__fromXFUND(src_path, lang=lang)
        elif src_data == "CUSTOM":
            return self.__fromIMG([src_path])
        else:
            raise Exception(
                f"Unsupported data source: {src_data}. Use FUNSD, XFUND, or CUSTOM."
            )

    # EDGE BUILDERS

    def fully_connected(self, ids: List[int]):
        u, v = [], []
        for i in ids:
            for j in ids:
                if i != j:
                    u.append(i)
                    v.append(j)
        return u, v

    def knn_connection(self, size: tuple, bboxs: list, k=10):
        edges = []
        width, height = size

        for i, box_i in enumerate(bboxs):
            distances = []
            for j, box_j in enumerate(bboxs):
                if i == j:
                    continue
                dist, _ = polar(box_i, box_j)
                distances.append((j, dist))

            distances.sort(key=lambda x: x[1])

            for j, _ in distances[:k]:
                edges.append((i, j))

        u = [e[0] for e in edges]
        v = [e[1] for e in edges]
        return u, v

    # DOCUMENT INFERENCE

    def __fromIMG(self, paths: list):

        graphs, node_labels, edge_labels = [], [], []
        features = {"paths": [], "texts": [], "boxs": []}

        reader = easyocr.Reader(["en"], gpu=False)

        for path in tqdm(paths, desc="Creating graphs - IMG"):

            if not os.path.exists(path):
                continue

            result = reader.readtext(path, paragraph=True)
            img = Image.open(path).convert("RGB")

            boxs, texts = [], []

            for r in result:
                box = [
                    int(r[0][0][0]),
                    int(r[0][0][1]),
                    int(r[0][2][0]),
                    int(r[0][2][1]),
                ]
                boxs.append(box)
                texts.append(r[1])

            if len(boxs) == 0:
                continue

            features["paths"].append(path)
            features["boxs"].append(boxs)
            features["texts"].append(texts)

            # Build edges
            if self.edge_type == "fully":
                u, v = self.fully_connected(range(len(boxs)))
            elif self.edge_type == "knn":
                u, v = self.knn_connection(img.size, boxs)
            else:
                raise Exception("Unsupported edge type.")

            u = torch.tensor(u, dtype=torch.int32)
            v = torch.tensor(v, dtype=torch.int32)

            g = dgl.graph((u, v), num_nodes=len(boxs), idtype=torch.int32)

            graphs.append(g)
            node_labels.append(["none"] * len(boxs))
            edge_labels.append(["none"] * len(u))

        return graphs, node_labels, edge_labels, features

    # FUNSD MODE (If you use dataset root)

    def __fromFUNSD(self, src: str):

        if isinstance(src, list):
            raise ValueError("__fromFUNSD expects dataset root path, not list.")

        graphs, node_labels, edge_labels = [], [], []
        features = {"paths": [], "texts": [], "boxs": []}

        ann_path = os.path.join(src, "adjusted_annotations")
        img_path = os.path.join(src, "images")

        for file in tqdm(sorted(os.listdir(ann_path)), desc="Creating graphs - FUNSD"):
            if not file.endswith(".json"):
                continue

            with open(os.path.join(ann_path, file), "r") as f:
                form = json.load(f)["form"]

            img_name = file.split(".")[0] + ".png"
            full_img_path = os.path.join(img_path, img_name)

            boxs, texts, labels = [], [], []

            for elem in form:
                boxs.append(elem["box"])
                texts.append(elem["text"])
                labels.append(elem["label"])

            if len(boxs) == 0:
                continue

            features["paths"].append(full_img_path)
            features["boxs"].append(boxs)
            features["texts"].append(texts)
            node_labels.append(labels)

            if self.edge_type == "fully":
                u, v = self.fully_connected(range(len(boxs)))
            elif self.edge_type == "knn":
                u, v = self.knn_connection(Image.open(full_img_path).size, boxs)
            else:
                raise Exception("Unsupported edge type.")

            u = torch.tensor(u, dtype=torch.int32)
            v = torch.tensor(v, dtype=torch.int32)

            g = dgl.graph((u, v), num_nodes=len(boxs), idtype=torch.int32)

            graphs.append(g)
            edge_labels.append(label_edges(form, u.tolist(), v.tolist()))

        return graphs, node_labels, edge_labels, features

    # XFUND MODE

    def __fromXFUND(self, src: str, lang: str = "zh"):
        """
        Build graphs from XFUND annotation files.

        XFUND structure:
            {src}/annotations/{lang}.train.json
            {src}/annotations/{lang}.val.json
            {src}/images/{uid}.jpg  (or .png)

        Each annotation file contains:
            {"documents": [{"uid": str, "document": [
                {"id": int, "text": str, "label": str,
                 "box": [x0,y0,x1,y1], "linking": [[src,dst],...]}
            ]}]}
        """
        if isinstance(src, list):
            raise ValueError("__fromXFUND expects dataset root path, not list.")

        graphs, node_labels, edge_labels = [], [], []
        features = {"paths": [], "texts": [], "boxs": []}

        if os.path.isdir(os.path.join(src, lang)):
            src = os.path.join(src, lang)
        ann_dir = os.path.join(src, "annotations")
        img_dir = os.path.join(src, "images")
        splits = ["train", "val"]

        all_documents = []

        for split in splits:
            ann_file = os.path.join(ann_dir, f"{lang}.{split}.json")
            if not os.path.exists(ann_file):
                continue
            with open(ann_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            all_documents.extend(data.get("documents", []))

        if not all_documents:
            raise FileNotFoundError(
                f"No XFUND annotation files found in {ann_dir} for lang={lang}"
            )

        for doc in tqdm(all_documents, desc=f"Creating graphs - XFUND [{lang}]"):

            # Use "id" field (e.g. "zh_train_0") for image lookup —
            # "uid" is a long hash that does NOT match the image filename.
            doc_id = str(doc.get("id", doc.get("uid", "unknown")))
            uid = doc_id  # keep uid alias for features/path storage
            form = doc["document"]

            boxs, texts, labels = [], [], []

            for elem in form:
                boxs.append(elem["box"])
                texts.append(elem.get("text", ""))
                labels.append(elem.get("label", "other"))

            if len(boxs) == 0:
                continue

            # Find image — try common extensions
            img_path = None
            for ext in (".jpg", ".jpeg", ".png"):
                candidate = os.path.join(img_dir, uid + ext)
                if os.path.exists(candidate):
                    img_path = candidate
                    break

            if img_path is None:
                # Use a dummy size if image not found — bbox edges still valid
                img_size = (1000, 1000)
            else:
                img_size = Image.open(img_path).size

            features["paths"].append(img_path or os.path.join(img_dir, uid + ".jpg"))
            features["boxs"].append(boxs)
            features["texts"].append(texts)
            node_labels.append(labels)

            if self.edge_type == "fully":
                u, v = self.fully_connected(range(len(boxs)))
            elif self.edge_type == "knn":
                u, v = self.knn_connection(img_size, boxs)
            else:
                raise Exception("Unsupported edge type.")

            u = torch.tensor(u, dtype=torch.int32)
            v = torch.tensor(v, dtype=torch.int32)

            g = dgl.graph((u, v), num_nodes=len(boxs), idtype=torch.int32)

            graphs.append(g)
            edge_labels.append(label_edges(form, u.tolist(), v.tolist()))

        return graphs, node_labels, edge_labels, features
