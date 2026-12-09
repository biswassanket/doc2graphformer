from random import randint
from typing import Tuple
import torch
import torch.utils.data as data
import os
import numpy as np
import dgl
from PIL import Image, ImageDraw

from src.data.feature_builder import FeatureBuilder
from src.data.graph_builder import GraphBuilder
from src.utils import get_config


class Document2Graph(data.Dataset):
    """
    This class converts documents (both images or PDFs) into graph structures.
    The updated pipeline uses LayoutLMv3 as the unified multimodal encoder.
    """

    def __init__(
        self, name: str, src_path: str, lang: str, device: str, output_dir: str
    ):
        """
        Args:
            name (str): should be one of the following: ['gt', 'img', 'pdf']
            src_path (str): path to folder containing documents
            lang (str): language for the dataset (e.g., 'en')
            device (str): device to use. Can be 'cpu' or 'cuda:n'
            output_dir (str): where to save printed graph examples
        """
        if not os.path.isdir(src_path):
            raise Exception(
                f"src_path {src_path} does not exist. Please provide an existing path."
            )

        self.name = name
        self.src_path = src_path
        self.lang = lang
        self.cfg_preprocessing = get_config("base")
        self.src_data = self.cfg_preprocessing.LOADER.src_data

        # Initialize GraphBuilder and the new LayoutLMv3-based FeatureBuilder
        self.GB = GraphBuilder()
        self.FB = FeatureBuilder(device)
        self.output_dir = output_dir

        # Define some colors for visualization (update as needed)
        self.COLORS = {
            "invoice_info": (150, 75, 0),
            "receiver": (0, 100, 0),
            "other": (128, 128, 128),
            "supplier": (255, 0, 255),
            "positions": (255, 140, 0),
            "total": (0, 255, 255),
        }

        # Build graphs from source data
        self.graphs, self.node_labels, self.edge_labels, self.paths = (
            self.__docs2graphs()
        )

        # Convert string labels to numeric labels for nodes
        if self.node_labels:
            self.node_unique_labels = np.unique(
                np.array([l for nl in self.node_labels for l in nl])
            )
            self.num_node_classes = len(self.node_unique_labels)
            self.node_num_features = self.graphs[0].ndata["feat"].shape[1]
            for idx, labels in enumerate(self.node_labels):
                # Map each label to its numeric class based on the unique labels array
                self.graphs[idx].ndata["label"] = torch.tensor(
                    [
                        np.where(target == self.node_unique_labels)[0][0]
                        for target in labels
                    ],
                    dtype=torch.int64,
                )

        # Convert string labels to numeric labels for edges
        if self.edge_labels:
            self.edge_unique_labels = np.array(["none", "pair"])
            self.num_edge_classes = len(self.edge_unique_labels)
            try:
                self.edge_num_features = self.graphs[0].edata["feat"].shape[1]
            except:
                self.edge_num_features = 0
            for idx, labels in enumerate(self.edge_labels):
                self.graphs[idx].edata["label"] = torch.tensor(
                    [
                        np.where(target == self.edge_unique_labels)[0][0]
                        for target in labels
                    ],
                    dtype=torch.int64,
                )

    def __getitem__(self, index: int) -> dgl.DGLGraph:
        """
        Returns the graph (item) for a given index.

        Args:
            index (int): index of the graph to be returned.
        """
        return self.graphs[index]

    def __len__(self) -> int:
        """Returns the number of graphs in the dataset."""
        return len(self.graphs)

    def __docs2graphs(self) -> Tuple[list, list, list, list]:
        """
        Uses GraphBuilder and FeatureBuilder to generate graphs (and labels, if any) from source data.

        Returns:
            tuple: (graphs, node_labels, edge_labels, paths)
                   - graphs: list of DGLGraph objects
                   - node_labels: list of node label lists
                   - edge_labels: list of edge label lists
                   - paths: list of image paths corresponding to each graph
        """
        graphs, node_labels, edge_labels, features = self.GB.get_graph(
            self.src_path, self.src_data, self.lang
        )
        # This call will use LayoutLMv3 to extract unified multimodal features and attach them to each graph's nodes.
        self.feature_chunks, self.num_mods = self.FB.add_features(graphs, features)
        return graphs, node_labels, edge_labels, features["paths"]

    def label2class(self, label: str, node=True) -> int:
        """
        Transforms a string label into its numeric class.

        Args:
            label (str): node or edge string label.
            node (bool): if True, treats label as node label; if False, as edge label.

        Returns:
            int: numeric class corresponding to the label.
        """
        if node:
            return self.node_unique_labels[label]
        else:
            return self.edge_unique_labels[label]

    def get_info(self, num_graph=0) -> None:
        """
        Prints dataset information and one example graph's details.

        Args:
            num_graph (int): index of a graph to print as an example.
        """
        print(f"\n{self.name.upper()} dataset:")
        print(f"-> Number of graphs: {len(self.graphs)}")
        print(f"-> Node labels: {self.node_unique_labels}")
        print(f"-> Edge labels: {self.edge_unique_labels}")
        print(f"-> Node feature dimensions: {self.node_num_features}")
        self.FB.get_info()
        print(f"-> Example graph: {self.graphs[num_graph]}")
        return

    def balance(self, cls="none", indices=None) -> None:
        """
        Calls GraphBuilder.balance_edges() to balance edges of a specified class.

        Args:
            cls (str): edge class label to balance.
            indices (list, optional): indices of graphs to balance. If None, all graphs are processed.
        """
        cls = int(np.where(cls == self.edge_unique_labels)[0][0])
        if indices is None:
            for i, g in enumerate(self.graphs):
                self.graphs[i] = self.GB.balance_edges(
                    g, self.edge_num_classes, cls=cls
                )
        else:
            for idx in indices:
                self.graphs[idx] = self.GB.balance_edges(
                    self.graphs[idx], self.edge_num_classes, cls=cls
                )
        return

    def get_chunks(self) -> list:
        """
        Returns the feature_chunks list, indicating the contribution (dimensionality)
        of each modality in the node feature.

        Returns:
            list: feature_chunks.
        """
        if len(self.feature_chunks) != self.num_mods:
            self.feature_chunks.pop(0)
        return self.feature_chunks

    def print_graph(
        self,
        num=None,
        node_labels=None,
        labels_ids=None,
        name="doc_graph",
        bidirect=True,
        regions=[],
        preds=None,
    ) -> Image:
        """
        Draws the graph over the document image and saves it.

        Args:
            num (int): which graph/document to print. Random if None.
            node_labels (list): list of node labels.
            labels_ids (list): list of edge label indices to print.
            name (str): output file name prefix.
            bidirect (bool): whether to draw bidirectional edges.
            regions (list): optional list of regions for debugging.
            preds (list): optional predictions to visualize.

        Returns:
            Image: the image with the graph drawn on it.
        """
        if num is None:
            num = randint(0, self.__len__() - 1)
        graph = self.graphs[num]
        graph_path = self.paths[num]
        graph_img = Image.open(graph_path).convert("RGB")
        if labels_ids is None:
            labels_ids = graph.edata["label"].nonzero().flatten().tolist()
        center = lambda rect: ((rect[2] + rect[0]) / 2, (rect[3] + rect[1]) / 2)
        graph_draw = ImageDraw.Draw(graph_img)
        w, h = graph_img.size
        # Use the 'geom' field to draw bounding boxes (assumed to be normalized)
        boxs = graph.ndata["geom"][:, :4].tolist()
        boxs = [[box[0] * w, box[1] * h, box[2] * w, box[3] * h] for box in boxs]

        if node_labels is not None:
            for b, box in enumerate(boxs):
                label = self.node_unique_labels[node_labels[b]]
                graph_draw.rectangle(box, outline=self.COLORS[label], width=2)
        else:
            for box in boxs:
                graph_draw.rectangle(box, outline="blue", width=2)

        for region in regions:
            color = self.COLORS[region[0]]
            graph_draw.rectangle(region[1], outline=color, width=4)

        if preds is not None:
            graph_draw.rectangle(preds, outline="green", width=4)

        u, v = graph.edges()
        for id in labels_ids:
            sc = center(boxs[u[id]])
            ec = center(boxs[v[id]])
            graph_draw.line((sc, ec), fill="violet", width=3)
            if bidirect:
                graph_draw.ellipse(
                    [(sc[0] - 4, sc[1] - 4), (sc[0] + 4, sc[1] + 4)],
                    fill="green",
                    outline="black",
                )
                graph_draw.ellipse(
                    [(ec[0] - 4, ec[1] - 4), (ec[0] + 4, ec[1] + 4)],
                    fill="red",
                    outline="black",
                )

        graph_img.save(self.output_dir / f"{name}.png")
        return graph_img
