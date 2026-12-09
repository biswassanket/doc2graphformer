import torch
from torch.nn import functional as F
import os
from PIL import Image, ImageDraw
import json

from src.data.feature_builder import FeatureBuilder
from src.data.graph_builder import GraphBuilder
from src.data.preprocessing import center
from src.models.graphformer import GraphformerPEneo
from src.paths import CHECKPOINTS, INFERENCE
from src.training.utils import get_device, load_weights
from src.utils import get_config


def inference(weights, paths, device=-1):
    print("Doc2GraphFormer inference")
    device = get_device(device)

    print("-> Creating graphs ...")
    gb = GraphBuilder()
    graphs, _, _, features = gb.get_graph(paths, "CUSTOM")

    print("-> Creating features ...")
    fb = FeatureBuilder(d=device)
    fb.add_features(graphs, features)
    input_dim = graphs[0].ndata["feat"].shape[1]

    print("-> Creating model ...")
    cfg = get_config("model")
    model = GraphformerPEneo(
        input_dim=input_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        num_node_classes=4,
        num_edge_classes=2,
        num_grouping_classes=2,
        dropout=cfg.dropout,
    ).to(device)

    load_weights(model, CHECKPOINTS / weights[0], device)
    model.eval()

    print("Predicting:")
    with torch.no_grad():
        for num, graph in enumerate(graphs):
            _, name = os.path.split(paths[num])
            name = name.split(".")[0]
            print(f" -> {name}")

            _, _, e = model(graph.to(device), graph.ndata["feat"].to(device), None)
            _, epreds = torch.max(F.softmax(e, dim=1), dim=1)

            # Save results
            # We assume an edge prediction of 1 indicates a valid link.
            links = (epreds == 1).nonzero(as_tuple=True)[0].tolist()
            u, v = graph.edges()
            entities = features["boxs"][num]
            contents = features["texts"][num]

            graph_img = Image.open(paths[num]).convert("RGB")
            graph_draw = ImageDraw.Draw(graph_img)

            result = []
            for idx in links:
                pair = {
                    "key": {"text": contents[u[idx]], "box": entities[u[idx]]},
                    "value": {"text": contents[v[idx]], "box": entities[v[idx]]},
                }
                result.append(pair)

                key_center = center(entities[u[idx]])
                value_center = center(entities[v[idx]])
                graph_draw.line((key_center, value_center), fill="violet", width=3)
                graph_draw.ellipse(
                    [
                        (key_center[0] - 4, key_center[1] - 4),
                        (key_center[0] + 4, key_center[1] + 4),
                    ],
                    fill="green",
                    outline="black",
                )
                graph_draw.ellipse(
                    [
                        (value_center[0] - 4, value_center[1] - 4),
                        (value_center[0] + 4, value_center[1] + 4),
                    ],
                    fill="red",
                    outline="black",
                )

            graph_img.save(INFERENCE / f"{name}.png")
            with open(INFERENCE / f"{name}.json", "w") as outfile:
                json.dump(result, outfile)
