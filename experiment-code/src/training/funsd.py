from datetime import datetime
from sklearn.model_selection import KFold
import torch
from torch.nn import functional as F
from random import seed
import dgl
import time
from statistics import mean
import numpy as np

from src.data.dataloader import Document2Graph
from src.paths import FUNSD_TRAIN, FUNSD_TEST, CHECKPOINTS, TRAIN_SAMPLES, TEST_SAMPLES
from src.training.losses import compute_crossentropy_loss
from src.training.metrics import compute_auc_mc, get_binary_accuracy_and_f1, get_f1
from src.training.utils import (
    load_weights,
    EarlyStopping,
    get_device,
    get_features,
    save_test_results,
)
from src.models.graphformer import GraphformerPEneo
from src.utils import get_config


def e2e(args):

    # configs
    start_training = time.time()
    cfg_train = get_config("train")
    cfg_model = get_config("model")
    seed(cfg_train.seed)
    device = get_device(args.gpu)

    if not args.test:
        # Load training data
        data = Document2Graph(
            name="FUNSD TRAIN",
            src_path=FUNSD_TRAIN,
            lang="en",
            device=device,
            output_dir=TRAIN_SAMPLES,
        )
        data.get_info()

        ss = KFold(n_splits=10, shuffle=True, random_state=cfg_train.seed)
        cv_indices = ss.split(data.graphs)

        models = []
        for train_index, val_index in cv_indices:

            # TRAIN
            train_graphs = [data.graphs[i] for i in train_index]
            tg = dgl.batch(train_graphs).to(device)
            tg = tg.int()  # ensure integer type if needed

            val_graphs = [data.graphs[i] for i in val_index]
            vg = dgl.batch(val_graphs).to(device)
            vg = vg.int().to(device)

            input_dim = data.graphs[0].ndata["feat"].shape[1]
            model = GraphformerPEneo(
                input_dim=input_dim,  # computed dynamically from your feature chunks
                hidden_dim=cfg_model.hidden_dim,
                num_layers=cfg_model.num_layers,
                num_heads=cfg_model.num_heads,
                num_node_classes=data.num_node_classes,
                num_edge_classes=data.num_edge_classes,
                num_grouping_classes=2,
                dropout=cfg_model.dropout,
            ).to(device)

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=float(cfg_train.lr),
                weight_decay=float(cfg_train.weight_decay),
            )
            e = datetime.now()
            train_name = args.model + f'-{e.strftime("%Y%m%d-%H%M%S-%f")}'
            models.append(train_name + ".pt")
            stopper = EarlyStopping(
                model, name=train_name, metric=cfg_train.stopper_metric, patience=2000
            )

            print("\n### TRAINING ###")
            print(f"-> Training samples: {tg.batch_size}")
            print(f"-> Validation samples: {vg.batch_size}\n")

            for epoch in range(cfg_train.epochs):
                model.train()
                n_scores, _, e_scores = model(tg, tg.ndata["feat"].to(device), None)
                n_loss = compute_crossentropy_loss(
                    n_scores, tg.ndata["label"].to(device)
                )
                e_loss = compute_crossentropy_loss(
                    e_scores, tg.edata["label"].to(device)
                )
                tot_loss = n_loss + e_loss
                macro, micro = get_f1(n_scores, tg.ndata["label"].to(device))
                auc = compute_auc_mc(e_scores, tg.edata["label"].to(device))

                optimizer.zero_grad()
                tot_loss.backward()
                _ = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_n_scores, _, val_e_scores = model(
                        vg, vg.ndata["feat"].to(device), None
                    )
                    val_n_loss = compute_crossentropy_loss(
                        val_n_scores, vg.ndata["label"].to(device)
                    )
                    val_e_loss = compute_crossentropy_loss(
                        val_e_scores, vg.edata["label"].to(device)
                    )
                    val_tot_loss = val_n_loss + val_e_loss
                    val_macro, _ = get_f1(val_n_scores, vg.ndata["label"].to(device))
                    val_auc = compute_auc_mc(val_e_scores, vg.edata["label"].to(device))

                print(
                    "Epoch {:05d} | TrainLoss {:.4f} | TrainF1-MACRO {:.4f} | TrainAUC-PR {:.4f} | ValLoss {:.4f} | ValF1-MACRO {:.4f} | ValAUC-PR {:.4f}".format(
                        epoch,
                        tot_loss.item(),
                        macro,
                        auc,
                        val_tot_loss.item(),
                        val_macro,
                        val_auc,
                    )
                )

                step_value = (
                    val_tot_loss.item()
                    if cfg_train.stopper_metric == "loss"
                    else val_auc
                )
                if stopper.step(step_value) == "stop":
                    break
                torch.cuda.empty_cache()

            # Save metrics for this fold
            # (You can store more detailed metrics as needed)
    else:
        print("\n### SKIP TRAINING ###")
        print(f"-> loading {args.weights}")
        models = args.weights

    print("\n### TESTING ###")
    test_data = Document2Graph(
        name="FUNSD TEST",
        src_path=FUNSD_TEST,
        lang="en",
        device=device,
        output_dir=TEST_SAMPLES,
    )
    test_data.get_info()

    # For testing, create a new instance of the model
    input_dim_test = test_data.graphs[0].ndata["feat"].shape[1]
    model = GraphformerPEneo(
        input_dim=input_dim_test,
        hidden_dim=cfg_model.hidden_dim,
        num_layers=cfg_model.num_layers,
        num_heads=cfg_model.num_heads,
        num_node_classes=test_data.num_node_classes,
        num_edge_classes=test_data.num_edge_classes,
        num_grouping_classes=2,
        dropout=cfg_model.dropout,
    ).to(device)

    best_model = ""
    nodes_micro = []
    edges_f1 = []
    test_graph = dgl.batch(test_data.graphs).to(device)

    for m in models:
        load_weights(model, CHECKPOINTS / m, device)
        model.eval()
        with torch.no_grad():
            n_scores, _, e_scores = model(
                test_graph, test_graph.ndata["feat"].to(device), None
            )
            auc = compute_auc_mc(e_scores, test_graph.edata["label"].to(device))
            _, preds = torch.max(F.softmax(e_scores, dim=1), dim=1)
            accuracy, f1 = get_binary_accuracy_and_f1(preds, test_graph.edata["label"])
            _, classes_f1 = get_binary_accuracy_and_f1(
                preds, test_graph.edata["label"], per_class=True
            )
            edges_f1.append(classes_f1[1])
            macro, micro = get_f1(n_scores, test_graph.ndata["label"].to(device))
            nodes_micro.append(micro)
            if classes_f1[1] >= max(edges_f1):
                best_model = m

            test_graph.edata["preds"] = preds

        print("\n### RESULTS {} ###".format(m))
        print(
            "F1 Edges: None {:.4f} - Pairs {:.4f}".format(classes_f1[0], classes_f1[1])
        )
        print("F1 Nodes: Macro {:.4f} - Micro {:.4f}".format(macro, micro))

    print(f"\n -> Loading best model {best_model}")
    load_weights(model, CHECKPOINTS / best_model, device)
    model.eval()
    with torch.no_grad():
        n_scores, _, e_scores = model(
            test_graph, test_graph.ndata["feat"].to(device), None
        )
        auc = compute_auc_mc(e_scores, test_graph.edata["label"].to(device))
        _, epreds = torch.max(F.softmax(e_scores, dim=1), dim=1)
        test_graph.edata["preds"] = epreds
        accuracy, f1 = get_binary_accuracy_and_f1(epreds, test_graph.edata["label"])
        _, classes_f1 = get_binary_accuracy_and_f1(
            epreds, test_graph.edata["label"], per_class=True
        )
        macro, micro = get_f1(n_scores, test_graph.ndata["label"].to(device))

    print("\n### BEST RESULTS ###")
    print("AUC {:.4f}".format(auc))
    print("Accuracy {:.4f}".format(accuracy))
    print("F1 Edges: Macro {:.4f} - Micro {:.4f}".format(f1[0], f1[1]))
    print("F1 Edges: None {:.4f} - Pairs {:.4f}".format(classes_f1[0], classes_f1[1]))
    print("F1 Nodes: Macro {:.4f} - Micro {:.4f}".format(macro, micro))

    print("\n### AVG RESULTS ###")
    print(
        "Semantic Entity Labeling: MEAN ",
        mean(nodes_micro),
        " STD: ",
        np.std(nodes_micro),
    )
    print("Entity Linking: MEAN ", mean(edges_f1), " STD: ", np.std(edges_f1))

    if not args.test:
        feat_n, feat_e = get_features(args)
        model_cfg = get_config("model")
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        results = {
            "MODEL": {
                "name": model.__class__.__name__,
                "weights": best_model,
                "net-params": total_params,
                "num-layers": model_cfg.num_layers,
                "projector-output": model_cfg.out_chunks,
                "dropout": model_cfg.dropout,
                "lastFC": model_cfg.hidden_dim,
            },
            "FEATURES": {"nodes": feat_n, "edges": feat_e},
            "PARAMS": {
                "start-lr": cfg_train.lr,
                "weight-decay": cfg_train.weight_decay,
                "seed": cfg_train.seed,
            },
            "RESULTS": {
                "val-loss": stopper.best_score,
                "f1-scores": f1,
                "f1-classes": classes_f1,
                "nodes-f1": [macro, micro],
                "AUC-PR": auc,
                "ACCURACY": accuracy,
                "std-pairs": np.std(edges_f1),
                "mean-pairs": mean(edges_f1),
            },
        }
        save_test_results(train_name, results)
        print("END TRAINING:", time.time() - start_training)

    return {
        "best_model": best_model,
        "Pairs-F1": {
            "max": max(edges_f1),
            "mean": mean(edges_f1),
            "std": np.std(edges_f1),
        },
    }


def entity_linking(args):
    # configs
    start_training = time.time()
    cfg_train = get_config("train")
    cfg_model = get_config("model")
    seed(cfg_train.seed)
    device = get_device(args.gpu)

    if not args.test:
        # Load training data
        data = Document2Graph(
            name="FUNSD TRAIN",
            src_path=FUNSD_TRAIN,
            lang="en",
            device=device,
            output_dir=TRAIN_SAMPLES,
        )
        data.get_info()

        ss = KFold(n_splits=10, shuffle=True, random_state=cfg_train.seed)
        cv_indices = ss.split(data.graphs)

        models = []
        for train_index, val_index in cv_indices:
            # TRAIN
            train_graphs = [data.graphs[i] for i in train_index]
            tg = dgl.batch(train_graphs).to(device)
            tg = tg.int().to(device)

            val_graphs = [data.graphs[i] for i in val_index]
            vg = dgl.batch(val_graphs).to(device)
            vg = vg.int().to(device)

            # For entity linking, we only need the edge head.
            # We create the GraphformerPEneo model and ignore the line extraction head during loss computation.
            input_dim = data.graphs[0].ndata["feat"].shape[1]
            model = GraphformerPEneo(
                input_dim=input_dim,  # computed dynamically from your feature chunks
                hidden_dim=cfg_model.hidden_dim,
                num_layers=cfg_model.num_layers,
                num_heads=cfg_model.num_heads,
                num_node_classes=data.num_node_classes,
                num_edge_classes=data.num_edge_classes,
                num_grouping_classes=2,
                dropout=cfg_model.dropout,
            ).to(device)

            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=float(cfg_train.lr),
                weight_decay=float(cfg_train.weight_decay),
            )
            e = datetime.now()
            train_name = args.model + f'-{e.strftime("%Y%m%d-%H%M%S-%f")}'
            models.append(train_name + ".pt")
            stopper = EarlyStopping(
                model, name=train_name, metric=cfg_train.stopper_metric, patience=1000
            )

            print("\n### TRAINING ###")
            print(f"-> Training samples: {tg.batch_size}")
            print(f"-> Validation samples: {vg.batch_size}\n")

            for epoch in range(cfg_train.epochs):
                model.train()
                # For entity linking, we get only the edge predictions.
                # We still need to call the model with the full forward; here, we ignore the node head.
                scores = model(tg, tg.ndata["feat"].to(device), None)[2]
                loss = compute_crossentropy_loss(scores, tg.edata["label"].to(device))
                auc = compute_auc_mc(scores, tg.edata["label"].to(device))

                optimizer.zero_grad()
                loss.backward()
                _ = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_scores = model(vg, vg.ndata["feat"].to(device), None)[2]
                    val_loss = compute_crossentropy_loss(
                        val_scores, vg.edata["label"].to(device)
                    )
                    val_auc = compute_auc_mc(val_scores, vg.edata["label"].to(device))

                print(
                    "Epoch {:05d} | TrainLoss {:.4f} | TrainAUC-PR {:.4f} | ValLoss {:.4f} | ValAUC-PR {:.4f} |".format(
                        epoch, loss.item(), auc, val_loss.item(), val_auc
                    )
                )

                step_value = (
                    val_loss.item() if cfg_train.stopper_metric == "loss" else val_auc
                )
                if stopper.step(step_value) == "stop":
                    break
                torch.cuda.empty_cache()

            # Save fold metrics as needed
    else:
        print("\n### SKIP TRAINING ###")
        print(f"-> loading {args.weights}")
        models = args.weights

        print("\n### TESTING ###")
        test_data = Document2Graph(
            name="FUNSD TEST",
            src_path=FUNSD_TEST,
            lang="en",
            device=device,
            output_dir=TEST_SAMPLES,
        )
        test_data.get_info()
        input_dim_test = test_data.graphs[0].ndata["feat"].shape[1]
        model = GraphformerPEneo(
            input_dim=input_dim_test,
            hidden_dim=cfg_model.hidden_dim,
            num_layers=cfg_model.num_layers,
            num_heads=cfg_model.num_heads,
            num_node_classes=test_data.num_node_classes,
            num_edge_classes=test_data.num_edge_classes,
            num_grouping_classes=2,
            dropout=cfg_model.dropout,
        ).to(device)
        best_model = ""
        pair_scores = []
        test_graph = dgl.batch(test_data.graphs).to(device)

        for m in models:
            load_weights(model, CHECKPOINTS / m, device)
            model.eval()
            with torch.no_grad():
                scores = model(test_graph, test_graph.ndata["feat"].to(device), None)[2]
                auc = compute_auc_mc(scores, test_graph.edata["label"].to(device))
                _, preds = torch.max(F.softmax(scores, dim=1), dim=1)
                accuracy, f1 = get_binary_accuracy_and_f1(
                    preds, test_graph.edata["label"]
                )
                _, classes_f1 = get_binary_accuracy_and_f1(
                    preds, test_graph.edata["label"], per_class=True
                )
                pair_scores.append(classes_f1[1])
                if classes_f1[1] >= max(pair_scores):
                    best_model = m
            print(f"\n### RESULTS {m} ###")
            print("F1 Score: Macro {:.4f} - Micro {:.4f}".format(f1[0], f1[1]))
            print(
                "F1 Classes: None {:.4f} - Pairs {:.4f}".format(
                    classes_f1[0], classes_f1[1]
                )
            )

        print(f"\nLoading best model {best_model}")
        load_weights(model, CHECKPOINTS / best_model, device)
        model.eval()
        with torch.no_grad():
            scores = model(test_graph, test_graph.ndata["feat"].to(device), None)[2]
            auc = compute_auc_mc(scores, test_graph.edata["label"].to(device))
            _, preds = torch.max(F.softmax(scores, dim=1), dim=1)
            test_graph.edata["preds"] = preds
            accuracy, f1 = get_binary_accuracy_and_f1(preds, test_graph.edata["label"])
            _, classes_f1 = get_binary_accuracy_and_f1(
                preds, test_graph.edata["label"], per_class=True
            )

    if not args.test:
        feat_n, feat_e = get_features(args)
        model_cfg = get_config("model")
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        results = {
            "MODEL": {
                "name": "GraphformerPEneo",
                "weights": best_model,
                "net-params": total_params(),
                "num-layers": model_cfg.num_layers,
                "projector-output": model_cfg.out_chunks,
                "dropout": model_cfg.dropout,
                "lastFC": model_cfg.hidden_dim,
            },
            "FEATURES": {"nodes": feat_n, "edges": feat_e},
            "PARAMS": {
                "start-lr": cfg_train.lr,
                "weight-decay": cfg_train.weight_decay,
                "seed": cfg_train.seed,
            },
            "RESULTS": {
                "val-loss": stopper.best_score,
                "f1-scores": f1,
                "f1-classes": classes_f1,
                "AUC-PR": auc,
                "ACCURACY": accuracy,
                "std-pairs": np.std(pair_scores),
                "mean-pairs": mean(pair_scores),
            },
        }
        save_test_results(train_name, results)
        print("END TRAINING:", time.time() - start_training)

    return {
        "best_model": best_model,
        "Pairs-F1": {
            "max": max(pair_scores),
            "mean": mean(pair_scores),
            "std": np.std(pair_scores),
        },
    }


def train_funsd(args):

    if args.model == "e2e":
        e2e(args)
    elif args.model == "edge":
        entity_linking(args)
    else:
        raise Exception("Model selected does not exist. Choose 'e2e' or 'edge'.")
    return
