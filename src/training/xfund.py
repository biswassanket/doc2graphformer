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
from src.paths import XFUND_TRAIN, XFUND_TEST, CHECKPOINTS, TRAIN_SAMPLES, TEST_SAMPLES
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
from src.settings import XFUND_LANGS
from src.utils import get_config


def e2e(args):

    # configs
    start_training = time.time()
    cfg_train = get_config("train")
    cfg_model = get_config("model")
    seed(cfg_train.seed)
    device = get_device(args.gpu)

    languages = (args.lang,) if args.lang else XFUND_LANGS
    models_by_lang = {}
    if not args.test:
        for lang in languages:
            # Load training data
            data = Document2Graph(
                name="XFUND TRAIN",
                src_path=XFUND_TRAIN,
                lang=lang,
                device=device,
                output_dir=TRAIN_SAMPLES,
            )
            data.get_info()

            ss = KFold(n_splits=10, shuffle=True, random_state=cfg_train.seed)
            cv_indices = ss.split(data.graphs)

            models = models_by_lang[lang] = []
            for train_index, val_index in cv_indices:

                # TRAIN
                train_graphs = [data.graphs[i] for i in train_index]
                mini_batch_size = getattr(cfg_train, "mini_batch_size", None)
                accumulation_steps = getattr(cfg_train, "accumulation_steps", None)
                whole_fold = mini_batch_size is None and accumulation_steps is None
                batch_size = mini_batch_size or len(train_graphs)
                steps = accumulation_steps or 1
                use_amp = device.startswith("cuda") and not whole_fold
                fold = dgl.batch(train_graphs).int().to(device) if whole_fold else None
                mini_batches = [
                    train_graphs[i : i + batch_size]
                    for i in range(0, len(train_graphs), batch_size)
                ]

                val_graphs = [data.graphs[i] for i in val_index]
                vg = dgl.batch(val_graphs).to(device)
                vg = vg.int().to(device)

                input_dim = data.graphs[0].ndata["feat"].shape[1]
                model = GraphformerPEneo(
                    input_dim=input_dim,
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
                    model,
                    name=train_name,
                    metric=cfg_train.stopper_metric,
                    patience=2000,
                )

                print("\n### TRAINING for language {} ###".format(lang))
                print(f"-> Training samples: {len(train_graphs)}")
                print(f"-> Validation samples: {vg.batch_size}\n")

                scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

                for epoch in range(cfg_train.epochs):
                    model.train()
                    optimizer.zero_grad()
                    accumulated_loss = 0.0

                    for i, mini_batch in enumerate(mini_batches):
                        mb = (
                            fold
                            if whole_fold
                            else dgl.batch(mini_batch).int().to(device)
                        )
                        with torch.autocast(device_type="cuda", enabled=use_amp):
                            n_scores, _, e_scores = model(
                                mb, mb.ndata["feat"].to(device), None
                            )
                            n_loss = compute_crossentropy_loss(
                                n_scores, mb.ndata["label"].to(device)
                            )
                            e_loss = compute_crossentropy_loss(
                                e_scores, mb.edata["label"].to(device)
                            )
                            tot_loss = n_loss + e_loss
                            # Scale loss for gradient accumulation
                            tot_loss = tot_loss / steps

                        # Backward pass with gradient scaling
                        scaler.scale(tot_loss).backward()
                        accumulated_loss += tot_loss.item()

                        if (i + 1) % steps == 0 or i + 1 == len(mini_batches):
                            if not whole_fold:
                                scaler.unscale_(optimizer)
                                torch.nn.utils.clip_grad_norm_(
                                    model.parameters(), max_norm=1
                                )
                            scaler.step(optimizer)
                            scaler.update()
                            optimizer.zero_grad()
                            print(
                                "Epoch {:05d} | Mini-batch {}/{} | Accumulated Loss {:.4f}".format(
                                    epoch, i + 1, len(mini_batches), accumulated_loss
                                )
                            )
                            accumulated_loss = 0.0

                    # End of training for the epoch

                    # Validation step after finishing the epoch
                    model.eval()
                    with torch.no_grad():
                        with torch.autocast(device_type="cuda", enabled=use_amp):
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
                            val_macro, _ = get_f1(
                                val_n_scores, vg.ndata["label"].to(device)
                            )
                            val_auc = compute_auc_mc(
                                val_e_scores, vg.edata["label"].to(device)
                            )

                    print(
                        "Epoch {:05d} | ValLoss {:.4f} | ValF1-MACRO {:.4f} | ValAUC-PR {:.4f}".format(
                            epoch, val_tot_loss.item(), val_macro, val_auc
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

    print("\n### TESTING ###")
    languages_results = {}
    for lang in languages:
        models = args.weights if args.test else models_by_lang[lang]
        test_data = Document2Graph(
            name="XFUND TEST",
            src_path=XFUND_TEST,
            lang=lang,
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
        nodes_micro = []
        edges_f1 = []
        test_graph = dgl.batch(test_data.graphs).to(device)

        # Evaluate all models from training folds
        for m in models:
            load_weights(model, CHECKPOINTS / m, device)
            model.eval()
            with torch.no_grad():
                n_scores, _, e_scores = model(
                    test_graph, test_graph.ndata["feat"].to(device), None
                )
                auc = compute_auc_mc(e_scores, test_graph.edata["label"].to(device))
                _, preds = torch.max(F.softmax(e_scores, dim=1), dim=1)
                accuracy, f1 = get_binary_accuracy_and_f1(
                    preds, test_graph.edata["label"]
                )
                _, classes_f1 = get_binary_accuracy_and_f1(
                    preds, test_graph.edata["label"], per_class=True
                )
                edges_f1.append(classes_f1[1])
                macro, micro = get_f1(n_scores, test_graph.ndata["label"].to(device))
                nodes_micro.append(micro)
                if classes_f1[1] >= max(edges_f1):
                    best_model = m

            print("\n### RESULTS {} for language {} ###".format(m, lang))
            print(
                "F1 Edges: None {:.4f} - Pairs {:.4f}".format(
                    classes_f1[0], classes_f1[1]
                )
            )
            print("F1 Nodes: Macro {:.4f} - Micro {:.4f}".format(macro, micro))

        # Load best model for the current language
        print(f"\n -> Loading best model {best_model} for language {lang}")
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

        # Display best results for the current language in original format
        print("\n### BEST RESULTS for language {} ###".format(lang))
        print("AUC {:.4f}".format(auc))
        print("Accuracy {:.4f}".format(accuracy))
        print("F1 Edges: Macro {:.4f} - Micro {:.4f}".format(f1[0], f1[1]))
        print(
            "F1 Edges: None {:.4f} - Pairs {:.4f}".format(classes_f1[0], classes_f1[1])
        )
        print("F1 Nodes: Macro {:.4f} - Micro {:.4f}".format(macro, micro))

        # Store results for averaging later
        languages_results[lang] = {
            "auc": auc,
            "accuracy": accuracy,
            "f1_edges_macro": f1[0],
            "f1_edges_micro": f1[1],
            "f1_edges_none": classes_f1[0],
            "f1_edges_pairs": classes_f1[1],
            "f1_nodes_macro": macro,
            "f1_nodes_micro": micro,
            "nodes_micro_list": nodes_micro,
            "edges_f1_list": edges_f1,
        }

    # Compute and display average results across all languages
    all_auc = [res["auc"] for res in languages_results.values()]
    all_accuracy = [res["accuracy"] for res in languages_results.values()]
    all_f1_edges_macro = [res["f1_edges_macro"] for res in languages_results.values()]
    all_f1_edges_micro = [res["f1_edges_micro"] for res in languages_results.values()]
    all_f1_edges_none = [res["f1_edges_none"] for res in languages_results.values()]
    all_f1_edges_pairs = [res["f1_edges_pairs"] for res in languages_results.values()]
    all_f1_nodes_macro = [res["f1_nodes_macro"] for res in languages_results.values()]
    all_f1_nodes_micro = [res["f1_nodes_micro"] for res in languages_results.values()]

    print("\n### AVG RESULTS ACROSS LANGUAGES ###")
    print("AUC: MEAN {:.4f} | STD {:.4f}".format(np.mean(all_auc), np.std(all_auc)))
    print(
        "Accuracy: MEAN {:.4f} | STD {:.4f}".format(
            np.mean(all_accuracy), np.std(all_accuracy)
        )
    )
    print(
        "F1 Edges Macro: MEAN {:.4f} | STD {:.4f}".format(
            np.mean(all_f1_edges_macro), np.std(all_f1_edges_macro)
        )
    )
    print(
        "F1 Edges Micro: MEAN {:.4f} | STD {:.4f}".format(
            np.mean(all_f1_edges_micro), np.std(all_f1_edges_micro)
        )
    )
    print(
        "F1 Edges None: MEAN {:.4f} | STD {:.4f}".format(
            np.mean(all_f1_edges_none), np.std(all_f1_edges_none)
        )
    )
    print(
        "F1 Edges Pairs: MEAN {:.4f} | STD {:.4f}".format(
            np.mean(all_f1_edges_pairs), np.std(all_f1_edges_pairs)
        )
    )
    print(
        "F1 Nodes Macro: MEAN {:.4f} | STD {:.4f}".format(
            np.mean(all_f1_nodes_macro), np.std(all_f1_nodes_macro)
        )
    )
    print(
        "F1 Nodes Micro: MEAN {:.4f} | STD {:.4f}".format(
            np.mean(all_f1_nodes_micro), np.std(all_f1_nodes_micro)
        )
    )

    if not args.test:
        feat_n, feat_e = get_features(args)
        model_cfg = get_config("model")
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        results = {
            "MODEL": {
                "name": model.__class__.__name__,
                "weights": best_model,
                "net-params": total_params,  # Replace with total parameter count if needed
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
                "std-pairs": np.std(all_f1_edges_pairs),
                "mean-pairs": np.mean(all_f1_edges_pairs),
            },
        }
        save_test_results(train_name, results)
        print("END TRAINING:", time.time() - start_training)

    return {
        "best_model": best_model,
        "Pairs-F1": {
            "max": max(all_f1_edges_pairs),
            "mean": np.mean(all_f1_edges_pairs),
            "std": np.std(all_f1_edges_pairs),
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
            name="XFUND TRAIN",
            src_path=XFUND_TRAIN,
            lang=args.lang or "es",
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
                _, _, scores = model(tg, tg.ndata["feat"].to(device), None)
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
        name="XFUND TEST",
        src_path=XFUND_TEST,
        lang=args.lang or "es",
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
            accuracy, f1 = get_binary_accuracy_and_f1(preds, test_graph.edata["label"])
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
                "name": model.__class__.__name__,
                "weights": best_model,
                "net-params": total_params,  # Replace with total parameter count if needed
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


def train_xfund(args):

    if args.model == "e2e":
        e2e(args)
    elif args.model == "edge":
        entity_linking(args)
    else:
        raise Exception("Model selected does not exist. Choose 'e2e' or 'edge'.")
    return
