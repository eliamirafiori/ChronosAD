import torch
import wandb
import argparse
import os
import glob
import transformers

import numpy as np
import pandas as pd

from torch import nn
from tqdm import tqdm
from datetime import datetime
from sklearn.utils import shuffle
from torch.nn import functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score

from models.lstm_atn import ChronosLSTM
from src.chronos import ChronosPipeline
from utils.utils import save_qualitative_results
from utils.fordA_utils import fordADatasetGenerator
from utils.PPOC_utils import PPOC_dataset_generator
from utils.swat_utils import swat_dataset_generator
from utils.mitBIH_utils import mitBIH_dataset_generator
from utils.cwru_utilities import cwru_dataset_generator
from utils.comcat_utils import comcat_dataset_generator
from utils.waveForm_utils import waveForm_dataset_generator
from utils.twoLeadECG_utils import twoLeadECG_dataset_generator
from utils.strawberry_utils import strawberry_dataset_generator
from utils.twoPatterns_utils import twoPatterns_dataset_generator
from utils.landingGear_utils import landingGear_dataset_generator
from utils.utils import get_chronos_cache_embeddings, save_chronos_cache_embeddings
from utils.uWaveGestureLibraryY_utils import uWaveGestureLibraryY_dataset_generator
from utils.smallKitchenAppliances_utils import smallKitchenAppliances_dataset_generator


def create_chronos_embeddings(
    data: pd.DataFrame, batch_size: int, device: torch.device = "cpu"
):
    feature_columns = [col for col in data.columns if col != "class"]
    dataframe_dict = {col: [] for col in feature_columns}

    chronos = ChronosPipeline.from_pretrained(
        "amazon/chronos-t5-large",
        device_map=device,
        torch_dtype=torch.float32,
    )

    def to_list_of_dicts(embedings: torch.tensor, scale: torch.tensor):
        embeddings_np = embedings.detach().cpu().numpy()
        scale_np = scale.detach().cpu().numpy()
        return [{"embeddings": e, "scale": b} for e, b in zip(embeddings_np, scale_np)]

    for i in tqdm(range(0, data.shape[0], batch_size)):
        batch_data = data.iloc[i : i + batch_size]

        for col in feature_columns:
            batch_data_col = None

            try:
                batch_data_col = torch.tensor(
                    np.stack(np.array(batch_data[col].values)), dtype=torch.float32
                )
            except Exception as e:
                batch_data_col = [
                    torch.tensor(np.array(item), dtype=torch.float32)
                    for item in batch_data[col].values
                ]

            chronos_emb = chronos.embed(batch_data_col)
            dataframe_dict[col] = dataframe_dict[col] + to_list_of_dicts(
                chronos_emb[0], chronos_emb[1]
            )

    dataframe_dict["class"] = data["class"].tolist()

    del chronos
    torch.cuda.empty_cache()

    return pd.DataFrame(dataframe_dict, index=data.index)


def train_model(
    model,
    criterion,
    optimizer,
    train_X,
    train_Y,
    num_epochs,
    device,
    batch_size,
    wandb_run=None,
    name="",
):
    print("Start training the model [...]")

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        with tqdm(
            total=len(train_X), desc=f"Epoch {epoch+1}/{num_epochs}", unit="batch"
        ) as pbar:
            for i in range(0, train_X.shape[0], batch_size):
                batch_data = train_X.iloc[i : i + batch_size]

                if batch_data.shape[0] < 2:  # For batch normalization
                    continue

                optimizer.zero_grad()
                output = model(batch_data)
                class_b = torch.tensor(
                    np.array(train_Y.iloc[i : i + batch_size]),
                    device=device,
                    dtype=torch.float,
                ).view(-1, 1)
                loss = criterion(output, class_b)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                pbar.set_postfix({"loss": running_loss / (i + 1)})
                pbar.update(batch_size)

        wandb_run.log({f"{name}/train_loss": running_loss / (i + 1), "epoch": epoch})


def evaluate_model(
    model, criterion, test_X, test_Y, device, batch_size, wandb_run=None, name=""
):
    print("Start evaluating the model [...]")
    model.eval()

    correct = 0
    running_loss = 0
    output_concat = []
    with torch.no_grad():
        with tqdm(total=len(test_X), desc="Evaluating", unit="batch") as pbar:
            for i in range(0, test_X.shape[0], batch_size):
                batch_data = test_X.iloc[i : i + batch_size]

                output = model(batch_data)
                class_b = torch.tensor(
                    np.array(test_Y.iloc[i : i + batch_size]),
                    device=device,
                    dtype=torch.float,
                ).view(-1, 1)
                loss = criterion(output, class_b)
                pred = (output > 0.5).float()
                batch_correct = (pred == class_b).sum().item()
                correct += batch_correct
                running_loss += loss.item()
                output_concat.append(output.cpu().numpy())
                pbar.set_postfix(
                    {
                        "accuracy": batch_correct / len(batch_data),
                        "loss": running_loss / (i + 1),
                    }
                )
                pbar.update(batch_size)

    wandb_run.log({f"{name}/test_loss": running_loss / (i + 1), "epoch": 1})
    print(f"{name}/test_loss:{running_loss/(i+1)}")

    output_concat = np.concatenate(output_concat).flatten()

    FPR, TPR, roc_thresholds = roc_curve(test_Y, output_concat)
    optimal_idx = np.argmax(TPR - FPR)
    optimal_threshold = roc_thresholds[optimal_idx]

    pred = (output_concat > optimal_threshold).astype(float)
    correct = (pred == test_Y).sum().item()
    optimal_accuracy = correct / len(test_Y)

    wandb_run.log({f"{name}/test_accuracy": optimal_accuracy, "epoch": 1})
    print(f"{name}/test_accuracy: {optimal_accuracy}")

    print(f"{name}/AUC:{roc_auc_score(test_Y, output_concat)}")
    wandb_run.log({f"{name}/AUC": roc_auc_score(test_Y, output_concat), "epoch": 1})
    print(f"{name}/AP:{average_precision_score(test_Y, output_concat)}")
    wandb_run.log(
        {f"{name}/AP": average_precision_score(test_Y, output_concat), "epoch": 1}
    )

    return pred


def main(args):
    print(f"Arguments: {args}")

    # Set seed for reproducibility.
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    transformers.set_seed(args.seed)

    device = torch.device(
        f"cuda:{args.gpu_idx}" if torch.cuda.is_available() else "cpu"
    )

    wandb_run = None
    dt_string = datetime.now().strftime("%d-%m-%Y-%H-%M")

    wandb.init(
        entity="intelligoml",
        project="chronos_ad",
        name=f"{args.model}_{dt_string}_LR-{args.learning_rate}_BS-{args.batch_size}_EP-{args.num_epochs}_CL-{args.context}",
        config=args,
        mode="online" if args.use_wandb else "disabled",
        group=args.dataset_name,
    )
    wandb_run = wandb

    dataGenerator = None
    multi_region = args.dataset_names is not None and args.dataset_paths is not None

    if multi_region:
        names = [n.strip() for n in args.dataset_names.split(",")]
        paths = [p.strip() for p in args.dataset_paths.split(",")]
        if len(names) != len(paths):
            raise Exception(
                "--dataset_names and --dataset_paths must have the same number "
                f"of entries (got {len(names)} names and {len(paths)} paths)."
            )
        # Validate all are comcat-based datasets.
        for n in names:
            if n.lower() not in ("comcat", "italy", "switzerland", "japan"):
                raise Exception(
                    f"Multi-region training currently supports only comcat-based "
                    f"datasets. Got: {n}"
                )
    elif args.dataset_name.lower() == "cwru":
        dataGenerator = cwru_dataset_generator(args.dataset_path, args.context)
    elif args.dataset_name.lower() in ("comcat", "italy", "switzerland", "japan"):
        dataGenerator = comcat_dataset_generator(
            path=args.dataset_path,
            context=args.context,
            bin_size_days=args.bin_size_days,
            mag_threshold=args.mag_threshold,
            anomaly_rate=args.anomaly_rate,
            normalize=args.normalize,
        )
    elif args.dataset_name.lower() == "landinggear":
        dataGenerator = landingGear_dataset_generator(args.dataset_path, args.context)
    elif args.dataset_name.lower() == "forda":
        dataGenerator = fordADatasetGenerator(args.dataset_path, args.context)
    elif args.dataset_name.lower() == "ppoc":
        dataGenerator = PPOC_dataset_generator(args.dataset_path, args.context)
    elif args.dataset_name.lower() == "twoleadecg":
        dataGenerator = twoLeadECG_dataset_generator(args.dataset_path, args.context)
    elif args.dataset_name.lower() == "strawberry":
        dataGenerator = strawberry_dataset_generator(args.dataset_path, args.context)
    elif args.dataset_name.lower() == "twopatterns":
        dataGenerator = twoPatterns_dataset_generator(args.dataset_path, args.context)
    elif args.dataset_name.lower() == "uwave":
        dataGenerator = uWaveGestureLibraryY_dataset_generator(
            args.dataset_path, args.context
        )
    elif args.dataset_name.lower() == "smallkitchen":
        dataGenerator = smallKitchenAppliances_dataset_generator(
            args.dataset_path, args.context
        )
    elif args.dataset_name.lower() == "waveform":
        dataGenerator = waveForm_dataset_generator(args.dataset_path, args.context)
    elif args.dataset_name.lower() == "swat":
        dataGenerator = swat_dataset_generator(
            args.dataset_path, args.context, args.seed, sampling_rate=0.8
        )
    elif args.dataset_name.lower() == "mit-bih":
        dataGenerator = mitBIH_dataset_generator(args.dataset_path, args.seed)
    else:
        raise Exception("Error: Wrong dataset name!")

    if multi_region:
        # --- Multi-region training: combine embeddings from all datasets ---
        all_embeddings = []
        all_source_names = []

        for name, path in zip(names, paths):
            print(f"Loading multi-region dataset: {name} from {path}")
            gen = comcat_dataset_generator(
                path=path,
                context=args.context,
                bin_size_days=args.bin_size_days,
                mag_threshold=args.mag_threshold,
                anomaly_rate=args.anomaly_rate,
                normalize=args.normalize,
            )
            for fileName, data in gen:
                cache_name = f"{name}_{fileName}"
                embeddings = get_chronos_cache_embeddings(
                    cache_name, name, args.context
                )
                if embeddings is None:
                    embeddings = create_chronos_embeddings(
                        data, args.batch_size, device
                    )
                    save_chronos_cache_embeddings(
                        embeddings, cache_name, name, args.context
                    )
                embeddings["source_dataset"] = name
                all_embeddings.append(embeddings)
                all_source_names.append(name)

        if not all_embeddings:
            raise Exception("No embeddings loaded for multi-region training.")

        combined = pd.concat(all_embeddings, ignore_index=True)
        combined = shuffle(combined, random_state=args.seed)

        train_X, test_X, train_y, test_y = train_test_split(
            combined.loc[:, ~combined.columns.isin(["class", "source_dataset"])],
            combined["class"],
            test_size=0.2,
            stratify=combined["class"],
            random_state=args.seed,
        )

        class_counts = np.bincount(
            np.astype(np.array(train_y), int)
        )
        if len(class_counts) < 2 or class_counts.min() < 2:
            raise Exception(
                f"Not enough samples per class in combined training data "
                f"(counts: {class_counts})."
            )

        num_classes = len(class_counts)
        weights = class_counts.sum() / (num_classes * class_counts)
        pos_weight = torch.tensor(weights[1], dtype=torch.float32)

        model = None
        if args.model.lower() == "chronoslstm":
            model = ChronosLSTM(
                device, train_X.shape[1], dataset="+".join(names)
            ).to(device)
        else:
            raise Exception("Error: Invalid model name!")

        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

        train_name = "+".join(names)
        print(f"Starting multi-region training on: {train_name}")
        train_model(
            model,
            criterion,
            optimizer,
            train_X,
            train_y,
            args.num_epochs,
            device,
            args.batch_size,
            wandb_run,
            train_name,
        )

        predictions = evaluate_model(
            model,
            criterion,
            test_X,
            test_y,
            device,
            args.batch_size,
            wandb_run,
            train_name,
        )

        if args.qualitative_results:
            print("Qualitative results not supported for multi-region training.")

        # --- Cross-test phase (multi-region) ---
        if args.cross_test is not None:
            cross_path = os.path.join(args.cross_test_path, args.cross_test)
            if not glob.glob(os.path.join(cross_path, "*.csv")):
                cross_path = args.cross_test_path
            cross_model_path = f".cache/cross_test_model_multi_{'_'.join(names)}.pt"

            torch.save(model.state_dict(), cross_model_path)
            print(f"Model saved to {cross_model_path} for cross-testing.")

            cross_gen = comcat_dataset_generator(
                path=cross_path,
                context=args.context,
                bin_size_days=args.cross_test_bin_size if args.cross_test_bin_size is not None else args.bin_size_days,
                mag_threshold=args.cross_test_mag_threshold if args.cross_test_mag_threshold is not None else args.mag_threshold,
                anomaly_rate=args.cross_test_anomaly_rate if args.cross_test_anomaly_rate is not None else args.anomaly_rate,
                normalize=args.normalize,
            )

            for cross_file, cross_data in cross_gen:
                cross_embeddings = get_chronos_cache_embeddings(
                    cross_file, args.cross_test, args.context
                )
                if cross_embeddings is None:
                    cross_embeddings = create_chronos_embeddings(
                        cross_data, args.batch_size, device
                    )
                    save_chronos_cache_embeddings(
                        cross_embeddings, cross_file, args.cross_test, args.context
                    )

                cross_X = cross_embeddings.loc[:, cross_embeddings.columns != "class"]
                cross_y = cross_embeddings["class"]

                if len(cross_X) == 0:
                    print(f"Skipping cross-test {cross_file}: no data.")
                    continue

                if len(np.unique(cross_y)) < 2:
                    print(
                        f"Skipping cross-test {cross_file}: only one class present "
                        f"(counts: {np.bincount(np.astype(np.array(cross_y), int))})."
                    )
                    continue

                cross_model = ChronosLSTM(
                    device, train_X.shape[1], dataset=args.cross_test
                ).to(device)
                cross_model.load_state_dict(torch.load(cross_model_path))
                cross_model.eval()

                cross_criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

                print(
                    f"Cross-testing on {cross_file} (trained on {train_name})..."
                )
                evaluate_model(
                    cross_model,
                    cross_criterion,
                    cross_X,
                    cross_y,
                    device,
                    args.batch_size,
                    wandb_run,
                    f"cross_test/{args.cross_test}/{cross_file}",
                )

            os.remove(cross_model_path)

    else:
        # --- Single-region training (existing behavior) ---
        for fileName, data in dataGenerator:
            embeddings = get_chronos_cache_embeddings(
                fileName, args.dataset_name, args.context
            )
            if embeddings is None:
                embeddings = create_chronos_embeddings(data, args.batch_size, device)
                save_chronos_cache_embeddings(
                    embeddings, fileName, args.dataset_name, args.context
                )

            embeddings = shuffle(embeddings, random_state=args.seed)

            train_X, test_X, train_y, test_y = train_test_split(
                embeddings.loc[:, embeddings.columns != "class"],
                embeddings["class"],
                test_size=0.2,
                stratify=embeddings["class"],
                random_state=args.seed,
            )

            class_counts = np.bincount(
                np.astype(np.array(train_y), int)
            )
            if len(class_counts) < 2 or class_counts.min() < 2:
                print(
                    f"Skipping {fileName}: not enough samples per class "
                    f"(counts: {class_counts})"
                )
                continue

            num_classes = len(class_counts)

            weights = class_counts.sum() / (num_classes * class_counts)
            pos_weight = torch.tensor(weights[1], dtype=torch.float32)

            model = None
            if args.model.lower() == "chronoslstm":
                model = ChronosLSTM(device, train_X.shape[1], dataset=args.dataset_name).to(
                    device
                )
            else:
                raise Exception("Error: Invalid model name!")

            criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

            train_model(
                model,
                criterion,
                optimizer,
                train_X,
                train_y,
                args.num_epochs,
                device,
                args.batch_size,
                wandb_run,
                fileName,
            )

            predictions = evaluate_model(
                model,
                criterion,
                test_X,
                test_y,
                device,
                args.batch_size,
                wandb_run,
                fileName,
            )

            if args.qualitative_results:
                test_x_orignal = data.loc[test_X.index, data.columns != "class"]
                test_y_orignal = data.loc[test_X.index, data.columns == "class"]
                print("Saving qualitative results [...]")
                save_qualitative_results(
                    test_x_orignal,
                    test_y_orignal,
                    predictions,
                    args.dataset_name + "_" + fileName,
                )
                print("Qualitative results saved!")

            # --- Cross-test phase (single-region) ---
            if args.cross_test is not None:
                cross_path = os.path.join(args.cross_test_path, args.cross_test)
                if not glob.glob(os.path.join(cross_path, "*.csv")):
                    cross_path = args.cross_test_path
                cross_model_path = f".cache/cross_test_model_{args.dataset_name}_{fileName}.pt"

                torch.save(model.state_dict(), cross_model_path)
                print(f"Model saved to {cross_model_path} for cross-testing.")

                cross_gen = comcat_dataset_generator(
                    path=cross_path,
                    context=args.context,
                    bin_size_days=args.cross_test_bin_size if args.cross_test_bin_size is not None else args.bin_size_days,
                    mag_threshold=args.cross_test_mag_threshold if args.cross_test_mag_threshold is not None else args.mag_threshold,
                    anomaly_rate=args.cross_test_anomaly_rate if args.cross_test_anomaly_rate is not None else args.anomaly_rate,
                    normalize=args.normalize,
                )

                for cross_file, cross_data in cross_gen:
                    cross_embeddings = get_chronos_cache_embeddings(
                        cross_file, args.cross_test, args.context
                    )
                    if cross_embeddings is None:
                        cross_embeddings = create_chronos_embeddings(
                            cross_data, args.batch_size, device
                        )
                        save_chronos_cache_embeddings(
                            cross_embeddings, cross_file, args.cross_test, args.context
                        )

                    cross_X = cross_embeddings.loc[:, cross_embeddings.columns != "class"]
                    cross_y = cross_embeddings["class"]

                    if len(cross_X) == 0:
                        print(f"Skipping cross-test {cross_file}: no data.")
                        continue

                    if len(np.unique(cross_y)) < 2:
                        print(
                            f"Skipping cross-test {cross_file}: only one class present "
                            f"(counts: {np.bincount(np.astype(np.array(cross_y), int))})."
                        )
                        continue

                    cross_model = ChronosLSTM(
                        device, train_X.shape[1], dataset=args.cross_test
                    ).to(device)
                    cross_model.load_state_dict(torch.load(cross_model_path))
                    cross_model.eval()

                    cross_criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

                    print(
                        f"Cross-testing on {cross_file} (trained on {fileName})..."
                    )
                    evaluate_model(
                        cross_model,
                        cross_criterion,
                        cross_X,
                        cross_y,
                        device,
                        args.batch_size,
                        wandb_run,
                        f"cross_test/{args.cross_test}/{cross_file}",
                    )

                os.remove(cross_model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # General parameters.
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--results", type=str, default="")
    parser.add_argument(
        "--use_wandb", action="store_true", help="Enable wandb logging."
    )
    parser.add_argument(
        "--qualitative_results", action="store_true", help="Enable qualitative results."
    )

    # Model specific parameters.
    parser.add_argument("--model", type=str, required=True)  # Options: ChronosLSTM.
    parser.add_argument("--context", type=int, default=256)

    # Training specific parameters.
    parser.add_argument("--gpu_idx", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=0.001)

    # Dataset specific parameters.
    parser.add_argument("--dataset_path", type=str, default=None,
                        help="Path to the dataset folder (single-region mode).")
    parser.add_argument("--dataset_name", type=str, default=None,
                        help="Dataset name (single-region mode).")
    parser.add_argument(
        "--dataset_names", type=str, default=None,
        help="Comma-separated list of dataset names for multi-region training "
        "(e.g., italy,switzerland,japan). Overrides --dataset_name.",
    )
    parser.add_argument(
        "--dataset_paths", type=str, default=None,
        help="Comma-separated list of dataset paths matching --dataset_names "
        "(e.g., ./datasets/comcat/,./datasets/comcat/tests/switzerland/).",
    )
    parser.add_argument(
        "--bin_size_days", type=float, default=30.0,
        help="Size of each time bin in days (used for both training and "
        "cross-test unless overridden).",
    )
    parser.add_argument(
        "--mag_threshold", type=float, default=3.5,
        help="Magnitude threshold for anomaly labeling. A bin is anomaly if "
        "its max magnitude exceeds this value. Ignored if --anomaly_rate is set.",
    )
    parser.add_argument(
        "--anomaly_rate", type=float, default=None,
        help="If set (e.g., 0.2), the top anomaly_rate fraction of bins by "
        "max_magnitude in each catalog are labeled as anomalies, guaranteeing "
        "both classes exist regardless of regional seismicity. Overrides "
        "--mag_threshold.",
    )
    parser.add_argument(
        "--normalize", action="store_true",
        help="Z-score normalize feature columns before windowing.",
    )

    # Cross-test specific parameters.
    parser.add_argument(
        "--cross_test",
        type=str,
        default=None,
        help="Dataset name to cross-test on (e.g., switzerland, japan, austria). "
        "If set, the model trained on --dataset_name (or --dataset_names) will "
        "be evaluated on this dataset.",
    )
    parser.add_argument(
        "--cross_test_path",
        type=str,
        default="./datasets/comcat/tests/",
        help="Base path containing test/ subfolders with cross-test CSVs.",
    )
    parser.add_argument(
        "--cross_test_bin_size", type=float, default=None,
        help="Bin size in days for cross-test data. Defaults to --bin_size_days.",
    )
    parser.add_argument(
        "--cross_test_mag_threshold", type=float, default=None,
        help="Magnitude threshold for cross-test anomaly labeling. Defaults "
        "to --mag_threshold.",
    )
    parser.add_argument(
        "--cross_test_anomaly_rate", type=float, default=None,
        help="Anomaly rate for cross-test labeling. Defaults to --anomaly_rate.",
    )

    args = parser.parse_args()
    main(args)
