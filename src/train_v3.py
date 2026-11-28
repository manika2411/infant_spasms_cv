from pathlib import Path
import sys
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import VideoDataset
from src.model import create_model

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPLITS_ROOT = (
    PROJECT_ROOT
    / "dataset"
    / "splits_grid"
)

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "checkpoints"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# GRID PARAMETERS
# ============================================================

if len(sys.argv) >= 3:

    WINDOW_SIZE = float(sys.argv[1])
    OVERLAP = float(sys.argv[2])

else:

    WINDOW_SIZE = 6.0
    OVERLAP = 50.0


SPLIT_NAME = (
    f"w{int(WINDOW_SIZE)}_o{int(OVERLAP)}"
)

SPLIT_DIR = (
    SPLITS_ROOT
    / SPLIT_NAME
)


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

NUM_FRAMES = 16
IMAGE_SIZE = 112

BATCH_SIZE = 2
EPOCHS = 2

LEARNING_RATE = 1e-5

NUM_WORKERS = 0

RANDOM_SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# METRIC
# ============================================================

def specificity_at_95_sensitivity(
    y_true,
    probabilities
):

    thresholds = np.unique(
        probabilities
    )

    thresholds = np.concatenate(
        [
            [0.0],
            thresholds,
            [1.0]
        ]
    )

    best_specificity = -1.0
    best_threshold = 0.5
    best_sensitivity = 0.0
    best_cm = None

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        cm = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        sensitivity = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else 0.0
        )

        specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else 0.0
        )

        # We need at least 95% sensitivity.
        if sensitivity >= 0.95:

            if specificity > best_specificity:

                best_specificity = specificity
                best_threshold = threshold
                best_sensitivity = sensitivity
                best_cm = cm

    # Fallback if 95% sensitivity was impossible.
    if best_cm is None:

        best_specificity = 0.0
        best_threshold = 0.0

        predictions = (
            probabilities >= best_threshold
        ).astype(int)

        best_cm = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        )

        tn, fp, fn, tp = best_cm.ravel()

        best_sensitivity = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else 0.0
        )

    return (
        best_specificity,
        best_threshold,
        best_sensitivity,
        best_cm
    )


# ============================================================
# RUN ONE EPOCH
# ============================================================

def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None
):

    training = optimizer is not None

    model.train(
        training
    )

    losses = []

    all_labels = []
    all_probabilities = []

    for batch_index, (
        videos,
        labels
    ) in enumerate(loader, start=1):

        videos = videos.to(
            DEVICE
        )

        labels = labels.to(
            DEVICE
        )

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(
            training
        ):

            outputs = model(
                videos
            )

            loss = criterion(
                outputs,
                labels
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[:, 1]

            if training:

                loss.backward()

                optimizer.step()

        losses.append(
            loss.item()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.detach()
            .cpu()
            .numpy()
        )

        if (
            batch_index % 100 == 0
            or
            batch_index == len(loader)
        ):

            prefix = (
                "Training"
                if training
                else "Validation"
            )

            print(
                f"{prefix} batch "
                f"{batch_index}/{len(loader)}",
                flush=True
            )

    y_true = np.array(
        all_labels
    )

    probabilities = np.array(
        all_probabilities
    )

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    pr_auc = average_precision_score(
        y_true,
        probabilities
    )

    try:

        roc_auc = roc_auc_score(
            y_true,
            probabilities
        )

    except ValueError:

        roc_auc = 0.0

    return {
        "loss": np.mean(losses),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "labels": y_true,
        "probabilities": probabilities,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "R3D-18 V3 GRID TRAINING"
    )
    print("=" * 70)

    print(
        f"\nWindow       : {WINDOW_SIZE}s"
    )

    print(
        f"Overlap      : {OVERLAP}%"
    )

    print(
        f"Frames       : {NUM_FRAMES}"
    )

    print(
        f"Image size   : {IMAGE_SIZE}x{IMAGE_SIZE}"
    )

    print(
        f"Batch size   : {BATCH_SIZE}"
    )

    print(
        f"Epochs       : {EPOCHS}"
    )

    print(
        f"Learning rate: {LEARNING_RATE}"
    )

    print(
        "\nMain metric : Specificity @ 95% sensitivity"
    )

    print(
        f"\nSplit directory:\n{SPLIT_DIR}"
    )

    # --------------------------------------------------------
    # Check split directory
    # --------------------------------------------------------

    if not SPLIT_DIR.exists():

        raise FileNotFoundError(
            f"\nSplit directory does not exist:\n"
            f"{SPLIT_DIR}\n\n"
            f"Create it first using:\n"
            f"python -u src\\create_grid_splits.py "
            f"{int(WINDOW_SIZE)} {int(OVERLAP)}"
        )

    train_csv = (
        SPLIT_DIR
        / "train.csv"
    )

    val_csv = (
        SPLIT_DIR
        / "validation.csv"
    )

    if not train_csv.exists():

        raise FileNotFoundError(
            f"Missing:\n{train_csv}"
        )

    if not val_csv.exists():

        raise FileNotFoundError(
            f"Missing:\n{val_csv}"
        )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset = VideoDataset(
    train_csv,
    num_frames=16,
    image_size=112,
    localize=True,
    augment=True
)

    val_dataset = VideoDataset(
    val_csv,
    num_frames=16,
    image_size=112,
    localize=True,
    augment=False
)

    print(
        f"\nLoaded {len(train_dataset)} "
        f"clips from train.csv"
    )

    print(
        f"Loaded {len(val_dataset)} "
        f"clips from validation.csv"
    )

    # --------------------------------------------------------
    # Class imbalance
    # --------------------------------------------------------

    train_labels = (
        train_dataset.data["label"]
        .values
    )

    negative_count = int(
        np.sum(train_labels == 0)
    )

    positive_count = int(
        np.sum(train_labels == 1)
    )

    total = (
        negative_count
        + positive_count
    )

    negative_weight = (
        total
        /
        (2 * negative_count)
    )

    positive_weight = (
        total
        /
        (2 * positive_count)
    )

    print("\n")
    print("=" * 70)
    print("CLASS IMBALANCE")
    print("=" * 70)

    print(
        f"Negative samples: {negative_count}"
    )

    print(
        f"Positive samples: {positive_count}"
    )

    print(
        f"Negative weight : {negative_weight:.4f}"
    )

    print(
        f"Positive weight : {positive_weight:.4f}"
    )

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print(
        "\nCreating pretrained R3D-18..."
    )

    model = create_model(
        num_classes=2,
        freeze_backbone=False
    )

    model = model.to(
        DEVICE
    )

    # --------------------------------------------------------
    # Partial fine-tuning
    # --------------------------------------------------------

    for param in model.parameters():

        param.requires_grad = False

    # Train the deeper layers + classifier.
    trainable_keywords = [
        "layer3",
        "layer4",
        "fc"
    ]

    for name, param in model.named_parameters():

        if any(
            key in name
            for key in trainable_keywords
        ):

            param.requires_grad = True

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\n")
    print("=" * 70)
    print("PARTIAL FINE-TUNING")
    print("=" * 70)

    print(
        f"Total parameters     : "
        f"{total_params:,}"
    )

    print(
        f"Trainable parameters : "
        f"{trainable_params:,}"
    )

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    class_weights = torch.tensor(
        [
            negative_weight,
            positive_weight
        ],
        dtype=torch.float32,
        device=DEVICE
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE
    )

    # --------------------------------------------------------
    # Checkpoint
    # --------------------------------------------------------



    checkpoint_path = (
    CHECKPOINT_DIR
    /
    f"r3d18_v3_w{int(WINDOW_SIZE)}_"
    f"o{int(OVERLAP)}_yolo_best.pth"
)

    best_specificity = -1.0
    best_epoch = 0
    best_threshold = 0.5

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        print("\n")
        print("=" * 70)
        print(
            f"EPOCH {epoch}/{EPOCHS}"
        )
        print("=" * 70)

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        train_results = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        print("\nTraining Results")
        print("-" * 45)

        print(
            f"Loss      : "
            f"{train_results['loss']:.4f}"
        )

        print(
            f"Precision : "
            f"{train_results['precision']:.4f}"
        )

        print(
            f"Recall    : "
            f"{train_results['recall']:.4f}"
        )

        print(
            f"F1        : "
            f"{train_results['f1']:.4f}"
        )

        print(
            f"PR-AUC    : "
            f"{train_results['pr_auc']:.4f}"
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        val_results = run_epoch(
            model,
            val_loader,
            criterion
        )

        print("\nValidation Results")
        print("-" * 45)

        print(
            f"Loss      : "
            f"{val_results['loss']:.4f}"
        )

        print(
            f"Precision : "
            f"{val_results['precision']:.4f}"
        )

        print(
            f"Recall    : "
            f"{val_results['recall']:.4f}"
        )

        print(
            f"F1        : "
            f"{val_results['f1']:.4f}"
        )

        print(
            f"PR-AUC    : "
            f"{val_results['pr_auc']:.4f}"
        )

        print(
            f"ROC-AUC   : "
            f"{val_results['roc_auc']:.4f}"
        )

        # ----------------------------------------------------
        # Specificity @ 95% sensitivity
        # ----------------------------------------------------

        specificity, threshold, sensitivity, cm = (
            specificity_at_95_sensitivity(
                val_results["labels"],
                val_results["probabilities"]
            )
        )

        tn, fp, fn, tp = cm.ravel()

        print(
            "\nSpecificity @ 95% Sensitivity"
        )

        print("-" * 45)

        print(
            f"Threshold   : {threshold:.4f}"
        )

        print(
            f"Sensitivity : {sensitivity:.4f}"
        )

        print(
            f"Specificity : {specificity:.4f}"
        )

        print(
            f"TN          : {tn}"
        )

        print(
            f"FP          : {fp}"
        )

        print(
            f"FN          : {fn}"
        )

        print(
            f"TP          : {tp}"
        )

        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

        if specificity > best_specificity:

            best_specificity = specificity
            best_epoch = epoch
            best_threshold = threshold

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "window_size":
                        WINDOW_SIZE,

                    "overlap":
                        OVERLAP,

                    "threshold":
                        threshold,

                    "specificity":
                        specificity,

                    "sensitivity":
                        sensitivity,

                    "epoch":
                        epoch,
                },
                checkpoint_path
            )

            print(
                "\nBEST MODEL SAVED"
            )

        else:

            print(
                "\nNo improvement."
            )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("V3 GRID TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"Window size: {WINDOW_SIZE}s"
    )

    print(
        f"Overlap: {OVERLAP}%"
    )

    print(
        f"Best epoch: {best_epoch}"
    )

    print(
        "Best validation Specificity "
        "@ 95% Sensitivity: "
        f"{best_specificity:.4f}"
    )

    print(
        f"Selected threshold: "
        f"{best_threshold:.4f}"
    )

    print(
        f"\nCheckpoint:\n"
        f"{checkpoint_path}"
    )


if __name__ == "__main__":
    main()