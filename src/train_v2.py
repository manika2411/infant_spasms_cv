from pathlib import Path
import sys
import random

import cv2
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPLIT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "splits_v2"
)

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "checkpoints"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)

from model import create_model


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

NUM_FRAMES = 16
IMAGE_SIZE = 112

BATCH_SIZE = 2

EPOCHS = 3

LEARNING_RATE = 1e-3

NUM_WORKERS = 0

WINDOW_SIZE = 6.0

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# R3D/Kinetics normalization
MEAN = np.array(
    [0.43216, 0.394666, 0.37645],
    dtype=np.float32
)

STD = np.array(
    [0.22803, 0.22145, 0.216989],
    dtype=np.float32
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ============================================================
# DATASET
# ============================================================

class InfantSpasmDataset(Dataset):

    def __init__(
        self,
        csv_file,
        training=False
    ):

        self.df = pd.read_csv(
            csv_file
        )

        self.training = training

        print(
            f"Loaded {len(self.df)} clips "
            f"from {csv_file.name}"
        )

    def __len__(self):

        return len(self.df)

    def _read_clip(
        self,
        video_path,
        start_time,
        end_time
    ):

        cap = cv2.VideoCapture(
            str(video_path)
        )

        if not cap.isOpened():

            raise RuntimeError(
                f"Could not open video:\n"
                f"{video_path}"
            )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        if fps <= 0:

            cap.release()

            raise RuntimeError(
                f"Invalid FPS:\n"
                f"{video_path}"
            )

        start_frame = int(
            start_time * fps
        )

        end_frame = int(
            end_time * fps
        )

        if end_frame <= start_frame:

            cap.release()

            raise RuntimeError(
                "Invalid clip range"
            )

        frame_indices = np.linspace(
            start_frame,
            end_frame - 1,
            NUM_FRAMES
        ).astype(int)

        frames = []

        # Same random horizontal flip
        # for every frame in the clip
        do_flip = (
            self.training
            and random.random() < 0.5
        )

        for frame_index in frame_indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(frame_index)
            )

            success, frame = cap.read()

            if not success:

                cap.release()

                raise RuntimeError(
                    f"Could not read frame "
                    f"{frame_index}"
                )

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame = cv2.resize(
                frame,
                (
                    IMAGE_SIZE,
                    IMAGE_SIZE
                )
            )

            if do_flip:

                frame = np.fliplr(
                    frame
                ).copy()

            frame = (
                frame.astype(
                    np.float32
                )
                / 255.0
            )

            frame = (
                frame - MEAN
            ) / STD

            frames.append(
                frame
            )

        cap.release()

        # [T,H,W,C]
        clip = np.stack(
            frames,
            axis=0
        )

        # [C,T,H,W]
        clip = np.transpose(
            clip,
            (3, 0, 1, 2)
        )

        return torch.from_numpy(
            clip
        ).float()

    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[index]

        video_path = Path(
            row["video_path"]
        )

        start = float(
            row["start"]
        )

        end = float(
            row["end"]
        )

        label = int(
            row["label"]
        )

        clip = self._read_clip(
            video_path,
            start,
            end
        )

        return (
            clip,
            torch.tensor(
                label,
                dtype=torch.long
            )
        )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    labels,
    probabilities,
    threshold=0.5
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    pr_auc = average_precision_score(
        labels,
        probabilities
    )

    # ROC-AUC can fail if only one class
    # appears in validation.
    try:

        roc_auc = roc_auc_score(
            labels,
            probabilities
        )

    except ValueError:

        roc_auc = float("nan")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc
    }


# ============================================================
# THRESHOLD SEARCH
# ============================================================

def find_best_threshold(
    labels,
    probabilities
):

    best_threshold = 0.5

    best_f1 = -1

    best_recall = 0

    for threshold in np.arange(
        0.10,
        0.91,
        0.01
    ):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        current_f1 = f1_score(
            labels,
            predictions,
            zero_division=0
        )

        current_recall = recall_score(
            labels,
            predictions,
            zero_division=0
        )

        # Primary objective:
        # maximize F1 while keeping
        # recall visible.
        if current_f1 > best_f1:

            best_f1 = current_f1

            best_recall = (
                current_recall
            )

            best_threshold = (
                threshold
            )

    return (
        best_threshold,
        best_f1,
        best_recall
    )


# ============================================================
# RUN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    running_loss = 0.0

    all_labels = []

    all_probabilities = []

    for batch_idx, (
        clips,
        labels
    ) in enumerate(loader):

        clips = clips.to(
            DEVICE
        )

        labels = labels.to(
            DEVICE
        )

        optimizer.zero_grad()

        outputs = model(
            clips
        )

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
            * clips.size(0)
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[:, 1]

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.detach()
            .cpu()
            .numpy()
        )

        if (
            batch_idx + 1
        ) % 25 == 0:

            print(
                f"\rTraining batch "
                f"{batch_idx + 1}/"
                f"{len(loader)}",
                end="",
                flush=True
            )

    print()

    avg_loss = (
        running_loss
        / len(loader.dataset)
    )

    metrics = calculate_metrics(
        np.array(all_labels),
        np.array(all_probabilities)
    )

    return (
        avg_loss,
        metrics
    )


# ============================================================
# VALIDATION
# ============================================================

def validate(
    model,
    loader,
    criterion
):

    model.eval()

    running_loss = 0.0

    all_labels = []

    all_probabilities = []

    with torch.no_grad():

        for batch_idx, (
            clips,
            labels
        ) in enumerate(loader):

            clips = clips.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )

            outputs = model(
                clips
            )

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item()
                * clips.size(0)
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[:, 1]

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu()
                .numpy()
            )

            if (
                batch_idx + 1
            ) % 25 == 0:

                print(
                    f"\rValidation batch "
                    f"{batch_idx + 1}/"
                    f"{len(loader)}",
                    end="",
                    flush=True
                )

    print()

    labels = np.array(
        all_labels
    )

    probabilities = np.array(
        all_probabilities
    )

    avg_loss = (
        running_loss
        / len(loader.dataset)
    )

    metrics = calculate_metrics(
        labels,
        probabilities
    )

    threshold, threshold_f1, threshold_recall = (
        find_best_threshold(
            labels,
            probabilities
        )
    )

    return (
        avg_loss,
        metrics,
        labels,
        probabilities,
        threshold,
        threshold_f1,
        threshold_recall
    )


# ============================================================
# PRINT METRICS
# ============================================================

def print_metrics(
    title,
    loss,
    metrics
):

    print()
    print(title)
    print("-" * 45)

    print(
        f"Loss      : {loss:.4f}"
    )

    print(
        f"Accuracy  : "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Precision : "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Recall    : "
        f"{metrics['recall']:.4f}"
    )

    print(
        f"F1        : "
        f"{metrics['f1']:.4f}"
    )

    print(
        f"PR-AUC    : "
        f"{metrics['pr_auc']:.4f}"
    )

    print(
        f"ROC-AUC   : "
        f"{metrics['roc_auc']:.4f}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(
        SEED
    )

    print("=" * 70)
    print(
        "R3D-18 V2 TRAINING"
    )
    print("=" * 70)

    print(
        f"\nDevice       : {DEVICE}"
    )

    print(
        f"Window       : {WINDOW_SIZE}s"
    )

    print(
        f"Frames       : {NUM_FRAMES}"
    )

    print(
        f"Image size   : "
        f"{IMAGE_SIZE}x{IMAGE_SIZE}"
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

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset = InfantSpasmDataset(
        SPLIT_DIR / "train.csv",
        training=True
    )

    val_dataset = InfantSpasmDataset(
        SPLIT_DIR / "validation.csv",
        training=False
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
    # Class weights
    # --------------------------------------------------------

    train_labels = (
        train_dataset.df["label"]
        .values
    )

    num_negative = np.sum(
        train_labels == 0
    )

    num_positive = np.sum(
        train_labels == 1
    )

    total = len(
        train_labels
    )

    weight_negative = (
        total
        / (2.0 * num_negative)
    )

    weight_positive = (
        total
        / (2.0 * num_positive)
    )

    class_weights = torch.tensor(
        [
            weight_negative,
            weight_positive
        ],
        dtype=torch.float32
    ).to(DEVICE)

    print("\n")
    print("=" * 70)
    print("CLASS IMBALANCE")
    print("=" * 70)

    print(
        f"Negative samples: "
        f"{num_negative}"
    )

    print(
        f"Positive samples: "
        f"{num_positive}"
    )

    print(
        f"Negative weight : "
        f"{weight_negative:.4f}"
    )

    print(
        f"Positive weight : "
        f"{weight_positive:.4f}"
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print("\n")
    print(
        "Creating pretrained R3D-18..."
    )

    model = create_model(
        num_classes=2,
        freeze_backbone=True
    )

    model = model.to(
        DEVICE
    )

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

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

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    best_pr_auc = -1

    best_epoch = 0

    best_threshold = 0.5

    checkpoint_path = (
        CHECKPOINT_DIR
        / "r3d18_v2_best.pth"
    )

    for epoch in range(
        EPOCHS
    ):

        print("\n")
        print("=" * 70)

        print(
            f"EPOCH "
            f"{epoch + 1}/{EPOCHS}"
        )

        print("=" * 70)

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        train_loss, train_metrics = (
            train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer
            )
        )

        print_metrics(
            "Training Results",
            train_loss,
            train_metrics
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        (
            val_loss,
            val_metrics,
            val_labels,
            val_probabilities,
            threshold,
            threshold_f1,
            threshold_recall
        ) = validate(
            model,
            val_loader,
            criterion
        )

        print_metrics(
            "Validation Results",
            val_loss,
            val_metrics
        )

        print(
            f"\nOptimal validation threshold:"
            f" {threshold:.2f}"
        )

        print(
            f"Threshold F1:"
            f" {threshold_f1:.4f}"
        )

        print(
            f"Threshold Recall:"
            f" {threshold_recall:.4f}"
        )

        # ----------------------------------------------------
        # Save based on PR-AUC
        # ----------------------------------------------------

        current_pr_auc = (
            val_metrics["pr_auc"]
        )

        if current_pr_auc > best_pr_auc:

            best_pr_auc = current_pr_auc

            best_epoch = (
                epoch + 1
            )

            best_threshold = threshold

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "epoch":
                        epoch + 1,

                    "val_pr_auc":
                        current_pr_auc,

                    "val_recall":
                        val_metrics["recall"],

                    "val_f1":
                        val_metrics["f1"],

                    "threshold":
                        threshold,

                    "class_weights":
                        class_weights.cpu()
                },
                checkpoint_path
            )

            print(
                "\n✓ BEST MODEL SAVED"
            )

            print(
                f"PR-AUC: "
                f"{best_pr_auc:.4f}"
            )

        else:

            print(
                "\nNo PR-AUC improvement."
            )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print(
        "V2 TRAINING COMPLETE"
    )
    print("=" * 70)

    print(
        f"\nBest epoch:"
        f" {best_epoch}"
    )

    print(
        f"Best validation PR-AUC:"
        f" {best_pr_auc:.4f}"
    )

    print(
        f"Selected threshold:"
        f" {best_threshold:.2f}"
    )

    print(
        f"\nCheckpoint:"
        f"\n{checkpoint_path}"
    )


if __name__ == "__main__":

    main()