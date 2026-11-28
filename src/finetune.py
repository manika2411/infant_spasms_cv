from pathlib import Path
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))

from dataset import VideoDataset
from model import create_model


TRAIN_CSV = (
    PROJECT_ROOT
    / "dataset"
    / "splits"
    / "train.csv"
)

VAL_CSV = (
    PROJECT_ROOT
    / "dataset"
    / "splits"
    / "val.csv"
)

STAGE1_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "r3d18_stage1_best.pth"
)

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Configuration
# ============================================================

NUM_FRAMES = 16
IMAGE_SIZE = 112

BATCH_SIZE = 2

NUM_EPOCHS = 5

LEARNING_RATE = 1e-5

NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# Metrics
# ============================================================

def calculate_metrics(labels, predictions):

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

    return accuracy, precision, recall, f1


# ============================================================
# Training
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):

    model.train()

    running_loss = 0.0

    all_labels = []
    all_predictions = []

    total_batches = len(loader)

    for batch_index, (videos, labels) in enumerate(loader):

        videos = videos.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(videos)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        print(
            f"\rTraining batch "
            f"{batch_index + 1}/{total_batches}",
            end="",
            flush=True
        )

    print()

    epoch_loss = (
        running_loss / total_batches
    )

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    return epoch_loss, *metrics


# ============================================================
# Validation
# ============================================================

def validate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    running_loss = 0.0

    all_labels = []
    all_predictions = []

    total_batches = len(loader)

    with torch.no_grad():

        for batch_index, (videos, labels) in enumerate(loader):

            videos = videos.to(device)
            labels = labels.to(device)

            outputs = model(videos)

            loss = criterion(
                outputs,
                labels
            )

            running_loss += loss.item()

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            print(
                f"\rValidation batch "
                f"{batch_index + 1}/{total_batches}",
                end="",
                flush=True
            )

    print()

    epoch_loss = (
        running_loss / total_batches
    )

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    return epoch_loss, *metrics


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("R3D-18 STAGE 2 FINE-TUNING")
    print("=" * 70)

    print(f"\nDevice: {DEVICE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")

    # --------------------------------------------------------
    # Check checkpoint
    # --------------------------------------------------------

    if not STAGE1_CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Stage 1 checkpoint not found:\n"
            f"{STAGE1_CHECKPOINT}"
        )

    print(
        f"\nLoading Stage 1 checkpoint:\n"
        f"{STAGE1_CHECKPOINT}"
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    print("\nLoading training dataset...")

    train_dataset = VideoDataset(
        TRAIN_CSV,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE
    )

    print(
        f"Training clips: {len(train_dataset)}"
    )

    print("\nLoading validation dataset...")

    val_dataset = VideoDataset(
        VAL_CSV,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE
    )

    print(
        f"Validation clips: {len(val_dataset)}"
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

    model = create_model(
        num_classes=2,
        freeze_backbone=True
    )

    # Load Stage 1 trained classifier
    checkpoint = torch.load(
        STAGE1_CHECKPOINT,
        map_location="cpu"
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("\nStage 1 checkpoint loaded.")

    # --------------------------------------------------------
    # Freeze everything first
    # --------------------------------------------------------

    for param in model.parameters():
        param.requires_grad = False

    # --------------------------------------------------------
    # Unfreeze deeper layers
    #
    # R3D-18 structure:
    #
    # stem
    # layer1
    # layer2
    # layer3
    # layer4
    # fc
    #
    # We keep early layers frozen and fine-tune
    # layer3, layer4 and fc.
    # --------------------------------------------------------

    for param in model.layer3.parameters():
        param.requires_grad = True

    for param in model.layer4.parameters():
        param.requires_grad = True

    for param in model.fc.parameters():
        param.requires_grad = True

    model = model.to(DEVICE)

    # --------------------------------------------------------
    # Display trainable parameters
    # --------------------------------------------------------

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nParameter configuration:")
    print(
        f"Total parameters     : {total_params:,}"
    )

    print(
        f"Trainable parameters : {trainable_params:,}"
    )

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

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

    best_f1 = -1.0

    patience = 2
    epochs_without_improvement = 0

    for epoch in range(NUM_EPOCHS):

        print("\n" + "=" * 70)
        print(
            f"EPOCH {epoch + 1}/{NUM_EPOCHS}"
        )
        print("=" * 70)

        start_time = time.time()

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        (
            train_loss,
            train_acc,
            train_precision,
            train_recall,
            train_f1
        ) = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            DEVICE
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        (
            val_loss,
            val_acc,
            val_precision,
            val_recall,
            val_f1
        ) = validate(
            model,
            val_loader,
            criterion,
            DEVICE
        )

        elapsed = time.time() - start_time

        # ----------------------------------------------------
        # Print results
        # ----------------------------------------------------

        print("\nTraining Results")
        print("-" * 40)

        print(f"Loss      : {train_loss:.4f}")
        print(f"Accuracy  : {train_acc:.4f}")
        print(f"Precision : {train_precision:.4f}")
        print(f"Recall    : {train_recall:.4f}")
        print(f"F1        : {train_f1:.4f}")

        print("\nValidation Results")
        print("-" * 40)

        print(f"Loss      : {val_loss:.4f}")
        print(f"Accuracy  : {val_acc:.4f}")
        print(f"Precision : {val_precision:.4f}")
        print(f"Recall    : {val_recall:.4f}")
        print(f"F1        : {val_f1:.4f}")

        print(
            f"\nEpoch time: {elapsed:.2f} seconds"
        )

        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

        if val_f1 > best_f1:

            best_f1 = val_f1
            epochs_without_improvement = 0

            checkpoint_path = (
                CHECKPOINT_DIR
                / "r3d18_finetuned_best.pth"
            )

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_f1": val_f1,
                    "val_accuracy": val_acc,
                    "val_precision": val_precision,
                    "val_recall": val_recall,
                },
                checkpoint_path
            )

            print(
                "\n✓ BEST MODEL SAVED:"
            )

            print(checkpoint_path)

        else:

            epochs_without_improvement += 1

            print(
                f"\nNo improvement."
                f" Patience: "
                f"{epochs_without_improvement}/{patience}"
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if epochs_without_improvement >= patience:

            print(
                "\nEarly stopping triggered."
            )

            break

    print("\n" + "=" * 70)
    print("STAGE 2 COMPLETE")
    print("=" * 70)

    print(
        f"\nBest validation F1: {best_f1:.4f}"
    )


if __name__ == "__main__":
    main()