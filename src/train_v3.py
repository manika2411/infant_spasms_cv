
from pathlib import Path
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
)

from src.dataset import VideoDataset
from src.model import create_model


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPLITS_ROOT = PROJECT_ROOT / "dataset" / "splits_grid"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

NUM_FRAMES = 16
IMAGE_SIZE = 112

BATCH_SIZE = 2
EPOCHS = 2
LEARNING_RATE = 1e-5

NUM_WORKERS = 0
RANDOM_SEED = 42

WINDOW_SIZE = 8
OVERLAP = 50

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# METRIC FUNCTIONS
# ============================================================

def calculate_specificity_at_95_sensitivity(y_true, y_prob):

    if len(np.unique(y_true)) < 2:
        return 0.0, 0.5

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)

    valid_indices = np.where(tpr >= 0.95)[0]

    if len(valid_indices) == 0:
        return 0.0, 0.0

    # Choose the highest threshold that achieves >=95% sensitivity
    best_index = valid_indices[-1]

    specificity = 1.0 - fpr[best_index]
    threshold = thresholds[best_index]

    return float(specificity), float(threshold)


def calculate_metrics(y_true, y_prob):

    y_pred = (y_prob >= 0.5).astype(int)

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    if len(np.unique(y_true)) == 2:
        roc_auc = roc_auc_score(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
    else:
        roc_auc = 0.0
        pr_auc = 0.0

    specificity_95, threshold_95 = (
        calculate_specificity_at_95_sensitivity(
            y_true, y_prob
        )
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "specificity_95": specificity_95,
        "threshold_95": threshold_95,
    }


# ============================================================
# MODEL SETUP
# ============================================================

def prepare_model():

    model = create_model(
        num_classes=2,
        freeze_backbone=False
    )

    # Freeze the complete backbone first
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Fine-tune only the final layers
    for parameter in model.layer3.parameters():
        parameter.requires_grad = True

    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    return model.to(DEVICE)


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0.0
    all_labels = []
    all_probabilities = []

    for videos, labels in loader:

        videos = videos.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(videos)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * videos.size(0)

        probabilities = torch.softmax(outputs, dim=1)[:, 1]

        all_labels.extend(labels.cpu().numpy())
        all_probabilities.extend(
            probabilities.detach().cpu().numpy()
        )

    average_loss = total_loss / len(loader.dataset)

    y_true = np.array(all_labels)
    y_prob = np.array(all_probabilities)

    metrics = calculate_metrics(y_true, y_prob)

    return average_loss, metrics


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    all_labels = []
    all_probabilities = []

    with torch.no_grad():

        for videos, labels in loader:

            videos = videos.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(videos)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * videos.size(0)

            probabilities = torch.softmax(
                outputs, dim=1
            )[:, 1]

            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    average_loss = total_loss / len(loader.dataset)

    y_true = np.array(all_labels)
    y_prob = np.array(all_probabilities)

    metrics = calculate_metrics(y_true, y_prob)

    return average_loss, metrics


# ============================================================
# MAIN
# ============================================================

def main():

    global WINDOW_SIZE, OVERLAP

    if len(sys.argv) >= 2:
        WINDOW_SIZE = int(float(sys.argv[1]))

    if len(sys.argv) >= 3:
        OVERLAP = int(float(sys.argv[2]))

    set_seed(RANDOM_SEED)

    split_dir = SPLITS_ROOT / (
        f"w{WINDOW_SIZE}_o{OVERLAP}"
    )

    train_csv = split_dir / "train.csv"
    val_csv = split_dir / "val.csv"

    checkpoint_path = CHECKPOINT_DIR / (
        f"r3d18_v3_w{WINDOW_SIZE}_o{OVERLAP}_best.pth"
    )

    print("\nINFANT SPASM DETECTION")
    print("=" * 65)
    print("R3D-18 V3 TRAINING - DIRECT RESIZE")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print(f"Window size: {WINDOW_SIZE} seconds")
    print(f"Overlap: {OVERLAP}%")
    print(f"Frames per clip: {NUM_FRAMES}")
    print(f"Image size: {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")

    print("\nPreprocessing:")
    print("- Direct frame resizing")
    print("- No YOLO")
    print("- No localization")
    print("- No cropping")
    print("- No padding")
    print("- No aspect-ratio preservation")

    # --------------------------------------------------------
    # CHECK SPLITS
    # --------------------------------------------------------

    if not train_csv.exists():
        raise FileNotFoundError(
            f"Training CSV not found: {train_csv}"
        )

    if not val_csv.exists():
        raise FileNotFoundError(
            f"Validation CSV not found: {val_csv}"
        )

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    print("\nLoading datasets...")

    train_dataset = VideoDataset(
        train_csv,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE,
        augment=True
    )

    val_dataset = VideoDataset(
        val_csv,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE,
        augment=False
    )

    if len(train_dataset) == 0:
        raise ValueError("Training dataset is empty.")

    if len(val_dataset) == 0:
        raise ValueError("Validation dataset is empty.")

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # --------------------------------------------------------
    # DATALOADERS
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    train_labels = train_dataset.data["label"].astype(int)

    class_counts = np.bincount(
        train_labels,
        minlength=2
    )

    if np.any(class_counts == 0):
        raise ValueError(
            f"Training data must contain both classes. "
            f"Class counts: {class_counts.tolist()}"
        )

    total_samples = class_counts.sum()

    class_weights = total_samples / (
        2.0 * class_counts
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=DEVICE
    )

    print("\nClass distribution:")
    print(f"Negative: {class_counts[0]}")
    print(f"Positive: {class_counts[1]}")
    print(f"Class weights: {class_weights.cpu().numpy()}")

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print("\nLoading R3D-18 model...")

    model = prepare_model()

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Model loaded successfully.")
    print(f"Trainable parameters: {trainable_parameters:,}")
    print(f"Total parameters: {total_parameters:,}")

    # --------------------------------------------------------
    # LOSS AND OPTIMIZER
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE
    )

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    best_specificity = -1.0

    print("\nStarting training...")
    print("=" * 65)

    for epoch in range(EPOCHS):

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
        print("-" * 65)

        train_loss, train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_metrics = validate(
            model,
            val_loader,
            criterion
        )

        print("\nTraining:")
        print(f"Loss: {train_loss:.4f}")
        print(f"Accuracy: {train_metrics['accuracy']:.4f}")
        print(f"Precision: {train_metrics['precision']:.4f}")
        print(f"Recall: {train_metrics['recall']:.4f}")
        print(f"F1-score: {train_metrics['f1']:.4f}")
        print(f"PR-AUC: {train_metrics['pr_auc']:.4f}")

        print("\nValidation:")
        print(f"Loss: {val_loss:.4f}")
        print(f"Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Precision: {val_metrics['precision']:.4f}")
        print(f"Recall: {val_metrics['recall']:.4f}")
        print(f"F1-score: {val_metrics['f1']:.4f}")
        print(f"ROC-AUC: {val_metrics['roc_auc']:.4f}")
        print(f"PR-AUC: {val_metrics['pr_auc']:.4f}")

        print(
            "Specificity @ 95% sensitivity: "
            f"{val_metrics['specificity_95']:.4f}"
        )

        # Save the best model using validation specificity
        current_specificity = val_metrics["specificity_95"]

        if current_specificity > best_specificity:

            best_specificity = current_specificity

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_specificity_95": best_specificity,
                    "window_size": WINDOW_SIZE,
                    "overlap": OVERLAP,
                    "num_frames": NUM_FRAMES,
                    "image_size": IMAGE_SIZE,
                },
                checkpoint_path
            )

            print("\nBest model saved:")
            print(checkpoint_path)

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)
    print(f"Best validation specificity @ 95% sensitivity: {best_specificity:.4f}")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
