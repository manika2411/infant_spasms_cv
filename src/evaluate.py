from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))

from dataset import VideoDataset
from model import create_model


TEST_CSV = (
    PROJECT_ROOT
    / "dataset"
    / "splits"
    / "test.csv"
)

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

STAGE1_CHECKPOINT = (
    CHECKPOINT_DIR
    / "r3d18_stage1_best.pth"
)

STAGE2_CHECKPOINT = (
    CHECKPOINT_DIR
    / "r3d18_finetuned_best.pth"
)

# ============================================================
# CONFIGURATION
# ============================================================

NUM_FRAMES = 16
IMAGE_SIZE = 112
BATCH_SIZE = 2
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(model, loader):

    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        total_batches = len(loader)

        for batch_index, (videos, labels) in enumerate(loader):

            videos = videos.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(videos)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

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

            # Probability of positive class
            all_probabilities.extend(
                probabilities[:, 1]
                .cpu()
                .numpy()
            )

            print(
                f"\rEvaluation batch "
                f"{batch_index + 1}/{total_batches}",
                end="",
                flush=True
            )

    print()

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    # --------------------------------------------------------
    # Confusion matrix
    #
    # [[TN, FP],
    #  [FN, TP]]
    # --------------------------------------------------------

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # --------------------------------------------------------
    # Specificity
    # --------------------------------------------------------

    if (tn + fp) > 0:

        specificity = tn / (tn + fp)

    else:

        specificity = 0.0

    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    try:

        roc_auc = roc_auc_score(
            all_labels,
            all_probabilities
        )

    except ValueError:

        roc_auc = 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


# ============================================================
# LOAD MODEL
# ============================================================

def load_stage1_model():

    print("\nLoading Stage 1 model...")

    model = create_model(
        num_classes=2,
        freeze_backbone=True
    )

    checkpoint = torch.load(
        STAGE1_CHECKPOINT,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    return model


def load_stage2_model():

    print("\nLoading Stage 2 model...")

    # Create same architecture used during Stage 2
    model = create_model(
        num_classes=2,
        freeze_backbone=True
    )

    # Freeze everything
    for param in model.parameters():

        param.requires_grad = False

    # Unfreeze same layers used during Stage 2
    for param in model.layer3.parameters():

        param.requires_grad = True

    for param in model.layer4.parameters():

        param.requires_grad = True

    for param in model.fc.parameters():

        param.requires_grad = True

    checkpoint = torch.load(
        STAGE2_CHECKPOINT,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    return model


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(name, results):

    print("\n")
    print("=" * 70)
    print(name)
    print("=" * 70)

    print(
        f"Accuracy     : {results['accuracy']:.4f}"
    )

    print(
        f"Precision    : {results['precision']:.4f}"
    )

    print(
        f"Recall       : {results['recall']:.4f}"
    )

    print(
        f"F1 Score     : {results['f1']:.4f}"
    )

    print(
        f"Specificity  : {results['specificity']:.4f}"
    )

    print(
        f"ROC-AUC      : {results['roc_auc']:.4f}"
    )

    print("\nConfusion Matrix")
    print("----------------")

    print(
        results["confusion_matrix"]
    )

    print(
        "\nTN:", results["tn"]
    )

    print(
        "FP:", results["fp"]
    )

    print(
        "FN:", results["fn"]
    )

    print(
        "TP:", results["tp"]
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FINAL TEST SET EVALUATION")
    print("=" * 70)

    print(
        f"\nDevice: {DEVICE}"
    )

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    if not TEST_CSV.exists():

        raise FileNotFoundError(
            f"Test CSV not found:\n{TEST_CSV}"
        )

    if not STAGE1_CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Stage 1 checkpoint not found:\n"
            f"{STAGE1_CHECKPOINT}"
        )

    if not STAGE2_CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Stage 2 checkpoint not found:\n"
            f"{STAGE2_CHECKPOINT}"
        )

    # --------------------------------------------------------
    # Test dataset
    # --------------------------------------------------------

    print("\nLoading test dataset...")

    test_dataset = VideoDataset(
        TEST_CSV,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE
    )

    print(
        f"Test clips: {len(test_dataset)}"
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # --------------------------------------------------------
    # Stage 1
    # --------------------------------------------------------

    stage1_model = load_stage1_model()

    print("\nEvaluating Stage 1...")

    stage1_results = evaluate_model(
        stage1_model,
        test_loader
    )

    print_results(
        "STAGE 1 — TEST RESULTS",
        stage1_results
    )

    # --------------------------------------------------------
    # Stage 2
    # --------------------------------------------------------

    stage2_model = load_stage2_model()

    print("\nEvaluating Stage 2...")

    stage2_results = evaluate_model(
        stage2_model,
        test_loader
    )

    print_results(
        "STAGE 2 — TEST RESULTS",
        stage2_results
    )

    # --------------------------------------------------------
    # Comparison
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    print(
        f"{'Metric':<15}"
        f"{'Stage 1':>15}"
        f"{'Stage 2':>15}"
    )

    print("-" * 45)

    metrics = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1", "f1"),
        ("Specificity", "specificity"),
        ("ROC-AUC", "roc_auc"),
    ]

    for metric_name, key in metrics:

        print(
            f"{metric_name:<15}"
            f"{stage1_results[key]:>15.4f}"
            f"{stage2_results[key]:>15.4f}"
        )

    print("\n")
    print("=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":

    main()