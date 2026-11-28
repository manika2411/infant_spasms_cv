
import os
import torch
import numpy as np

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

from src.dataset import VideoDataset
from src.model import create_model


# ============================================================
# CONFIGURATION
# ============================================================

CHECKPOINT = (
    "checkpoints/"
    "r3d18_v3_w8_o50_aspect_preserved_best.pth"
)

TEST_CSV = "dataset/splits_grid/w8_o50/test.csv"

NUM_FRAMES = 16
IMAGE_SIZE = 112
BATCH_SIZE = 2

# Selected using validation data, NOT test data
VALIDATION_THRESHOLD = 0.3778

# Standard threshold for additional comparison
STANDARD_THRESHOLD = 0.50

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_true, predictions
    )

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

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


def print_metrics(title, metrics):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    print(f"Threshold   : {metrics['threshold']:.4f}")
    print(f"Accuracy    : {metrics['accuracy']:.4f}")
    print(f"Precision   : {metrics['precision']:.4f}")
    print(f"Recall      : {metrics['recall']:.4f}")
    print(f"F1 Score    : {metrics['f1']:.4f}")
    print(f"Specificity : {metrics['specificity']:.4f}")

    print("\nConfusion Matrix:")
    print(
        f"TN: {metrics['tn']}   FP: {metrics['fp']}"
    )
    print(
        f"FN: {metrics['fn']}   TP: {metrics['tp']}"
    )


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("\nINFANT SPASM DETECTION - TEST EVALUATION")
    print("=" * 60)

    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Test CSV: {TEST_CSV}")

    # --------------------------------------------------------
    # CHECK FILES
    # --------------------------------------------------------

    if not os.path.exists(CHECKPOINT):
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT}"
        )

    if not os.path.exists(TEST_CSV):
        raise FileNotFoundError(
            f"Test CSV not found: {TEST_CSV}"
        )

    # --------------------------------------------------------
    # LOAD TEST DATASET
    # --------------------------------------------------------

    print("\nLoading test dataset...")

    test_dataset = VideoDataset(
        TEST_CSV,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print(f"Test samples: {len(test_dataset)}")

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    print("\nLoading R3D-18 model...")

    model = create_model(
        num_classes=2,
        freeze_backbone=False
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )
    else:
        model.load_state_dict(checkpoint)

    model = model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")

    # --------------------------------------------------------
    # RUN INFERENCE
    # --------------------------------------------------------

    print("\nRunning inference...")

    all_labels = []
    all_probabilities = []

    with torch.no_grad():

        for batch_idx, (videos, labels) in enumerate(
            test_loader
        ):

            videos = videos.to(DEVICE)

            outputs = model(videos)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[:, 1]

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
            )

            print(
                f"Processed batch "
                f"{batch_idx + 1}/{len(test_loader)}"
            )

    y_true = np.array(all_labels)
    y_prob = np.array(all_probabilities)

    # --------------------------------------------------------
    # THRESHOLD-INDEPENDENT METRICS
    # --------------------------------------------------------

    print("\nCalculating threshold-independent metrics...")

    pr_auc = average_precision_score(
        y_true,
        y_prob
    )

    roc_auc = roc_auc_score(
        y_true,
        y_prob
    )

    print("\n" + "=" * 60)
    print("THRESHOLD-INDEPENDENT TEST RESULTS")
    print("=" * 60)

    print(f"PR-AUC  : {pr_auc:.4f}")
    print(f"ROC-AUC : {roc_auc:.4f}")

    # --------------------------------------------------------
    # VALIDATION-SELECTED THRESHOLD
    # --------------------------------------------------------

    validation_metrics = calculate_metrics(
        y_true,
        y_prob,
        VALIDATION_THRESHOLD
    )

    print_metrics(
        "TEST RESULTS - VALIDATION-SELECTED THRESHOLD",
        validation_metrics
    )

    # --------------------------------------------------------
    # STANDARD THRESHOLD 0.50
    # --------------------------------------------------------

    standard_metrics = calculate_metrics(
        y_true,
        y_prob,
        STANDARD_THRESHOLD
    )

    print_metrics(
        "TEST RESULTS - STANDARD THRESHOLD 0.50",
        standard_metrics
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL TEST SUMMARY")
    print("=" * 60)

    print(f"Test samples : {len(y_true)}")
    print(f"Positive     : {int(np.sum(y_true == 1))}")
    print(f"Negative     : {int(np.sum(y_true == 0))}")

    print(f"\nPR-AUC       : {pr_auc:.4f}")
    print(f"ROC-AUC      : {roc_auc:.4f}")

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
