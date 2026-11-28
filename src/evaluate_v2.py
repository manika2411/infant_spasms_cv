from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

import torch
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

SPLIT_DIR = PROJECT_ROOT / "dataset" / "splits_v2"

CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "r3d18_v2_best.pth"
)

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)

from model import create_model


# ============================================================
# CONFIG
# ============================================================

NUM_FRAMES = 16
IMAGE_SIZE = 112
BATCH_SIZE = 2

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

MEAN = np.array(
    [0.43216, 0.394666, 0.37645],
    dtype=np.float32
)

STD = np.array(
    [0.22803, 0.22145, 0.216989],
    dtype=np.float32
)


# ============================================================
# DATASET
# ============================================================

class InfantSpasmDataset(Dataset):

    def __init__(self, csv_file):

        self.df = pd.read_csv(
            csv_file
        )

        print(
            f"Loaded {len(self.df)} test clips"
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

        start_frame = int(
            start_time * fps
        )

        end_frame = int(
            end_time * fps
        )

        frame_indices = np.linspace(
            start_frame,
            end_frame - 1,
            NUM_FRAMES
        ).astype(int)

        frames = []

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

        # T,H,W,C -> C,T,H,W

        clip = np.stack(
            frames,
            axis=0
        )

        clip = np.transpose(
            clip,
            (3, 0, 1, 2)
        )

        return torch.from_numpy(
            clip
        ).float()

    def __getitem__(self, index):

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

def evaluate_threshold(
    labels,
    probabilities,
    threshold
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

    cm = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    print()
    print("=" * 70)

    print(
        f"RESULTS — THRESHOLD {threshold:.2f}"
    )

    print("=" * 70)

    print(
        f"Accuracy     : {accuracy:.4f}"
    )

    print(
        f"Precision    : {precision:.4f}"
    )

    print(
        f"Recall       : {recall:.4f}"
    )

    print(
        f"F1 Score     : {f1:.4f}"
    )

    print(
        f"Specificity  : {specificity:.4f}"
    )

    print()

    print("Confusion Matrix")
    print("----------------")

    print(cm)

    print()

    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")

    return {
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


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("V2 FINAL TEST SET EVALUATION")
    print("=" * 70)

    print(
        f"\nDevice: {DEVICE}"
    )

    print(
        f"\nCheckpoint:"
        f"\n{CHECKPOINT}"
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    test_csv = (
        SPLIT_DIR
        / "test.csv"
    )

    print(
        "\nLoading test dataset..."
    )

    dataset = InfantSpasmDataset(
        test_csv
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print(
        "\nLoading V2 R3D-18 model..."
    )

    model = create_model(
        num_classes=2,
        freeze_backbone=False
    )

    checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model = model.to(
        DEVICE
    )

    model.eval()

    # --------------------------------------------------------
    # Stored validation threshold
    # --------------------------------------------------------

    selected_threshold = checkpoint.get(
        "threshold",
        0.5
    )

    print(
        f"\nSelected validation threshold:"
        f" {selected_threshold:.2f}"
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    all_labels = []

    all_probabilities = []

    print(
        "\nEvaluating test set..."
    )

    with torch.no_grad():

        for batch_idx, (
            clips,
            labels
        ) in enumerate(loader):

            clips = clips.to(
                DEVICE
            )

            outputs = model(
                clips
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[:, 1]

            all_labels.extend(
                labels.numpy()
            )

            all_probabilities.extend(
                probabilities.cpu()
                .numpy()
            )

            print(
                f"\rEvaluation batch "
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

    # ========================================================
    # OVERALL PROBABILITY METRICS
    # ========================================================

    pr_auc = average_precision_score(
        labels,
        probabilities
    )

    roc_auc = roc_auc_score(
        labels,
        probabilities
    )

    print()
    print("=" * 70)
    print("PROBABILITY-BASED TEST METRICS")
    print("=" * 70)

    print(
        f"PR-AUC  : {pr_auc:.4f}"
    )

    print(
        f"ROC-AUC : {roc_auc:.4f}"
    )

    # ========================================================
    # THRESHOLD 0.50
    # ========================================================

    results_05 = evaluate_threshold(
        labels,
        probabilities,
        0.50
    )

    # ========================================================
    # SELECTED VALIDATION THRESHOLD
    # ========================================================

    results_selected = (
        evaluate_threshold(
            labels,
            probabilities,
            selected_threshold
        )
    )

    # ========================================================
    # COMPARISON
    # ========================================================

    print()
    print("=" * 70)
    print("THRESHOLD COMPARISON")
    print("=" * 70)

    print(
        f"{'Metric':<18}"
        f"{'0.50':>12}"
        f"{'Selected':>15}"
    )

    print("-" * 45)

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "specificity"
    ]:

        print(
            f"{metric.capitalize():<18}"
            f"{results_05[metric]:>12.4f}"
            f"{results_selected[metric]:>15.4f}"
        )

    print()
    print("=" * 70)
    print("V2 EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":

    main()