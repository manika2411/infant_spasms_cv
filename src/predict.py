from pathlib import Path
import sys
import argparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))

from model import create_model


CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "r3d18_stage1_best.pth"
)

# ============================================================
# CONFIGURATION
# ============================================================

NUM_FRAMES = 16
IMAGE_SIZE = 112

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# These should match the normalization used during training.
MEAN = np.array(
    [0.43216, 0.394666, 0.37645],
    dtype=np.float32
)

STD = np.array(
    [0.22803, 0.22145, 0.216989],
    dtype=np.float32
)


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print("\nLoading R3D-18...")

    model = create_model(
        num_classes=2,
        freeze_backbone=True
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    print("Model loaded successfully.")

    return model


# ============================================================
# READ VIDEO INFORMATION
# ============================================================

def get_video_info(video_path):

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open video:\n{video_path}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    frame_count = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    cap.release()

    duration = (
        frame_count / fps
        if fps > 0
        else 0
    )

    return (
        fps,
        frame_count,
        width,
        height,
        duration
    )


# ============================================================
# EXTRACT CLIP
# ============================================================

def extract_clip(
    video_path,
    start_time,
    end_time,
    num_frames=16
):

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open video."
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:

        cap.release()

        raise RuntimeError(
            "Invalid video FPS."
        )

    start_frame = int(
        start_time * fps
    )

    end_frame = int(
        end_time * fps
    )

    if end_frame <= start_frame:

        cap.release()

        return None

    frame_indices = np.linspace(
        start_frame,
        end_frame - 1,
        num_frames
    ).astype(int)

    frames = []

    for frame_index in frame_indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        success, frame = cap.read()

        if not success:

            continue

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
            ) / 255.0
        )

        # Normalize
        frame = (
            frame - MEAN
        ) / STD

        frames.append(frame)

    cap.release()

    # If some frames were missed, don't use incomplete clip
    if len(frames) != num_frames:

        return None

    # --------------------------------------------------------
    # Current:
    # [T, H, W, C]
    #
    # Need:
    # [C, T, H, W]
    # --------------------------------------------------------

    clip = np.stack(
        frames,
        axis=0
    )

    clip = np.transpose(
        clip,
        (3, 0, 1, 2)
    )

    clip = torch.from_numpy(
        clip
    ).float()

    # Add batch dimension
    clip = clip.unsqueeze(0)

    return clip


# ============================================================
# PREDICT SINGLE CLIP
# ============================================================

def predict_clip(
    model,
    clip
):

    clip = clip.to(DEVICE)

    with torch.no_grad():

        outputs = model(
            clip
        )

        probabilities = F.softmax(
            outputs,
            dim=1
        )

    probability_negative = (
        probabilities[0, 0].item()
    )

    probability_positive = (
        probabilities[0, 1].item()
    )

    prediction = (
        1
        if probability_positive >= 0.5
        else 0
    )

    return (
        prediction,
        probability_negative,
        probability_positive
    )


# ============================================================
# PREDICT ENTIRE VIDEO
# ============================================================

def predict_video(
    model,
    video_path,
    clip_duration=4.0
):

    (
        fps,
        frame_count,
        width,
        height,
        duration
    ) = get_video_info(
        video_path
    )

    print("\nVideo information")
    print("-" * 40)

    print(
        f"FPS       : {fps:.2f}"
    )

    print(
        f"Frames    : {frame_count}"
    )

    print(
        f"Resolution: {width} x {height}"
    )

    print(
        f"Duration  : {duration:.2f} seconds"
    )

    # --------------------------------------------------------
    # Generate time windows
    # --------------------------------------------------------

    windows = []

    start = 0.0

    while start < duration:

        end = min(
            start + clip_duration,
            duration
        )

        # Ignore very short final segment
        if end - start >= 1.0:

            windows.append(
                (start, end)
            )

        start += clip_duration

    print(
        f"\nAnalyzing {len(windows)} clips..."
    )

    results = []

    for index, (
        start_time,
        end_time
    ) in enumerate(windows):

        print(
            f"\rClip "
            f"{index + 1}/{len(windows)}"
            f"  "
            f"{start_time:.1f}s - "
            f"{end_time:.1f}s",
            end="",
            flush=True
        )

        clip = extract_clip(
            video_path,
            start_time,
            end_time,
            NUM_FRAMES
        )

        if clip is None:

            continue

        (
            prediction,
            probability_negative,
            probability_positive
        ) = predict_clip(
            model,
            clip
        )

        results.append(
            {
                "start": start_time,
                "end": end_time,
                "prediction": prediction,
                "negative_probability":
                    probability_negative,
                "positive_probability":
                    probability_positive,
            }
        )

    print()

    return results


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(results):

    if not results:

        print(
            "\nNo valid clips could be analyzed."
        )

        return

    print("\n")
    print("=" * 70)
    print("CLIP-LEVEL PREDICTIONS")
    print("=" * 70)

    for result in results:

        label = (
            "SPASM"
            if result["prediction"] == 1
            else "NON-SPASM"
        )

        probability = (
            result["positive_probability"]
            if result["prediction"] == 1
            else result["negative_probability"]
        )

        print(
            f"{result['start']:7.1f}s - "
            f"{result['end']:7.1f}s  |  "
            f"{label:<10} |  "
            f"{probability * 100:6.2f}%"
        )

    # --------------------------------------------------------
    # Overall prediction
    # --------------------------------------------------------

    positive_probabilities = [
        r["positive_probability"]
        for r in results
    ]

    average_positive_probability = (
        sum(positive_probabilities)
        / len(positive_probabilities)
    )

    positive_clips = sum(
        r["prediction"] == 1
        for r in results
    )

    total_clips = len(results)

    positive_ratio = (
        positive_clips
        / total_clips
    )

    # Overall decision
    overall_prediction = (
        "SPASM"
        if positive_ratio >= 0.5
        else "NON-SPASM"
    )

    print("\n")
    print("=" * 70)
    print("OVERALL PREDICTION")
    print("=" * 70)

    print(
        f"\nPositive clips:"
        f" {positive_clips}/{total_clips}"
    )

    print(
        f"Positive clip ratio:"
        f" {positive_ratio * 100:.2f}%"
    )

    print(
        f"Average spasm probability:"
        f" {average_positive_probability * 100:.2f}%"
    )

    print(
        f"\nPrediction: {overall_prediction}"
    )

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Infant Spasm Detection using "
            "pretrained R3D-18"
        )
    )

    parser.add_argument(
        "--video",
        required=True,
        help="Path to input video"
    )

    args = parser.parse_args()

    video_path = Path(
        args.video
    )

    # --------------------------------------------------------
    # Check video
    # --------------------------------------------------------

    if not video_path.exists():

        raise FileNotFoundError(
            f"Video not found:\n"
            f"{video_path}"
        )

    if not CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Checkpoint not found:\n"
            f"{CHECKPOINT}"
        )

    print("=" * 70)
    print("INFANT SPASM DETECTION")
    print("=" * 70)

    print(
        f"\nVideo: {video_path}"
    )

    print(
        f"Device: {DEVICE}"
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    results = predict_video(
        model,
        video_path,
        clip_duration=4.0
    )

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    display_results(
        results
    )


if __name__ == "__main__":

    main()