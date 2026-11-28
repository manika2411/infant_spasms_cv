
from pathlib import Path

import cv2
import numpy as np

from src.dataset import VideoDataset


# ============================================================
# CONFIGURATION
# ============================================================

CSV_PATH = "dataset/splits_grid/w8_o50/train.csv"

OUTPUT_DIR = Path(
    "dataset/preprocessing_audit/localization_comparison"
)

SAMPLE_SIZE = 180
COLUMNS = 4


# ============================================================
# RESIZE FRAME WHILE PRESERVING ASPECT RATIO
# ============================================================

def fit_frame(frame, size):

    h, w = frame.shape[:2]

    scale = min(size / w, size / h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        frame,
        (new_w, new_h)
    )

    canvas = np.zeros(
        (size, size, 3),
        dtype=np.uint8
    )

    x = (size - new_w) // 2
    y = (size - new_h) // 2

    canvas[y:y + new_h, x:x + new_w] = resized

    return canvas


# ============================================================
# READ ORIGINAL 16 FRAMES
# ============================================================

def read_original_frames(dataset, row):

    video_path = row["video_path"]

    start_time = float(row["start"])
    end_time = float(row["end"])

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    start_frame = max(0, int(start_time * fps))
    end_frame = min(total_frames - 1, int(end_time * fps))

    indices = np.linspace(
        start_frame,
        end_frame,
        dataset.num_frames
    ).astype(int)

    frames = []

    for index in indices:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))

        success, frame = cap.read()

        frames.append(frame if success else None)

    cap.release()

    valid_indices = [
        i for i, frame in enumerate(frames)
        if frame is not None
    ]

    if not valid_indices:
        raise RuntimeError(f"No readable frames: {video_path}")

    for i in range(len(frames)):

        if frames[i] is None:

            nearest = min(
                valid_indices,
                key=lambda x: abs(x - i)
            )

            frames[i] = frames[nearest].copy()

    return frames


# ============================================================
# GENERATE ORIGINAL VS LOCALIZED CONTACT SHEET
# ============================================================

def create_contact_sheet(dataset, row, sample_name):

    print(f"\nProcessing {sample_name} clip...")

    original_frames = read_original_frames(
        dataset,
        row
    )

    # Run the same localization function used by dataset.py.
    localized_frames = dataset._localize_clip(
        [frame.copy() for frame in original_frames]
    )

    tile_width = SAMPLE_SIZE * 2
    tile_height = SAMPLE_SIZE + 30

    rows = int(np.ceil(len(original_frames) / COLUMNS))

    sheet = np.full(
        (
            rows * tile_height,
            COLUMNS * tile_width,
            3
        ),
        35,
        dtype=np.uint8
    )

    for i, (original, localized) in enumerate(
        zip(original_frames, localized_frames)
    ):

        original_tile = fit_frame(
            original,
            SAMPLE_SIZE
        )

        localized_tile = fit_frame(
            localized,
            SAMPLE_SIZE
        )

        row_index = i // COLUMNS
        col_index = i % COLUMNS

        x = col_index * tile_width
        y = row_index * tile_height

        cv2.putText(
            sheet,
            f"Frame {i + 1} - Original",
            (x + 5, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )

        cv2.putText(
            sheet,
            "Localized",
            (x + SAMPLE_SIZE + 5, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1
        )

        sheet[
            y + 30:y + 30 + SAMPLE_SIZE,
            x:x + SAMPLE_SIZE
        ] = original_tile

        sheet[
            y + 30:y + 30 + SAMPLE_SIZE,
            x + SAMPLE_SIZE:x + tile_width
        ] = localized_tile

    output_path = OUTPUT_DIR / f"{sample_name}.jpg"

    cv2.imwrite(
        str(output_path),
        sheet
    )

    print(f"Saved: {output_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load dataset and YOLO once.
    dataset = VideoDataset(
        CSV_PATH,
        num_frames=16,
        image_size=112,
        augment=False,
        localize=True
    )

    labels = dataset.data["label"].astype(int)

    positive_indices = np.where(
        labels.values == 1
    )[0]

    negative_indices = np.where(
        labels.values == 0
    )[0]

    if len(positive_indices) == 0 or len(negative_indices) == 0:
        raise RuntimeError(
            "Both positive and negative samples are required."
        )

    # Select one sample of each class.
    positive_index = int(positive_indices[0])
    negative_index = int(negative_indices[0])

    print("\nSelected samples:")
    print("Positive index:", positive_index)
    print("Negative index:", negative_index)

    create_contact_sheet(
        dataset,
        dataset.data.iloc[positive_index],
        "positive_localization"
    )

    create_contact_sheet(
        dataset,
        dataset.data.iloc[negative_index],
        "negative_localization"
    )

    print("\nLocalization visualization completed.")


if __name__ == "__main__":
    main()
