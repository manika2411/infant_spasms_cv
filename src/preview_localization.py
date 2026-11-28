
from pathlib import Path

import cv2
import numpy as np

from src.dataset import VideoDataset


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

CSV_FILE = "dataset/splits_grid/w8_o50/train.csv"

OUTPUT_DIR = Path(
    "dataset/preprocessing_audit/pose_localization_preview"
)

NUM_FRAMES = 16

TILE_WIDTH = 240
TILE_HEIGHT = 180

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------------------------
# CREATE DATASET
# ------------------------------------------------------------

dataset = VideoDataset(
    CSV_FILE,
    num_frames=NUM_FRAMES,
    image_size=112,
    augment=False,
    localize=True
)


# ------------------------------------------------------------
# READ ORIGINAL FRAMES
# ------------------------------------------------------------

def read_frames(video_path, start_time, end_time):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    start_frame = max(
        0,
        int(start_time * fps)
    )

    end_frame = min(
        total_frames - 1,
        int(end_time * fps)
    )

    indices = np.linspace(
        start_frame,
        end_frame,
        NUM_FRAMES
    ).astype(int)

    frames = []

    for index in indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(index)
        )

        success, frame = cap.read()

        if success:
            frames.append(frame)
        else:
            frames.append(None)

    cap.release()

    valid_indices = [
        i for i, frame in enumerate(frames)
        if frame is not None
    ]

    if not valid_indices:
        raise RuntimeError("No frames decoded.")

    for i in range(len(frames)):

        if frames[i] is None:

            nearest = min(
                valid_indices,
                key=lambda x: abs(x - i)
            )

            frames[i] = frames[nearest].copy()

    return frames


# ------------------------------------------------------------
# RESIZE FRAME FOR CONTACT SHEET
# ------------------------------------------------------------

def make_tile(frame, label):

    h, w = frame.shape[:2]

    scale = min(
        TILE_WIDTH / w,
        TILE_HEIGHT / h
    )

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        frame,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros(
        (TILE_HEIGHT + 25, TILE_WIDTH, 3),
        dtype=np.uint8
    )

    x = (TILE_WIDTH - new_w) // 2
    y = 25 + (TILE_HEIGHT - new_h) // 2

    canvas[
        y:y + new_h,
        x:x + new_w
    ] = resized

    cv2.putText(
        canvas,
        label,
        (5, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return canvas


# ------------------------------------------------------------
# GENERATE ORIGINAL VS LOCALIZED CONTACT SHEET
# ------------------------------------------------------------

def preview_clip(
    video_path,
    start_time,
    end_time,
    label,
    filename
):

    print(f"\nProcessing {label} clip...")
    print("Video:", video_path)
    print("Time:", start_time, "-", end_time)

    original_frames = read_frames(
        video_path,
        start_time,
        end_time
    )

    # Apply the exact dynamic localization method
    # used by VideoDataset.
    localized_frames = dataset._localize_clip(
        [frame.copy() for frame in original_frames]
    )

    sheet_rows = []

    for i in range(NUM_FRAMES):

        original_tile = make_tile(
            original_frames[i],
            f"Frame {i + 1} - Original"
        )

        localized_tile = make_tile(
            localized_frames[i],
            f"Frame {i + 1} - Localized"
        )

        pair = np.hstack([
            original_tile,
            localized_tile
        ])

        sheet_rows.append(pair)

    # Four pairs per row.
    rows = []

    for i in range(0, NUM_FRAMES, 2):

        row = np.hstack([
            sheet_rows[i],
            sheet_rows[i + 1]
        ])

        rows.append(row)

    contact_sheet = np.vstack(rows)

    output_path = OUTPUT_DIR / filename

    cv2.imwrite(
        str(output_path),
        contact_sheet
    )

    print("Saved:", output_path)


# ------------------------------------------------------------
# NEGATIVE CLIP
# ------------------------------------------------------------

negative_row = dataset.data[
    (dataset.data["video"] == "vid01.mp4")
    & (dataset.data["start"] == 0.0)
    & (dataset.data["end"] == 8.0)
]

if len(negative_row) == 0:
    raise RuntimeError("Negative sample not found.")

negative = negative_row.iloc[0]

preview_clip(
    negative["video_path"],
    float(negative["start"]),
    float(negative["end"]),
    "NEGATIVE",
    "negative_vid01_0_8.jpg"
)


# ------------------------------------------------------------
# POSITIVE CLIP
# ------------------------------------------------------------

positive_row = dataset.data[
    (dataset.data["video"] == "vid01.mp4")
    & (dataset.data["start"] == 32.0)
    & (dataset.data["end"] == 40.0)
]

if len(positive_row) == 0:
    raise RuntimeError("Positive sample not found.")

positive = positive_row.iloc[0]

preview_clip(
    positive["video_path"],
    float(positive["start"]),
    float(positive["end"]),
    "POSITIVE",
    "positive_vid01_32_40.jpg"
)


print("\n" + "=" * 55)
print("LOCALIZATION PREVIEW COMPLETED")
print("=" * 55)
print("Output directory:", OUTPUT_DIR)
