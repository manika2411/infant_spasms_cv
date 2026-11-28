from pathlib import Path
import pandas as pd
import cv2
import numpy as np

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = PROCESSED_DIR / "metadata_v2.csv"


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = 6.0       # seconds
STRIDE = 3.0            # 50% overlap

VIDEO_EXTENSIONS = [
    ".mp4",
    ".avi",
    ".mov",
    ".mkv"
]


# ============================================================
# GET VIDEO DURATION
# ============================================================

def get_video_info(video_path):

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():
        print(
            f"WARNING: Could not open {video_path}"
        )
        return None, None

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    frame_count = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    cap.release()

    if fps <= 0:
        return None, None

    duration = frame_count / fps

    return fps, duration


# ============================================================
# LOAD ANNOTATIONS
# ============================================================

def load_annotations(video_path):

    csv_path = (
        video_path.parent
        / f"{video_path.stem}.csv"
    )

    if not csv_path.exists():

        print(
            f"WARNING: Annotation file missing:"
            f" {csv_path}"
        )

        return []

    try:

        df = pd.read_csv(
            csv_path
        )

    except Exception as e:

        print(
            f"ERROR reading {csv_path}: {e}"
        )

        return []

    if len(df) == 0:
        return []

    # Normalize column names
    df.columns = [
        str(c).strip().lower()
        for c in df.columns
    ]

    if (
        "start time" not in df.columns
        or
        "end time" not in df.columns
    ):

        print(
            f"WARNING: Invalid columns in {csv_path}"
        )

        return []

    events = []

    for _, row in df.iterrows():

        try:

            start = float(
                row["start time"]
            )

            end = float(
                row["end time"]
            )

            if end > start:

                events.append(
                    (
                        start,
                        end
                    )
                )

        except (
            ValueError,
            TypeError
        ):

            continue

    return events


# ============================================================
# CHECK WHETHER WINDOW IS POSITIVE
# ============================================================

def window_is_positive(
    window_start,
    window_end,
    events
):

    for (
        event_start,
        event_end
    ) in events:

        overlap_start = max(
            window_start,
            event_start
        )

        overlap_end = min(
            window_end,
            event_end
        )

        overlap = (
            overlap_end
            - overlap_start
        )

        if overlap > 0:

            return True

    return False



def process_video(
    video_path
):

    fps, duration = get_video_info(
        video_path
    )

    if duration is None:

        return []

    events = load_annotations(
        video_path
    )

    records = []

    start = 0.0

    window_id = 0

    while start < duration:

        end = min(
            start + WINDOW_SIZE,
            duration
        )

        actual_duration = (
            end - start
        )
        if actual_duration < 3.0:
            break

        positive = window_is_positive(
            start,
            end,
            events
        )

        label = 1 if positive else 0

        records.append(
            {
                "clip_id": window_id,
                "video": video_path.name,
                "video_path": str(
                    video_path
                ),
                "label": label,
                "start": start,
                "end": end,
            }
        )

        window_id += 1

        start += STRIDE

    return records


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "CREATING V2 DATASET"
    )
    print("=" * 70)

    print(
        f"\nWindow size : {WINDOW_SIZE}s"
    )

    print(
        f"Stride      : {STRIDE}s"
    )

    print(
        "Overlap     : 50%"
    )

    video_files = []

    for extension in VIDEO_EXTENSIONS:

        video_files.extend(
            RAW_DIR.glob(
                f"*{extension}"
            )
        )

    video_files = sorted(
        video_files
    )

    print(
        f"\nVideos found: {len(video_files)}"
    )

    all_records = []

    for index, video_path in enumerate(
        video_files,
        start=1
    ):

        print(
            f"\n[{index}/{len(video_files)}]"
            f" {video_path.name}"
        )

        records = process_video(
            video_path
        )

        positive = sum(
            r["label"] == 1
            for r in records
        )

        negative = sum(
            r["label"] == 0
            for r in records
        )

        print(
            f"Windows: {len(records)}"
        )

        print(
            f"Positive: {positive}"
        )

        print(
            f"Negative: {negative}"
        )

        all_records.extend(
            records
        )

    # --------------------------------------------------------
    # Create dataframe
    # --------------------------------------------------------

    metadata = pd.DataFrame(
        all_records
    )

    # Reassign global IDs
    metadata["clip_id"] = np.arange(
        len(metadata)
    )


    metadata.to_csv(
        OUTPUT_FILE,
        index=False
    )


    total = len(metadata)

    positive = int(
        metadata["label"].sum()
    )

    negative = (
        total - positive
    )

    print("\n")
    print("=" * 70)
    print("V2 DATASET COMPLETE")
    print("=" * 70)

    print(
        f"Total windows : {total}"
    )

    print(
        f"Positive      : {positive}"
    )

    print(
        f"Negative      : {negative}"
    )

    print(
        f"Positive %    : "
        f"{positive / total * 100:.2f}%"
    )

    print(
        f"Negative %    : "
        f"{negative / total * 100:.2f}%"
    )

    print(
        f"\nSaved to:\n{OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()