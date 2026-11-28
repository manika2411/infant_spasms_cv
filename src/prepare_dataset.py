from pathlib import Path
import cv2
import pandas as pd
import random


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"

OUTPUT_FILE = PROCESSED_DIR / "metadata.csv"

# Length of negative clips in seconds
NEGATIVE_CLIP_LENGTH = 4

# Reproducibility
RANDOM_SEED = 42

random.seed(RANDOM_SEED)


# ============================================================
# Find video files
# ============================================================

def get_video_files():

    extensions = {".mp4", ".avi", ".mov", ".mkv"}

    videos = {}

    for file in RAW_DIR.iterdir():

        if file.is_file() and file.suffix.lower() in extensions:
            videos[file.stem.lower()] = file

    return videos


# ============================================================
# Get video duration
# ============================================================

def get_video_duration(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    cap.release()

    if fps <= 0:
        return None

    return frames / fps


# ============================================================
# Read annotation CSV
# ============================================================

def read_annotations(csv_path):

    df = pd.read_csv(csv_path)

    # Make column names consistent
    df.columns = [str(col).strip().lower() for col in df.columns]

    start_col = "start time"
    end_col = "end time"

    if start_col not in df.columns or end_col not in df.columns:
        raise ValueError(
            f"Unexpected columns in {csv_path.name}: {list(df.columns)}"
        )

    annotations = []

    for _, row in df.iterrows():

        try:
            start = float(row[start_col])
            end = float(row[end_col])

            if end > start:
                annotations.append((start, end))

        except (ValueError, TypeError):
            continue

    return annotations


# ============================================================
# Check whether two intervals overlap
# ============================================================

def overlaps(start1, end1, start2, end2):

    return start1 < end2 and end1 > start2


# ============================================================
# Generate negative clips
# ============================================================

def generate_negative_clips(duration, annotations):

    candidates = []

    start = 0.0

    while start + NEGATIVE_CLIP_LENGTH <= duration:

        end = start + NEGATIVE_CLIP_LENGTH

        has_overlap = False

        for event_start, event_end in annotations:

            if overlaps(start, end, event_start, event_end):
                has_overlap = True
                break

        if not has_overlap:

            candidates.append((start, end))

        start += NEGATIVE_CLIP_LENGTH

    return candidates


# ============================================================
# Main dataset preparation
# ============================================================

def main():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    videos = get_video_files()

    print("=" * 70)
    print("PREPARING VIDEO DATASET")
    print("=" * 70)

    print(f"\nVideos found: {len(videos)}")

    all_records = []

    total_positive = 0
    total_negative_candidates = 0

    # --------------------------------------------------------
    # Process every CSV file
    # --------------------------------------------------------

    csv_files = sorted(RAW_DIR.glob("*.csv"))

    for csv_path in csv_files:

        video_key = csv_path.stem.lower()

        if video_key not in videos:

            print(
                f"\nWARNING: No matching video found for "
                f"{csv_path.name}"
            )

            continue

        video_path = videos[video_key]

        duration = get_video_duration(video_path)

        if duration is None:

            print(
                f"\nWARNING: Could not determine duration of "
                f"{video_path.name}"
            )

            continue

        annotations = read_annotations(csv_path)

        print(f"\n{video_path.name}")
        print(f"Duration: {duration:.2f} seconds")
        print(f"Events: {len(annotations)}")

        # ----------------------------------------------------
        # Positive clips
        # ----------------------------------------------------

        for event_index, (start, end) in enumerate(annotations):

            # Make sure annotation stays inside video
            start = max(0.0, start)
            end = min(duration, end)

            if end <= start:
                continue

            all_records.append({
                "video": video_path.name,
                "video_path": str(video_path),
                "label": 1,
                "start": start,
                "end": end,
                "event_id": event_index
            })

            total_positive += 1

        # ----------------------------------------------------
        # Negative clips
        # ----------------------------------------------------

        negative_candidates = generate_negative_clips(
            duration,
            annotations
        )

        total_negative_candidates += len(negative_candidates)

        # Store candidates temporarily
        for start, end in negative_candidates:

            all_records.append({
                "video": video_path.name,
                "video_path": str(video_path),
                "label": 0,
                "start": start,
                "end": end,
                "event_id": -1
            })

    # ========================================================
    # Balance the dataset
    # ========================================================

    df = pd.DataFrame(all_records)

    if df.empty:

        print("\nERROR: No data was generated.")
        return

    positive_df = df[df["label"] == 1].copy()
    negative_df = df[df["label"] == 0].copy()

    print("\n" + "=" * 70)
    print("BEFORE BALANCING")
    print("=" * 70)

    print(f"Positive clips: {len(positive_df)}")
    print(f"Negative clips: {len(negative_df)}")

    # --------------------------------------------------------
    # Keep approximately equal number of negative clips
    # --------------------------------------------------------

    number_of_negatives = min(
        len(negative_df),
        len(positive_df)
    )

    if number_of_negatives > 0:

        negative_df = negative_df.sample(
            n=number_of_negatives,
            random_state=RANDOM_SEED
        )

    final_df = pd.concat(
        [positive_df, negative_df],
        ignore_index=True
    )

    # Shuffle
    final_df = final_df.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    # Add unique clip ID
    final_df.insert(
        0,
        "clip_id",
        range(len(final_df))
    )

    # Save
    final_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 70)
    print("FINAL DATASET")
    print("=" * 70)

    print(f"Total clips : {len(final_df)}")
    print(f"Positive    : {(final_df['label'] == 1).sum()}")
    print(f"Negative    : {(final_df['label'] == 0).sum()}")

    print(f"\nSaved to:")
    print(OUTPUT_FILE)

    print("\nFirst 10 records:")
    print(final_df.head(10).to_string(index=False))

    print("\n" + "=" * 70)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 70)


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    main()