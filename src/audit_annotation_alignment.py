
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "dataset" / "raw"
METADATA_FILE = ROOT / "dataset" / "processed" / "metadata_w8_o50.csv"

OUTPUT_DIR = ROOT / "dataset" / "preprocessing_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_REPORT = OUTPUT_DIR / "annotation_window_audit.csv"
VIDEO_REPORT = OUTPUT_DIR / "annotation_video_summary.csv"

WINDOW_SECONDS = 8
STRIDE_SECONDS = 4


# ============================================================
# LOAD ANNOTATIONS
# ============================================================

def load_annotations(video_name):

    annotation_file = RAW_DIR / f"{Path(video_name).stem}.csv"

    if not annotation_file.exists():
        return None, "MISSING_FILE"

    df = pd.read_csv(annotation_file)

    required = {"start time", "end time"}

    if not required.issubset(df.columns):
        return None, "INVALID_COLUMNS"

    if df.empty:
        return [], "EMPTY_ANNOTATIONS"

    df["start time"] = pd.to_numeric(
        df["start time"], errors="coerce"
    )

    df["end time"] = pd.to_numeric(
        df["end time"], errors="coerce"
    )

    df = df.dropna(subset=["start time", "end time"])

    annotations = []

    for _, row in df.iterrows():

        start = float(row["start time"])
        end = float(row["end time"])

        if end <= start:
            continue

        annotations.append((start, end))

    return annotations, "OK"


# ============================================================
# OVERLAP CALCULATION
# ============================================================

def calculate_overlap(window_start, window_end, annotations):

    overlap_durations = []

    for event_start, event_end in annotations:

        overlap = max(
            0.0,
            min(window_end, event_end) -
            max(window_start, event_start)
        )

        if overlap > 0:
            overlap_durations.append(overlap)

    return overlap_durations


# ============================================================
# MAIN AUDIT
# ============================================================

def main():

    metadata = pd.read_csv(METADATA_FILE)

    required_columns = {
        "clip_id", "video", "label", "start", "end"
    }

    if not required_columns.issubset(metadata.columns):
        raise ValueError(
            f"Missing metadata columns: "
            f"{required_columns - set(metadata.columns)}"
        )

    window_results = []
    video_results = []

    print("=" * 75)
    print("ANNOTATION-TO-WINDOW ALIGNMENT AUDIT")
    print("=" * 75)

    for video_name, group in metadata.groupby("video"):

        group = group.copy()

        annotations, status = load_annotations(video_name)

        print(f"\nVideo: {video_name}")
        print(f"Annotation status: {status}")

        if annotations is None:
            video_results.append({
                "video": video_name,
                "annotation_status": status
            })
            continue

        annotations = sorted(annotations)

        expected_labels = []
        overlap_ratios = []
        overlap_seconds_list = []

        for _, row in group.iterrows():

            start = float(row["start"])
            end = float(row["end"])

            overlaps = calculate_overlap(
                start, end, annotations
            )

            overlap_seconds = sum(overlaps)

            # Label rule: positive if any event overlaps
            expected_label = int(overlap_seconds > 0)

            # Cap ratio at 1 because annotations may overlap
            overlap_ratio = min(
                1.0,
                overlap_seconds / (end - start)
            ) if end > start else 0.0

            actual_label = int(row["label"])

            expected_labels.append(expected_label)
            overlap_ratios.append(overlap_ratio)
            overlap_seconds_list.append(overlap_seconds)

            window_results.append({
                "clip_id": row["clip_id"],
                "video": video_name,
                "start": start,
                "end": end,
                "actual_label": actual_label,
                "expected_label": expected_label,
                "overlap_seconds": round(overlap_seconds, 3),
                "overlap_ratio": round(overlap_ratio, 4),
                "label_match": actual_label == expected_label,
                "boundary_dominated": (
                    expected_label == 1 and overlap_ratio < 0.25
                )
            })

        group["expected_label"] = expected_labels

        actual = group["label"].astype(int).to_numpy()
        expected = np.array(expected_labels)

        mismatches = int(np.sum(actual != expected))

        positive_mask = expected == 1
        positive_ratios = np.array(overlap_ratios)[positive_mask]

        boundary_count = int(
            np.sum(positive_ratios < 0.25)
        )

        positive_windows = int(np.sum(expected == 1))
        negative_windows = int(np.sum(expected == 0))

        event_window_counts = []

        for event_start, event_end in annotations:

            count = sum(
                1 for _, row in group.iterrows()
                if min(float(row["end"]), event_end) >
                   max(float(row["start"]), event_start)
            )

            event_window_counts.append(count)

        uncovered_events = sum(
            count == 0 for count in event_window_counts
        )

        print(f"Annotated events: {len(annotations)}")
        print(f"Positive windows: {positive_windows}")
        print(f"Negative windows: {negative_windows}")
        print(f"Label mismatches: {mismatches}")
        print(f"Boundary-dominated positive windows: {boundary_count}")
        print(f"Unrepresented events: {uncovered_events}")

        video_results.append({
            "video": video_name,
            "annotation_status": status,
            "annotation_count": len(annotations),
            "positive_windows": positive_windows,
            "negative_windows": negative_windows,
            "label_mismatches": mismatches,
            "boundary_dominated_positive_windows": boundary_count,
            "unrepresented_events": uncovered_events,
            "minimum_positive_overlap_ratio": (
                round(float(positive_ratios.min()), 4)
                if len(positive_ratios) else np.nan
            ),
            "mean_positive_overlap_ratio": (
                round(float(positive_ratios.mean()), 4)
                if len(positive_ratios) else np.nan
            )
        })

    # ========================================================
    # SAVE REPORTS
    # ========================================================

    window_df = pd.DataFrame(window_results)
    video_df = pd.DataFrame(video_results)

    window_df.to_csv(WINDOW_REPORT, index=False)
    video_df.to_csv(VIDEO_REPORT, index=False)

    print("\n" + "=" * 75)
    print("OVERALL RESULTS")
    print("=" * 75)

    if not window_df.empty:

        print(
            "Total windows:",
            len(window_df)
        )

        print(
            "Label mismatches:",
            int((~window_df["label_match"]).sum())
        )

        print(
            "Boundary-dominated positive windows:",
            int(window_df["boundary_dominated"].sum())
        )

    print("\nReports saved:")
    print(WINDOW_REPORT)
    print(VIDEO_REPORT)


if __name__ == "__main__":
    main()
