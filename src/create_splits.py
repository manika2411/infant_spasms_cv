from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "metadata_v2.csv"
)

SPLIT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "splits_v2"
)

SPLIT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "CREATING V2 VIDEO-LEVEL DATASET SPLITS"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------

    df = pd.read_csv(
        METADATA_FILE
    )

    print(
        f"\nTotal windows: {len(df)}"
    )

    # --------------------------------------------------------
    # Get video-level information
    # --------------------------------------------------------

    video_info = (
        df.groupby("video")["label"]
        .agg(
            positive_windows=lambda x:
                int((x == 1).sum()),

            negative_windows=lambda x:
                int((x == 0).sum()),

            total_windows="count"
        )
        .reset_index()
    )

    # Video is considered positive if it contains
    # at least one positive window.
    video_info["video_label"] = (
        video_info["positive_windows"] > 0
    ).astype(int)

    print(
        f"Unique videos: {len(video_info)}"
    )

    print("\nVIDEO-LEVEL INFORMATION")
    print("-" * 70)

    print(
        video_info.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # First split:
    #
    # TRAIN = 70%
    # TEMP  = 30%
    # --------------------------------------------------------

    train_videos, temp_videos = train_test_split(
        video_info["video"],
        test_size=(
            VAL_RATIO + TEST_RATIO
        ),
        random_state=RANDOM_STATE,
        stratify=video_info["video_label"]
    )

    # --------------------------------------------------------
    # Get labels for temporary set
    # --------------------------------------------------------

    temp_info = video_info[
        video_info["video"].isin(
            temp_videos
        )
    ]

    # --------------------------------------------------------
    # Split TEMP into VAL and TEST
    #
    # Equal split:
    # 15% / 15%
    # --------------------------------------------------------

    val_videos, test_videos = train_test_split(
        temp_info["video"],
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=temp_info["video_label"]
    )

    # --------------------------------------------------------
    # Create clip-level datasets
    # --------------------------------------------------------

    train_df = df[
        df["video"].isin(train_videos)
    ].copy()

    val_df = df[
        df["video"].isin(val_videos)
    ].copy()

    test_df = df[
        df["video"].isin(test_videos)
    ].copy()

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    train_file = (
        SPLIT_DIR
        / "train.csv"
    )

    val_file = (
        SPLIT_DIR
        / "validation.csv"
    )

    test_file = (
        SPLIT_DIR
        / "test.csv"
    )

    train_df.to_csv(
        train_file,
        index=False
    )

    val_df.to_csv(
        val_file,
        index=False
    )

    test_df.to_csv(
        test_file,
        index=False
    )

    # --------------------------------------------------------
    # Statistics function
    # --------------------------------------------------------

    def print_stats(
        name,
        dataset
    ):

        positive = int(
            dataset["label"].sum()
        )

        negative = (
            len(dataset)
            - positive
        )

        videos = dataset["video"].nunique()

        print(
            f"\n{name}:"
        )

        print(
            f"  Videos   : {videos}"
        )

        print(
            f"  Windows  : {len(dataset)}"
        )

        print(
            f"  Positive : {positive}"
        )

        print(
            f"  Negative : {negative}"
        )

        if len(dataset) > 0:

            print(
                f"  Positive % : "
                f"{positive / len(dataset) * 100:.2f}%"
            )

    # --------------------------------------------------------
    # Print statistics
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("V2 CLIP DISTRIBUTION")
    print("=" * 70)

    print_stats(
        "TRAIN",
        train_df
    )

    print_stats(
        "VALIDATION",
        val_df
    )

    print_stats(
        "TEST",
        test_df
    )

    # --------------------------------------------------------
    # Overlap check
    # --------------------------------------------------------

    train_set = set(
        train_videos
    )

    val_set = set(
        val_videos
    )

    test_set = set(
        test_videos
    )

    print("\n")
    print("=" * 70)
    print("VIDEO OVERLAP CHECK")
    print("=" * 70)

    print(
        "Train ∩ Validation:",
        train_set & val_set
    )

    print(
        "Train ∩ Test:",
        train_set & test_set
    )

    print(
        "Validation ∩ Test:",
        val_set & test_set
    )

    # --------------------------------------------------------
    # Video lists
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("VIDEOS")
    print("=" * 70)

    print("\nTRAIN:")
    for video in sorted(train_videos):
        print(" ", video)

    print("\nVALIDATION:")
    for video in sorted(val_videos):
        print(" ", video)

    print("\nTEST:")
    for video in sorted(test_videos):
        print(" ", video)

    print("\n")
    print("=" * 70)
    print("SPLITS SAVED")
    print("=" * 70)

    print(
        SPLIT_DIR
    )


if __name__ == "__main__":
    main()