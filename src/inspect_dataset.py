from pathlib import Path
import cv2
import pandas as pd


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"


# --------------------------------------------------
# Inspect video files
# --------------------------------------------------

def inspect_videos():
    video_extensions = {".mp4", ".avi", ".mov", ".mkv"}

    videos = [
        f for f in RAW_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in video_extensions
    ]

    print("\n" + "=" * 70)
    print("VIDEO FILES")
    print("=" * 70)

    if not videos:
        print("No video files found.")
        return

    for video_path in sorted(videos):

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print(f"\nCould not open: {video_path.name}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps > 0:
            duration = frame_count / fps
        else:
            duration = 0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"\nFile       : {video_path.name}")
        print(f"FPS        : {fps:.2f}")
        print(f"Frames     : {frame_count}")
        print(f"Resolution : {width} x {height}")
        print(f"Duration   : {duration:.2f} seconds")

        cap.release()


# --------------------------------------------------
# Inspect annotation files
# --------------------------------------------------

def inspect_annotations():

    annotation_extensions = {".csv", ".xlsx", ".xls"}

    files = [
        f for f in RAW_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in annotation_extensions
    ]

    print("\n" + "=" * 70)
    print("ANNOTATION FILES")
    print("=" * 70)

    if not files:
        print("No CSV/Excel annotation files found.")
        return

    for file_path in sorted(files):

        print(f"\nFile: {file_path.name}")

        try:

            if file_path.suffix.lower() == ".csv":
                df = pd.read_csv(file_path)
            else:
                df = pd.read_excel(file_path)

            print(f"Rows    : {len(df)}")
            print(f"Columns : {list(df.columns)}")

            print("\nFirst 5 rows:")
            print(df.head().to_string(index=False))

        except Exception as e:
            print(f"Could not read file: {e}")


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print("INFANT SPASM DATASET INSPECTION")
    print("=" * 70)

    print(f"\nDataset location:")
    print(RAW_DIR)

    if not RAW_DIR.exists():
        print("\nERROR: Raw dataset folder does not exist.")
        exit()

    inspect_videos()
    inspect_annotations()

    print("\n" + "=" * 70)
    print("INSPECTION COMPLETE")
    print("=" * 70)