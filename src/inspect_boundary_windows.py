
from pathlib import Path
import cv2
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "dataset" / "raw"
AUDIT_FILE = (
    ROOT / "dataset" / "preprocessing_audit"
    / "annotation_window_audit.csv"
)

OUTPUT_DIR = (
    ROOT / "dataset" / "preprocessing_audit"
    / "boundary_windows"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(AUDIT_FILE)

boundary = df[
    (df["expected_label"] == 1) &
    (df["overlap_ratio"] < 0.25)
].copy()

print("Boundary windows:", len(boundary))

def extract_frame(video_path, timestamp):

    cap = cv2.VideoCapture(str(video_path))

    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        timestamp * 1000
    )

    ret, frame = cap.read()
    cap.release()

    if not ret:
        return None

    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def main():

    for _, row in boundary.iterrows():

        video = row["video"]
        start = float(row["start"])
        end = float(row["end"])

        video_path = RAW_DIR / video

        timestamps = np.linspace(start, end, 4)

        frames = []

        for timestamp in timestamps:

            frame = extract_frame(
                video_path, timestamp
            )

            if frame is None:
                continue

            h, w = frame.shape[:2]
            scale = min(400 / w, 300 / h)

            frame = cv2.resize(
                frame,
                (int(w * scale), int(h * scale))
            )

            canvas = np.zeros((300, 400, 3), dtype=np.uint8)

            y = (300 - frame.shape[0]) // 2
            x = (400 - frame.shape[1]) // 2

            canvas[
                y:y + frame.shape[0],
                x:x + frame.shape[1]
            ] = frame

            frames.append(canvas)

        if not frames:
            continue

        sheet = np.concatenate(frames, axis=1)

        filename = (
            f"{video.replace('.mp4', '')}"
            f"_clip{int(row['clip_id'])}.jpg"
        )

        cv2.imwrite(
            str(OUTPUT_DIR / filename),
            cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)
        )

    print("Inspection images saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
