
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "preprocessing_audit" / "contact_sheets"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

SAMPLE_POSITIONS = [0.20, 0.50, 0.80]

FRAME_WIDTH = 480
FRAME_HEIGHT = 320


def resize_with_padding(frame):
    h, w = frame.shape[:2]

    scale = min(FRAME_WIDTH / w, FRAME_HEIGHT / h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(frame, (new_w, new_h))

    canvas = np.zeros(
        (FRAME_HEIGHT, FRAME_WIDTH, 3),
        dtype=np.uint8
    )

    x = (FRAME_WIDTH - new_w) // 2
    y = (FRAME_HEIGHT - new_h) // 2

    canvas[y:y + new_h, x:x + new_w] = resized

    return canvas


def create_contact_sheet(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open: {video_path.name}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    sampled_images = []

    for position in SAMPLE_POSITIONS:

        frame_number = int(position * (total_frames - 1))

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        ret, frame = cap.read()

        if not ret:
            print(
                f"Could not read frame {frame_number} "
                f"from {video_path.name}"
            )
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = resize_with_padding(frame)

        timestamp = frame_number / fps if fps > 0 else 0

        frame = cv2.putText(
            frame,
            f"{position * 100:.0f}% | {timestamp:.1f}s",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        sampled_images.append(frame)

    cap.release()

    if not sampled_images:
        return

    sheet = np.concatenate(sampled_images, axis=1)

    output_path = OUTPUT_DIR / f"{video_path.stem}_contact.jpg"

    cv2.imwrite(
        str(output_path),
        cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

    print(f"Saved: {output_path.name}")


def main():

    videos = sorted(
        p for p in RAW_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    print(f"Videos found: {len(videos)}")
    print("Generating visual contact sheets...\n")

    for index, video in enumerate(videos, 1):

        print(f"[{index}/{len(videos)}] {video.name}")

        create_contact_sheet(video)

    print("\nVisual inspection completed.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
