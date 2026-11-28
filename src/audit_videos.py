
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"

OUTPUT_DIR = PROJECT_ROOT / "dataset" / "preprocessing_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "video_quality_report.csv"

VIDEO_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv"]

# Inspect at most 100 evenly distributed frames per video
MAX_SAMPLE_FRAMES = 100


# ============================================================
# VIDEO AUDIT
# ============================================================

def audit_video(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return {
            "video": video_path.name,
            "status": "FAILED_TO_OPEN"
        }

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = total_frames / fps if fps > 0 else 0

    sample_count = min(total_frames, MAX_SAMPLE_FRAMES)

    if sample_count == 0:
        cap.release()
        return {
            "video": video_path.name,
            "status": "NO_FRAMES"
        }

    sample_indices = np.linspace(
        0,
        total_frames - 1,
        sample_count,
        dtype=int
    )

    brightness_values = []
    blur_values = []
    black_frames = 0
    readable_frames = 0

    for frame_idx in sample_indices:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))

        ret, frame = cap.read()

        if not ret or frame is None:
            continue

        readable_frames += 1

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Brightness
        brightness = float(np.mean(gray))
        brightness_values.append(brightness)

        # Blur score: lower means potentially blurrier
        blur_score = float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F
            ).var()
        )

        blur_values.append(blur_score)

        # Nearly black frame detection
        if brightness < 10:
            black_frames += 1

    cap.release()

    def safe_mean(values):
        return float(np.mean(values)) if values else np.nan

    def safe_std(values):
        return float(np.std(values)) if values else np.nan

    return {
        "video": video_path.name,
        "status": "OK",
        "width": width,
        "height": height,
        "aspect_ratio": round(width / height, 3) if height else np.nan,
        "fps": round(fps, 3) if fps > 0 else np.nan,
        "total_frames": total_frames,
        "duration_seconds": round(duration, 2),
        "sampled_frames": sample_count,
        "readable_frames": readable_frames,
        "brightness_mean": round(safe_mean(brightness_values), 2),
        "brightness_std": round(safe_std(brightness_values), 2),
        "blur_mean": round(safe_mean(blur_values), 2),
        "blur_std": round(safe_std(blur_values), 2),
        "black_frame_percentage": round(
            black_frames / readable_frames * 100, 2
        ) if readable_frames else np.nan
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("INFANT SPASM DETECTION - VIDEO PREPROCESSING AUDIT")
    print("=" * 70)

    video_files = sorted(
        p for p in RAW_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    print(f"\nVideos found: {len(video_files)}")

    if not video_files:
        print("ERROR: No videos found in dataset/raw.")
        return

    results = []

    for i, video_path in enumerate(video_files, 1):

        print(f"\n[{i}/{len(video_files)}] Auditing {video_path.name}")

        result = audit_video(video_path)
        results.append(result)

        if result["status"] == "OK":
            print(f"Resolution: {result['width']}x{result['height']}")
            print(f"FPS: {result['fps']}")
            print(f"Duration: {result['duration_seconds']} seconds")
            print(f"Mean brightness: {result['brightness_mean']}")
            print(f"Mean blur score: {result['blur_mean']}")
            print(f"Black frames: {result['black_frame_percentage']}%")
        else:
            print(f"WARNING: {result['status']}")

    df = pd.DataFrame(results)

    df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 70)
    print("AUDIT COMPLETE")
    print("=" * 70)

    successful = df[df["status"] == "OK"]

    print(f"\nTotal videos: {len(df)}")
    print(f"Successfully audited: {len(successful)}")
    print(f"Failed: {len(df) - len(successful)}")

    if len(successful):

        print("\nRESOLUTION DISTRIBUTION")
        print(successful.groupby(
            ["width", "height"]
        ).size().to_string())

        print("\nFPS DISTRIBUTION")
        print(successful["fps"].describe().round(2))

        print("\nBLUR SCORE DISTRIBUTION")
        print(successful["blur_mean"].describe().round(2))

        print("\nBRIGHTNESS DISTRIBUTION")
        print(successful["brightness_mean"].describe().round(2))

    print(f"\nReport saved to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
