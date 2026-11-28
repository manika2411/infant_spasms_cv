
from pathlib import Path
import cv2
import pandas as pd
from ultralytics import YOLO


# =====================================================
# CONFIGURATION
# =====================================================

VIDEO_DIR = Path("dataset/raw")

OUTPUT_DIR = Path(
    "dataset/preprocessing_audit/yolo_all_videos"
)

IMAGE_DIR = OUTPUT_DIR / "annotated_frames"

MODEL_NAME = "yolov8n.pt"

CONFIDENCE = 0.15

SAMPLE_PERCENTAGES = [20, 50, 80]


# =====================================================
# MAIN
# =====================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    video_files = sorted(VIDEO_DIR.glob("*.mp4"))

    if not video_files:
        raise RuntimeError(
            f"No MP4 videos found in {VIDEO_DIR}"
        )

    print(f"Videos found: {len(video_files)}")

    print("\nLoading YOLO model...")
    model = YOLO(MODEL_NAME)

    records = []

    # =================================================
    # PROCESS EVERY VIDEO
    # =================================================

    for video_number, video_path in enumerate(
        video_files, start=1
    ):

        print(
            f"\n[{video_number}/{len(video_files)}] "
            f"Processing {video_path.name}"
        )

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print("ERROR: Could not open video.")
            continue

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            print("ERROR: Invalid frame count.")
            cap.release()
            continue

        for percentage in SAMPLE_PERCENTAGES:

            frame_index = min(
                total_frames - 1,
                int(total_frames * percentage / 100)
            )

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_index
            )

            success, frame = cap.read()

            if not success:
                print(
                    f"Could not read frame at {percentage}%"
                )
                continue

            results = model.predict(
                source=frame,
                classes=[0],
                conf=CONFIDENCE,
                imgsz=640,
                device="cpu",
                verbose=False
            )

            result = results[0]
            boxes = result.boxes

            detection_count = (
                len(boxes) if boxes is not None else 0
            )

            print(
                f"  {percentage}%: "
                f"{detection_count} person detections"
            )

            # Save annotated image.
            annotated = result.plot()

            output_image = IMAGE_DIR / (
                f"{video_path.stem}_{percentage}.jpg"
            )

            cv2.imwrite(
                str(output_image),
                annotated
            )

            # Record all detections.
            if boxes is not None:

                for detection_number, box in enumerate(
                    boxes
                ):

                    x1, y1, x2, y2 = (
                        box.xyxy[0]
                        .cpu()
                        .numpy()
                        .tolist()
                    )

                    confidence = float(
                        box.conf[0].item()
                    )

                    records.append({
                        "video": video_path.name,
                        "percentage": percentage,
                        "frame_index": frame_index,
                        "detection_number": detection_number + 1,
                        "confidence": confidence,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "image_path": str(output_image)
                    })

            else:

                records.append({
                    "video": video_path.name,
                    "percentage": percentage,
                    "frame_index": frame_index,
                    "detection_number": 0,
                    "confidence": 0,
                    "x1": None,
                    "y1": None,
                    "x2": None,
                    "y2": None,
                    "image_path": str(output_image)
                })

        cap.release()

    # =================================================
    # SAVE CSV
    # =================================================

    df = pd.DataFrame(records)

    csv_path = OUTPUT_DIR / "yolo_detection_results.csv"

    df.to_csv(csv_path, index=False)

    print("\n" + "=" * 55)
    print("YOLO AUDIT COMPLETED")
    print("=" * 55)

    print(f"Videos processed: {len(video_files)}")
    print(f"Detection records: {len(df)}")
    print(f"CSV saved: {csv_path}")
    print(f"Images saved: {IMAGE_DIR}")

    print("\nDetection summary:")

    if not df.empty:

        summary = (
            df.groupby("video")
            .agg(
                sampled_frames=("percentage", "nunique"),
                frames_with_detection=(
                    "confidence",
                    lambda x: int((x > 0).sum())
                ),
                max_confidence=("confidence", "max")
            )
        )

        print(summary.to_string())

        print(
            "\nFrames with no detection:",
            int((df["confidence"] == 0).sum())
        )


if __name__ == "__main__":
    main()
