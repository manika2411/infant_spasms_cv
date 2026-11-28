
from pathlib import Path

import cv2
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = Path("dataset/raw/vid01.mp4")

OUTPUT_DIR = Path(
    "dataset/preprocessing_audit/yolo_detection"
)

MODEL_NAME = "yolov8n.pt"

CONFIDENCE = 0.15

SAMPLE_PERCENTAGES = [20, 50, 80]


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    print("Loading YOLO model...")

    model = YOLO(MODEL_NAME)

    print("Model loaded successfully.")

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {VIDEO_PATH}"
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print(f"\nVideo: {VIDEO_PATH}")
    print(f"Total frames: {total_frames}")

    for percentage in SAMPLE_PERCENTAGES:

        frame_index = int(
            total_frames * percentage / 100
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

        print(
            f"\nProcessing frame at {percentage}%..."
        )

        results = model.predict(
            source=frame,
            classes=[0],       # COCO person class
            conf=CONFIDENCE,
            imgsz=640,
            device="cpu",
            verbose=False
        )

        result = results[0]

        boxes = result.boxes

        if boxes is None or len(boxes) == 0:

            print("No person detected.")

        else:

            print(
                f"Persons detected: {len(boxes)}"
            )

            for i, box in enumerate(boxes):

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().numpy().astype(int)
                )

                confidence = float(
                    box.conf[0].item()
                )

                print(
                    f"Detection {i + 1}: "
                    f"Box=({x1}, {y1}, {x2}, {y2}), "
                    f"Confidence={confidence:.3f}"
                )

        # Draw bounding boxes.
        annotated_frame = result.plot()

        output_path = OUTPUT_DIR / (
            f"vid01_{percentage}_percent.jpg"
        )

        cv2.imwrite(
            str(output_path),
            annotated_frame
        )

        print(f"Saved: {output_path}")

    cap.release()

    print("\nDetection experiment completed.")
    print(f"Check images inside: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
