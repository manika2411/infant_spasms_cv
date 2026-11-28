
import cv2
import numpy as np
from pathlib import Path

from src.dataset import VideoDataset

VIDEO = Path("dataset/raw/vid01.mp4")

OUTPUT = Path(
    "dataset/preprocessing_audit/localization_debug"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

dataset = VideoDataset(
    "dataset/splits_grid/w8_o50/train.csv",
    localize=True,
    augment=False
)

intervals = [
    ("negative_0_8", 0, 8),
    ("positive_32_40", 32, 40)
]


def main():

    cap = cv2.VideoCapture(str(VIDEO))

    fps = cap.get(cv2.CAP_PROP_FPS)

    for name, start, end in intervals:

        indices = np.linspace(
            int(start * fps),
            int(end * fps),
            16
        ).astype(int)

        frames = []

        for index in indices:

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))

            success, frame = cap.read()

            if not success:
                continue

            frames.append(frame)

        print(f"\n{name}: {len(frames)} frames")

        annotated = []

        for i, frame in enumerate(frames):

            results = dataset.yolo.predict(
                frame,
                classes=[0],
                conf=0.15,
                imgsz=640,
                device="cpu",
                verbose=False
            )

            result = results[0]

            detections = []

            if result.boxes is not None:

                for box in result.boxes:

                    xyxy = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].item())

                    detections.append(
                        (xyxy, confidence)
                    )

                    print(
                        f"Frame {i + 1}: "
                        f"confidence={confidence:.3f}, "
                        f"box={xyxy.astype(int).tolist()}"
                    )

            display = frame.copy()

            for box, confidence in detections:

                x1, y1, x2, y2 = box.astype(int)

                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    2
                )

                cv2.putText(
                    display,
                    f"Person {confidence:.2f}",
                    (x1, max(20, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            display = cv2.resize(
                display,
                (320, 320)
            )

            annotated.append(display)

        columns = 4
        rows = int(np.ceil(len(annotated) / columns))

        sheet = np.zeros(
            (rows * 320, columns * 320, 3),
            dtype=np.uint8
        )

        for i, frame in enumerate(annotated):

            y = (i // columns) * 320
            x = (i % columns) * 320

            sheet[y:y + 320, x:x + 320] = frame

        cv2.imwrite(
            str(OUTPUT / f"{name}.jpg"),
            sheet
        )

    cap.release()

    print("\nDebug visualization completed.")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
