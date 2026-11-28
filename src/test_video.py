from pathlib import Path
import cv2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO = PROJECT_ROOT / "dataset" / "raw" / "vid01.mp4"


print("Starting...")
print("Video:", VIDEO)
print("Exists:", VIDEO.exists())

cap = cv2.VideoCapture(str(VIDEO))

print("VideoCapture created")
print("Opened:", cap.isOpened())

if cap.isOpened():

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cv2.CAP_PROP_FRAME_HEIGHT)

    print("FPS:", fps)
    print("Frames:", frames)
    print("Resolution:", width, "x", height)

    print("Reading first frame...")

    success, frame = cap.read()

    print("Frame read:", success)

    if success:
        print("Frame shape:", frame.shape)

    cap.release()

print("DONE")