from pathlib import Path
import sys
import time

print("1. Starting test...", flush=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

print("2. Importing VideoDataset...", flush=True)

from dataset import VideoDataset

print("3. VideoDataset imported!", flush=True)

TRAIN_CSV = (
    PROJECT_ROOT
    / "dataset"
    / "splits"
    / "train.csv"
)

print(f"4. CSV: {TRAIN_CSV}", flush=True)
print(f"5. CSV exists: {TRAIN_CSV.exists()}", flush=True)

print("6. Creating dataset...", flush=True)

dataset = VideoDataset(
    TRAIN_CSV,
    num_frames=16,
    image_size=112
)

print("7. Dataset created!", flush=True)
print(f"8. Number of samples: {len(dataset)}", flush=True)

print("9. Loading first sample...", flush=True)

start_time = time.time()

video, label = dataset[0]

elapsed = time.time() - start_time

print("10. First sample loaded!", flush=True)
print(f"11. Loading time: {elapsed:.2f} seconds", flush=True)

print(f"12. Video shape: {video.shape}", flush=True)
print(f"13. Label: {label.item()}", flush=True)
print(f"14. Data type: {video.dtype}", flush=True)
print(f"15. Min value: {video.min().item():.4f}", flush=True)
print(f"16. Max value: {video.max().item():.4f}", flush=True)

expected_shape = (3, 16, 112, 112)

print(f"17. Expected shape: {expected_shape}", flush=True)

if tuple(video.shape) == expected_shape:
    print("\nSUCCESS! 3D CNN input is working.", flush=True)
else:
    print("\nERROR: Unexpected tensor shape.", flush=True)