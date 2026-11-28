
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class VideoDataset(Dataset):

    def __init__(
        self,
        csv_file,
        num_frames=16,
        image_size=112,
        augment=False
    ):
        self.csv_file = Path(csv_file)
        self.data = pd.read_csv(self.csv_file)

        self.num_frames = num_frames
        self.image_size = image_size
        self.augment = augment

        required_columns = {"video_path", "start", "end", "label"}
        missing = required_columns - set(self.data.columns)

        if missing:
            raise ValueError(
                f"Missing columns in {self.csv_file}: {missing}"
            )

        # Kinetics normalization values
        self.mean = np.array(
            [0.43216, 0.394666, 0.37645],
            dtype=np.float32
        ).reshape(1, 1, 3)

        self.std = np.array(
            [0.22803, 0.22145, 0.216989],
            dtype=np.float32
        ).reshape(1, 1, 3)

    def __len__(self):
        return len(self.data)

    def _resize_frame(self, frame):
        """
        Directly resize the complete frame to image_size x image_size.
        No cropping, padding, or aspect-ratio preservation.
        """
        return cv2.resize(
            frame,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR
        )

    def _augment_clip(self, frames):
        """
        Apply consistent augmentation across all frames in a clip.
        """
        # Horizontal flip
        if np.random.rand() < 0.5:
            frames = [cv2.flip(frame, 1) for frame in frames]

        # Brightness and contrast
        if np.random.rand() < 0.5:
            alpha = np.random.uniform(0.9, 1.1)
            beta = np.random.uniform(-10, 10)

            augmented = []

            for frame in frames:
                frame = np.clip(
                    alpha * frame.astype(np.float32) + beta,
                    0,
                    255
                ).astype(np.uint8)

                augmented.append(frame)

            frames = augmented

        return frames

    def _read_video_clip(self, video_path, start_time, end_time):

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or total_frames <= 0:
            cap.release()
            raise RuntimeError(
                f"Invalid video metadata: {video_path}"
            )

        start_frame = max(0, int(float(start_time) * fps))
        end_frame = min(
            total_frames,
            int(float(end_time) * fps)
        )

        if end_frame <= start_frame:
            cap.release()
            raise ValueError(
                f"Invalid clip boundaries for {video_path}: "
                f"{start_time} - {end_time}"
            )

        # Uniformly sample the required number of frames
        frame_indices = np.linspace(
            start_frame,
            end_frame - 1,
            self.num_frames
        ).astype(int)

        frames = []

        for frame_index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            success, frame = cap.read()

            if not success or frame is None:
                # Use the nearest valid frame if reading fails
                if frames:
                    frames.append(frames[-1].copy())
                    continue

                cap.release()
                raise RuntimeError(
                    f"Could not read frame {frame_index} "
                    f"from {video_path}"
                )

            # OpenCV BGR -> RGB
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Direct resize to 112 x 112
            frame = self._resize_frame(frame)

            frames.append(frame)

        cap.release()

        if len(frames) != self.num_frames:
            raise RuntimeError(
                f"Expected {self.num_frames} frames, "
                f"got {len(frames)} from {video_path}"
            )

        if self.augment:
            frames = self._augment_clip(frames)

        # Convert to float and scale to [0, 1]
        frames = np.stack(frames).astype(np.float32) / 255.0

        # Kinetics normalization
        frames = (frames - self.mean) / self.std

        # [T, H, W, C] -> [C, T, H, W]
        frames = np.transpose(frames, (3, 0, 1, 2))

        return torch.from_numpy(
            frames.astype(np.float32)
        )

    def __getitem__(self, index):

        row = self.data.iloc[index]

        video_path = Path(str(row["video_path"]))

        # Support relative paths in CSV files
        if not video_path.is_absolute():
            video_path = self.csv_file.parent / video_path

        start_time = float(row["start"])
        end_time = float(row["end"])
        label = int(row["label"])

        video = self._read_video_clip(
            video_path,
            start_time,
            end_time
        )

        return video, torch.tensor(label, dtype=torch.long)
