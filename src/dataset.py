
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

        self.num_frames = num_frames
        self.image_size = image_size
        self.augment = augment

        self.data = pd.read_csv(self.csv_file)

        # Kinetics-pretrained R3D-18 normalization.
        self.mean = np.array(
            [0.43216, 0.394666, 0.37645],
            dtype=np.float32
        )

        self.std = np.array(
            [0.22803, 0.22145, 0.216989],
            dtype=np.float32
        )

    def __len__(self):

        return len(self.data)

    # ========================================================
    # ASPECT-RATIO-PRESERVING RESIZING
    # ========================================================

    def _resize_with_padding(self, frame):

        h, w = frame.shape[:2]

        scale = min(
            self.image_size / w,
            self.image_size / h
        )

        new_w = max(
            1,
            int(round(w * scale))
        )

        new_h = max(
            1,
            int(round(h * scale))
        )

        frame = cv2.resize(
            frame,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA
        )

        # Fill unused area with normalization mean color.
        mean_color = (
            self.mean * 255
        ).astype(np.uint8)

        canvas = np.empty(
            (
                self.image_size,
                self.image_size,
                3
            ),
            dtype=np.uint8
        )

        canvas[:] = mean_color

        x_offset = (
            self.image_size - new_w
        ) // 2

        y_offset = (
            self.image_size - new_h
        ) // 2

        canvas[
            y_offset:y_offset + new_h,
            x_offset:x_offset + new_w
        ] = frame

        return canvas

    # ========================================================
    # CLIP-CONSISTENT AUGMENTATION
    # ========================================================

    def _augment_clip(self, frames):

        size = self.image_size

        center = (
            size / 2,
            size / 2
        )

        angle = np.random.uniform(
            -20,
            20
        )

        scale = np.random.uniform(
            0.90,
            1.10
        )

        tx = np.random.uniform(
            -0.05,
            0.05
        ) * size

        ty = np.random.uniform(
            -0.05,
            0.05
        ) * size

        matrix = cv2.getRotationMatrix2D(
            center,
            angle,
            scale
        )

        matrix[0, 2] += tx
        matrix[1, 2] += ty

        mean_color = tuple(
            int(x)
            for x in (self.mean * 255)
        )

        augmented = []

        for frame in frames:

            transformed = cv2.warpAffine(
                frame,
                matrix,
                (size, size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=mean_color
            )

            augmented.append(transformed)

        frames = augmented

        # Same horizontal flip for the whole clip.
        if np.random.random() < 0.5:

            frames = [
                cv2.flip(frame, 1)
                for frame in frames
            ]

        # Same brightness and contrast for the whole clip.
        alpha = np.random.uniform(
            0.85,
            1.15
        )

        beta = np.random.uniform(
            -15,
            15
        )

        frames = [
            cv2.convertScaleAbs(
                frame,
                alpha=alpha,
                beta=beta
            )
            for frame in frames
        ]

        return frames

    # ========================================================
    # READ VIDEO CLIP
    # ========================================================

    def _read_video_clip(
        self,
        video_path,
        start_time,
        end_time
    ):

        cap = cv2.VideoCapture(
            str(video_path)
        )

        if not cap.isOpened():

            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0 or total_frames <= 0:

            cap.release()

            raise RuntimeError(
                f"Invalid video information: {video_path}"
            )

        start_frame = max(
            0,
            int(start_time * fps)
        )

        end_frame = min(
            total_frames - 1,
            int(end_time * fps)
        )

        if end_frame <= start_frame:

            cap.release()

            raise RuntimeError(
                f"Invalid clip range: "
                f"{start_time}-{end_time}"
            )

        # Uniform temporal sampling.
        frame_indices = np.linspace(
            start_frame,
            end_frame,
            self.num_frames
        ).astype(int)

        frames = []

        for frame_index in frame_indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(frame_index)
            )

            success, frame = cap.read()

            if success:
                frames.append(frame)
            else:
                frames.append(None)

        cap.release()

        # Replace failed frames with nearest valid frame.
        valid_indices = [
            i
            for i, frame in enumerate(frames)
            if frame is not None
        ]

        if not valid_indices:

            raise RuntimeError(
                f"No frames could be decoded from {video_path}"
            )

        for i in range(len(frames)):

            if frames[i] is None:

                nearest = min(
                    valid_indices,
                    key=lambda x: abs(x - i)
                )

                frames[i] = frames[nearest].copy()

        # ----------------------------------------------------
        # BGR TO RGB
        # ----------------------------------------------------

        frames = [
            cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )
            for frame in frames
        ]

        # ----------------------------------------------------
        # RESIZE WITH ASPECT RATIO PRESERVATION
        # ----------------------------------------------------

        frames = [
            self._resize_with_padding(frame)
            for frame in frames
        ]

        # ----------------------------------------------------
        # OPTIONAL AUGMENTATION
        # ----------------------------------------------------

        if self.augment:

            frames = self._augment_clip(
                frames
            )

        # ----------------------------------------------------
        # NORMALIZATION
        # ----------------------------------------------------

        normalized_frames = []

        for frame in frames:

            frame = frame.astype(
                np.float32
            ) / 255.0

            frame = (
                frame - self.mean
            ) / self.std

            normalized_frames.append(frame)

        frames = np.stack(
            normalized_frames
        )

        # [T, H, W, C] -> [C, T, H, W]
        frames = np.transpose(
            frames,
            (3, 0, 1, 2)
        )

        return torch.tensor(
            frames,
            dtype=torch.float32
        )

    # ========================================================
    # DATASET ITEM
    # ========================================================

    def __getitem__(self, index):

        row = self.data.iloc[index]

        video_path = row["video_path"]

        start_time = float(
            row["start"]
        )

        end_time = float(
            row["end"]
        )

        label = int(
            row["label"]
        )

        video = self._read_video_clip(
            video_path,
            start_time,
            end_time
        )

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return video, label
