
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from ultralytics import YOLO


# ============================================================
# SHARED STANDARD YOLO MODEL
# ============================================================

_YOLO_MODEL = None


def get_yolo_model():

    global _YOLO_MODEL

    if _YOLO_MODEL is None:

        print("Loading standard YOLOv8 model...")

        _YOLO_MODEL = YOLO("yolov8n.pt")

        print("YOLOv8 model loaded successfully.")

    return _YOLO_MODEL


class VideoDataset(Dataset):

    def __init__(
        self,
        csv_file,
        num_frames=16,
        image_size=112,
        localize=True,
        augment=False
    ):

        self.csv_file = Path(csv_file)

        self.num_frames = num_frames
        self.image_size = image_size

        self.localize = localize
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

        # Localization configuration.
        self.crop_padding = 0.15

        # Standard YOLO confidence threshold.
        self.detection_confidence = 0.45

        # Require detections in at least half the frames.
        self.minimum_detection_ratio = 0.50

        self.yolo = (
            get_yolo_model()
            if self.localize
            else None
        )

    def __len__(self):

        return len(self.data)

    # ========================================================
    # INTERSECTION OVER UNION
    # ========================================================

    @staticmethod
    def _calculate_iou(box1, box2):

        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])

        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = (
            max(0, x2 - x1)
            * max(0, y2 - y1)
        )

        area1 = (
            max(0, box1[2] - box1[0])
            * max(0, box1[3] - box1[1])
        )

        area2 = (
            max(0, box2[2] - box2[0])
            * max(0, box2[3] - box2[1])
        )

        union = area1 + area2 - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    # ========================================================
    # STANDARD YOLO PERSON DETECTION
    # ========================================================

    def _detect_person(
        self,
        frame,
        previous_box=None
    ):

        height, width = frame.shape[:2]

        results = self.yolo.predict(
            source=frame,
            conf=self.detection_confidence,
            imgsz=640,
            classes=[0],  # COCO person class
            device="cpu",
            verbose=False
        )

        result = results[0]

        if (
            result.boxes is None
            or len(result.boxes) == 0
        ):
            return None

        boxes = result.boxes.xyxy.cpu().numpy()

        confidences = (
            result.boxes.conf.cpu().numpy()
        )

        candidates = []

        for i, box in enumerate(boxes):

            confidence = float(confidences[i])

            x1, y1, x2, y2 = box

            x1 = np.clip(x1, 0, width - 1)
            y1 = np.clip(y1, 0, height - 1)

            x2 = np.clip(x2, 0, width - 1)
            y2 = np.clip(y2, 0, height - 1)

            box = np.array(
                [x1, y1, x2, y2],
                dtype=np.float32
            )

            box_width = x2 - x1
            box_height = y2 - y1

            if box_width <= 1 or box_height <= 1:
                continue

            area_fraction = (
                box_width * box_height
            ) / (width * height)

            # Reject extremely small detections.
            if area_fraction < 0.01:
                continue

            score = confidence

            # Prefer detections consistent with the
            # previously selected bounding box.
            if previous_box is not None:

                iou = self._calculate_iou(
                    previous_box,
                    box
                )

                score = confidence * (
                    0.7 + 0.3 * iou
                )

            candidates.append(
                (score, box)
            )

        if not candidates:
            return None

        candidates.sort(
            key=lambda item: item[0],
            reverse=True
        )

        return candidates[0][1]

    # ========================================================
    # TEMPORAL BOX INTERPOLATION AND SMOOTHING
    # ========================================================

    def _smooth_boxes(
        self,
        boxes,
        frame_count
    ):

        valid_indices = [
            i
            for i, box in enumerate(boxes)
            if box is not None
        ]

        minimum_detections = max(
            2,
            int(
                np.ceil(
                    frame_count
                    * self.minimum_detection_ratio
                )
            )
        )

        # If detections are insufficient, do not crop.
        if len(valid_indices) < minimum_detections:
            return None

        valid_boxes = np.array(
            [boxes[i] for i in valid_indices],
            dtype=np.float32
        )

        all_indices = np.arange(frame_count)

        interpolated = np.zeros(
            (frame_count, 4),
            dtype=np.float32
        )

        # Interpolate missing detections.
        for coordinate in range(4):

            interpolated[:, coordinate] = np.interp(
                all_indices,
                valid_indices,
                valid_boxes[:, coordinate]
            )

        # Three-frame moving average.
        if frame_count >= 3:

            padded = np.pad(
                interpolated,
                ((1, 1), (0, 0)),
                mode="edge"
            )

            smoothed = (
                padded[:-2]
                + padded[1:-1]
                + padded[2:]
            ) / 3.0

        else:

            smoothed = interpolated

        return smoothed

    # ========================================================
    # SQUARE CROP WITH PADDING
    # ========================================================

    def _crop_person(
        self,
        frame,
        box
    ):

        height, width = frame.shape[:2]

        x1, y1, x2, y2 = box

        box_width = x2 - x1
        box_height = y2 - y1

        if box_width <= 1 or box_height <= 1:
            return None

        padded_width = (
            box_width * (1 + 2 * self.crop_padding)
        )

        padded_height = (
            box_height * (1 + 2 * self.crop_padding)
        )

        # Square crop.
        side = max(
            1,
            int(
                np.ceil(
                    max(
                        padded_width,
                        padded_height
                    )
                )
            )
        )

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        crop_x1 = int(
            round(center_x - side / 2)
        )

        crop_y1 = int(
            round(center_y - side / 2)
        )

        crop_x2 = crop_x1 + side
        crop_y2 = crop_y1 + side

        # Pad when crop extends beyond image boundaries.
        pad_left = max(0, -crop_x1)
        pad_top = max(0, -crop_y1)

        pad_right = max(
            0,
            crop_x2 - width
        )

        pad_bottom = max(
            0,
            crop_y2 - height
        )

        if any([
            pad_left,
            pad_top,
            pad_right,
            pad_bottom
        ]):

            frame = cv2.copyMakeBorder(
                frame,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                cv2.BORDER_CONSTANT,
                value=(96, 100, 110)
            )

        crop_x1 += pad_left
        crop_x2 += pad_left

        crop_y1 += pad_top
        crop_y2 += pad_top

        crop = frame[
            crop_y1:crop_y2,
            crop_x1:crop_x2
        ]

        if crop.size == 0:
            return None

        return crop

    # ========================================================
    # LOCALIZE ENTIRE CLIP
    # ========================================================

    def _localize_clip(self, frames):

        if not self.localize:
            return frames

        detected_boxes = []

        previous_box = None

        for frame in frames:

            box = self._detect_person(
                frame,
                previous_box
            )

            detected_boxes.append(box)

            if box is not None:
                previous_box = box

        smoothed_boxes = self._smooth_boxes(
            detected_boxes,
            len(frames)
        )

        # Insufficient detections:
        # retain all original frames.
        if smoothed_boxes is None:
            return frames

        localized_frames = []

        for frame, box in zip(
            frames,
            smoothed_boxes
        ):

            crop = self._crop_person(
                frame,
                box
            )

            if crop is None:
                localized_frames.append(frame)
            else:
                localized_frames.append(crop)

        return localized_frames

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
        # STANDARD YOLO LOCALIZATION
        # ----------------------------------------------------

        frames = self._localize_clip(frames)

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
