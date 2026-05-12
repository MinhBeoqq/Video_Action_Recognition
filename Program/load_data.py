from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from pipeline_utils import find_case_insensitive_child, load_project_config, project_path

try:
    cv2.setLogLevel(3)
except AttributeError:
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass


def augment_sequences(
    sequences: np.ndarray,
    *,
    seed: int,
    flip_probability: float,
) -> np.ndarray:
    if flip_probability <= 0:
        return sequences

    rng = np.random.default_rng(seed)
    augmented = np.array(sequences, copy=True)

    for index, clip in enumerate(augmented):
        if rng.random() < flip_probability:
            augmented[index] = np.flip(clip, axis=2)

    return augmented


def load_data(config: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray]:
    config = config or load_project_config()

    data_cfg = config["data"]
    paths_cfg = config["paths"]

    classes = list(data_cfg["classes"])
    img_size = int(data_cfg["img_size"])
    max_frames = int(data_cfg["max_frames"])
    frames_root = project_path(paths_cfg["frames_dir"])

    X = []
    y = []

    for label, cls in enumerate(classes):
        class_folder = find_case_insensitive_child(frames_root, cls)
        if class_folder is None or not class_folder.exists():
            continue

        for video_folder in sorted(path for path in class_folder.iterdir() if path.is_dir()):
            frames = []

            for frame_index in range(max_frames):
                frame_path = video_folder / f"frame_{frame_index}.jpg"
                if not frame_path.exists():
                    continue

                img = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)

                if img is None:
                    continue

                img = cv2.resize(img, (img_size, img_size))
                img = img.astype(np.float32)
                img = (img - 127.5) / 127.5
                frames.append(img)

            if not frames:
                continue

            while len(frames) < max_frames:
                frames.append(frames[-1].copy())

            X.append(frames)
            y.append(label)

    if not X:
        raise ValueError(f"No training data found under: {paths_cfg['frames_dir']}")

    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64)