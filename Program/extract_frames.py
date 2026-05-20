from __future__ import annotations

import shutil
from pathlib import Path

import cv2

from pipeline_utils import ensure_directory, find_case_insensitive_child, load_project_config, project_path

try:
    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(getattr(cv2, "LOG_LEVEL_ERROR", 3))
    elif hasattr(cv2, "utils") and hasattr(cv2.utils, "logging"):
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass


def extract_frames(config: dict | None = None) -> None:
    config = config or load_project_config()

    data_cfg = config["data"]
    paths_cfg = config["paths"]

    dataset_root = project_path(paths_cfg["dataset_dir"])
    frames_root = ensure_directory(project_path(paths_cfg["frames_dir"]))
    classes = list(data_cfg["classes"])
    img_size = int(data_cfg["img_size"])
    max_frames = int(data_cfg["max_frames"])

    for cls in classes:
        video_folder = find_case_insensitive_child(dataset_root, cls)
        if video_folder is None or not video_folder.exists():
            print(f"[WARN] Missing dataset folder for class: {cls}")
            continue

        output_folder = frames_root / cls
        if output_folder.exists():
            shutil.rmtree(output_folder)
        ensure_directory(output_folder)

        for video_path in sorted(path for path in video_folder.iterdir() if path.is_file() and path.suffix.lower() in {".avi", ".mp4", ".mov", ".mkv"}):
            cap = cv2.VideoCapture(str(video_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames == 0:
                cap.release()
                continue

            step = max(1, total_frames // max_frames)
            frame_count = 0
            saved_count = 0

            video_output_folder = output_folder / video_path.stem
            ensure_directory(video_output_folder)

            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                if frame_count % step == 0 and saved_count < max_frames:
                    frame = cv2.resize(frame, (img_size, img_size))
                    frame_name = video_output_folder / f"frame_{saved_count}.jpg"
                    cv2.imwrite(str(frame_name), frame)
                    saved_count += 1

                frame_count += 1

                if saved_count == max_frames:
                    break

            cap.release()


if __name__ == "__main__":
    extract_frames()
