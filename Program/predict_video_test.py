from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet import preprocess_input
from tensorflow.keras.models import load_model

from pipeline_utils import first_existing_path, load_project_config, project_path


def resolve_model_path(config: dict) -> Path:
    paths_cfg = config["paths"]
    checkpoints_dir = project_path(paths_cfg["checkpoints_dir"])

    candidates = [
        checkpoints_dir / "latest_model.keras",
        checkpoints_dir / "best_model.keras",
        project_path(paths_cfg["final_model_path"]),
    ]

    model_path = first_existing_path(candidates)
    if model_path is None:
        raise FileNotFoundError(
            "No trained model found. Expected one of: "
            + ", ".join(str(candidate) for candidate in candidates)
        )

    return model_path


def main() -> None:
    config = load_project_config()
    data_cfg = config["data"]
    prediction_cfg = config["prediction"]

    img_size = int(data_cfg["img_size"])
    max_frames = int(data_cfg["max_frames"])
    class_names = list(data_cfg["classes"])

    model_path = resolve_model_path(config)
    model = load_model(str(model_path), compile=False)

    video_path = input("Nhập đường dẫn video: ").strip()
    if not video_path:
        print("Chưa nhập đường dẫn video")
        return

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames == 0:
        print("Không đọc được video")
        cap.release()
        return

    step = max(1, total_frames // max_frames)
    frames = []
    frame_count = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        if frame_count % step == 0:
            frame = cv2.resize(frame, (img_size, img_size))
            frame = preprocess_input(frame.astype(np.float32))
            frames.append(frame)

            if len(frames) == max_frames:
                break

        frame_count += 1

    cap.release()

    if not frames:
        print("Không lấy được frame nào từ video")
        return

    while len(frames) < max_frames:
        frames.append(frames[-1].copy())

    X = np.asarray(frames, dtype=np.float32)
    X = np.expand_dims(X, axis=0)
    pred = model.predict(X, verbose=0)[0]

    class_index = int(np.argmax(pred))
    confidence = float(np.max(pred))

    sorted_pred = np.sort(pred)
    margin = float(sorted_pred[-1] - sorted_pred[-2])

    threshold = float(prediction_cfg["confidence_threshold"])
    margin_threshold = float(prediction_cfg["margin_threshold"])

    print("\n========== KẾT QUẢ ==========")
    print("Model loaded from:", model_path)
    print("Dự đoán gốc:", pred)
    print("Độ tin cậy:", confidence)
    print("Margin:", margin)

    if confidence < threshold:
        print("VIDEO KHÔNG THUỘC DATASET (không đủ độ tin cậy)")
    elif margin < margin_threshold:
        print("KHÔNG CHẮC CHẮN (2 lớp bị nhầm lẫn)")
    else:
        print("Dự đoán:", class_names[class_index])
        print(f"Độ tin cậy: {confidence * 100:.2f}%")


if __name__ == "__main__":
    main()