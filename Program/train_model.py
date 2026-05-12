from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, Input, LSTM, TimeDistributed
from tensorflow.keras.models import Model, load_model

from load_data import augment_sequences, load_data
from pipeline_utils import (
    ensure_directory,
    first_existing_path,
    load_json,
    load_project_config,
    project_path,
    save_json,
    set_global_seed,
    to_serializable_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


class CheckpointManager(tf.keras.callbacks.Callback):
    def __init__(
        self,
        *,
        config: dict,
        class_names: list[str],
        checkpoint_dir: Path,
        logger: logging.Logger,
        history_path: Path,
        state_path: Path,
        config_path: Path,
        labels_path: Path,
        total_epochs: int,
        initial_history: dict | None = None,
        initial_state: dict | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.class_names = class_names
        self.checkpoint_dir = checkpoint_dir
        self.logger = logger
        self.history_path = history_path
        self.state_path = state_path
        self.config_path = config_path
        self.labels_path = labels_path
        self.total_epochs = total_epochs
        self.latest_model_path = checkpoint_dir / "latest_model.keras"
        self.best_model_path = checkpoint_dir / "best_model.keras"

        self.history_payload = initial_history or {"history": {"epoch": []}}
        if not isinstance(self.history_payload.get("history"), dict):
            self.history_payload["history"] = {"epoch": []}

        self.history = self.history_payload["history"]
        self.best_val_loss = math.inf
        self.best_epoch = None

        if initial_state:
            best_val_loss = initial_state.get("best_val_loss")
            if best_val_loss is not None:
                try:
                    self.best_val_loss = float(best_val_loss)
                except (TypeError, ValueError):
                    self.best_val_loss = math.inf

            best_epoch = initial_state.get("best_epoch")
            if best_epoch is not None:
                try:
                    self.best_epoch = int(best_epoch)
                except (TypeError, ValueError):
                    self.best_epoch = None

    def on_train_begin(self, logs=None):
        save_json(self.config_path, to_serializable_config(self.config))
        save_json(
            self.labels_path,
            {
                "class_names": self.class_names,
                "class_to_index": {name: index for index, name in enumerate(self.class_names)},
            },
        )

    def _append_metrics(self, epoch_number: int, logs: dict) -> dict:
        sanitized_logs = {
            key: float(value)
            for key, value in logs.items()
            if value is not None
        }

        self.history.setdefault("epoch", []).append(epoch_number)
        for key, value in sanitized_logs.items():
            self.history.setdefault(key, []).append(value)

        self.history_payload["history"] = self.history
        self.history_payload["last_epoch"] = epoch_number
        self.history_payload["best_val_loss"] = None if math.isinf(self.best_val_loss) else float(self.best_val_loss)
        self.history_payload["best_epoch"] = self.best_epoch
        self.history_payload["class_names"] = self.class_names
        self.history_payload["latest_model_path"] = str(self.latest_model_path)
        self.history_payload["best_model_path"] = str(self.best_model_path)

        save_json(self.history_path, self.history_payload)

        state_payload = {
            "last_epoch": epoch_number,
            "best_val_loss": None if math.isinf(self.best_val_loss) else float(self.best_val_loss),
            "best_epoch": self.best_epoch,
            "latest_model_path": str(self.latest_model_path),
            "best_model_path": str(self.best_model_path),
        }
        save_json(self.state_path, state_payload)

        return sanitized_logs

    def _save_model(self, path: Path, label: str) -> None:
        try:
            self.model.save(path)
            self.logger.info("Saved %s -> %s", label, display_path(path))
        except Exception as exc:  # pragma: no cover - best effort persistence
            self.logger.exception("Failed to save %s at %s: %s", label, display_path(path), exc)

    def on_epoch_end(self, epoch, logs=None):
        epoch_number = epoch + 1
        sanitized_logs = self._append_metrics(epoch_number, logs or {})

        self._save_model(self.latest_model_path, "latest checkpoint")

        val_loss = sanitized_logs.get("val_loss")
        if val_loss is not None and val_loss <= self.best_val_loss:
            self.best_val_loss = val_loss
            self.best_epoch = epoch_number
            self._save_model(self.best_model_path, "best model")

        epoch_message = [f"Epoch {epoch_number}/{self.total_epochs}"]
        for metric_name in ("loss", "accuracy", "val_loss", "val_accuracy"):
            value = sanitized_logs.get(metric_name)
            if value is not None:
                epoch_message.append(f"{metric_name}={value:.4f}")

        self.logger.info(" | ".join(epoch_message))


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("action_training")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger


def build_model(config: dict, num_classes: int, logger: logging.Logger) -> Model:
    model_cfg = config["model"]
    data_cfg = config["data"]

    img_size = int(data_cfg["img_size"])
    max_frames = int(data_cfg["max_frames"])
    trainable_layers = int(model_cfg["trainable_backbone_layers"])

    cnn = MobileNet(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(img_size, img_size, 3),
    )
    cnn.trainable = True

    for layer in cnn.layers[:-trainable_layers]:
        layer.trainable = False

    for layer in cnn.layers[-trainable_layers:]:
        layer.trainable = True

    inputs = Input(shape=(max_frames, img_size, img_size, 3))
    x = TimeDistributed(cnn)(inputs)
    x = LSTM(
        int(model_cfg["lstm_units"]),
        return_sequences=False,
        dropout=float(model_cfg["dropout"]),
        recurrent_dropout=float(model_cfg["dropout"]),
    )(x)
    x = Dropout(float(model_cfg["dropout"]))(x)
    x = Dense(int(model_cfg["dense_units"]), activation="relu")(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(model_cfg["learning_rate"])),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    logger.info("Model built with %d classes, input shape %s", num_classes, inputs.shape)
    return model


def plot_history(history_payload: dict, result_path: Path, logger: logging.Logger) -> None:
    history = history_payload.get("history", history_payload)

    if not isinstance(history, dict):
        logger.warning("Training history is not a mapping. Skipping plot generation.")
        return

    epochs = history.get("epoch", list(range(1, len(history.get("loss", [])) + 1)))
    if not epochs:
        logger.warning("No history data found. Skipping plot generation.")
        return

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    if history.get("accuracy"):
        plt.plot(epochs, history.get("accuracy", []), label="Train Accuracy")
    if history.get("val_accuracy"):
        plt.plot(epochs, history.get("val_accuracy", []), label="Val Accuracy")
    plt.title("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    if history.get("loss"):
        plt.plot(epochs, history.get("loss", []), label="Train Loss")
    if history.get("val_loss"):
        plt.plot(epochs, history.get("val_loss", []), label="Val Loss")
    plt.title("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(result_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved training plot -> %s", result_path)


def load_checkpoint_model(candidate_paths: list[Path], logger: logging.Logger):
    for candidate in candidate_paths:
        if not candidate.exists():
            continue

        try:
            logger.info("Trying checkpoint: %s", candidate)
            return load_model(str(candidate), compile=True), candidate
        except Exception as exc:
            logger.warning("Failed to load checkpoint %s: %s", candidate, exc)

    return None, None


def main() -> None:
    config = load_project_config()
    seed = int(config["seed"])
    set_global_seed(seed)

    paths_cfg = config["paths"]
    data_cfg = config["data"]
    training_cfg = config["training"]

    project_checkpoints_dir = ensure_directory(project_path(paths_cfg["checkpoints_dir"]))
    result_path = project_path(paths_cfg["training_results_path"])
    log_path = project_path(paths_cfg["training_log_path"])
    config_path = project_checkpoints_dir / "config.json"
    labels_path = project_checkpoints_dir / "labels.json"
    history_path = project_checkpoints_dir / "training_history.json"
    state_path = project_checkpoints_dir / "training_state.json"
    final_model_path = project_path(paths_cfg["final_model_path"])

    logger = setup_logger(log_path)
    logger.info("Workspace ready")
    logger.info("Checkpoint directory: %s", display_path(project_checkpoints_dir))
    logger.info("Final model path: %s", display_path(final_model_path))

    X, y = load_data(config)
    X, y = shuffle(X, y, random_state=int(data_cfg["shuffle_seed"]))

    class_names = list(data_cfg["classes"])
    num_classes = len(class_names)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=float(data_cfg["validation_split"]),
        random_state=seed,
        stratify=y,
    )

    y_train = tf.keras.utils.to_categorical(y_train, num_classes=num_classes)
    y_val = tf.keras.utils.to_categorical(y_val, num_classes=num_classes)

    flip_probability = float(data_cfg.get("augment_flip_probability", 0.0))
    if flip_probability > 0:
        X_train = augment_sequences(
            X_train,
            seed=seed,
            flip_probability=flip_probability,
        )
        logger.info("Applied deterministic flip augmentation to training set (p=%.2f)", flip_probability)

    resume_enabled = bool(training_cfg.get("resume", True))
    candidate_paths = [
        project_checkpoints_dir / "latest_model.keras",
        project_checkpoints_dir / "best_model.keras",
        final_model_path,
    ]

    existing_history = load_json(history_path, default=None) if resume_enabled else None
    existing_state = load_json(state_path, default=None) if resume_enabled else None

    model = None
    checkpoint_source = None
    if resume_enabled:
        model, checkpoint_source = load_checkpoint_model(candidate_paths, logger)

    if model is None:
        model = build_model(config, num_classes, logger)
        initial_epoch = 0
        existing_history = {"history": {"epoch": []}}
        existing_state = None
    else:
        initial_epoch = 0
        if isinstance(existing_state, dict):
            try:
                initial_epoch = int(existing_state.get("last_epoch", 0))
            except (TypeError, ValueError):
                initial_epoch = 0
        logger.info("Resuming from checkpoint: %s (initial_epoch=%s)", display_path(checkpoint_source), initial_epoch)

    model.summary(print_fn=logger.info)

    epochs = int(training_cfg["epochs"])
    batch_size = int(training_cfg["batch_size"])

    checkpoint_manager = CheckpointManager(
        config=config,
        class_names=class_names,
        checkpoint_dir=project_checkpoints_dir,
        logger=logger,
        history_path=history_path,
        state_path=state_path,
        config_path=config_path,
        labels_path=labels_path,
        total_epochs=epochs,
        initial_history=existing_history,
        initial_state=existing_state,
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=int(training_cfg["early_stopping_patience"]),
        restore_best_weights=True,
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=float(training_cfg["reduce_lr_factor"]),
        patience=int(training_cfg["reduce_lr_patience"]),
        min_lr=1e-6,
        verbose=1,
    )

    if initial_epoch >= epochs:
        logger.info("Checkpoint already reached target epochs (%s). Skipping training run.", epochs)
        history_payload = load_json(history_path, default={"history": {}}) or {"history": {}}
    else:
        history = model.fit(
            X_train,
            y_train,
            epochs=epochs,
            initial_epoch=initial_epoch,
            batch_size=batch_size,
            validation_data=(X_val, y_val),
            callbacks=[checkpoint_manager, early_stop, reduce_lr],
            verbose=0,
        )

        history_payload = load_json(history_path, default={"history": {}}) or {"history": {}}
        if not isinstance(history_payload.get("history"), dict) or not history_payload["history"]:
            runtime_history = history.history
            history_payload["history"] = {
                "epoch": list(range(initial_epoch + 1, initial_epoch + len(runtime_history.get("loss", [])) + 1)),
            }
            for key, values in runtime_history.items():
                if key == "epoch":
                    continue
                history_payload["history"][key] = [float(item) for item in values]

        save_json(history_path, history_payload)

    evaluation_loss, evaluation_accuracy = model.evaluate(X_val, y_val, verbose=0)
    evaluation_payload = {
        "loss": float(evaluation_loss),
        "accuracy": float(evaluation_accuracy),
    }
    logger.info("Validation evaluation -> loss: %.4f | accuracy: %.4f", evaluation_payload["loss"], evaluation_payload["accuracy"])

    history_payload = load_json(history_path, default={"history": {}}) or {"history": {}}
    history_payload["evaluation"] = evaluation_payload
    save_json(history_path, history_payload)

    model.save(final_model_path)
    logger.info("Saved final compatibility model -> %s", final_model_path)

    plot_history(history_payload, result_path, logger)


if __name__ == "__main__":
    main()