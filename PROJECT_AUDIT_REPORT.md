# Project Audit Report

## Scope
Repository: `d:\Tiểu Luận_DL`

This audit covers the video action recognition pipeline, the training/inference scripts, checkpointing, reproducibility, and Git readiness.

## Architecture Summary
The project is a script-based deep learning workflow with four main steps:

- `Program/extract_frames.py` extracts up to 15 frames per source video into the `frames/` folder.
- `Program/load_data.py` reads extracted frame sequences and converts them into tensors for training.
- `Program/train_model.py` builds a MobileNet + TimeDistributed + LSTM classifier and trains it.
- `Program/predict_video_test.py` loads a saved model and runs inference on a single video.

## Issues Found
1. Model persistence was incomplete.
- The original training script only saved a single final model at the end of training.
- There was no robust best/latest checkpoint system.
- There was no saved training history, labels snapshot, config snapshot, or resume state.

2. Training reproducibility was weak.
- Hyperparameters were hardcoded in the training script.
- No centralized config file existed.
- Global seed handling was missing.

3. Logging was minimal.
- Training metrics were only shown through Keras defaults.
- There was no durable log file for epoch-by-epoch status or checkpoint events.

4. Data pipeline reliability was fragile.
- The data loader assumed every frame file existed.
- The loader emitted noisy OpenCV warnings when frames were missing or unreadable.
- The workspace `frames/` tree appears incomplete or stale in the current checkout.

5. Inference path selection was brittle.
- The prediction script depended on a single root model file.
- There was no fallback order for latest/best/final artifacts.

6. Git was not initialized.
- No `.git` metadata existed in the workspace.
- No remote was configured.

7. Runtime environment risk.
- The current Python environment is 3.14.
- TensorFlow is not available for that interpreter in this workspace, so full train/inference execution could not be completed here.

## Fixes Applied
1. Added config-driven training.
- Created `configs/train.yaml`.
- Moved paths, classes, image size, frame count, optimizer settings, and training settings into config.

2. Added shared pipeline utilities.
- Created `Program/pipeline_utils.py` for config loading, path handling, JSON persistence, seed control, and checkpoint helpers.

3. Implemented robust checkpointing and autosave.
- `Program/train_model.py` now saves:
  - `checkpoints/latest_model.keras`
  - `checkpoints/best_model.keras`
  - `checkpoints/training_history.json`
  - `checkpoints/training_state.json`
  - `checkpoints/config.json`
  - `checkpoints/labels.json`
- The final compatibility model is still saved as `action_model.h5`.
- Resume-from-checkpoint logic was added.
- Early stopping and learning-rate reduction were retained and integrated.

4. Improved reproducibility.
- Seed initialization now covers Python, NumPy, and TensorFlow.
- Training uses deterministic settings where possible.
- Augmentation is applied at the clip level instead of frame-by-frame.

5. Improved logging.
- Training now logs epoch summaries and checkpoint events.
- A log file is written under `checkpoints/`.
- Output paths in logs are relative/ASCII-safe to avoid Windows console encoding issues.

6. Hardened data extraction/loading.
- `Program/extract_frames.py` now uses config-driven paths.
- Stale extracted frames are cleared before regeneration.
- `Program/load_data.py` now skips missing frames cleanly and fails fast with a readable error if no training samples are available.
- OpenCV warning spam is suppressed.

7. Improved inference loading.
- `Program/predict_video_test.py` now searches for `latest_model.keras`, then `best_model.keras`, then `action_model.h5`.

8. Added repository hygiene.
- Created `.gitignore` for generated artifacts, dataset/video assets, environments, checkpoints, and cache files.
- Initialized Git in the workspace.

## Model Save Verification
Verified by code inspection and static validation:

- The checkpoint manager in `Program/train_model.py` saves the latest model at the end of every epoch.
- When validation loss improves, the best model is also saved.
- Training state, history, labels, and config are persisted alongside the weights/model.
- The code was syntax-checked successfully with `py_compile`.
- The config/augmentation pipeline was smoke-tested successfully.

Full end-to-end TensorFlow training could not be executed in this environment because the active interpreter is Python 3.14 and TensorFlow is unavailable here.

## Files Modified
- `.gitignore`
- `configs/train.yaml`
- `Program/pipeline_utils.py`
- `Program/extract_frames.py`
- `Program/load_data.py`
- `Program/predict_video_test.py`
- `Program/train_model.py`

## Git Commits
- `2c8bafd` - `feat: complete training pipeline and checkpoint automation`

## Git Status
- Git repository initialized locally.
- No remote repository is configured in this workspace.
- Push was not performed because there is no remote to push to.

## Recommendations
1. Install Python 3.12 or 3.13 in a clean environment and reinstall TensorFlow there.
2. Regenerate `frames/` from the source videos before final training.
3. Consider Git LFS if you decide to version large model artifacts.
4. Keep `checkpoints/` ignored unless you explicitly want to store trained binaries in Git.

## Remaining Risks
- The current workspace does not have a TensorFlow-compatible runtime, so the full training loop remains unexecuted here.
- The extracted frame dataset appears incomplete in the current checkout, so training may fail until frames are regenerated.
- Remote Git synchronization still requires a configured remote URL.
