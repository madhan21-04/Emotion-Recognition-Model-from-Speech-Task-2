# Task 2 — Emotion Recognition from Speech

## Objective (from the CodeAlpha brief)
Recognize human emotions such as happy, angry, and sad from speech audio.

## Approach (from the brief)
Use deep learning and speech signal processing. This implementation extracts MFCCs and trains a CNN.

## Key features (from the brief)
- MFCC (Mel-Frequency Cepstral Coefficients) feature extraction.
- CNN model.
- RAVDESS dataset.

## Dataset setup
Download the **RAVDESS audio-only speech** dataset and extract its actor folders into this project's `dataset/` directory. Keep the original RAVDESS filenames because the emotion label is read from the filename's third field. The script supports all eight RAVDESS emotion codes: neutral, calm, happy, sad, angry, fearful, disgust, and surprised.

Dataset page: https://zenodo.org/records/1188976

Expected example:
```text
dataset/
  Actor_01/
    03-01-01-01-01-01-01.wav
    ...
  Actor_02/
    ...
```
The exact archive may contain an extra parent directory; the recursive loader searches subfolders.

## Run
```bash
python -m venv .venv
# activate the environment
pip install -r requirements.txt
python src/train.py
```
TensorFlow and librosa can take time to install. Python 3.10/3.11 is recommended.

## Outputs
`results/emotion_cnn.keras`, `results/best_emotion_cnn.keras`, `results/metrics.json`, `results/training_history.json`, `results/confusion_matrix.png`, and `results/label_classes.npy`.

The model predicts the emotion classes found in the dataset. Speech emotion classification is affected by speaker, recording conditions, and dataset limitations.
