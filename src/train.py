from pathlib import Path
import json
import numpy as np
import librosa
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import layers, models

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SAMPLE_RATE = 22050
DURATION = 3.0
N_MFCC = 40
MAX_FRAMES = 130
RAVDESS_EMOTIONS = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"
}

def emotion_from_filename(path):
    # RAVDESS filename: modality-vocal_channel-emotion-intensity-statement-repetition-actor
    parts = path.stem.split("-")
    if len(parts) != 7 or parts[2] not in RAVDESS_EMOTIONS:
        return None
    return RAVDESS_EMOTIONS[parts[2]]

def extract_mfcc(path):
    audio, sr = librosa.load(path, sr=SAMPLE_RATE, duration=DURATION)
    target_len = int(SAMPLE_RATE * DURATION)
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    if mfcc.shape[1] < MAX_FRAMES:
        mfcc = np.pad(mfcc, ((0, 0), (0, MAX_FRAMES - mfcc.shape[1])))
    else:
        mfcc = mfcc[:, :MAX_FRAMES]
    return mfcc.astype("float32")

def main():
    files = list(DATA.rglob("*.wav")) + list(DATA.rglob("*.WAV"))
    if not files:
        raise SystemExit(
            "No WAV files found. Download/extract the RAVDESS speech audio dataset "
            "so actor folders containing .wav files are inside Task_2.../dataset/."
        )
    features, labels = [], []
    for i, path in enumerate(files, 1):
        label = emotion_from_filename(path)
        if label is None:
            continue
        try:
            features.append(extract_mfcc(path))
            labels.append(label)
        except Exception as exc:
            print(f"Skipping {path.name}: {exc}")
        if i % 100 == 0:
            print(f"Processed {i}/{len(files)} audio files")
    if len(features) < 20:
        raise SystemExit("Too few valid RAVDESS files were found. Check the dataset folder and filenames.")
    X = np.expand_dims(np.array(features), axis=-1)
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = models.Sequential([
        layers.Input(shape=X_train.shape[1:]),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.35),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(len(encoder.classes_), activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(OUT / "best_emotion_cnn.keras", save_best_only=True)
    ]
    history = model.fit(
        X_train, y_train, validation_split=0.20, epochs=50, batch_size=32,
        callbacks=callbacks, verbose=1
    )
    pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, pred, average="weighted", zero_division=0
    )
    report = classification_report(y_test, pred, target_names=encoder.classes_, zero_division=0)
    cm = confusion_matrix(y_test, pred)
    np.save(OUT / "label_classes.npy", encoder.classes_)
    model.save(OUT / "emotion_cnn.keras")
    plt.figure(figsize=(8, 6))
    plt.imshow(cm)
    plt.xticks(range(len(encoder.classes_)), encoder.classes_, rotation=45)
    plt.yticks(range(len(encoder.classes_)), encoder.classes_)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("RAVDESS Emotion Recognition — Confusion Matrix")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png")
    plt.close()
    pd_history = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    (OUT / "training_history.json").write_text(json.dumps(pd_history, indent=2))
    metrics = {
        "dataset": "RAVDESS speech audio",
        "feature": f"{N_MFCC} MFCC coefficients, padded/truncated to {MAX_FRAMES} frames",
        "classes": encoder.classes_.tolist(),
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1_score": float(f1),
        "classification_report": report,
        "test_samples": int(len(y_test))
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(report)
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))
    print(f"Saved outputs to: {OUT}")

if __name__ == "__main__":
    main()
