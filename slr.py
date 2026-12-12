import argparse
import math
import os
import pickle
from pathlib import Path

SOURCE_DIR = Path(os.environ.get("ASL_DATASET_DIR", "data/asl"))
MODEL_PATH = Path(os.environ.get("ASL_MODEL_PATH", "asl_model_new.pkl"))
NUM_LABELS = 28


def extract_features(hand_landmarks):
    """Extract normalized landmark coordinates and fingertip distances."""
    points = hand_landmarks.landmark
    x_values = [point.x for point in points]
    y_values = [point.y for point in points]
    z_values = [point.z for point in points]

    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    z_min, z_max = min(z_values), max(z_values)
    x_range = max(x_max - x_min, 1e-6)
    y_range = max(y_max - y_min, 1e-6)
    z_range = max(z_max - z_min, 1e-6)

    features = []
    for point in points:
        features.extend(
            (
                (point.x - x_min) / x_range,
                (point.y - y_min) / y_range,
                (point.z - z_min) / z_range,
            )
        )

    wrist = points[0]
    features.extend(
        (
            _distance(points[4], points[8]),
            _distance(points[4], wrist),
            _distance(points[8], wrist),
            _distance(points[12], wrist),
            _distance(points[16], wrist),
            _distance(points[20], wrist),
        )
    )
    return features


def _distance(first, second):
    return math.sqrt(
        (first.x - second.x) ** 2
        + (first.y - second.y) ** 2
        + (first.z - second.z) ** 2
    )


def load_model(model_path=MODEL_PATH):
    """Load a previously trained sign classifier."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"ASL model not found at {path}. Train it with "
            "`python slr.py --dataset-dir <dataset> --model-path <output.pkl>`."
        )
    with path.open("rb") as model_file:
        return pickle.load(model_file)


def train_model(dataset_dir=SOURCE_DIR, model_path=MODEL_PATH):
    """Train and save the Random Forest classifier from numbered class folders."""
    import cv2
    import mediapipe as mp
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split

    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"ASL dataset directory not found: {dataset_dir}")

    data = []
    labels = []
    skipped_count = 0
    processed_count = 0

    hands = mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5
    )
    try:
        for label in range(NUM_LABELS):
            class_dir = dataset_dir / str(label)
            if not class_dir.is_dir():
                continue
            print(f"Processing class {label}: {class_dir}")
            for file_path in sorted(class_dir.iterdir()):
                if not file_path.is_file():
                    continue
                image = cv2.imread(str(file_path))
                if image is None:
                    skipped_count += 1
                    continue
                results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                if not results.multi_hand_landmarks:
                    skipped_count += 1
                    continue
                data.append(extract_features(results.multi_hand_landmarks[0]))
                labels.append(label)
                processed_count += 1
    finally:
        hands.close()

    if not data:
        raise ValueError(f"No hand landmarks were found in {dataset_dir}")
    class_counts = np.bincount(labels, minlength=NUM_LABELS)
    if np.any(class_counts[class_counts > 0] < 2):
        raise ValueError("Each represented class needs at least two valid images.")

    print(
        f"Extracted {processed_count} images; skipped {skipped_count}. "
        "Training classifier..."
    )
    represented_classes = np.count_nonzero(class_counts)
    test_fraction = max(0.2, represented_classes / len(data))
    x_train, x_test, y_train, y_test = train_test_split(
        np.asarray(data),
        np.asarray(labels),
        test_size=test_fraction,
        random_state=42,
        stratify=labels,
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    print(f"Model accuracy: {accuracy_score(y_test, model.predict(x_test)):.4f}")

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as model_file:
        pickle.dump(model, model_file)
    print(f"Saved ASL model to {model_path}")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train the GestureConnect ASL model.")
    parser.add_argument("--dataset-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    train_model(args.dataset_dir, args.model_path)


if __name__ == "__main__":
    main()
