from pathlib import Path
import numpy as np
import joblib

from spatial_lbp import extract_spatial_lbp
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE = Path("dataset")


def load_dataset(split):
    features = []
    labels = []

    for category, label in [("real", 0), ("spoof", 1)]:
        folder = BASE / split / category

        for image_path in folder.glob("*.jpg"):
            feature = extract_spatial_lbp(image_path)

            if feature is not None:
                features.append(feature)
                labels.append(label)

        print(f"Loaded {category} images from {split}")

    return np.array(features), np.array(labels)


print("Loading training data...")
X_train, y_train = load_dataset("train")

print("\nLoading validation data...")
X_val, y_val = load_dataset("validation")

print("\nTraining Spatial LBP + SVM model...")

model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale",
    class_weight="balanced"
)

model.fit(X_train, y_train)

print("\nEvaluating validation data...")

predictions = model.predict(X_val)

accuracy = accuracy_score(y_val, predictions)

print("\nValidation Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_val,
    predictions,
    target_names=["Real", "Spoof"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))

Path("models").mkdir(exist_ok=True)

joblib.dump(
    model,
    "models/spatial_lbp_svm_model.pkl"
)

print("\nSpatial LBP model saved successfully!")