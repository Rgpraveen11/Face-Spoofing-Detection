from pathlib import Path
import cv2
import numpy as np
import joblib

from skimage.feature import local_binary_pattern
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

model = joblib.load("models/lbp_svm_model.pkl")

RADIUS = 1
POINTS = 8
BINS = POINTS + 2


def extract_lbp(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    image = cv2.resize(image, (128, 128))

    lbp = local_binary_pattern(
        image, POINTS, RADIUS, method="uniform"
    )

    histogram, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, BINS + 1),
        range=(0, BINS)
    )

    histogram = histogram.astype("float32")
    histogram /= histogram.sum() + 1e-7

    return histogram


X_test = []
y_test = []

for category, label in [("real", 0), ("spoof", 1)]:
    folder = Path("dataset") / "test" / category

    for image_path in folder.glob("*.jpg"):
        feature = extract_lbp(image_path)

        if feature is not None:
            X_test.append(feature)
            y_test.append(label)

X_test = np.array(X_test)
y_test = np.array(y_test)

predictions = model.predict(X_test)

print("Test Accuracy:", round(
    accuracy_score(y_test, predictions) * 100, 2
), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Real", "Spoof"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))