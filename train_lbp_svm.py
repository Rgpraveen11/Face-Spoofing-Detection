from pathlib import Path
import cv2
import numpy as np
import joblib

from skimage.feature import local_binary_pattern
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Dataset folders
BASE = Path("dataset")

# LBP settings
RADIUS = 1
POINTS = 8
BINS = POINTS + 2


def extract_lbp(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    image = cv2.resize(image, (128, 128))

    lbp = local_binary_pattern(
        image,
        POINTS,
        RADIUS,
        method="uniform"
    )

    histogram, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, BINS + 1),
        range=(0, BINS)
    )

    histogram = histogram.astype("float32")
    histogram /= (histogram.sum() + 1e-7)

    return histogram


def load_dataset(split):
    features = []
    labels = []

    for category, label in [("real", 0), ("spoof", 1)]:
        folder = BASE / split / category

        for image_path in folder.glob("*.jpg"):
            feature = extract_lbp(image_path)

            if feature is not None:
                features.append(feature)
                labels.append(label)

        print(f"Loaded {category} images from {split}")

    return np.array(features), np.array(labels)


print("Loading training images...")
X_train, y_train = load_dataset("train")

print("\nLoading validation images...")
X_val, y_val = load_dataset("validation")

print("\nTraining SVM model...")

model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale",
    class_weight="balanced"
)

model.fit(X_train, y_train)

print("\nEvaluating validation dataset...")

predictions = model.predict(X_val)

accuracy = accuracy_score(y_val, predictions)

print("\nValidation Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_val,
        predictions,
        target_names=["Real", "Spoof"]
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))

# Save model
Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/lbp_svm_model.pkl")

print("\nModel saved successfully!")