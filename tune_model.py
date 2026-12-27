from pathlib import Path
import numpy as np

from spatial_lbp import extract_spatial_lbp
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score

BASE = Path("dataset")


def load_data(split):
    X, y = [], []

    for category, label in [("real", 0), ("spoof", 1)]:
        folder = BASE / split / category

        for path in folder.glob("*.jpg"):
            feature = extract_spatial_lbp(path)

            if feature is not None:
                X.append(feature)
                y.append(label)

    return np.array(X), np.array(y)


print("Loading training data...")
X_train, y_train = load_data("train")

print("Loading validation data...")
X_val, y_val = load_data("validation")

best_score = -1
best_model = None
best_settings = None

for C in [0.1, 1, 10, 100]:
    for gamma in ["scale", 0.001, 0.01, 0.1]:

        print(f"\nTesting C={C}, gamma={gamma}")

        model = SVC(
            kernel="rbf",
            C=C,
            gamma=gamma,
            class_weight="balanced"
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)
        balanced = balanced_accuracy_score(y_val, predictions)

        print("Accuracy:", round(accuracy * 100, 2), "%")
        print("Balanced accuracy:", round(balanced * 100, 2), "%")

        if balanced > best_score:
            best_score = balanced
            best_model = model
            best_settings = (C, gamma)

print("\nBest settings:", best_settings)
print("Best balanced accuracy:", round(best_score * 100, 2), "%")

import joblib
joblib.dump(best_model, "models/tuned_spatial_lbp_model.pkl")

print("Tuned model saved successfully!")