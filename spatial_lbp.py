import cv2
import numpy as np
from skimage.feature import local_binary_pattern

RADIUS = 1
POINTS = 8
GRID_SIZE = 4
BINS = POINTS + 2


def extract_spatial_lbp(image_path):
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

    features = []

    cell_size = 128 // GRID_SIZE

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):

            cell = lbp[
                row * cell_size:(row + 1) * cell_size,
                col * cell_size:(col + 1) * cell_size
            ]

            histogram, _ = np.histogram(
                cell.ravel(),
                bins=np.arange(0, BINS + 1),
                range=(0, BINS)
            )

            histogram = histogram.astype("float32")
            histogram /= histogram.sum() + 1e-7

            features.extend(histogram)

    return np.array(features, dtype="float32")