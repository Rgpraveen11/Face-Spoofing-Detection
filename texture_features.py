import cv2
import numpy as np
from skimage.feature import local_binary_pattern

def extract_texture_features(face_image):

    # Convert image to grayscale
    gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)

    # LBP settings
    radius = 1
    points = 8 * radius

    # Extract LBP features
    lbp = local_binary_pattern(
        gray,
        points,
        radius,
        method="uniform"
    )

    # Calculate histogram
    bins = points + 2

    histogram, _ = np.histogram(
        lbp.ravel(),
        bins=bins,
        range=(0, bins),
        density=True
    )

    return histogram, lbp


if __name__ == "__main__":
    image = cv2.imread("test_images/test_face.jpg")

    if image is not None:
        histogram, lbp_image = extract_texture_features(image)

        print("Texture features extracted successfully!")
        print("Feature vector shape:", histogram.shape)

        cv2.imshow("LBP Texture", np.uint8(
            255 * lbp_image / (lbp_image.max() + 1e-7)
        ))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Image not found!")