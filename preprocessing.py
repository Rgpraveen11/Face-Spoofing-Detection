import cv2

def preprocess_image(image_path):

    # Read image
    image = cv2.imread(image_path)

    if image is None:
        print("Image not found!")
        return None

    # Resize image
    image = cv2.resize(image, (128, 128))

    # Normalize image
    image = image / 255.0

    print("Image preprocessing completed!")

    return image