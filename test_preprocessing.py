from preprocessing import preprocess_image

image = preprocess_image("test_images/test_face.jpg")

if image is not None:
    print("Image shape:", image.shape)
    print("Preprocessing successful!")