from face_detection import detect_faces
import cv2

image_path = "test_images/test_face.jpg"

result = detect_faces(image_path)

if result is not None:
    cv2.imshow("Face Detection Result", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()