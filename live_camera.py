import streamlit as st
import cv2
import numpy as np
import joblib

from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
from skimage.feature import local_binary_pattern

# Load model
@st.cache_resource
def load_model():
    return joblib.load("models/lbp_svm_model.pkl")

model = load_model()

RADIUS = 1
POINTS = 8
BINS = POINTS + 2


def extract_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128))

    lbp = local_binary_pattern(
        gray, POINTS, RADIUS, method="uniform"
    )

    histogram, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, BINS + 1),
        range=(0, BINS)
    )

    histogram = histogram.astype("float32")
    histogram /= histogram.sum() + 1e-7

    return histogram.reshape(1, -1)


class FaceSpoofProcessor(VideoProcessorBase):

    def __init__(self):
        self.result = "Waiting for camera..."
        self.lock = __import__("threading").Lock()

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        # Predict using the existing LBP + SVM model
        features = extract_features(image)
        prediction = model.predict(features)[0]

        if prediction == 0:
            result = "REAL FACE"
            color = (0, 180, 0)
        else:
            result = "SPOOF FACE"
            color = (0, 0, 255)

        with self.lock:
            self.result = result

        cv2.putText(
            image,
            result,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

        return frame.from_ndarray(image, format="bgr24")


st.title("📷 Live Camera Detection")

st.info(
    "Experimental LBP + SVM image-texture classification. "
    "It does not verify identity or prove liveness."
)

ctx = webrtc_streamer(
    key="face-spoof-camera",
    video_processor_factory=FaceSpoofProcessor,
    rtc_configuration=RTCConfiguration(
        {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    ),
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)

if ctx.video_processor:
    st.write("Camera prediction is running.")
    if st.button("Show latest prediction"):
        with ctx.video_processor.lock:
            st.write("Latest result:", ctx.video_processor.result)