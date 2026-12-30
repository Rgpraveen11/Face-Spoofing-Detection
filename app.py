import streamlit as st
import cv2
import numpy as np
import joblib
import threading
import os
import pandas as pd

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    RTCConfiguration
)

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="FaceGuard Detection",
    page_icon="🛡️",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: #f3f6fc;
}
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}
.hero {
    background: linear-gradient(120deg,#102a56,#2878c7);
    padding: 30px;
    border-radius: 16px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
}
.hero h1 {
    color: white !important;
    font-size: 34px;
}
.hero p {
    color: #e0ecff !important;
}
.card {
    background: white !important;
    border: 1px solid #e1e8f0;
    padding: 22px;
    border-radius: 14px;
    margin-bottom: 18px;
    color: #172b4d !important;
}
.card h3 {
    color: #17365d !important;
}
.card p {
    color: #475569 !important;
}
div.stButton > button {
    background: #1d5fa7;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: bold;
}
.stApp, .stMarkdown, .stMarkdown p,
.stMarkdown h1, .stMarkdown h2,
.stMarkdown h3, .stMarkdown h4,
label, .stCaption {
    color: #172b4d !important;
}
h1, h2, h3 {
    color: #17365d !important;
    font-weight: 700 !important;
}
section[data-testid="stSidebar"] {
    background-color: #eaf1fb !important;
}
section[data-testid="stSidebar"] * {
    color: #17365d !important;
}
[data-testid="stFileUploader"] {
    color: #17365d !important;
}
[data-testid="stMetricValue"] {
    color: #17365d !important;
    font-weight: 800 !important;
}
[data-testid="stMetricLabel"] {
    color: #334155 !important;
    font-weight: 600 !important;
}
[data-testid="stMetricDelta"] {
    color: #2563eb !important;
}
.stMarkdown li {
    color: #172b4d !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    model_path = "models/lbp_svm_model.pkl"

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return joblib.load(model_path)


try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# ---------------- PREDICTION STORAGE ----------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ---------------- LBP SETTINGS ----------------

RADIUS = 1
POINTS = 8
BINS = POINTS + 2

# ---------------- NUMPY LBP FUNCTION ----------------

def calculate_lbp(gray):
    """
    Calculate uniform LBP without importing scikit-image.
    Returns values from 0 to 9 for an 8-point uniform LBP.
    """

    gray = gray.astype(np.float32)

    height, width = gray.shape

    y, x = np.indices((height, width), dtype=np.float32)

    lbp_bits = []

    # Sample 8 circular neighbours using OpenCV interpolation
    for point in range(POINTS):

        angle = 2.0 * np.pi * point / POINTS

        map_x = (x - RADIUS * np.sin(angle)).astype(np.float32)
        map_y = (y + RADIUS * np.cos(angle)).astype(np.float32)

        neighbour = cv2.remap(
            gray,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT
        )

        bit = (neighbour >= gray).astype(np.uint8)

        lbp_bits.append(bit)

    # Count transitions in the circular binary pattern
    transitions = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    ones = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    for i in range(POINTS):
        current_bit = lbp_bits[i]
        next_bit = lbp_bits[(i + 1) % POINTS]

        transitions += (current_bit != next_bit)
        ones += current_bit

    # Uniform patterns: number of ones (0 to 8)
    # Non-uniform patterns: 9
    lbp = np.where(
        transitions <= 2,
        ones,
        POINTS + 1
    )

    return lbp.astype(np.uint8)


# ---------------- FEATURE EXTRACTION ----------------

def extract_features(image):

    if image is None:
        raise ValueError("Invalid image.")

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    gray = cv2.resize(
        gray,
        (128, 128)
    )

    lbp = calculate_lbp(gray)

    histogram, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, BINS + 1),
        range=(0, BINS)
    )

    histogram = histogram.astype("float32")

    histogram /= histogram.sum() + 1e-7

    return histogram.reshape(1, -1)


# ---------------- CAMERA PROCESSOR ----------------

class FaceSpoofProcessor(VideoProcessorBase):

    def __init__(self):
        self.result = "Waiting for camera..."
        self.lock = threading.Lock()

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        try:
            rgb_image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            features = extract_features(rgb_image)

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

        except Exception as e:
            with self.lock:
                self.result = "Prediction error"

            cv2.putText(
                image,
                "Prediction error",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        return frame.from_ndarray(
            image,
            format="bgr24"
        )


# ---------------- SIDEBAR ----------------

def go_to_page(selected_page):
    st.session_state["navigation"] = selected_page


st.sidebar.title("🛡️ FaceGuard")
st.sidebar.caption("Face Spoofing Detection System")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📤 Image Upload",
        "📷 Live Camera",
        "📊 Analysis Dashboard",
        "🔬 LBP Visualization",
        "🛠️ Admin Dashboard",
        "ℹ️ About Project"
    ],
    key="navigation"
)

st.sidebar.divider()
st.sidebar.write("Feature Extraction: LBP")
st.sidebar.write("Classifier: SVM")
st.sidebar.write("Framework: Streamlit")
# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🛡️ Face Spoofing Detection System</h1>
    <p>Experimental Image Texture Classification</p>
</div>
""", unsafe_allow_html=True)


# ---------------- HOME PAGE ----------------

if page == "🏠 Home":

    st.subheader("Welcome to FaceGuard")

    st.write(
        "This application uses Local Binary Pattern (LBP) "
        "features and a Support Vector Machine (SVM) "
        "to classify images."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="card">
            <h3>📤 Image Upload</h3>
            <p>Upload an image to detect face spoofing.</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "📤 Image Upload",
            key="home_upload_btn",
            on_click=go_to_page,
            args=("📤 Image Upload",)
        )

    with col2:

        st.markdown("""
        <div class="card">
            <h3>📷 Live Camera</h3>
            <p>Use your webcam for experimental frame classification.</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "📷 Open Live Camera",
            key="home_camera_btn",
            on_click=go_to_page,
            args=("📷 Live Camera",)
        )

# ---------------- IMAGE UPLOAD PAGE ----------------

elif page == "📤 Image Upload":

    st.subheader("📤 Image Upload Detection")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        file_bytes = np.asarray(
            bytearray(uploaded_file.read()),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if image is None:

            st.error("Unable to read this image.")

        else:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            st.image(
                image,
                caption="Uploaded Image",
                width=400
            )

            if st.button("🔍 Detect Face Spoofing"):

                try:
                    features = extract_features(image)
                    prediction = model.predict(features)[0]

                    st.subheader("Detection Result")

                    if prediction == 0:
                        result = "REAL FACE"
                        st.success("Prediction: REAL FACE")
                    else:
                        result = "SPOOF FACE"
                        st.error("Prediction: SPOOF FACE")

                    st.session_state.prediction_history.append({
                        "Result": result,
                        "Filename": uploaded_file.name
                    })

                    st.caption(
                        "Experimental classification only. "
                        "This does not prove liveness or identity."
                    )

                except Exception as e:
                    st.error(f"Prediction failed: {e}")


# ---------------- ANALYSIS DASHBOARD ----------------

elif page == "📊 Analysis Dashboard":

    st.subheader("📊 Analysis Dashboard")

    history = st.session_state.prediction_history

    total = len(history)

    real_count = sum(
        1 for item in history
        if item["Result"] == "REAL FACE"
    )

    spoof_count = sum(
        1 for item in history
        if item["Result"] == "SPOOF FACE"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Predictions", total)
    col2.metric("Real Predictions", real_count)
    col3.metric("Spoof Predictions", spoof_count)

    st.divider()

    st.subheader("Prediction Analysis")

    if total > 0:

        chart_data = pd.DataFrame({
            "Category": ["Real Face", "Spoof Face"],
            "Count": [real_count, spoof_count]
        })

        st.bar_chart(
            chart_data.set_index("Category")
        )

        st.subheader("Prediction Distribution")

        st.dataframe(
            pd.DataFrame(history),
            use_container_width=True
        )

        csv_data = pd.DataFrame(history).to_csv(index=False)

        st.download_button(
            "📥 Download Prediction History",
            data=csv_data,
            file_name="faceguard_predictions.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No predictions available yet. "
            "Upload an image to generate dashboard statistics."
        )

    if st.button("Clear Dashboard Data"):

        st.session_state.prediction_history = []
        st.rerun()


# ---------------- LIVE CAMERA PAGE ----------------

elif page == "📷 Live Camera":

    st.subheader("📷 Live Camera Detection")

    st.info(
        "Allow camera permission in your browser. "
        "The existing LBP + SVM model will classify camera frames."
    )

    ctx = webrtc_streamer(
        key="faceguard-camera",
        video_processor_factory=FaceSpoofProcessor,
        rtc_configuration=RTCConfiguration({
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]}
            ]
        }),
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    if ctx.video_processor is not None:

        with ctx.video_processor.lock:
            latest_result = ctx.video_processor.result

        st.write(
            "**Latest frame prediction:**",
            latest_result
        )


# ---------------- LBP VISUALIZATION ----------------

# ---------------- LBP VISUALIZATION ----------------

elif page == "🔬 LBP Visualization":

    st.subheader("🔬 LBP Texture Analysis")

    uploaded_file = st.file_uploader(
        "Upload an image for LBP analysis",
        type=["jpg", "jpeg", "png"],
        key="lbp_visualization"
    )

    if uploaded_file is not None:

        file_bytes = np.asarray(
            bytearray(uploaded_file.read()),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if image is None:
            st.error("Unable to read image.")

        else:

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

            gray = cv2.resize(
                gray,
                (128, 128)
            )

            lbp = calculate_lbp(gray)

            histogram, _ = np.histogram(
                lbp.ravel(),
                bins=np.arange(0, BINS + 1),
                range=(0, BINS)
            )

            normalized_histogram = (
                histogram.astype("float32") /
                (histogram.sum() + 1e-7)
            )

            st.divider()

            # IMAGE DISPLAY

            st.markdown("### 🖼️ Image Processing")

            col1, col2 = st.columns(2)

            with col1:
                st.write("Original Image")
                st.image(
                    cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                    use_container_width=True
                )

            with col2:
                st.write("Grayscale Image")
                st.image(
                    gray,
                    clamp=True,
                    use_container_width=True
                )

            st.divider()

            # LBP IMAGE

            st.markdown("### 🔬 LBP Texture Image")

            # Normalize LBP image for display
            lbp_display = cv2.normalize(
                lbp,
                None,
                0,
                255,
                cv2.NORM_MINMAX
            ).astype(np.uint8)

            st.image(
                lbp_display,
                caption="Enhanced LBP Texture Image",
                clamp=True,
                use_container_width=True
            )

            st.caption(
                "Each pixel represents a local texture pattern."
            )

            st.divider()

            # HISTOGRAM

            st.markdown("### 📊 LBP Histogram")

            histogram_df = pd.DataFrame({
                "LBP Pattern": [
                    f"Pattern {i}" for i in range(BINS)
                ],
                "Pixel Count": histogram
            })

            st.bar_chart(
                histogram_df.set_index("LBP Pattern")
            )

            st.dataframe(
                histogram_df,
                use_container_width=True
            )

            st.divider()

            # FEATURE VALUES

            st.markdown("### 📈 Extracted LBP Features")

            feature_df = pd.DataFrame({
                "Feature": [
                    f"LBP Feature {i}" for i in range(BINS)
                ],
                "Normalized Value": normalized_histogram
            })

            st.dataframe(
                feature_df,
                use_container_width=True
            )

            # SUMMARY

            st.markdown("### 📋 Texture Analysis Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Image Width",
                image.shape[1]
            )

            col2.metric(
                "Image Height",
                image.shape[0]
            )

            col3.metric(
                "LBP Features",
                BINS
            )

            st.success(
                "LBP texture analysis completed successfully!"
            )

# ---------------- ADMIN DASHBOARD ----------------

elif page == "🛠️ Admin Dashboard":

    st.subheader("🛠️ Admin Dashboard")

    st.write("Project monitoring and dataset information.")

    st.markdown("### 🤖 Model Information")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Model Status",
            "Loaded" if model is not None else "Not Loaded"
        )

    with col2:
        st.metric("Algorithm", "LBP + SVM")

    st.divider()

    st.markdown("### 📁 Dataset Statistics")

    dataset_paths = {
        "Training Real": "dataset/train/real",
        "Training Spoof": "dataset/train/spoof",
        "Validation Real": "dataset/validation/real",
        "Validation Spoof": "dataset/validation/spoof",
        "Testing Real": "dataset/test/real",
        "Testing Spoof": "dataset/test/spoof"
    }

    def count_images(folder):

        if not os.path.isdir(folder):
            return 0

        return sum(
            1 for file in os.listdir(folder)
            if file.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp")
            )
        )

    dataset_data = {
        name: count_images(path)
        for name, path in dataset_paths.items()
    }

    total_images = sum(dataset_data.values())

    st.metric("Total Dataset Images", total_images)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Training Images",
            dataset_data["Training Real"] +
            dataset_data["Training Spoof"]
        )

    with col2:
        st.metric(
            "Validation Images",
            dataset_data["Validation Real"] +
            dataset_data["Validation Spoof"]
        )

    with col3:
        st.metric(
            "Testing Images",
            dataset_data["Testing Real"] +
            dataset_data["Testing Spoof"]
        )

    st.dataframe(
        {
            "Dataset Category": list(dataset_data.keys()),
            "Image Count": list(dataset_data.values())
        },
        use_container_width=True
    )

    st.divider()

    st.markdown("### 📌 Project Information")

    st.write("**Project:** Face Spoofing Detection")
    st.write("**Feature Extraction:** Local Binary Pattern (LBP)")
    st.write("**Classifier:** Support Vector Machine (SVM)")
    st.write("**Interface:** Streamlit")
    st.write("**Camera Support:** Live camera interface")

    st.info(
        "This is an experimental academic prototype, "
        "not a production security system."
    )


# ---------------- ABOUT PAGE ----------------

elif page == "ℹ️ About Project":

    st.subheader("About the Project")

    st.write(
        "Deep Learning-Based Intelligent System for Robust "
        "Face Spoofing Detection Using Texture Feature Measurement"
    )

    st.markdown("""
    **Current implementation**

    - Local Binary Pattern (LBP)
    - Support Vector Machine (SVM)
    - OpenCV image processing
    - Streamlit interface
    - Webcam frame classification

    **Limitations**

    - The current classifier is a machine-learning model.
    - It classifies image texture, not verified liveness.
    - Camera frames are currently classified as whole images.
    - It is an academic prototype, not a security system.
    """)

    st.divider()

    st.caption(
        "FaceGuard | Academic Project | Experimental Prototype"
    )