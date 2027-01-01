
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Pothole Detection System",
    page_icon="🚧",
    layout="wide"
)

# Application title
st.title("🚧 Pothole Detection System")

st.write(
    "Upload a road image to detect potholes "
    "using YOLOv8 Object Detection."
)

st.divider()

# Correct trained model path
MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "best.pt"
)

# Load trained model
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


try:
    model = load_model()
    st.success("YOLOv8 model loaded successfully!")

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# Sidebar settings
st.sidebar.header("Detection Settings")

confidence_threshold = st.sidebar.slider(
    "Detection Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

# Upload road image
uploaded_file = st.file_uploader(
    "Upload Road Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Road Image")

    st.image(
        image,
        use_container_width=True
    )

    # Detect potholes
    if st.button(
        "🔍 Detect Potholes",
        type="primary",
        use_container_width=True
    ):

        with st.spinner("Detecting potholes..."):

            image_array = np.array(image)

            results = model.predict(
                source=image_array,
                conf=confidence_threshold,
                verbose=False
            )

            result = results[0]
            boxes = result.boxes

            pothole_count = len(boxes) if boxes is not None else 0

            annotated_image = result.plot()
            annotated_image = annotated_image[:, :, ::-1]

        st.divider()

        st.subheader("Detection Results")

        st.image(
            annotated_image,
            caption="Potholes Detected with Bounding Boxes",
            use_container_width=True
        )

        # Detection summary
        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Total Potholes Detected",
                pothole_count
            )

        with col2:
            st.metric(
                "Confidence Threshold",
                f"{confidence_threshold * 100:.0f}%"
            )

        st.divider()

        # Individual detection details
        st.subheader("Individual Pothole Details")

        if pothole_count > 0:

            st.error(
                f"⚠️ {pothole_count} pothole(s) detected!"
            )

            for index, box in enumerate(boxes):

                confidence = float(box.conf[0]) * 100

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                with st.expander(
                    f"Pothole {index + 1} - "
                    f"{confidence:.2f}% confidence"
                ):

                    st.write(
                        f"**Detection Confidence:** "
                        f"{confidence:.2f}%"
                    )

                    st.write(
                        f"**Bounding Box:** "
                        f"({x1:.0f}, {y1:.0f}, "
                        f"{x2:.0f}, {y2:.0f})"
                    )

            st.warning("Road inspection recommended.")

        else:

            st.success(
                "No potholes detected in this image."
            )

            st.info(
                "No potholes were detected above the selected "
                "confidence threshold. This does not guarantee "
                "that the road is completely free of potholes."
            )

        st.divider()

        st.info(
            "Detection completed successfully using YOLOv8."
        )

else:

    st.info(
        "Please upload a road image to start pothole detection."
    )

# Footer
st.divider()

st.caption(
    "Pothole Detection System | "
    "YOLOv8 Object Detection | "
    "Deep Learning Project"
)
