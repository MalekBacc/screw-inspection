
import streamlit as st
import torch
from PIL import Image
from pathlib import Path

from models import load_model
from inference import predict_image

# --------------------------------------------------
# Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Screw Inspection System",
    page_icon="🔩",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_OPTIONS = [
    "ResNet18",
    "EfficientNet-B0",
    "MobileNetV3-Small"
]

# --------------------------------------------------
# Load models and cache them
# --------------------------------------------------

@st.cache_resource
def get_model(model_name):
    return load_model(model_name, str(BASE_DIR))


# --------------------------------------------------
# Interface
# --------------------------------------------------

st.title("🔩 Screw Inspection System")

st.markdown(
    "### AI-powered industrial quality inspection"
)

st.write(
    "Upload an image of a screw or capture one using your camera. "
    "Choose a trained deep learning model to inspect it."
)

st.divider()

# Model selection
st.subheader("1. Select an AI model")

selected_model = st.selectbox(
    "Choose the model:",
    MODEL_OPTIONS,
    index=1
)

st.caption(
    "All three models perform binary classification: "
    "Normal or Defective."
)

st.divider()

# Image source
st.subheader("2. Provide a screw image")

image_source = st.radio(
    "Choose image source:",
    ["Upload an image", "Take a picture"],
    horizontal=True
)

image = None

if image_source == "Upload an image":
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

else:
    camera_file = st.camera_input(
        "Take a picture of the screw"
    )

    if camera_file is not None:
        image = Image.open(camera_file).convert("RGB")

# --------------------------------------------------
# Display and predict
# --------------------------------------------------

if image is not None:

    st.divider()
    st.subheader("3. Image inspection")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Input screw image",
            use_container_width=True
        )

    with col2:
        st.write(f"**Selected model:** {selected_model}")

        if st.button(
            "Run inspection",
            type="primary",
            use_container_width=True
        ):

            try:
                with st.spinner("Analyzing screw..."):

                    model = get_model(selected_model)
                    result = predict_image(model, image)

                st.session_state["inspection_result"] = {
                    "model": selected_model,
                    "result": result
                }

            except Exception as error:
                st.error(f"Inspection failed: {error}")

    # Show the result after inference
    saved_result = st.session_state.get(
        "inspection_result"
    )

    if saved_result is not None:

        if saved_result["model"] == selected_model:

            result = saved_result["result"]

            st.divider()
            st.subheader("4. Inspection result")

            if result["prediction"] == "Normal":
                st.success("NORMAL SCREW")
            else:
                st.error("DEFECTIVE SCREW")

            st.metric(
                "Model confidence",
                f'{result["confidence"] * 100:.2f}%'
            )

            st.write("**Class scores**")

            for class_name, score in result["probabilities"].items():
                st.write(
                    f"{class_name}: {score * 100:.2f}%"
                )
                st.progress(score)

            st.caption(
                "Confidence scores are softmax outputs, "
                "not calibrated probabilities. "
                "Results depend on image quality and "
                "similarity to the training dataset."
            )

else:
    st.info("Please upload an image or take a picture to begin.")

st.divider()

st.caption(
    "Computer Vision Project | Deep Learning-based Screw Inspection"
)
