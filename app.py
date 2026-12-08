import streamlit as st
from PIL import Image

from model.model_loader import load_model
from model.predictor import predict_image


# Page configuration
st.set_page_config(
    page_title="Solar Panel Fault Detector",
    page_icon="☀️",
    layout="wide"
)


# Load model once and reuse it
@st.cache_resource
def get_model():
    return load_model()


# Application heading
st.title("Solar Panel Fault Detector")

st.write(
    "An AI-powered demonstration for identifying potential "
    "faults in solar panel thermal images."
)

st.divider()


# Load trained model
try:
    model, device = get_model()
except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()


# Image upload
st.subheader("Upload Thermal Image")

uploaded_file = st.file_uploader(
    "Choose a thermal image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded Thermal Image",
            use_container_width=True
        )

    with col2:

        st.write("Image Details")
        st.write(f"Image dimensions: {image.size}")
        st.write(f"Image format: {image.format}")

        if st.button("Analyse Image", type="primary"):

            with st.spinner("Analysing image..."):

                try:
                    results = predict_image(
                        image,
                        model,
                        device
                    )

                    st.session_state["results"] = results

                except Exception as error:
                    st.error(f"Prediction failed: {error}")


# Display prediction results
if "results" in st.session_state:

    results = st.session_state["results"]

    st.divider()
    st.subheader("Analysis Results")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:
        st.metric(
            "Predicted Fault",
            results["predicted_class"]
        )

    with result_col2:
        st.metric(
            "Model Confidence",
            f"{results['confidence'] * 100:.2f}%"
        )

    with result_col3:
        st.metric(
            "Defect Probability",
            f"{results['defect_probability'] * 100:.2f}%"
        )

    if results["defect_detected"]:
        st.warning("Equipment Defect")
    else:
        st.success("No Equipment Defect Detected")

    st.subheader("Class Prediction Scores")

    st.bar_chart(
        {
            "Model Score": {
                name: round(score * 100, 2)
                for name, score
                in results["class_probabilities"].items()
            }
        }
    )

    st.caption(
        "Model confidence represents a softmax prediction score, "
        "not a calibrated probability of correctness."
    )

    st.info(
        "This application is an experimental demonstration. "
        "Its predictions are not a substitute for professional "
        "solar panel inspection."
    )


st.divider()

st.caption(
    "Solar Panel Fault Detector | AI Computer Vision Portfolio Project"
)
