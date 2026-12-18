"""
PlantGuard AI — Optional Streamlit Community Cloud Entry Point
Run with: streamlit run streamlit_app.py
"""

import json
from pathlib import Path

import streamlit as st

from predict import EVAL_PATH, ImageValidationError, LeafClassifier

st.set_page_config(page_title="PlantGuard AI — Leaf Classification", layout="wide")


@st.cache_resource
def load_classifier() -> LeafClassifier:
    return LeafClassifier()


st.title("PlantGuard AI — Plant Leaf Classification System")
st.write(
    "Upload a leaf image (JPG, JPEG, or PNG) to run MobileNetV2 classification across 6 PlantVillage categories."
)

classifier = load_classifier()

uploaded_file = st.file_uploader("Upload Leaf Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    col1, col2 = st.columns(2)
    image_bytes = uploaded_file.read()
    with col1:
        st.image(image_bytes, caption=uploaded_file.name, use_container_width=True)

    with col2:
        if st.button("Analyze Leaf", type="primary"):
            try:
                with st.spinner("Running MobileNetV2 inference..."):
                    result = classifier.predict_bytes(image_bytes)
                st.subheader(f"{result['plant_name']} — {result['disease_name']}")
                st.metric("Model Confidence", f"{result['confidence_percent']:.2f}%")
                st.write(f"**Status:** {result['status']} | **Pathogen:** {result['pathogen']}")
                if result["warnings"]:
                    for warning in result["warnings"]:
                        st.warning(warning)
                st.write("**Overview:**", result["description"])
                st.write("**Recommended Treatment:**")
                for item in result["treatment"]:
                    st.write(f"- {item}")
                st.write("**Prevention Tips:**")
                for tip in result["prevention"]:
                    st.write(f"- {tip}")
                st.info(result["disclaimer"])
            except ImageValidationError as exc:
                st.error(str(exc))

if EVAL_PATH.exists():
    ev = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    with st.expander("Model Evaluation Summary"):
        st.write(f"Architecture: {ev['model_architecture']}")
        st.write(f"Validation Accuracy: {ev['val_accuracy'] * 100:.2f}% ({ev['val_samples']} samples)")
        st.write(f"Validation Loss: {ev['val_loss']:.4f}")
