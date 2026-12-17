"""
app.py
------
STEP 8 - Streamlit web application for the TB Detection system.

Flow:
    Upload Chest X-ray -> Display Original Image -> Predict ->
    Display Prediction + Confidence + Grad-CAM Heatmap + Medical Report ->
    Download Report

Run:
    streamlit run streamlit_app/app.py
"""

import os
import sys
import uuid
import tempfile

import streamlit as st
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.inference import predict_image
from report_generator.report_generator import generate_report

st.set_page_config(page_title="TB Detection - Explainable AI", layout="wide")

st.title("🫁 Explainable AI-Based Tuberculosis Detection")
st.caption(
    "Foundation-model (BiomedCLIP) powered chest X-ray screening tool with "
    "Grad-CAM explainability. **For research / screening purposes only — "
    "not a substitute for professional medical diagnosis.**"
)

with st.sidebar:
    st.header("About")
    st.write(
        "This application fine-tunes **BiomedCLIP**, a biomedical vision-"
        "language foundation model, for binary classification of chest "
        "X-rays into **Normal** or **Tuberculosis**, and explains each "
        "prediction with a **Grad-CAM** heatmap."
    )
    st.markdown("---")
    patient_id_input = st.text_input("Patient ID (optional)", value="")

uploaded_file = st.file_uploader(
    "Upload a chest X-ray image (PNG/JPG)", type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    col1, col2 = st.columns(2)

    # ---- Save upload to a temp file (models/gradcam expect a filepath) ----
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    original_image = Image.open(tmp_path).convert("RGB")
    with col1:
        st.subheader("Original X-ray")
        st.image(original_image, use_container_width=True)

    if st.button("🔍 Predict", type="primary"):
        with st.spinner("Running BiomedCLIP inference + Grad-CAM..."):
            result = predict_image(tmp_path)

        prediction = result["prediction"]
        confidence = result["confidence"]
        overlay = result["overlay"]
        cam = result["cam"]

        with col2:
            st.subheader("Grad-CAM Heatmap")
            st.image(overlay, use_container_width=True)

        st.markdown("---")
        m1, m2 = st.columns(2)
        m1.metric("Prediction", prediction)
        m2.metric("Confidence", f"{confidence * 100:.2f}%")

        if prediction == "Tuberculosis":
            st.error("⚠️ Findings suggestive of Tuberculosis detected.")
        else:
            st.success("✅ No radiological signs of Tuberculosis detected.")

        # ---- Generate report ----
        patient_id = patient_id_input.strip() or f"PATIENT_{uuid.uuid4().hex[:8].upper()}"
        report = generate_report(patient_id, prediction, confidence, cam)

        st.markdown("### 📄 AI-Generated Medical Report")
        st.write(f"**Patient ID:** {report['patient_id']}")
        st.write(f"**Timestamp:** {report['timestamp']}")
        st.write(f"**Prediction:** {report['prediction']}")
        st.write(f"**Confidence Score:** {report['confidence_score']}")
        st.write(f"**Affected Region:** {report['affected_region']}")
        st.write(f"**AI Explanation:** {report['ai_explanation']}")
        st.write(f"**Recommendation:** {report['recommendation']}")
        st.info(report["disclaimer"])

        if "pdf_path" in report and os.path.exists(report["pdf_path"]):
            with open(report["pdf_path"], "rb") as f:
                st.download_button(
                    label="⬇️ Download Report (PDF)",
                    data=f,
                    file_name=os.path.basename(report["pdf_path"]),
                    mime="application/pdf",
                )
else:
    st.info("Upload a chest X-ray image to begin.")
