"""
AI Waste Vision Scanner Component for Streamlit UI.
Supports image uploads, preset sample selection, live camera feeds,
and displays OpenCV contour analysis, carbon metrics & handling protocols.
"""

import os
import io
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from backend.classifier import classifier_service, WASTE_CATEGORIES

SAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "sample_images")


def render_vision_scanner():
    st.markdown("### 📷 AI Computer Vision Waste Scanner")
    st.markdown("Automated waste localization, contour segmentation, and material classification with OpenCV & Deep Feature Analytics.")

    col_input, col_meta = st.columns([1.2, 1.8], gap="medium")

    image_to_process = None
    input_source_name = ""

    with col_input:
        st.markdown("##### 📥 Input Mode")
        input_mode = st.radio(
            "Select Image Source:",
            ["Preset Sample Gallery", "Upload Image File", "Live Camera Feed"],
            horizontal=True
        )

        if input_mode == "Preset Sample Gallery":
            sample_options = {
                "Plastic Beverage Bottle": "plastic_bottle.png",
                "Organic Food Waste / Scraps": "organic_food_waste.png",
                "Cardboard Box Packaging": "cardboard_box.png",
                "Aluminum Beverage Can": "aluminum_can.png",
                "Lithium-Ion Hazard Battery": "li_ion_battery.png",
                "Electronic Circuit Board (PCB)": "electronic_pcb.png"
            }
            selected_sample = st.selectbox("Choose Benchmark Waste Item:", list(sample_options.keys()))
            sample_file = sample_options[selected_sample]
            sample_path = os.path.join(SAMPLE_DIR, sample_file)

            if os.path.exists(sample_path):
                img = Image.open(sample_path)
                image_to_process = np.array(img)
                input_source_name = selected_sample
                st.image(img, caption=f"Selected: {selected_sample}", use_container_width=True)
            else:
                st.warning("Sample image not found on disk.")

        elif input_mode == "Upload Image File":
            uploaded_file = st.file_uploader("Upload waste photo (JPG, PNG, WEBP):", type=["jpg", "jpeg", "png", "webp"])
            if uploaded_file is not None:
                img = Image.open(uploaded_file)
                image_to_process = np.array(img)
                input_source_name = uploaded_file.name
                st.image(img, caption="Uploaded Image", use_container_width=True)

        elif input_mode == "Live Camera Feed":
            camera_img = st.camera_input("Take photo of waste item:")
            if camera_img is not None:
                img = Image.open(camera_img)
                image_to_process = np.array(img)
                input_source_name = "Live Camera Capture"

    with col_meta:
        if image_to_process is not None:
            # Convert RGB to BGR for OpenCV
            if len(image_to_process.shape) == 3 and image_to_process.shape[2] == 3:
                img_bgr = cv2.cvtColor(image_to_process, cv2.COLOR_RGB2BGR)
            elif len(image_to_process.shape) == 3 and image_to_process.shape[2] == 4:
                img_bgr = cv2.cvtColor(image_to_process, cv2.COLOR_RGBA2BGR)
            else:
                img_bgr = cv2.cvtColor(image_to_process, cv2.COLOR_GRAY2BGR)

            with st.spinner("Analyzing contours, edge gradients, and spectral signatures..."):
                annotated_bgr, contours, features = classifier_service.process_opencv_contours(img_bgr)
                result = classifier_service.classify(img_bgr)

            # Display CV Annotated Output
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            st.markdown("##### 🔍 OpenCV Contour & ROI Segmentation")
            st.image(annotated_rgb, caption=f"OpenCV Processed ({len(contours)} Regions of Interest)", use_container_width=True)

            # Results Cards
            cat_color = result.bin_color_code
            st.markdown(f"""
            <div style="background: rgba(15, 23, 42, 0.85); border: 2px solid {cat_color}; border-radius: 14px; padding: 1.2rem; margin: 1rem 0;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 1.3rem; font-weight: 700; color: #ffffff;">🏷️ {result.category}</span>
                    <span style="background: {cat_color}; color: #ffffff; padding: 0.25rem 0.8rem; border-radius: 20px; font-weight: 700; font-size: 0.85rem;">
                        {result.confidence * 100:.1f}% Match
                    </span>
                </div>
                <div style="color: #94a3b8; font-size: 0.95rem; margin-top: 0.3rem;">Specific Sub-Type: <b>{result.sub_type}</b></div>
            </div>
            """, unsafe_allow_html=True)

            # Metrics Row
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric(
                    label="♻️ Recyclability Score",
                    value=f"{result.recyclability_score} / 100",
                    delta=f"{'High' if result.recyclability_score >= 80 else 'Moderate' if result.recyclability_score >= 50 else 'Low'}"
                )
            with m2:
                st.metric(
                    label="🌍 Carbon Factor",
                    value=f"{result.carbon_intensity_kg_co2} kg CO₂e",
                    delta="Lifecycle saved/kg"
                )
            with m3:
                st.metric(
                    label="⏳ Degradation Time",
                    value=result.decomposition_estimate.split('(')[0]
                )

            # Handling Protocol & Hazards
            st.markdown("##### 📋 Recommended Disposal Protocol")
            st.info(f"**Action:** {result.handling_protocol}")

            if result.hazard_warning:
                st.error(f"**Safety Alert:** {result.hazard_warning}")

            # Technical Feature Inspection Accordion
            with st.expander("🛠️ Inspect OpenCV Visual Telemetry & Spectral Features"):
                st.json({
                    "Image Resolution": features.get("image_dims"),
                    "Total Detected Regions": features.get("detected_rois"),
                    "Color HSV Means": features.get("hsv_means"),
                    "Edge Density Ratio": features.get("edge_density"),
                    "Texture Classification": features.get("dominant_texture"),
                    "Detected Bounding Boxes": [c.model_dump() for c in result.contours]
                })

        else:
            st.info("👈 Select a sample from the gallery or upload an image to begin classification.")
