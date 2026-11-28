"""
app.py

Main Streamlit application for Weed Detection Using Images.

Features:
- Upload agricultural field images
- Detect weeds using YOLO deep learning model
- Display detected weeds with bounding boxes and confidence scores
- Download processed result images
"""

import streamlit as st
from PIL import Image
import io
import os

# Import local utility modules
from utils.model_loader import load_model, check_model_exists
from utils.detector import detect_weeds, convert_to_pil


# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Weed Detection Using Images",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS for Beautiful UI
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-header {
        font-size: 3rem;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .upload-box {
        border: 2px dashed #4CAF50;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        background-color: #f9f9f9;
    }
    .result-box {
        border: 2px solid #4CAF50;
        border-radius: 10px;
        padding: 1.5rem;
        background-color: #f1f8e9;
        margin-top: 1rem;
    }
    .metric-card {
        background-color: #ffffff;
        border-radius: 8px;
        padding: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2E7D32;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #666;
    }
    .warning-box {
        background-color: #fff3e0;
        border: 1px solid #ff9800;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #e3f2fd;
        border: 1px solid #2196f3;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<h1 class="main-header">🌿 Weed Detection Using Images</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Upload agricultural field images to detect weeds using YOLO deep learning</p>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Settings")

# Model path configuration
model_path = st.sidebar.text_input(
    "Model File Path",
    value="models/best.pt",
    help="Path to your trained YOLO model file (.pt)",
)

# Confidence threshold slider
confidence_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.25,
    step=0.05,
    help="Minimum confidence score for a detection to be shown. Lower = more detections.",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 About")
st.sidebar.info(
    "This app uses YOLOv8 to detect weeds in agricultural field images. "
    "Upload an image to get started."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📋 Instructions")
st.sidebar.markdown(
    """
    1. Train a YOLO model on weed dataset (see README.md)
    2. Place the trained model at `models/best.pt`
    3. Upload a field image
    4. View detection results with bounding boxes
    5. Download the processed image
    """
)

# ---------------------------------------------------------------------------
# Check if model exists
# ---------------------------------------------------------------------------
model_exists = check_model_exists(model_path)

if not model_exists:
    st.markdown(
        """
        <div class="warning-box">
            <h3>⚠️ Model Not Found</h3>
            <p>
            The trained model file <b>'models/best.pt'</b> was not found.<br>
            Please follow these steps:<br>
            1. Prepare a weed detection dataset<br>
            2. Train a YOLOv8 model (see notebooks/train_model.ipynb)<br>
            3. Save the trained model as <b>models/best.pt</b><br>
            4. Restart this app
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Main Content - Image Upload
# ---------------------------------------------------------------------------
st.markdown("### 📤 Upload Field Image")

uploaded_file = st.file_uploader(
    "Choose an agricultural field image",
    type=["jpg", "jpeg", "png"],
    help="Upload a photo of a field with crops and weeds",
)

if uploaded_file is not None:
    # Load the uploaded image
    image = Image.open(uploaded_file)

    # Display original image
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📸 Original Image")
        st.image(image, caption="Uploaded Field Image", use_column_width=True)

    # Run detection if model exists
    if model_exists:
        with st.spinner("🔍 Detecting weeds... Please wait."):
            # Load the model
            model = load_model(model_path)

            if model is not None:
                # Run detection
                processed_image, detections = detect_weeds(
                    model, image, confidence_threshold=confidence_threshold
                )

                with col2:
                    st.markdown("#### 🎯 Detection Results")
                    st.image(
                        processed_image,
                        caption="Detected Weeds",
                        use_column_width=True,
                    )

                # Display statistics
                st.markdown("### 📈 Detection Statistics")

                total_weeds = len(detections)

                col_stat1, col_stat2, col_stat3 = st.columns(3)

                with col_stat1:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-value">{total_weeds}</div>
                            <div class="metric-label">Weeds Detected</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                with col_stat2:
                    if detections:
                        avg_confidence = sum(d["confidence"] for d in detections) / len(detections)
                        st.markdown(
                            f"""
                            <div class="metric-card">
                                <div class="metric-value">{avg_confidence:.2%}</div>
                                <div class="metric-label">Average Confidence</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            """
                            <div class="metric-card">
                                <div class="metric-value">0%</div>
                                <div class="metric-label">Average Confidence</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                with col_stat3:
                    if detections:
                        max_confidence = max(d["confidence"] for d in detections)
                        st.markdown(
                            f"""
                            <div class="metric-card">
                                <div class="metric-value">{max_confidence:.2%}</div>
                                <div class="metric-label">Highest Confidence</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            """
                            <div class="metric-card">
                                <div class="metric-value">0%</div>
                                <div class="metric-label">Highest Confidence</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                # Detection details table
                if detections:
                    st.markdown("### 🔍 Detection Details")

                    import pandas as pd

                    detection_data = []
                    for i, det in enumerate(detections, 1):
                        detection_data.append(
                            {
                                "#": i,
                                "Weed Type": det["class_name"],
                                "Confidence": f"{det['confidence']:.2%}",
                                "Bounding Box": f"({det['bbox'][0]}, {det['bbox'][1]}, {det['bbox'][2]}, {det['bbox'][3]})",
                            }
                        )

                    df = pd.DataFrame(detection_data)
                    st.dataframe(df, use_container_width=True, hide_index=True)

                # Download processed image
                st.markdown("### 💾 Download Result")

                # Convert processed image to bytes for download
                pil_image = convert_to_pil(processed_image)
                img_byte_arr = io.BytesIO()
                pil_image.save(img_byte_arr, format="PNG")
                img_byte_arr.seek(0)

                st.download_button(
                    label="📥 Download Processed Image",
                    data=img_byte_arr,
                    file_name="weed_detection_result.png",
                    mime="image/png",
                    help="Download the image with detected weeds highlighted",
                )

            else:
                st.error("❌ Failed to load the model. Please check the model file path.")
    else:
        # Show info box when model not found but image is uploaded
        with col2:
            st.markdown(
                """
                <div class="info-box">
                    <h3>📋 Ready for Detection</h3>
                    <p>
                    Image uploaded successfully!<br>
                    However, the trained model is not available yet.<br>
                    Please train the model first and place it at <b>models/best.pt</b>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #666; font-size: 0.9rem;">
        <p>🌿 Weed Detection Using Images | College Project</p>
        <p>Built with Python, YOLOv8, OpenCV, and Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True,
)