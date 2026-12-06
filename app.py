import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.models import load_model

# ---------------------------------
# Page Configuration (Must be first)
# ---------------------------------
st.set_page_config(
    page_title="NeuroScan AI | Brain MRI Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------
# Custom CSS Styling
# ---------------------------------
st.markdown("""
    <style>
    .header-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        padding: 1.8rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.8rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    .header-box h1 {
        color: #ffffff;
        margin-bottom: 0.3rem;
        font-size: 2rem;
    }
    .header-box p {
        color: #cbd5e1;
        font-size: 1rem;
        margin: 0;
    }
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #2563eb 0%, #1d4ed8 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.65rem 1.5rem;
        font-size: 1rem;
        font-weight: 600;
        width: 100%;
        transition: all 0.2s ease;
    }
    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.35);
    }
    .result-safe {
        background-color: #ecfdf5;
        border-left: 6px solid #10b981;
        padding: 1.2rem;
        border-radius: 8px;
        color: #065f46;
        margin-bottom: 1rem;
    }
    .result-alert {
        background-color: #fef2f2;
        border-left: 6px solid #ef4444;
        padding: 1.2rem;
        border-radius: 8px;
        color: #991b1b;
        margin-bottom: 1rem;
    }
    .placeholder-box {
        padding: 3rem 1.5rem;
        text-align: center;
        color: #64748b;
        border: 2px dashed #cbd5e1;
        border-radius: 12px;
        background-color: #f8fafc;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------
# Configuration & Constants
# ---------------------------------
MODEL_PATH = "efficient.h5"

# Keep exact order as LabelEncoder used during training
class_names = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

class_descriptions = {
    "Glioma": "Tumor originating in the glial cells of the brain or spinal cord.",
    "Meningioma": "Tumor arising from the meninges surrounding the brain and spinal cord.",
    "No Tumor": "No abnormal mass or tumorous growth detected in the MRI scan.",
    "Pituitary": "Abnormal growth developing in the pituitary gland at the base of the brain."
}

# ---------------------------------
# Load Trained Model & Auto-Detect Input Size
# ---------------------------------
@st.cache_resource
def load_prediction_model():
    return load_model(MODEL_PATH, compile=False)

model = load_prediction_model()

# Automatically extract expected (height, width) from model.input_shape
# Fallback to (224, 224) if the model allows dynamic spatial dimensions (None, None)
input_shape = model.input_shape
if isinstance(input_shape, list):
    input_shape = input_shape[0]

TARGET_HEIGHT = input_shape[1] or 224
TARGET_WIDTH = input_shape[2] or 224

# ---------------------------------
# Image Preprocessing & Prediction
# ---------------------------------
def preprocess_image(image):
    # Convert any mode (Grayscale, RGBA, CMYK) to 3-channel RGB
    image = image.convert("RGB")
    
    # Automatically resize any uploaded image dimension to match the model's expected input
    image = image.resize((TARGET_WIDTH, TARGET_HEIGHT), Image.Resampling.BILINEAR)
    
    # Convert to float32 numpy array and add batch dimension
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

def predict_image(image):
    processed_image = preprocess_image(image)
    predictions = model.predict(processed_image, verbose=0)
    predicted_index = np.argmax(predictions[0])
    predicted_class = class_names[predicted_index]
    confidence = float(predictions[0][predicted_index]) * 100
    return predicted_class, confidence, predictions[0]

# ---------------------------------
# Sidebar
# ---------------------------------
with st.sidebar:
    st.title("Model Details")
    st.markdown("---")
    st.markdown("**Architecture:** EfficientNetB3")
    st.markdown(f"**Model Input:** {TARGET_WIDTH} × {TARGET_HEIGHT} px (Auto-detected)")
    st.markdown("**Upload Support:** Any image resolution")
    st.markdown("**Classes:**")
    for cls in class_names:
        st.markdown(f"- {cls}")
    
    st.markdown("---")
    st.warning(
        "⚠️ **Disclaimer:** This app is for educational and research purposes only. "
        "Consult a qualified medical professional for clinical diagnosis."
    )

# ---------------------------------
# Header Banner
# ---------------------------------
st.markdown("""
    <div class="header-box">
        <h1>🧠 NeuroScan AI</h1>
        <p>Brain MRI Tumor Classification</p>
    </div>
""", unsafe_allow_html=True)

# ---------------------------------
# Main Two-Column Layout
# ---------------------------------
col1, col2 = st.columns([1, 1.2], gap="large")

with col1:
    st.subheader("1. Upload MRI Scan")
    uploaded_file = st.file_uploader(
        "Upload your image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(
            image,
            caption=f"{uploaded_file.name} ({image.size[0]}×{image.size[1]} px → auto-scaled to {TARGET_WIDTH}×{TARGET_HEIGHT})",
            use_container_width=True
        )
        predict_clicked = st.button("🔍 Predict Image")
    else:
        st.info("Upload a brain MRI image of any resolution (JPG, PNG, BMP, or WebP) to begin.")
        predict_clicked = False

with col2:
    st.subheader("2. Classification Results")

    if uploaded_file is not None and predict_clicked:
        with st.spinner("Analyzing scan..."):
            predicted_class, confidence, probabilities = predict_image(image)

        # Color-coded status card
        if predicted_class == "No Tumor":
            st.markdown(f"""
                <div class="result-safe">
                    <h3 style="margin:0;">✅ Predicted: {predicted_class}</h3>
                    <p style="margin:6px 0 0 0;">{class_descriptions[predicted_class]}</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="result-alert">
                    <h3 style="margin:0;">⚠️ Predicted: {predicted_class}</h3>
                    <p style="margin:6px 0 0 0;">{class_descriptions[predicted_class]}</p>
                </div>
            """, unsafe_allow_html=True)

        st.metric(
            label="Prediction Confidence",
            value=f"{confidence:.2f}%",
            delta="High Confidence" if confidence >= 85 else "Moderate Confidence",
            delta_color="normal" if confidence >= 85 else "off"
        )

        st.markdown("---")
        st.markdown("#### Class-wise Probabilities")

        # Sort from highest to lowest probability
        sorted_indices = np.argsort(probabilities)[::-1]
        for idx in sorted_indices:
            name = class_names[idx]
            prob = float(probabilities[idx])
            
            label_col, val_col = st.columns([3, 1])
            label_col.write(f"**{name}**")
            val_col.write(f"`{prob * 100:.2f}%`")
            st.progress(prob)

    elif uploaded_file is not None:
        st.info("Click **Predict Image** on the left to view the classification results.")
    else:
        st.markdown("""
            <div class="placeholder-box">
                <h4>No Scan Selected</h4>
                <p>Prediction confidence and class probabilities will appear here once an image is analyzed.</p>
            </div>
        """, unsafe_allow_html=True)