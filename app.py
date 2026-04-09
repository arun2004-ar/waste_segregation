# app.py
# ─────────────────────────────────────────────
# Streamlit Web Interface for Waste Classification
# Run with: streamlit run app.py
# ─────────────────────────────────────────────

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import io
import os
import time

# ── Page Config ──
st.set_page_config(
    page_title="♻️ Waste Segregation AI",
    page_icon="♻️",
    layout="centered"
)

# ── Constants ──
MODEL_PATH  = "model/waste_cnn_model.keras"
IMG_SIZE    = (224, 224)
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

CLASS_INFO = {
    'cardboard': {
        'emoji': '📦',
        'color': '#8B4513',
        'bin'  : 'Blue Recycling Bin',
        'tip'  : 'Flatten boxes to save space. Remove tape and staples.',
        'facts': 'Cardboard is 100% recyclable and can be recycled up to 7 times.'
    },
    'glass': {
        'emoji': '🍶',
        'color': '#2E8B57',
        'bin'  : 'Green Glass Bin',
        'tip'  : 'Rinse containers. Do not mix broken glass with recyclables.',
        'facts': 'Glass can be recycled indefinitely without quality loss.'
    },
    'metal': {
        'emoji': '🔩',
        'color': '#708090',
        'bin'  : 'Metal Recycling Bin',
        'tip'  : 'Clean food residue. Crush cans to save space.',
        'facts': 'Recycling aluminum saves 95% of the energy used to make new aluminum.'
    },
    'paper': {
        'emoji': '📄',
        'color': '#DAA520',
        'bin'  : 'Blue Recycling Bin',
        'tip'  : 'Keep paper dry. Shredded paper is usually not recyclable.',
        'facts': 'Recycling 1 ton of paper saves 17 trees and 7,000 gallons of water.'
    },
    'plastic': {
        'emoji': '🧴',
        'color': '#4169E1',
        'bin'  : 'Yellow Recycling Bin',
        'tip'  : 'Check the recycling number (1-7). Rinse containers before recycling.',
        'facts': 'Plastics #1 (PET) and #2 (HDPE) are most widely recyclable.'
    },
    'trash': {
        'emoji': '🗑️',
        'color': '#696969',
        'bin'  : 'General Waste / Landfill Bin',
        'tip'  : 'Consider if this item can be donated or repaired before throwing away.',
        'facts': 'Waste in landfills produces methane, a potent greenhouse gas.'
    }
}

# ─────────────────────────────────────────────
# Load Model (cached so it only loads once)
# ─────────────────────────────────────────────
@st.cache_resource
def load_waste_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return load_model(MODEL_PATH)

# ─────────────────────────────────────────────
# Prediction Function
# ─────────────────────────────────────────────
def predict(pil_image, model):
    """Takes a PIL image, returns (class_name, confidence, all_probs)."""
    img = pil_image.resize(IMG_SIZE)
    img_array = np.array(img) / 255.0

    # Handle RGBA images (convert to RGB)
    if img_array.shape[-1] == 4:
        img_array = img_array[:, :, :3]

    img_array = np.expand_dims(img_array, axis=0)

    preds       = model.predict(img_array, verbose=0)[0]
    pred_index  = np.argmax(preds)
    pred_class  = CLASS_NAMES[pred_index]
    confidence  = preds[pred_index] * 100

    return pred_class, confidence, preds

# ─────────────────────────────────────────────
# UI Layout
# ─────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center;'>♻️ AI Waste Segregation System</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align:center; color:gray;'>Upload an image of waste — our CNN will classify it instantly</p>",
    unsafe_allow_html=True
)
st.divider()

# Load model
model = load_waste_model()

if model is None:
    st.error(
        "⚠️ Model not found! Please run `train_model.py` first to train and save the model.",
        icon="🚨"
    )
    st.code("python train_model.py", language="bash")
    st.stop()

# ── Sidebar ──
with st.sidebar:
    st.header("ℹ️ About")
    st.write(
        "This system uses a **Convolutional Neural Network (CNN)** "
        "based on MobileNetV2, trained on the TrashNet dataset."
    )
    st.divider()
    st.subheader("📦 Supported Categories")
    for name, info in CLASS_INFO.items():
        st.write(f"{info['emoji']} **{name.capitalize()}** — {info['bin']}")
    st.divider()
    st.caption("Built with TensorFlow + Streamlit")

# ── Upload Area ──
uploaded_file = st.file_uploader(
    "📷 Upload Waste Image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Supported formats: JPG, JPEG, PNG, WEBP"
)

# ── Camera Input ──
use_camera = st.checkbox("📸 Use Camera Instead")
camera_image = None
if use_camera:
    camera_image = st.camera_input("Take a photo of the waste item")

# ── Determine source ──
source_image = camera_image if use_camera and camera_image else uploaded_file

# ─────────────────────────────────────────────
# Prediction & Results
# ─────────────────────────────────────────────
if source_image is not None:
    pil_img = Image.open(io.BytesIO(source_image.read()))

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(pil_img, caption="Uploaded Image", use_container_width=True)

    with col2:
        with st.spinner("🤖 Analyzing waste..."):
            time.sleep(0.5)  # Small delay for UX
            pred_class, confidence, all_probs = predict(pil_img, model)

        info = CLASS_INFO[pred_class]

        # Result Box
        st.markdown(
            f"""
            <div style='
                background-color: {info["color"]}22;
                border-left: 5px solid {info["color"]};
                border-radius: 8px;
                padding: 16px;
                margin-bottom: 10px;
            '>
                <h2 style='color:{info["color"]}; margin:0;'>
                    {info["emoji"]} {pred_class.upper()}
                </h2>
                <p style='margin:5px 0;'><b>Confidence:</b> {confidence:.1f}%</p>
                <p style='margin:5px 0;'><b>Dispose in:</b> {info["bin"]}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Confidence meter
        st.progress(int(confidence))

    # ── Tips & Facts ──
    st.divider()
    col3, col4 = st.columns(2)
    with col3:
        st.info(f"💡 **Disposal Tip**\n\n{info['tip']}")
    with col4:
        st.success(f"🌍 **Did You Know?**\n\n{info['facts']}")

    # ── All Probabilities Chart ──
    st.divider()
    st.subheader("📊 Confidence for All Categories")
    prob_data = {
        CLASS_NAMES[i]: float(all_probs[i] * 100)
        for i in range(len(CLASS_NAMES))
    }
    # Sort by probability
    prob_sorted = dict(sorted(prob_data.items(), key=lambda x: x[1], reverse=True))

    for cls, prob in prob_sorted.items():
        bar_color = CLASS_INFO[cls]['color']
        is_pred   = (cls == pred_class)
        label     = f"{CLASS_INFO[cls]['emoji']} {cls.capitalize()}"
        if is_pred:
            label += " ✅"
        col_label, col_bar = st.columns([1, 3])
        with col_label:
            st.write(label)
        with col_bar:
            st.progress(int(prob))
        st.caption(f"{prob:.2f}%")

else:
    # Placeholder
    st.markdown(
        """
        <div style='text-align:center; padding:60px; border:2px dashed #ccc; border-radius:12px;'>
            <h3>📂 Upload an image to get started</h3>
            <p style='color:gray;'>Supported items: Cardboard, Glass, Metal, Paper, Plastic, Trash</p>
        </div>
        """,
        unsafe_allow_html=True
    )