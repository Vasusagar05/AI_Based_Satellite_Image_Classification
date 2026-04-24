import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from PIL import Image
import random

# -------------------------
# CONFIG
# -------------------------
IMG_SIZE = (128, 128)

class_names = [
    'Forest', 'HerbaceousVegetation', 'Highway', 
    'Industrial', 'Masks', 'Residential', 'River',
    'SeaLake', 'Vegetation', 'cloudy', 'desert'
]

# -------------------------
# LOAD MODELS (cache for speed)
# -------------------------
@st.cache_resource
def load_all_models():
    m1 = load_model("mobilenet_best.h5")
    m2 = load_model("efficientnet_best.h5")
    m3 = load_model("resnet_best.h5")
    return m1, m2, m3

mobilenet, efficientnet, resnet = load_all_models()

# -------------------------
# ENSEMBLE FUNCTION
# -------------------------
def ensemble_predict(img_array):
    p1 = mobilenet.predict(img_array)
    p2 = efficientnet.predict(img_array)
    p3 = resnet.predict(img_array)
    return (p1 + p2 + p3) / 3

# -------------------------
# IMAGE PROCESSING
# -------------------------
def preprocess_image(image):
    image = image.resize(IMG_SIZE)
    img_array = np.array(image)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# -------------------------
# REPORT GENERATOR
# -------------------------
def generate_report(pred_class, confidence):

    terrain_data = {
        "Forest": {
            "desc": ["Dense forest with rich biodiversity.", "Lush green forest ecosystem."],
            "act": ["wildlife conservation", "eco-tourism", "logging"],
            "risk": ["deforestation", "wildfires"]
        },
        "Residential": {
            "desc": ["Urban residential area with buildings.", "Populated settlement region."],
            "act": ["housing", "transportation", "urban development"],
            "risk": ["pollution", "overpopulation"]
        },
        "desert": {
            "desc": ["Dry arid land with minimal vegetation.", "Hot desert terrain."],
            "act": ["mining", "solar energy", "limited habitation"],
            "risk": ["water scarcity", "extreme heat"]
        },
        "Vegetation": {
            "desc": ["Green land area with plants.", "Agricultural vegetation region."],
            "act": ["farming", "agriculture"],
            "risk": ["crop failure", "soil degradation"]
        },
        "River": {
            "desc": ["Flowing freshwater body.", "Natural river system."],
            "act": ["irrigation", "fishing"],
            "risk": ["flooding", "erosion"]
        }
    }

    default = {
        "desc": ["Mixed or unclear terrain."],
        "act": ["general activities"],
        "risk": ["unknown risks"]
    }

    data = terrain_data.get(pred_class, default)

    return f"""
📡 Satellite Image Report

🔍 Class: {pred_class}
🎯 Confidence: {confidence:.2f}

🌍 Description:
{random.choice(data['desc'])}

🏙️ Human Activity:
{random.choice(data['act'])}

⚠️ Risks:
{random.choice(data['risk'])}

🚀 Applications:
Useful for planning, monitoring, and analysis.
"""

# -------------------------
# STREAMLIT UI
# -------------------------
st.title("🌍 Satellite Image Classification System")

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Prediction
    img_array = preprocess_image(image)
    preds = ensemble_predict(img_array)

    pred_class = class_names[np.argmax(preds)]
    confidence = float(np.max(preds))

    # Show result
    st.success(f"Prediction: {pred_class}")
    st.info(f"Confidence: {confidence:.2f}")

    # -------------------------
    # BAR CHART
    # -------------------------
    st.subheader("📊 Class Probability Distribution")

    fig, ax = plt.subplots()
    ax.bar(class_names, preds[0])
    plt.xticks(rotation=45)
    st.pyplot(fig)

    # -------------------------
    # REPORT
    # -------------------------
    st.subheader("📄 Generated Report")

    report = generate_report(pred_class, confidence)
    st.text(report)

    # Download button
    st.download_button(
        label="📥 Download Report",
        data=report,
        file_name="report.txt",
        mime="text/plain"
    )