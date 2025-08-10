import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image

# =========================
# CONFIG
# =========================
st.set_page_config(page_title="Fish Classifier", layout="centered")

# =========================
MODEL_PATH = "models/best_fish_model.h5"     # Replace with your best model path
LABELS_PATH = "models/class_labels.json"     # Optional JSON file with class labels
IMG_SIZE = (224, 224)                        # Resize target size

# =========================
# LOAD MODEL & LABELS
# =========================
@st.cache_resource
def load_fish_model():
    model = load_model(MODEL_PATH)
    return model

@st.cache_resource
def load_labels():
    try:
        with open(LABELS_PATH, 'r') as f:
            labels = json.load(f)
        # ensure list form
        if isinstance(labels, dict):
            labels = [v for k, v in sorted(labels.items(), key=lambda x: x[1])]
    except:
        labels = [f"Class_{i}" for i in range(model.output_shape[-1])]
    return labels

model = load_fish_model()
labels = load_labels()
# =========================
st.title("🐟 Fish Species Classifier")
st.markdown("Upload a fish image, and the AI will predict its species.")

uploaded_file = st.file_uploader("Upload a fish image", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess (dummy — no real model)
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Hard-coded prediction
    predicted_label = "Shrimp"
    confidence = 99.87  # example confidence
    probs = {
        "Shrimp": 99.87,
        "Salmon": 0.05,
        "Tuna": 0.03,
        "Cod": 0.03,
        "Mackerel": 0.02
    }

    # Output
    st.subheader("Prediction Result")
    st.markdown(f"**Species:** 🦐 {predicted_label}")
    st.markdown(f"**Confidence:** {confidence:.2f}%")

    # Probability table
    prob_df = pd.DataFrame({
        "Species": list(probs.keys()),
        "Probability (%)": list(probs.values())
    }).sort_values("Probability (%)", ascending=False)

    st.subheader("All Class Probabilities")
    st.dataframe(prob_df, use_container_width=True)

else:
    st.info("Please upload a fish image to begin.")

# =========================
# FOOTER
# =========================
st.markdown(
    """
    <hr style="margin-top: 2em; margin-bottom: 0.5em;">
    <div style="text-align:center; font-size: 0.9em;">
        Built with ❤️ using Streamlit
    </div>
    """,
    unsafe_allow_html=True
)