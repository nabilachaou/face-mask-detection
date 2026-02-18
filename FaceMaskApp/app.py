import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# -----------------------------
# Charger le modèle
# -----------------------------
model = tf.keras.models.load_model("face_mask_model.h5")

# -----------------------------
# Titre et description
# -----------------------------
st.title("😷 Face Mask Detection App")
st.write("Upload an image to check if a person is wearing a mask.")

# -----------------------------
# Upload de l’image
# -----------------------------
uploaded_file = st.file_uploader(
    "Choose an image", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    # Ouvrir et convertir l'image en RGB (important pour WebP)
    image = Image.open(uploaded_file).convert("RGB")

    # Afficher l’image
    st.image(image, caption="Uploaded Image", width=400)

    # Prétraitement pour le modèle
    image = image.resize((128, 128))
    image_array = np.array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    # Prédiction
    prediction = model.predict(image_array)[0][0]

    # Affichage du résultat avec probabilité
    confidence = prediction if prediction > 0.5 else 1 - prediction
    confidence_percent = confidence * 100

    if prediction < 0.5:
        st.error(f"Without Mask ❌ ({confidence_percent:.2f}% confidence)")
    else:
        st.success(f"With Mask ✅ ({confidence_percent:.2f}% confidence)")
