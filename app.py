import os
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ----------------------------
# 🔹 Page Configuration
# ----------------------------
st.set_page_config(page_title="Potato Disease Classification", layout="centered")

# ----------------------------
# 🔹 Model Path
# ----------------------------
MODEL_PATH = r"D:/AI&ML Training/PlantVillage/potato_disease classifier/saved_models/1.keras"
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

# ----------------------------
# 🔹 Load Model Safely
# ----------------------------
if not os.path.exists(MODEL_PATH):
    st.error(f"❌ Model file not found at: {MODEL_PATH}")
    st.stop()

try:
    MODEL = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    st.error(f"⚠️ Failed to load model: {e}")
    st.stop()

# ----------------------------
# 🔹 UI Header
# ----------------------------
st.title("🌿 Potato Disease Classification")
st.write("Upload a potato leaf image to predict if it's **Healthy**, **Early Blight**, or **Late Blight**.")

# ----------------------------
# 🔹 File Uploader
# ----------------------------
uploaded_file = st.file_uploader("📂 Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # ----------------------------
    # 🔹 Preprocess Image
    # ----------------------------
    try:
        # Resize image to match model input shape
        img_resized = image.resize((256, 256))  # Change size if your model expects different input
        img_array = np.array(img_resized) / 255.0  # Normalize pixel values
        img_batch = np.expand_dims(img_array, axis=0)

        # ----------------------------
        # 🔹 Model Prediction
        # ----------------------------
        predictions = MODEL.predict(img_batch)
        predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
        confidence = np.max(predictions[0]) * 100

        # ----------------------------
        # 🔹 Display Results
        # ----------------------------
        st.subheader(f"🟢 Prediction: **{predicted_class}**")
        st.write(f"**Confidence:** {confidence:.2f}%")

        # Probability chart
        st.bar_chart(predictions[0])

    except Exception as e:
        st.error(f"⚠️ Error during prediction: {e}")

# ----------------------------
# 🔹 Footer
# ----------------------------
st.markdown("---")
st.caption("✅ Built with Streamlit & TensorFlow | Potato Disease Classification")
