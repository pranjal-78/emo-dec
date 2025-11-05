import streamlit as st
import cv2
import numpy as np
from deepface import DeepFace
import tempfile
import matplotlib.pyplot as plt

st.set_page_config(page_title="Emotion Detection App", layout="centered")

st.title("🎭 Emotion Detection using DeepFace")
st.write("Upload an image to detect the dominant emotion on the face.")

# File uploader for image
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

def detect_emotion(image_path):
    """Detect emotion using DeepFace."""
    try:
        result = DeepFace.analyze(img_path=image_path, actions=['emotion'], enforce_detection=False)

        # Handle DeepFace result format
        if isinstance(result, list) and len(result) > 0 and 'dominant_emotion' in result[0]:
            emotion_label = result[0]['dominant_emotion']
        else:
            emotion_label = "No face detected"

        return emotion_label
    except Exception as e:
        st.error(f"❌ Error during emotion detection: {e}")
        return None

if uploaded_file is not None:
    # Save uploaded image temporarily
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        image_path = tmp_file.name

    # Read and display the image
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    st.image(image_rgb, caption="Uploaded Image", use_column_width=True)

    # Run emotion detection
    with st.spinner("Analyzing emotion..."):
        emotion = detect_emotion(image_path)

    if emotion:
        st.success(f"🎯 Detected Emotion: **{emotion.upper()}**")
    else:
        st.warning("No emotion detected. Try another image.")
else:
    st.info("👆 Upload an image to start emotion detection.")
