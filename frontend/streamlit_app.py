import streamlit as st
from PIL import Image
import requests
import os


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Food Healthiness Classifier", page_icon=":broccoli:")

# Check if API is working
if st.button("Check API Health", type="tertiary", icon=":material/right_click:"):
    try:
        # API request
        response = requests.get(f"{API_URL}/health")
        response.raise_for_status()
        health = response.json()

        if health["status"] == "ok" and health["model_loaded"]:
            st.success("API is healthy")
        else:
            st.warning(f"API reachable but model not loaded: {health.get('detail', '')}")

    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach API: {e}")

# File upload
st.write("Upload an image of food product, and the model will classify it as **Healthy** or **Unhealthy**.")
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

show_image = st.checkbox("Show uploaded image")
# Predictions
if uploaded_file is not None:
    # Show preview
    if show_image:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict", icon=":material/start:"):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        try:
            # API request
            response = requests.post(f"{API_URL}/predict", files=files)
            response.raise_for_status()
            result = response.json()

            st.progress(value=round(result["probability"], 1) / 100, text="Healthiness confidence")
            st.success(f"Prediction: **{result['prediction']}**")

        except requests.exceptions.RequestException as e:
            st.error(f"Error connecting to API: {e}")
