import cv2
import numpy as np
from PIL import Image
import streamlit as st
from ultralytics import YOLO

# Page setup
st.set_page_config(page_title="Road Damage Detection", layout="centered")
st.title("Road Damage Detection (YOLO26)")
st.write(
    "Upload a road image from your computer to detect potholes using your"
    " trained model."
)


# Load the model once and cache it so the app stays fast
@st.cache_resource
def load_model():
  return YOLO("best.pt")


model = load_model()

# Confidence slider
conf_threshold = st.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05,
)

# File uploader (select image from local storage)
uploaded_file = st.file_uploader(
    "Choose a road image...", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
  # Read image with Pillow and show the original
  image = Image.open(uploaded_file).convert("RGB")
  st.subheader("Original Image")
  st.image(image, use_container_width=True)

  # Run detection when user clicks the button
  if st.button("Detect Potholes"):
    with st.spinner("Running detection..."):
      # Convert RGB (Pillow) to BGR (OpenCV) for YOLO
      img_array = np.array(image)
      img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

      results = model.predict(source=img_bgr, conf=conf_threshold, save=False)

      # Draw bounding boxes and convert back to RGB for Streamlit display
      annotated_bgr = results[0].plot()
      annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

      num_potholes = len(results[0].boxes)

    st.subheader(f"Detection Result — {num_potholes} pothole(s) found")
    st.image(annotated_rgb, use_container_width=True)