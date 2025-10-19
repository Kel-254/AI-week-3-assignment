import streamlit as st
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="MNIST Digit Classifier", layout="centered")
st.title("🧮 MNIST Handwritten Digit Classifier")

# Load model (make sure mnist_cnn.h5 is in same folder)
@st.cache_resource
def load_cnn_model():
    return load_model("mnist_cnn.h5")

model = load_cnn_model()
st.write("Draw a digit (0–9) below and let the AI predict it!")

canvas_result = st_canvas(
    fill_color="#000000",
    stroke_width=15,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if canvas_result.image_data is not None:
    img = Image.fromarray((canvas_result.image_data[:, :, 0]).astype(np.uint8))
    img = img.resize((28, 28)).convert("L")
    img_array = np.expand_dims(np.expand_dims(np.array(img) / 255.0, axis=0), axis=-1)

    if st.button("Predict Digit"):
        prediction = model.predict(img_array)
        pred_digit = np.argmax(prediction)
        st.success(f"🧠 Predicted Digit: {pred_digit}")
        st.bar_chart(prediction[0])
