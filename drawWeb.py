import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image, ImageOps
import numpy as np
import torch
from model import Net


from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parent
# print(PROJECT_DIR) # = C:\Users\riko6\Desktop\NN course\NN\MNIST-NN

device = torch.device("cpu")
# Load model
model = Net()
state = torch.load(PROJECT_DIR / 'model.pth', 
                   map_location=device, weights_only=False)

if isinstance(state, dict):
    model.load_state_dict(state)
else:
    model = state

model.eval()

st.title("🧠 MNIST Digit Predictor")
st.write("Draw a digit below 👇")

canvas_result = st_canvas(
    fill_color="white",
    stroke_width=8,
    stroke_color="black",
    background_color="white",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if canvas_result.image_data is not None:
    img = Image.fromarray((255 - canvas_result.image_data[:, :, 0]).astype(np.uint8))
    img = img.resize((28, 28)).convert('L')
    tensor = torch.tensor(np.array(img) / 255.0).view(1, 784).float()

    with torch.no_grad():
        out = model(tensor)
        pred = out.argmax(dim=1).item()
    st.subheader(f"🧮 Prediction: **{pred}**")
