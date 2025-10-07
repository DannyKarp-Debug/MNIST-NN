import tkinter as tk
from PIL import Image, ImageDraw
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

# GUI setup
CANVAS_SIZE = 280
IMG_SIZE = 28

root = tk.Tk()
root.title("Draw a digit (0-9)")

canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg='black')
canvas.pack()

# Create PIL image for drawing (this is the key fix!)
pil_image = Image.new('L', (CANVAS_SIZE, CANVAS_SIZE), 0)  # black background
draw_obj = ImageDraw.Draw(pil_image)

# Prediction label
pred_label = tk.Label(root, text="Prediction: ", font=("Arial", 20))
pred_label.pack()

def draw(event):
    x, y = event.x, event.y
    r = 8  # brush radius
    # Draw on both canvas and PIL image
    canvas.create_oval(x - r, y - r, x + r, y + r, fill='white', outline='white')
    draw_obj.ellipse([x - r, y - r, x + r, y + r], fill=255)

canvas.bind("<B1-Motion>", draw)

def clear():
    global pil_image, draw_obj
    canvas.delete("all")
    pil_image = Image.new('L', (CANVAS_SIZE, CANVAS_SIZE), 0)
    draw_obj = ImageDraw.Draw(pil_image)
    pred_label.config(text="Prediction: ")

clear_btn = tk.Button(root, text="Clear", command=clear)
clear_btn.pack()

def predict():
    # Use the PIL image we've been drawing on
    img = pil_image.copy()
    
    # Resize to 28x28
    img = img.resize((IMG_SIZE, IMG_SIZE))
    
    # Convert to tensor and normalize (MNIST uses mean=0.1307, std=0.3081)
    pixels = torch.tensor(list(img.getdata()), dtype=torch.float32) / 255.0
    
    # Optional: Apply MNIST normalization for better accuracy
    # pixels = (pixels - 0.1307) / 0.3081

    tensor = pixels.view(1, 784).to(device)

    with torch.no_grad():
        out = model(tensor)
        pred = out.argmax(dim=1).item()
        
        # Get confidence scores
        probs = torch.softmax(out, dim=1)
        confidence = probs[0][pred].item() * 100
    
    pred_label.config(text=f"Prediction: {pred} ({confidence:.1f}% confident)")

predict_btn = tk.Button(root, text="Predict", command=predict)
predict_btn.pack()

root.mainloop()