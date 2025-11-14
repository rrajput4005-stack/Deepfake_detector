import gradio as gr
import torch
from torchvision import transforms, models
from PIL import Image, ImageDraw
import torch.nn.functional as F
import numpy as np
import cv2
import os
import requests

# -----------------------------
# MODEL LOAD (cached)
# -----------------------------
def load_model():
    device = torch.device("cpu")
    model = models.resnet18(weights=None)
    num_features = model.fc.in_features
    model.fc = torch.nn.Linear(num_features, 2)

    model.load_state_dict(torch.load("mini_deepfake_model.pth", map_location=device))
    model.eval()
    return model

model = load_model()
classes = ["Fake", "Real"]

# -----------------------------
# Face Detector (HF compatible)
# -----------------------------
haar_url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
haar_path = "haarcascade.xml"

if not os.path.exists(haar_path):
    data = requests.get(haar_url).content
    with open(haar_path, "wb") as f:
        f.write(data)

face_cascade = cv2.CascadeClassifier(haar_path)

# -----------------------------
# Image Transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def detect(image):
    # Convert to PIL
    img = Image.fromarray(image).convert("RGB")

    # FACE DETECTION
    np_img = np.array(img)
    gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # Draw face boxes
    img_out = img.copy()
    if len(faces) > 0:
        draw = ImageDraw.Draw(img_out)
        for (x, y, w, h) in faces:
            draw.rectangle([x, y, x+w, y+h], outline="red", width=3)

    # MODEL PREDICTION
    img_t = transform(img).unsqueeze(0)
    outputs = model(img_t)
    probs = F.softmax(outputs, dim=1)
    conf, pred_class = torch.max(probs, 1)

    label = classes[pred_class.item()]
    confidence = float(conf.item() * 100)

    result_text = f"Prediction: {label}\nConfidence: {confidence:.2f}%\nFaces detected: {len(faces)}"

    return img_out, result_text


# -----------------------------
# GRADIO UI
# -----------------------------
demo = gr.Interface(
    fn=detect,
    inputs=gr.Image(type="numpy", label="Upload Image"),
    outputs=[
        gr.Image(label="Processed Image"),
        gr.Textbox(label="Result")
    ],
    title= " Deepfake Detector ",
    description="Upload an image to check if it's REAL or AI-generated (Deepfake)."
)

demo.launch()
