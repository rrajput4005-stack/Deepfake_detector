import streamlit as st
import torch
from torchvision import transforms, models
from PIL import Image, ImageDraw
import torch.nn.functional as F
from streamlit_lottie import st_lottie
import requests
import numpy as np
import cv2

# =============================
# PAGE CONFIG
# =============================
st.set_page_config(
    page_title="Deepfake Detector PRO",
    page_icon="🕵️‍♂️",
    layout="wide"
)

# =============================
# BACKGROUND IMAGE
# =============================
page_bg = """
<style>
[data-testid="stAppViewContainer"] > .main {
    background-image: url("https://images.unsplash.com/photo-1526378722446-4a122118538d?auto=format&fit=crop&w=1500&q=80");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}
[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# =============================
# LOTTIE ANIMATION
# =============================
def load_lottie(url):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

lottie_ai = load_lottie("https://assets10.lottiefiles.com/packages/lf20_tnrzlN.json")

# =============================
# TITLE
# =============================
st.markdown("<h1 style='text-align:center;color:#00E5FF;text-shadow:0px 0px 10px black;'>🕵️‍♂️ Deepfake Detector PRO+</h1>",
            unsafe_allow_html=True)
st_lottie(lottie_ai, height=200)

# =============================
# INFO SECTION
# =============================
st.markdown("""
<div style="
background-color:rgba(0,0,0,0.6);
padding:20px;
border-radius:12px;
color:white;
border-left:5px solid #00E5FF;
margin-bottom:20px;">
<h3>🔍 Upload one or multiple images to detect whether they are REAL or AI-generated (Deepfake).</h3>
</div>
""", unsafe_allow_html=True)

# =============================
# LOAD MODEL
# =============================
device = torch.device("cpu")
model = models.resnet18()
num_features = model.fc.in_features
model.fc = torch.nn.Linear(num_features, 2)
model.load_state_dict(torch.load("mini_deepfake_model.pth", map_location=device))
model.eval()

classes = ["Fake", "Real"]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# FACE DETECTION
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# =============================
# UPLOAD SECTION (Combined)
# =============================
st.markdown("## 📤 Upload Image(s)")
files = st.file_uploader("Select one or multiple images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

if files:
    for idx, file in enumerate(files):
        st.markdown(f"### 🖼 Image #{idx+1}")
        st.markdown("---")

        img = Image.open(file).convert("RGB")
        st.image(img, width=300)

        # FACE DETECTION
        np_img = np.array(img)
        gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) > 0:
            st.info(f"🧑 Faces detected: {len(faces)}")

            draw = ImageDraw.Draw(img)
            for (x, y, w, h) in faces:
                draw.rectangle([x, y, x+w, y+h], outline="red", width=3)
            st.image(img, width=300)

        # PREDICTION
        with st.spinner("Analyzing..."):
            img_t = transform(img).unsqueeze(0)

            outputs = model(img_t)
            probs = F.softmax(outputs, dim=1)
            conf, pred_class = torch.max(probs, 1)

        label = classes[pred_class.item()]
        confidence = conf.item() * 100

        # DISPLAY RESULT
        if confidence < 60:
            st.warning(f"⚠ Low Confidence ({confidence:.2f}%) — Not Sure")
        else:
            if label == "Real":
                st.success(f"✨ REAL IMAGE ({confidence:.2f}%)")
            else:
                st.error(f"🔥 FAKE / AI GENERATED ({confidence:.2f}%)")

# =============================
# FOOTER
# =============================
st.markdown("<h4 style='text-align:center;color:white;margin-top:50px;'>© 2025 Rahul Rajput | Deepfake Detector PRO+</h4>",
            unsafe_allow_html=True)
