import streamlit as st
import torch
import timm
import json
from PIL import Image
from torchvision import transforms
from pathlib import Path

# === Paths ===
BASE_DIR = Path(__file__).resolve().parent
# Try outputs/ first, else root
META_PATH = BASE_DIR / "outputs" / "model_meta.json"
MODEL_PATH = BASE_DIR / "outputs" / "best_dr_model.pth"
if not META_PATH.exists():
    META_PATH = BASE_DIR / "model_meta.json"
if not MODEL_PATH.exists():
    MODEL_PATH = BASE_DIR / "best_dr_model.pth"

# --- Page Config ---
st.set_page_config(page_title="Diabetic Retinopathy Detection", page_icon="👁️", layout="centered")

# --- Custom CSS ---
st.markdown("""
    <style>
        .reportview-container {
            background-color: #f7f9fc;
        }
        h1 {
            text-align: center;
            color: #0D1B2A;
        }
        .stImage img {
            border-radius: 10px;
            border: 2px solid #5DAE49;
        }
    </style>
""", unsafe_allow_html=True)

# --- Load model metadata ---
if not META_PATH.exists():
    st.error(f"Metadata file not found at {META_PATH}")
    st.stop()

with open(META_PATH, "r") as f:
    meta = json.load(f)

# --- Load model (cached) ---
@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(meta["model_name"], pretrained=False, num_classes=meta["num_classes"])
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model, device

model, device = load_model()

# --- Define transforms ---
transform = transforms.Compose([
    transforms.Resize((meta["img_size"], meta["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# --- Title & Description ---
st.title("👁️ Diabetic Retinopathy Detection")
st.markdown("<p style='text-align:center;font-size:18px;'>Upload a retina image to predict the DR stage with AI assistance.</p>", unsafe_allow_html=True)
st.write("---")

# --- File Uploader ---
uploaded_file = st.file_uploader("📤 Upload Retina Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="🩺 Uploaded Retina Image", use_column_width=True)

    # Preprocess
    img_tensor = transform(image).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        pred_class = torch.argmax(probs).item()

    # --- Results ---
    st.write("---")
    st.markdown(f"<h2 style='color:#5DAE49;text-align:center;'>Prediction: {meta['class_names'][pred_class]}</h2>", unsafe_allow_html=True)
    st.subheader("Confidence Scores")

    # Confidence Progress Bars
    for i, p in enumerate(probs):
        st.progress(float(p))
        st.write(f"**{meta['class_names'][i]}**: {p.item()*100:.2f}%")

    # Footer
    st.write("---")
    st.markdown("<p style='text-align:center;font-size:14px;color:gray;'>Developed with ❤️ using Streamlit & PyTorch</p>", unsafe_allow_html=True)
