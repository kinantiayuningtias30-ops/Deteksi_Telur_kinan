import streamlit as st
from ultralytics import YOLO
import numpy as np
from PIL import Image

# Load model
model = YOLO("model/best.pt")

# Config
st.set_page_config(page_title="Deteksi Telur", layout="centered")

# Judul
st.markdown("## 🥚 Deteksi Telur")
st.caption("Upload gambar untuk melihat hasil deteksi")

# Upload
file = st.file_uploader("Upload gambar", type=["jpg","png","jpeg"])

# ===============================
# PROSES
# ===============================
if file:
    image = Image.open(file)
    img_np = np.array(image)

    # tampilkan asli
    st.image(image, caption="Gambar Asli", use_column_width=True)

    st.divider()  # pemisah (biar beda dari yang lain)

    # deteksi
    results = model(img_np)
    result_img = results[0].plot()

    # tampilkan hasil
    st.image(result_img, caption="Hasil Deteksi", use_column_width=True)

    # info simpel di bawah
    boxes = results[0].boxes
    total = len(boxes) if boxes is not None else 0

    st.markdown(f"**Jumlah telur terdeteksi: {total}**")