"""Simple Streamlit app for airplane detection using YOLOv8."""
import streamlit as st
from ultralytics import YOLO
from PIL import Image


def load_model():
    """Load YOLOv8 model with caching to avoid reloading on every run."""
    return YOLO('yolov8n.pt')


model = load_model()

st.title("Deteksi Pesawat dengan YOLO")

uploaded_file = st.file_uploader(
    "Unggah gambar (format: jpg, jpeg, png)", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    results = model(image, classes=[4])  # 4 adalah indeks kelas 'airplane' di COCO
    annotated_frame = results[0].plot()  # hasil visualisasi
    st.image(annotated_frame, caption="Hasil Deteksi", use_column_width=True)
else:
    st.write("Silakan unggah gambar untuk mendeteksi pesawat.")

