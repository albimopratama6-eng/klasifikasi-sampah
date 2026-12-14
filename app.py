import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

INFO = [("Baterai", "Berbahaya"), ("Sisa makanan/organik", "Organik"),
        ("Kardus", "Anorganik"), ("Pakaian/kain", "Anorganik"),
        ("Kaca", "Anorganik"), ("Logam/kaleng", "Anorganik"),
        ("Kertas", "Anorganik"), ("Plastik", "Anorganik"),
        ("Sepatu/sandal", "Anorganik"), ("Sampah lain", "Residu")]

@st.cache_resource
def muat():
    return tf.keras.models.load_model("model.keras", compile=False)

st.title("Klasifikasi Sampah")
foto = st.file_uploader("Ambil atau pilih foto sampah",
                        type=["jpg", "jpeg", "png", "webp", "jfif"])
if foto:
    img = ImageOps.exif_transpose(Image.open(foto)).convert("RGB")
    st.image(img)
    x = tf.image.resize(np.array(img), (224, 224))[None]
    p = muat().predict(x, verbose=0)[0]
    jenis, kategori = INFO[p.argmax()]
    if p.max() < 0.7:
        st.warning(f"Belum yakin (mungkin {jenis}). Coba foto lebih dekat.")
    else:
        st.success(f"{jenis} | Kategori: {kategori} | {p.max():.0%}")
