import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="Pilah Sampah", page_icon="♻️")

INFO = [("🔋 Baterai", "Berbahaya"), ("🍌 Sisa makanan/organik", "Organik"),
        ("📦 Kardus", "Anorganik"), ("👕 Pakaian/kain", "Anorganik"),
        ("🍾 Kaca", "Anorganik"), ("🥫 Logam/kaleng", "Anorganik"),
        ("📄 Kertas", "Anorganik"), ("🧴 Plastik", "Anorganik"),
        ("👟 Sepatu/sandal", "Anorganik"), ("🗑️ Sampah lain", "Residu")]

GAYA = {
    "Organik":   ("#2e7d32", "Jadikan kompos atau buang ke tempat sampah organik."),
    "Anorganik": ("#f9a825", "Bersihkan, keringkan, lalu pilah untuk didaur ulang atau disumbangkan."),
    "Berbahaya": ("#c62828", "Pisahkan dan serahkan ke tempat pengumpulan limbah B3."),
    "Residu":    ("#546e7a", "Buang ke tempat sampah residu.")}

@st.cache_resource
def muat():
    return tf.keras.models.load_model("model.keras", compile=False)

st.markdown("""<div style="background:linear-gradient(135deg,#1b5e20,#43a047);
padding:28px;border-radius:18px;text-align:center;color:white;margin-bottom:20px">
<h1 style="color:white;margin:0">♻️ Pilah Sampah</h1>
<p style="margin:6px 0 0">Foto sampahnya, kenali jenisnya, buang dengan benar</p>
</div>""", unsafe_allow_html=True)

cara = st.radio("Pilih sumber foto", ["📁 Unggah", "📷 Kamera"], horizontal=True)
if cara == "📷 Kamera":
    foto = st.camera_input("Ambil foto satu benda")
else:
    foto = st.file_uploader("Pilih foto satu benda",
                            type=["jpg", "jpeg", "png", "webp", "jfif"])

if foto:
    img = ImageOps.exif_transpose(Image.open(foto)).convert("RGB")
    kiri, kanan = st.columns(2)
    kiri.image(img, use_container_width=True)
    x = tf.image.resize(np.array(img), (224, 224))[None]
    with st.spinner("Menganalisis..."):
        p = muat().predict(x, verbose=0)[0]
    jenis, kategori = INFO[p.argmax()]
    warna, saran = GAYA[kategori]
    with kanan:
        if p.max() < 0.7:
            st.warning(f"Belum yakin (mungkin {jenis}). Coba foto lebih dekat.")
        else:
            gaya = f"border-left:8px solid {warna};background:{warna}22;"
            gaya += "padding:16px;border-radius:12px"
            isi = f"<h3>{jenis}</h3><p>Kategori: <b>{kategori}</b></p><p>{saran}</p>"
            st.markdown(f'<div style="{gaya}">{isi}</div>', unsafe_allow_html=True)
            st.progress(float(p.max()), text=f"Keyakinan {p.max():.0%}")

st.caption("Hasil bisa keliru. Periksa kembali, terutama untuk baterai.")
