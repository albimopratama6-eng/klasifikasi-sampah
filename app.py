import hashlib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="Pilah Sampah", page_icon="♻️", layout="wide")

INFO = [("🔋 Baterai", "Berbahaya"), ("🍌 Sisa makanan", "Organik"),
        ("📦 Kardus", "Anorganik"), ("👕 Pakaian/kain", "Anorganik"),
        ("🍾 Kaca", "Anorganik"), ("🥫 Logam/kaleng", "Anorganik"),
        ("📄 Kertas", "Anorganik"), ("🧴 Plastik", "Anorganik"),
        ("👟 Sepatu/sandal", "Anorganik"), ("🗑️ Sampah lain", "Residu")]

# kategori: (warna, ikon, contoh, cara membuang)
KATEGORI = {
    "Organik": ("#2e7d32", "🌿", "Sisa makanan, daun",
                ["Tiriskan airnya", "Pisahkan dari plastik", "Jadikan kompos"]),
    "Anorganik": ("#b7791f", "♻️", "Plastik, kertas, kaca, logam",
                  ["Kosongkan dan bersihkan", "Keringkan", "Setor ke bank sampah"]),
    "Berbahaya": ("#c62828", "⚠️", "Baterai, elektronik, obat",
                  ["Jangan dibakar atau dibongkar", "Simpan terpisah", "Serahkan ke pengumpul limbah B3"]),
    "Residu": ("#546e7a", "🗑️", "Popok, tisu kotor",
               ["Bungkus rapat", "Buang ke tempat sampah residu"])}

st.session_state.setdefault("riwayat", {})


@st.cache_resource
def muat():
    return tf.keras.models.load_model("model.keras", compile=False)


def kartu(warna, isi):
    gaya = f"border-top:6px solid {warna};background:{warna}1f;padding:16px;"
    gaya += "border-radius:12px;margin-bottom:12px;min-height:130px"
    st.markdown(f'<div style="{gaya}">{isi}</div>', unsafe_allow_html=True)


gaya = "background:#1b5e20;color:#fff;padding:32px;border-radius:18px;margin-bottom:20px"
judul = '<h1 style="color:#fff;margin:0">♻️ Pilah Sampah</h1>'
sub = "<p style='margin:8px 0 0'>Foto sampahnya, kenali jenisnya, buang dengan benar.</p>"
st.markdown(f'<div style="{gaya}">{judul}{sub}</div>', unsafe_allow_html=True)

for kolom, (nama, (warna, ikon, contoh, _)) in zip(st.columns(4), KATEGORI.items()):
    with kolom:
        kartu(warna, f"<h3>{ikon} {nama}</h3><small>{contoh}</small>")

cek, panduan, riwayat, tentang = st.tabs(
    ["🔍 Cek sampah", "📘 Panduan", "🕘 Riwayat", "ℹ️ Tentang"])

with cek:
    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        cara = st.radio("Sumber foto", ["Unggah", "Kamera"], horizontal=True)
        if cara == "Kamera":
            foto = st.camera_input("Ambil foto satu benda")
        else:
            foto = st.file_uploader("Pilih foto satu benda",
                                    type=["jpg", "jpeg", "png", "webp", "jfif"])
        st.info("Tips: satu benda saja, latar polos, cahaya terang.")
        if foto:
            img = ImageOps.exif_transpose(Image.open(foto)).convert("RGB")
            st.image(img, width="stretch")
    with kanan:
        if not foto:
            st.write("Hasil akan muncul di sini setelah Anda memasukkan foto.")
        else:
            x = tf.image.resize(np.array(img), (224, 224))[None]
            with st.spinner("Menganalisis..."):
                p = muat().predict(x, verbose=0)[0]
            jenis, kat = INFO[p.argmax()]
            warna, ikon, _, langkah = KATEGORI[kat]
            if p.max() < 0.7:
                st.warning(f"Belum yakin (mungkin {jenis}). Coba foto lebih dekat.")
            else:
                kartu(warna, f"<h2>{jenis}</h2>Kategori: <b>{ikon} {kat}</b>")
                st.subheader("Cara membuang")
                for i, teks in enumerate(langkah, 1):
                    st.write(f"{i}. {teks}")
                kunci = hashlib.md5(foto.getvalue()).hexdigest()
                st.session_state.riwayat[kunci] = (jenis, kat)
            st.subheader("Kemungkinan teratas")
            for i in p.argsort()[::-1][:3]:
                st.progress(float(p[i]), text=f"{INFO[i][0]}: {p[i]:.0%}")

with panduan:
    for nama, (_, ikon, contoh, langkah) in KATEGORI.items():
        with st.expander(f"{ikon} {nama}"):
            st.write(f"Contoh: {contoh}")
            for teks in langkah:
                st.write(f"- {teks}")

with riwayat:
    data = list(st.session_state.riwayat.values())
    if not data:
        st.write("Belum ada riwayat. Cek satu foto dulu.")
    else:
        for kolom, nama in zip(st.columns(4), KATEGORI):
            kolom.metric(nama, sum(k == nama for _, k in data))
        st.table([{"Sampah": j, "Kategori": k} for j, k in data])
        if st.button("Hapus riwayat"):
            st.session_state.riwayat = {}
            st.rerun()

with tentang:
    st.write("Model CNN (MobileNetV2, transfer learning) yang mengenali 10 jenis sampah.")
    st.write("Daun, elektronik, obat, dan popok belum punya kelas sendiri, "
             "jadi hasil untuk benda itu bisa keliru.")

st.caption("Hasil bisa keliru. Periksa kembali, terutama untuk baterai.")
