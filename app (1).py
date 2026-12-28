import runpy
runpy.run_path("app.py", run_name="__main__")

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageOps

st.set_page_config(page_title="Pilah Sampah", page_icon="♻️", layout="wide")

JENIS = [("Baterai", "Berbahaya"), ("Sisa makanan", "Organik"),
         ("Kardus", "Anorganik"), ("Pakaian/kain", "Anorganik"),
         ("Kaca", "Anorganik"), ("Logam/kaleng", "Anorganik"),
         ("Kertas", "Anorganik"), ("Plastik", "Anorganik"),
         ("Sepatu/sandal", "Anorganik"), ("Sampah lain", "Residu")]

# Warna mengikuti tempat sampah di Indonesia: hijau, kuning, merah, abu-abu
TONG = {
    "Organik":   {"warna": "#2f8f4e", "teks": "#ffffff", "tong": "Tong hijau",
                  "langkah": ["Tiriskan airnya", "Pisahkan dari plastik", "Olah jadi kompos"]},
    "Anorganik": {"warna": "#f2b705", "teks": "#14201a", "tong": "Tong kuning",
                  "langkah": ["Kosongkan dan bilas", "Keringkan", "Setor ke bank sampah"]},
    "Berbahaya": {"warna": "#d93a2b", "teks": "#ffffff", "tong": "Tong merah",
                  "langkah": ["Jangan dibakar atau dibongkar", "Simpan terpisah dari sampah lain",
                              "Serahkan ke pengumpul limbah B3"]},
    "Residu":    {"warna": "#6b7580", "teks": "#ffffff", "tong": "Tong abu-abu",
                  "langkah": ["Bungkus rapat", "Buang ke tempat sampah residu"]},
}

KATA_CARI = ["bottle", "can", "paper", "cardboard box", "battery", "food",
             "fruit peel", "shoe", "clothing", "plastic bag", "cup", "trash"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"], .stMarkdown, label, button { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Bricolage Grotesque', sans-serif !important; letter-spacing: -0.02em; }
[data-testid="stAppViewContainer"] { background: #eef1ec; }
[data-testid="stHeader"] { background: transparent; }
.hero { background: #14201a; color: #f4f7f2; border-radius: 22px; padding: 36px 36px 0 36px;
        overflow: hidden; margin-bottom: 22px; }
.hero h1 { color: #f4f7f2; font-size: clamp(2rem, 5vw, 3.4rem); line-height: 1.02; margin: 0 0 10px 0; max-width: 14em; }
.hero p { color: #b9c7bd; max-width: 34em; margin: 0 0 26px 0; font-size: 1.05rem; }
.rak { display: flex; gap: 14px; align-items: flex-end; }
.tong { flex: 1; border-radius: 12px 12px 0 0; padding: 0 12px 14px 12px; min-height: 92px;
        position: relative; margin-top: 14px; display: flex; flex-direction: column; justify-content: flex-end; }
.tong::before { content: ""; position: absolute; left: -4px; right: -4px; top: -12px; height: 14px;
                border-radius: 8px 8px 2px 2px; background: inherit; filter: brightness(0.86); }
.tong b { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.15rem; }
.tong small { opacity: .85; }
.laci { border-radius: 14px; overflow: hidden; background: #fff; margin-bottom: 14px; }
.laci .kepala { padding: 12px 16px; display: flex; justify-content: space-between; align-items: baseline; }
.laci .kepala b { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.15rem; }
.laci .kepala span { font-size: 1.8rem; font-weight: 800; font-family: 'Bricolage Grotesque', sans-serif; }
.laci .isi { padding: 12px 16px 16px 16px; min-height: 64px; color: #14201a; }
.chip { display: inline-block; background: #eef1ec; border-radius: 999px; padding: 4px 12px;
        margin: 0 6px 6px 0; font-size: .92rem; }
.kosong { color: #8a948d; font-size: .92rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def muat_klasifikasi():
    return tf.keras.models.load_model("model.keras", compile=False)


@st.cache_resource
def muat_yolo():
    try:
        from ultralytics import YOLOWorld
        y = YOLOWorld("yolov8s-worldv2.pt")
        y.set_classes(KATA_CARI)
        return y, None
    except Exception as e:
        return None, str(e)[:300]


def warna_hex(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def analisis(img, conf, banyak):
    klas = muat_klasifikasi()
    W, H = img.size
    kotak = []
    if banyak:
        yolo, _ = muat_yolo()
        r = yolo.predict(img, conf=conf, iou=0.4, agnostic_nms=True,
                         verbose=False, imgsz=640)[0].boxes
        urut = sorted(zip(r.conf.tolist(), r.xyxy.tolist()), reverse=True)[:12]
        kotak = [k for _, k in urut if (k[2] - k[0]) * (k[3] - k[1]) > 0.004 * W * H]
    if not kotak:
        kotak = [(0, 0, W, H)]
    potongan = []
    for k in kotak:
        px, py = (k[2] - k[0]) * 0.05, (k[3] - k[1]) * 0.05
        area = (max(0, k[0] - px), max(0, k[1] - py), min(W, k[2] + px), min(H, k[3] + py))
        potongan.append(np.array(img.crop(area).resize((224, 224))).astype("float32"))
    P = klas.predict(np.stack(potongan), verbose=0)
    hasil = []
    for no, (k, p) in enumerate(zip(kotak, P), 1):
        jenis, kat = JENIS[int(p.argmax())]
        hasil.append({"no": no, "jenis": jenis, "kat": kat,
                      "yakin": float(p.max()), "kotak": k})
    return hasil


def gambar_hasil(img, hasil):
    out = img.copy()
    d = ImageDraw.Draw(out)
    tebal = max(3, img.size[0] // 200)
    for h in hasil:
        ragu = h["yakin"] < 0.6
        warna = (255, 255, 255) if ragu else warna_hex(TONG[h["kat"]]["warna"])
        d.rectangle(h["kotak"], outline=warna, width=tebal)
        x, y = h["kotak"][0], h["kotak"][1]
        ukuran = max(18, img.size[0] // 28)
        d.rectangle((x, y, x + ukuran * 1.4, y + ukuran * 1.3), fill=warna)
        d.text((x + 6, y + 2), str(h["no"]), fill=(20, 32, 26), font_size=ukuran)
    return out


# ---------- Tampilan ----------
rak = "".join(
    f'<div class="tong" style="background:{v["warna"]};color:{v["teks"]}">'
    f'<b>{k}</b><small>{v["tong"]}</small></div>' for k, v in TONG.items())
st.markdown(f"""
<div class="hero">
  <h1>Pilah sampahmu dalam satu foto</h1>
  <p>Foto beberapa sampah sekaligus. Setiap benda dikenali lalu diarahkan ke tong yang tepat.</p>
  <div class="rak">{rak}</div>
</div>""", unsafe_allow_html=True)

pilah, panduan, tentang = st.tabs(["Pilah sampah", "Panduan membuang", "Tentang"])

with pilah:
    kiri, kanan = st.columns([1, 1.15], gap="large")
    with kiri:
        mode = st.radio("Mode", ["Banyak benda", "Satu benda"], horizontal=True)
        banyak = mode == "Banyak benda"
        if banyak and muat_yolo()[0] is None:
            st.warning("Deteksi banyak benda belum bisa dimuat di server ini. "
                       "Aplikasi memakai mode satu benda.")
            banyak = False
        conf = st.slider("Kepekaan deteksi", 0.05, 0.50, 0.15, 0.05,
                         help="Turunkan jika ada benda terlewat, naikkan jika kotak terlalu banyak.",
                         disabled=not banyak)
        sumber = st.radio("Sumber foto", ["Unggah", "Kamera"], horizontal=True)
        if sumber == "Kamera":
            foto = st.camera_input("Ambil foto")
        else:
            foto = st.file_uploader("Pilih foto", type=["jpg", "jpeg", "png", "webp", "jfif"])
        st.caption("Tips: foto dari atas, latar polos, benda tidak saling menumpuk.")

    with kanan:
        if not foto:
            st.markdown("#### Hasil muncul di sini")
            st.write("Masukkan foto, lalu tiap benda akan diberi nomor dan masuk ke tongnya.")
        else:
            img = ImageOps.exif_transpose(Image.open(foto)).convert("RGB")
            with st.spinner("Mencari dan mengenali sampah..."):
                hasil = analisis(img, conf, banyak)
            st.image(gambar_hasil(img, hasil), width="stretch")
            st.caption("Kotak putih berarti model belum yakin.")

    if foto:
        st.subheader(f"{len(hasil)} benda ditemukan")
        if any(h["kat"] == "Berbahaya" and h["yakin"] >= 0.6 for h in hasil):
            st.error("Ada sampah berbahaya. Pisahkan dari sampah lain.")
        for kolom, (kat, v) in zip(st.columns(4), TONG.items()):
            isi = [h for h in hasil if h["kat"] == kat and h["yakin"] >= 0.6]
            chip = "".join(f'<span class="chip">{h["no"]}. {h["jenis"]} {h["yakin"]:.0%}</span>'
                           for h in isi) or '<span class="kosong">Kosong</span>'
            kolom.markdown(
                f'<div class="laci"><div class="kepala" style="background:{v["warna"]};color:{v["teks"]}">'
                f'<b>{kat}</b><span>{len(isi)}</span></div><div class="isi">{chip}</div></div>',
                unsafe_allow_html=True)
        ragu = [h for h in hasil if h["yakin"] < 0.6]
        if ragu:
            nomor = ", ".join(str(h["no"]) for h in ragu)
            st.info(f"Belum yakin untuk nomor {nomor}. Coba foto lebih dekat atau satu per satu.")

with panduan:
    kol = st.columns(2)
    for i, (kat, v) in enumerate(TONG.items()):
        langkah = "".join(f"<li>{s}</li>" for s in v["langkah"])
        kol[i % 2].markdown(
            f'<div class="laci"><div class="kepala" style="background:{v["warna"]};color:{v["teks"]}">'
            f'<b>{kat}</b><span style="font-size:1rem">{v["tong"]}</span></div>'
            f'<div class="isi"><ol>{langkah}</ol></div></div>', unsafe_allow_html=True)

with tentang:
    st.write("Aplikasi ini memakai dua model. YOLO-World mencari letak setiap benda, "
             "lalu model CNN (MobileNetV2) mengenali jenisnya dari 10 kelas.")
    st.write("Daun, elektronik, obat, dan popok belum punya kelas sendiri, "
             "jadi hasil untuk benda itu bisa keliru. Hasil bisa meleset, terutama untuk "
             "baterai, jadi periksa kembali sebelum membuang.")
