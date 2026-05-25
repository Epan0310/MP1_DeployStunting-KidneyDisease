"""
app.py — MediScan AI: Flask Backend
====================================
Mendukung dua fitur prediksi:
  1. /predict         → Prediksi stunting balita (KNN)
  2. /predict_disease → Deteksi Gagal Ginjal Kronis (KNN)

Struktur file model yang dibutuhkan:
  - model_knn_stunting.pkl
  - scaler_stunting.pkl
  - model_knn_disease.pkl
  - scaler_disease.pkl
"""

import json
import numpy as np
from flask import Flask, render_template, request
import joblib

# ============================================================
# 1. INISIALISASI APLIKASI FLASK
# ============================================================
app = Flask(__name__)


# ============================================================
# 2. LOAD SEMUA MODEL & SCALER
#    Dibungkus try/except agar server tetap jalan walau
#    salah satu model belum tersedia.
# ============================================================
try:
    model_stunting  = joblib.load('model_knn_stunting.pkl')
    scaler_stunting = joblib.load('scaler_stunting.pkl')
    print("[OK] Model & scaler stunting berhasil dimuat.")
except Exception as e:
    model_stunting  = None
    scaler_stunting = None
    print(f"[WARN] Gagal muat model stunting: {e}")

try:
    model_disease  = joblib.load('model_knn_disease.pkl')
    scaler_disease = joblib.load('scaler_disease.pkl')
    print("[OK] Model & scaler disease (Ginjal) berhasil dimuat.")
except Exception as e:
    model_disease  = None
    scaler_disease = None
    print(f"[WARN] Gagal muat model disease: {e}")


# ============================================================
# 3. KONSTANTA / MAPPING LABEL
# ============================================================

# Label hasil prediksi stunting
STUNTING_LABEL = {
    0: "Normal",
    1: "Sangat Pendek",
    2: "Pendek",
    3: "Tinggi",
}

# Label hasil prediksi penyakit ginjal kronis (berdasarkan LabelEncoder Colab)
# 0 = ckd (Chronic Kidney Disease), 1 = notckd (Normal)
DISEASE_LABEL = {
    0: "Terdeteksi Sakit Ginjal Kronis (CKD)",
    1: "Ginjal Anda Normal / Sehat",
}

# Rekomendasi & saran berdasarkan status Ginjal
DISEASE_INFO = {
    "Terdeteksi Sakit Ginjal Kronis (CKD)": {
        "status_class": "sangat-pendek",  # Merah di UI
        "rekomendasi": "Indikasi klinis menunjukkan gejala Chronic Kidney Disease (CKD).",
        "saran": "Segera konsultasikan ke dokter spesialis penyakit dalam (Nefrologi). Batasi konsumsi garam, protein berlebih, dan hindari obat-obatan tanpa resep dokter.",
    },
    "Ginjal Anda Normal / Sehat": {
        "status_class": "normal",  # Hijau di UI
        "rekomendasi": "Fungsi ginjal Anda saat ini terdeteksi dalam batas normal.",
        "saran": "Pertahankan pola hidup sehat dengan minum air putih yang cukup (minimal 2 liter sehari), batasi makanan cepat saji, dan rutin berolahraga.",
    },
}

# Info default bila label tidak ditemukan di mapping
DEFAULT_DISEASE_INFO = {
    "status_class": "normal",
    "rekomendasi": "Gagal membaca hasil analisis laboratorium.",
    "saran": "Pastikan data klinis yang diisi valid dan lakukan pemeriksaan ulang.",
}


# ============================================================
# 4. ROUTE: Halaman Utama
# ============================================================
@app.route("/")
def home():
    """Tampilkan halaman utama tanpa hasil prediksi."""
    return render_template("index.html", active_tab="stunting")


# ============================================================
# 5. ROUTE: Prediksi Stunting
# ============================================================
@app.route("/predict", methods=["POST"])
def predict():
    """Menerima data form stunting, validasi, lalu prediksi dengan model KNN."""
    if model_stunting is None or scaler_stunting is None:
        return render_template(
            "index.html",
            prediction_text="Model stunting belum tersedia.",
            status_class="error",
            rekomendasi="Hubungi administrator sistem.",
            saran="File model_knn_stunting.pkl atau scaler_stunting.pkl tidak ditemukan.",
            active_tab="stunting",
        )

    try:
        umur   = float(request.form["umur"])
        jk_str = request.form["Jenis_kelamin"]
        tinggi = float(request.form["tinggi"])

        if umur < 0 or umur > 35:
            return render_template(
                "index.html",
                prediction_text="Umur tidak valid!",
                status_class="error",
                rekomendasi="Umur harus antara 0 hingga 35 bulan.",
                saran="Masukkan umur anak dalam rentang 0–35 bulan.",
                active_tab="stunting",
            )

        if tinggi < 45 or tinggi > 110:
            return render_template(
                "index.html",
                prediction_text="Tinggi badan tidak valid!",
                status_class="error",
                rekomendasi="Tinggi harus antara 45 cm dan 110 cm.",
                saran="Pastikan pengukuran tinggi badan sudah benar.",
                active_tab="stunting",
            )

        jk = 1 if jk_str == "laki-laki" else 0

        fitur_raw    = np.array([[umur, jk, tinggi]])
        fitur_scaled = scaler_stunting.transform(fitur_raw)

        prediksi     = model_stunting.predict(fitur_scaled)
        kode_hasil   = int(prediksi[0])
        label_hasil  = STUNTING_LABEL.get(kode_hasil, f"Kode #{kode_hasil}")

        status_map = {
            "Normal":       ("normal",        "Pertumbuhan anak berada pada kategori normal.",
                             "Pertahankan pola makan sehat, aktivitas fisik, dan waktu istirahat cukup."),
            "Pendek":       ("pendek",        "Pertumbuhan anak sedikit di bawah rata-rata.",
                             "Berikan makanan bergizi seimbang, susu, protein, dan lakukan pemeriksaan rutin."),
            "Sangat Pendek":("sangat-pendek", "Anak memerlukan perhatian khusus terhadap pertumbuhannya.",
                             "Segera konsultasikan ke dokter atau ahli gizi dan perbaiki pola makan."),
            "Tinggi":       ("tinggi",        "Pertumbuhan anak berada di atas rata-rata — bagus!",
                             "Tetap jaga pola hidup sehat dan nutrisi agar pertumbuhan tetap optimal."),
        }

        status_class, rekomendasi, saran = status_map.get(label_hasil, ("normal", "-", "-"))

        return render_template(
            "index.html",
            prediction_text=f"Hasil: {label_hasil}",
            status_class=status_class,
            rekomendasi=rekomendasi,
            saran=saran,
            active_tab="stunting",
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text="Kesalahan Sistem",
            status_class="error",
            rekomendasi=f"Terjadi kesalahan: {str(e)}",
            saran="Pastikan semua kolom terisi dengan benar, lalu coba lagi.",
            active_tab="stunting",
        )


# ============================================================
# 6. ROUTE: Prediksi Penyakit Ginjal (Sesuai 7 Fitur Colab Baru)
# ============================================================
@app.route("/predict_disease", methods=["POST"])
def predict_disease():
    """
    Menerima 7 data klinis laboratorium ginjal dari form web,
    lalu memprediksi status ginjal (CKD / Normal) menggunakan KNN.
    """
    if model_disease is None or scaler_disease is None:
        return render_template(
            "index.html",
            prediction_text="Model ginjal belum tersedia.",
            status_class="error",
            rekomendasi="Hubungi administrator sistem.",
            saran="File model_knn_disease.pkl atau scaler_disease.pkl tidak ditemukan.",
            active_tab="disease",
        )

    try:
        # ---- Ambil 7 Fitur Klinis dari Form HTML ----
        age = float(request.form["age"])
        bp  = float(request.form["bp"])
        sg  = float(request.form["sg"])
        al  = float(request.form["al"])
        su  = float(request.form["su"])
        
        # Mapping rbc & pc ke angka sesuai training (abnormal=0, normal=1)
        rbc = 1 if request.form["rbc"].strip().lower() == "normal" else 0
        pc  = 1 if request.form["pc"].strip().lower() == "normal" else 0

        # ---- Buat Array & Lakukan Scaling ----
        # Urutan array HARUS pas: ['age', 'bp', 'sg', 'al', 'su', 'rbc', 'pc']
        fitur_raw    = np.array([[age, bp, sg, al, su, rbc, pc]])
        fitur_scaled = scaler_disease.transform(fitur_raw)

        # ---- Prediksi Menggunakan Model KNN Ginjal ----
        prediksi      = model_disease.predict(fitur_scaled)
        kode_hasil    = int(prediksi[0])
        nama_penyakit = DISEASE_LABEL.get(kode_hasil, f"Status #{kode_hasil}")

        # ---- Ambil Info Teks Rekomendasi & Saran ----
        info = DISEASE_INFO.get(nama_penyakit, DEFAULT_DISEASE_INFO)

        return render_template(
            "index.html",
            prediction_text=f"{nama_penyakit}",
            status_class=info["status_class"],
            rekomendasi=info["rekomendasi"],
            saran=info["saran"],
            active_tab="disease",  # Mengunci tab agar tetap aktif di Deteksi Penyakit setelah di-submit
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text="Kesalahan Sistem Lab",
            status_class="error",
            rekomendasi=f"Terjadi kesalahan input data: {str(e)}",
            saran="Pastikan seluruh angka laboratorium diisi dengan benar tanpa teks lambang.",
            active_tab="disease",
        )


# ============================================================
# 7. JALANKAN SERVER
# ============================================================
if __name__ == "__main__":
    app.run(debug=True)