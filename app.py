import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Klasifikasi Penyakit Padi", page_icon="🌾", layout="centered")

# --- SIDEBAR: PENGATURAN & INFORMASI ---
st.sidebar.title("⚙️ Pengaturan Sistem")
pilihan_model = st.sidebar.radio("Pilih Arsitektur Model:", ("MobileNetV3-Large", "EfficientNet-B0"), index=0)

st.sidebar.markdown("---")
st.sidebar.title("ℹ️ Informasi Dataset")
st.sidebar.write("**Total Data:** 2.628 citra")
st.sidebar.write("**Jumlah Kelas:** 6 Jenis Kondisi")
st.sidebar.write("- Bacterial Leaf Blight\n- Brown Spot\n- Healthy\n- Leaf Blast\n- Leaf Scald\n- Narrow Brown Spot")
st.sidebar.success("**Akurasi:** 95.83% (MobileNetV3)")

# --- FUNGSI LOAD MODEL (ANTI-ERROR) ---
@st.cache_resource
def load_model_lokal(nama_model):
    if nama_model == "MobileNetV3-Large":
        base = tf.keras.applications.MobileNetV3Large(input_shape=(224, 224, 3), include_top=False, weights=None)
        file_bobot = 'mobilenetv3_large_best.weights.h5'
    else:
        base = tf.keras.applications.EfficientNetB0(input_shape=(224, 224, 3), include_top=False, weights=None)
        file_bobot = 'efficientnet_b0_best.weights.h5'
        
    model = tf.keras.Sequential([
        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(6, activation='softmax')
    ])
    model.build((None, 224, 224, 3))
    model.load_weights(file_bobot)
    return model

# Panggil fungsi muat model
model = load_model_lokal(pilihan_model)
daftar_kelas = ['Bacterial Leaf Blight', 'Brown Spot', 'Healthy', 'Leaf Blast', 'Leaf Scald', 'Narrow Brown Spot']

# --- TAMPILAN UTAMA ---
st.title("🌾 Aplikasi Deteksi Penyakit Daun Padi")
st.write("Silakan unggah foto daun padi untuk melihat hasil klasifikasi.")

file_unggahan = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"])

if file_unggahan is not None:
    # 1. Tampilkan Gambar
    gambar = Image.open(file_unggahan).convert('RGB')
    st.image(gambar, caption="Gambar yang diunggah", use_container_width=True)
    
    with st.spinner(f"Memproses dengan {pilihan_model}..."):
        # 2. Preprocessing
        img_resized = gambar.resize((224, 224))
        img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
        img_array = np.expand_dims(img_array, axis=0)
        
        if pilihan_model == "MobileNetV3-Large":
            img_array = tf.keras.applications.mobilenet_v3.preprocess_input(img_array)
        else:
            img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)
            
        # 3. Prediksi
        prediksi = model.predict(img_array)
        akurasi = np.max(prediksi[0]) * 100
        hasil_nama = daftar_kelas[np.argmax(prediksi[0])]

    st.markdown("---")
    
    # --- LOGIKA THRESHOLD 70% ---
    if akurasi >= 70.0:
        st.success(f"**Hasil Klasifikasi:** {hasil_nama}")
        st.info(f"**Tingkat Keyakinan:** {akurasi:.2f}%")
    else:
        st.warning(f"⚠️ Keyakinan Rendah ({akurasi:.2f}%). Sistem mencurigai kualitas gambar kurang baik.")
        if st.checkbox("Saya yakin ini gambar daun padi. Tampilkan hasil."):
            st.success(f"**Hasil Klasifikasi:** {hasil_nama}")