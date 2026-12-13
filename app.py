import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Prediksi Harga Rumah", page_icon="🏠", layout="wide")


@st.cache_resource
def muat_model():
    """Memuat model yang sudah dilatih (tanpa training ulang)."""
    paket = joblib.load("rumah_model.joblib")
    df = pd.read_csv("data_rumah.csv")
    return df, paket


df, paket = muat_model()
model = paket["model"]
FITUR = paket["fitur"]
TARGET = paket["target"]
X_test, y_test = paket["X_test"], paket["y_test"]
y_pred = model.predict(X_test)


def rupiah(juta):
    """Format nilai juta rupiah, mis. 1041.2 -> Rp 1,04 miliar."""
    if abs(juta) >= 1000:
        return f"Rp {juta / 1000:,.2f} miliar".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"Rp {juta:,.0f} juta".replace(",", ".")


st.title("🏠 Prediksi Harga Rumah dengan Linear Regression")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Data", "Eksplorasi", "Model & Evaluasi", "Prediksi Harga"]
)

# ---------------- TAB 1: DATA ----------------
with tab1:
    st.subheader("Dataset Harga Rumah")
    st.write(f"Jumlah data: **{len(df)}** baris | Jumlah kolom: **{df.shape[1]}**")
    st.dataframe(df, use_container_width=True)
    st.subheader("Keterangan Kolom")
    st.markdown(
        "- **luas_m2**: luas rumah (m²)\n"
        "- **kamar**: jumlah kamar tidur\n"
        "- **kamar_mandi**: jumlah kamar mandi\n"
        "- **usia_rumah**: umur rumah (tahun)\n"
        "- **jarak_kota_km**: jarak dari pusat kota (km)\n"
        "- **harga_juta**: harga rumah (juta rupiah), **target yang diprediksi**"
    )
    st.subheader("Statistik Deskriptif")
    st.dataframe(df.describe().T.round(2), use_container_width=True)

# ---------------- TAB 2: EKSPLORASI ----------------
with tab2:
    st.subheader("Distribusi Harga Rumah")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.hist(df[TARGET], bins=30, color="steelblue", edgecolor="white")
    ax.set_xlabel("Harga rumah (juta rupiah)")
    ax.set_ylabel("Frekuensi")
    st.pyplot(fig)
    st.caption(f"Skewness: {df[TARGET].skew():.2f} (dekat 0 = distribusi hampir simetris)")

    st.subheader("Korelasi Tiap Variabel dengan Harga")
    korelasi = df.corr()[TARGET].drop(TARGET).sort_values()
    fig2, ax2 = plt.subplots(figsize=(8, 3.8))
    ax2.barh(korelasi.index, korelasi.values,
             color=["tomato" if v < 0 else "steelblue" for v in korelasi.values])
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.set_xlabel("Korelasi")
    st.pyplot(fig2)
    st.dataframe(korelasi.round(2).rename("Korelasi").to_frame().T,
                 use_container_width=True)

    st.subheader("Hubungan Tiap Variabel dengan Harga")
    fig3, axes = plt.subplots(2, 3, figsize=(14, 7))
    for a, f in zip(axes.ravel(), FITUR):
        a.scatter(df[f], df[TARGET], s=8, alpha=0.5, color="teal")
        a.set_xlabel(f)
        a.set_ylabel(TARGET)
        a.set_title(f"{f} vs {TARGET}")
    for a in axes.ravel()[len(FITUR):]:
        a.axis("off")
    plt.tight_layout()
    st.pyplot(fig3)

# ---------------- TAB 3: MODEL & EVALUASI ----------------
with tab3:
    st.subheader("Evaluasi pada Data Uji (20%)")
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", f"{mae:.2f} juta")
    c2.metric("MSE", f"{mse:,.1f}")
    c3.metric("RMSE", f"{rmse:.2f} juta")
    c4.metric("R²", f"{r2:.4f}")
    st.caption(f"Rata-rata kesalahan sekitar {mae / df[TARGET].mean() * 100:.1f}% "
               f"dari rata-rata harga ({df[TARGET].mean():,.0f} juta). "
               f"Data latih: {len(df) - len(X_test)} | Data uji: {len(X_test)}")

    st.subheader("Actual vs Predicted")
    fig4, ax4 = plt.subplots(figsize=(5.5, 5.5))
    ax4.scatter(y_test, y_pred, alpha=0.6, color="steelblue", label="Data uji")
    batas = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax4.plot(batas, batas, color="red", linestyle="--", label="Prediksi sempurna")
    ax4.set_xlabel("Harga aktual (juta rupiah)")
    ax4.set_ylabel("Harga prediksi (juta rupiah)")
    ax4.grid(alpha=0.3)
    ax4.legend()
    st.pyplot(fig4)

    st.subheader("Koefisien Model")
    koef = pd.DataFrame({"Variabel": FITUR, "Koefisien": model.coef_}).round(4)
    st.dataframe(koef, use_container_width=True, hide_index=True)
    persamaan = f"Harga = {model.intercept_:.4f}"
    for n, k in zip(FITUR, model.coef_):
        persamaan += f" {'+' if k >= 0 else '-'} {abs(k):.4f}×{n}"
    st.code(persamaan)
    st.caption("Koefisien positif: harga naik saat variabel naik (variabel lain tetap). "
               "Besar koefisien tidak bisa langsung dibaca sebagai tingkat kepentingan "
               "karena satuan tiap variabel berbeda.")

    st.subheader("Contoh Prediksi pada Data Uji")
    hasil = pd.DataFrame({"Harga Aktual (juta)": y_test.values,
                          "Harga Prediksi (juta)": y_pred})
    hasil["Selisih (juta)"] = hasil["Harga Prediksi (juta)"] - hasil["Harga Aktual (juta)"]
    st.dataframe(hasil.head(10).round(2), use_container_width=True)

# ---------------- TAB 4: PREDIKSI ----------------
with tab4:
    st.subheader("Prediksi Harga Rumah")
    st.write("Atur karakteristik rumah, lalu lihat estimasi harganya.")
    k1, k2 = st.columns(2)
    luas = k1.slider("Luas rumah (m²)", int(df.luas_m2.min()), int(df.luas_m2.max()),
                     int(df.luas_m2.median()))
    jarak = k2.slider("Jarak ke pusat kota (km)", float(df.jarak_kota_km.min()),
                      float(df.jarak_kota_km.max()), float(round(df.jarak_kota_km.median(), 1)), 0.1)
    k3, k4, k5 = st.columns(3)
    kamar = k3.slider("Jumlah kamar tidur", int(df.kamar.min()), int(df.kamar.max()),
                      int(df.kamar.median()))
    kamar_mandi = k4.slider("Jumlah kamar mandi", int(df.kamar_mandi.min()),
                            int(df.kamar_mandi.max()), int(df.kamar_mandi.median()))
    usia = k5.slider("Usia rumah (tahun)", int(df.usia_rumah.min()),
                     int(df.usia_rumah.max()), int(df.usia_rumah.median()))

    data_baru = pd.DataFrame([{
        "luas_m2": luas, "kamar": kamar, "kamar_mandi": kamar_mandi,
        "usia_rumah": usia, "jarak_kota_km": jarak,
    }])[FITUR]
    harga = float(model.predict(data_baru)[0])
    st.success(f"Estimasi harga: **{rupiah(harga)}** ({harga:,.1f} juta rupiah)")
    st.caption(f"Perkiraan rentang (± MAE {mae:.0f} juta): "
               f"{rupiah(max(harga - mae, 0))} sampai {rupiah(harga + mae)}")
    st.dataframe(data_baru, use_container_width=True, hide_index=True)
