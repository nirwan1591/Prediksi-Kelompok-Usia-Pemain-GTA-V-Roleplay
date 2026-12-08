"""
Aplikasi Prediksi Kelompok Usia Pemain GTA V Roleplay (Tugas Besar Part 3).
Model = Logistic Regression hasil Part 2, diekspor dari Colab ke JSON
(models/model_usia_gta5rp.json). Inferensi memakai numpy murni, sehingga
TIDAK bergantung pada versi scikit-learn.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "models" / "model_usia_gta5rp.json"

FEATURE_INFO = {  # nama tampilan, keterangan, min, max, step
    "jam_main_favorit": ("Jam main favorit", "Jam (0-23) yang paling sering dipakai bermain.", 0.0, 23.0, 1.0),
    "rata_lama_sesi_jam": ("Rata-rata lama sesi (jam)", "Durasi rata-rata satu sesi bermain.", 0.0, 24.0, 0.5),
    "persen_sesi_akhir_pekan": ("Sesi di akhir pekan (%)", "Persentase sesi pada Sabtu/Minggu.", 0.0, 100.0, 1.0),
    "rata_panjang_pesan": ("Rata-rata panjang pesan chat", "Rata-rata panjang pesan chat in-game.", 0.0, None, 1.0),
    "singkatan_gaul_per100": ("Singkatan gaul per 100 kata", "Frekuensi singkatan/slang dalam chat.", 0.0, None, 0.5),
    "emoji_per100": ("Emoji per 100 kata", "Frekuensi emoji dalam chat.", 0.0, None, 0.5),
    "rasio_tanda_baca": ("Rasio tanda baca", "Proporsi tanda baca dalam chat.", 0.0, None, 0.01),
    "umur_akun_hari": ("Umur akun (hari)", "Sudah berapa hari akun dibuat.", 0.0, None, 1.0),
    "jumlah_laporan": ("Jumlah laporan", "Berapa kali pemain dilaporkan.", 0.0, None, 1.0),
    "usia_pengakuan": ("Usia pengakuan (tahun)", "Usia yang diakui pemain sendiri (belum terverifikasi).", 0.0, None, 1.0),
}
GROUP_NOTE = {
    "<17": "Pemain kemungkinan **di bawah 17 tahun**.",
    "17-24": "Pemain kemungkinan berusia **17-24 tahun**.",
    "25+": "Pemain kemungkinan berusia **25 tahun ke atas**.",
}

st.set_page_config(page_title="Prediksi Usia Pemain GTA V RP", page_icon="🎮", layout="wide")


class LogRegModel:
    """Pengganti Pipeline sklearn: impute median -> RobustScaler -> OneHot -> Logistic Regression."""

    def __init__(self, p):
        self.p = p
        self.classes = p["classes"]
        self.num = p["num_features"]
        self.cat = p["cat_features"]
        self.median = np.array(p["num_impute"], dtype=float)
        self.center = np.array(p["scaler_center"], dtype=float)
        self.scale = np.array(p["scaler_scale"], dtype=float)
        self.cats = p["cat_categories"]
        self.cat_fill = p["cat_impute"]
        self.coef = np.array(p["coef"], dtype=float)
        self.intercept = np.array(p["intercept"], dtype=float)

    def _design(self, df):
        x = df[self.num].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        x = np.where(np.isnan(x), self.median, x)
        x = (x - self.center) / self.scale
        blocks = [x]
        for c, cats, fill in zip(self.cat, self.cats, self.cat_fill):
            v = df[c].astype(object).where(df[c].notna(), fill).to_numpy()
            blocks.append(np.array([[1.0 if str(val) == str(k) else 0.0 for k in cats] for val in v]))
        return np.hstack(blocks)

    def predict_proba(self, df):
        z = self._design(df) @ self.coef.T + self.intercept
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, df):
        proba = self.predict_proba(df)
        return [self.classes[i] for i in proba.argmax(axis=1)], proba


@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    if not MODEL_PATH.exists():
        return None
    return LogRegModel(json.loads(MODEL_PATH.read_text(encoding="utf-8")))


st.title("🎮 Prediksi Kelompok Usia Pemain GTA V Roleplay")
st.caption("Tugas Besar Machine Learning - Part 3 | Model klasifikasi dari Part 2 (perilaku bermain & gaya chat)")

model = load_model()
if model is None:
    st.error("File model belum ditemukan. Letakkan `model_usia_gta5rp.json` (hasil dari Colab) di folder `models/`.")
    st.stop()

meta = model.p
with st.sidebar:
    st.header("Tentang Model")
    st.write(f"**Algoritma:** {meta.get('model_name', 'Logistic Regression')}")
    if "params" in meta:
        st.write(f"**Parameter:** {meta['params']}")
    st.write("**Kelas target:** " + ", ".join(model.classes))
    st.write(f"**Jumlah fitur:** {len(model.num) + len(model.cat)}")
    for k, label in [("f1_test", "F1-macro (test)"), ("acc_test", "Akurasi (test)")]:
        if k in meta:
            st.write(f"**{label}:** {meta[k]:.3f}")
    st.info("Hasil prediksi bersifat estimasi statistik, bukan penentu usia sebenarnya.")

tab1, tab2, tab3 = st.tabs(["🔮 Prediksi Tunggal", "📄 Prediksi Massal (CSV)", "ℹ️ Panduan Fitur"])

with tab1:
    with st.form("form_prediksi"):
        cols = st.columns(3)
        vals = {}
        for i, c in enumerate(model.num):
            label, help_, lo, hi, step = FEATURE_INFO.get(c, (c, "", 0.0, None, 0.1))
            rng = ""
            if "num_min" in meta:
                rng = f" Rentang data latih: {meta['num_min'][i]:.2f} - {meta['num_max'][i]:.2f}."
            with cols[i % 3]:
                vals[c] = st.number_input(label, min_value=lo, max_value=hi,
                                          value=float(round(model.median[i], 3)), step=step,
                                          help=help_ + rng, key=f"in_{c}")
        for j, c in enumerate(model.cat):
            with cols[(len(model.num) + j) % 3]:
                vals[c] = st.selectbox(c.replace("_", " ").capitalize(), model.cats[j], key=f"in_{c}")
        unknown = st.multiselect(
            "Fitur yang datanya tidak diketahui (diganti median oleh model)",
            [c for c in model.num if c in meta.get("num_has_missing", [])],
            format_func=lambda c: FEATURE_INFO.get(c, (c,))[0],
        )
        ok = st.form_submit_button("Prediksi Kelompok Usia", type="primary", width="stretch")

    if ok:
        row = {c: (np.nan if c in unknown else v) for c, v in vals.items()}
        labels, proba = model.predict(pd.DataFrame([row]))
        st.success(f"### Prediksi: **{labels[0]}**")
        st.write(GROUP_NOTE.get(labels[0], ""))
        dist = pd.Series(proba[0], index=model.classes).sort_values(ascending=False)
        st.subheader("Tingkat keyakinan model")
        st.bar_chart(dist)
        st.dataframe(dist.rename("Probabilitas").map("{:.1%}".format), width="stretch")

with tab2:
    st.write("Unggah CSV berisi kolom fitur yang sama dengan dataset (kolom `id_pemain`, "
             "`usia_terverifikasi`, dan `kelompok_usia` boleh ada dan akan diabaikan).")
    tpl = pd.DataFrame([{**{c: round(model.median[i], 3) for i, c in enumerate(model.num)},
                         **{c: model.cats[j][0] for j, c in enumerate(model.cat)}}])
    st.download_button("⬇️ Unduh template CSV", tpl.to_csv(index=False).encode(), "template_input.csv", "text/csv")
    up = st.file_uploader("Unggah file CSV", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        missing = [c for c in model.num + model.cat if c not in data.columns]
        if missing:
            st.error(f"Kolom berikut tidak ada di file: {missing}")
        else:
            labels, proba = model.predict(data)
            out = data.copy()
            out["prediksi_kelompok_usia"] = labels
            out["keyakinan"] = proba.max(axis=1).round(3)
            st.dataframe(out, width="stretch")
            st.bar_chart(out["prediksi_kelompok_usia"].value_counts())
            if "kelompok_usia" in data.columns:
                st.metric("Akurasi terhadap kolom kelompok_usia",
                          f"{(out['prediksi_kelompok_usia'] == data['kelompok_usia']).mean():.1%}")
            st.download_button("⬇️ Unduh hasil prediksi", out.to_csv(index=False).encode(),
                               "hasil_prediksi.csv", "text/csv")

with tab3:
    st.write("Fitur yang dipakai model (`usia_terverifikasi` sengaja **tidak** dipakai karena menyebabkan data leakage):")
    st.dataframe(pd.DataFrame(
        [{"Kolom": c, "Nama": FEATURE_INFO.get(c, (c, ""))[0], "Keterangan": FEATURE_INFO.get(c, (c, ""))[1]}
         for c in model.num] +
        [{"Kolom": c, "Nama": c.capitalize(), "Keterangan": "Pilihan: " + ", ".join(map(str, model.cats[j]))}
         for j, c in enumerate(model.cat)]), hide_index=True, width="stretch")
