# 🎮 Prediksi Kelompok Usia Pemain GTA V Roleplay

Aplikasi web (Streamlit) untuk memprediksi `kelompok_usia` (`<17`, `17-24`, `25+`) dari perilaku bermain
dan gaya chat. Model: **Logistic Regression** hasil Tugas Besar Part 2, diekspor dari Google Colab ke
`models/model_usia_gta5rp.json`. Inferensi memakai numpy, jadi **tidak bergantung pada versi scikit-learn**.

## Fitur
- Prediksi tunggal (form + grafik probabilitas)
- Prediksi massal lewat unggah CSV
- Panduan fitur dan info model

## Struktur
```
├── app.py
├── requirements.txt
├── models/model_usia_gta5rp.json   <- hasil ekspor Colab (WAJIB ada)
└── README.md
```

## Menjalankan
```bash
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Buka http://localhost:8501

## Deploy gratis (opsional)
Streamlit Community Cloud -> New app -> pilih repo -> file utama `app.py`.
