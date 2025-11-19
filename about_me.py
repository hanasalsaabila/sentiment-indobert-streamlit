import streamlit as st

st.title("About Me")

st.write(
    """\
Halo! 👋

Ini adalah aplikasi **Analisis Sentimen** menggunakan **IndoBERT** 
yang dibuat untuk keperluan skripsi.

Di halaman **Dashboard Sentimen** kamu bisa melihat:
- Data mentah hasil scraping dari `skripsi.csv`
- Teks yang sudah melalui proses pembersihan (cleaning)
- Hasil klasifikasi sentimen (positive / neutral / negative)
- Visualisasi distribusi sentimen

Silakan pindah ke tab *Dashboard Sentimen* di sidebar untuk melihat hasil analisis.
"""
)
