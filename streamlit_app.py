import streamlit as st

# Konfigurasi umum aplikasi
st.set_page_config(
    page_title="Analisis Sentimen IndoBERT",
    page_icon=":bar_chart:",
    layout="wide",
)

# Definisi halaman-halaman
about_page = st.Page(
    "about_me.py",
    title="Profil Aplikasi",
    icon=":material/info:",
    default=True,
)

dashboard_page = st.Page(
    "dashboard.py",
    title="Analisis Sentimen & Wordcloud",
    icon=":material/leaderboard:",
)

evaluation_page = st.Page(
    "evaluation.py",
    title="Pemodelan & Evaluasi",
    icon=":material/insights:",
)

# Navigation (menu di sidebar)
pg = st.navigation(
    {
        "Informasi Umum": [about_page],
        "Analisis": [dashboard_page, evaluation_page],
    }
)

# Jalankan halaman yang terpilih
pg.run()
