import re
from pathlib import Path

import emoji
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
import torch
from transformers import pipeline
from wordcloud import WordCloud


# =========================
# 1. Fungsi utilitas
# =========================

DATA_PATH = Path(__file__).parent / "skripsi.csv"


def clean_teks(text: str) -> str:
    """
    Membersihkan teks ulasan agar konsisten dengan preprocessing pada notebook IndoBERT.
    """
    if not isinstance(text, str):
        text = str(text)

    # Hilangkan teks sebelum dan termasuk "·"
    text = re.sub(r"^.*?·\s*", "", text)
    # Hapus URL
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    # Hapus hashtag
    text = re.sub(r"#\w+", "", text)
    # Hapus mention
    text = re.sub(r"@\w+", "", text)
    # Hapus frasa "show more"
    text = re.sub(r"(?i)show more", "", text)
    # Hapus isi dalam [brackets]
    text = re.sub(r"\[\s*.*?\s*\]", "", text)
    # Hapus timestamp hh:mm
    text = re.sub(r"\b\d{1,2}:\d{2}\b", "", text)
    # Hapus emoji
    text = emoji.replace_emoji(text, replace="")
    # Hapus karakter non-ASCII
    text = text.encode("ascii", "ignore").decode("ascii")

    # Filter token yang hanya angka / simbol
    tokens = text.split()
    kept = []
    for tok in tokens:
        # buang token yang hanya angka (boleh ada . / k), misal "2", "2.6k", ".6k"
        if re.fullmatch(r"\.?\d+(\.\d+)?k?", tok):
            continue
        # buang token yang hanya simbol
        if re.fullmatch(r"[\-\.\~#]+", tok):
            continue
        kept.append(tok)

    text = " ".join(kept)
    # Lowercase & rapikan spasi
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource(show_spinner=False)
def get_sentiment_pipeline():
    """
    Memuat model IndoBERT sekali saja (cache di level resource).
    """
    device = 0 if torch.cuda.is_available() else -1
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="mdhugol/indonesia-bert-sentiment-classification",
        device=device,
    )
    label_index = {"LABEL_0": "positive", "LABEL_1": "neutral", "LABEL_2": "negative"}
    return sentiment_pipeline, label_index


@st.cache_data(show_spinner=False)
def load_raw_data() -> pd.DataFrame:
    """
    Membaca data mentah hasil scraping dari skripsi.csv.
    """
    df = pd.read_csv(DATA_PATH)
    return df


@st.cache_data(show_spinner=False)
def prepare_and_analyze() -> pd.DataFrame:
    """
    Membaca CSV, melakukan pembersihan teks, dan mengklasifikasikan sentimen dengan IndoBERT.

    Output:
        DataFrame dengan kolom tambahan:
        - cleaned_text
        - label_raw
        - score
        - sentimen
    """
    df = load_raw_data().copy()

    if "full_text" not in df.columns:
        raise KeyError("Kolom 'full_text' tidak ditemukan di skripsi.csv")

    # Cleaning teks
    df["cleaned_text"] = df["full_text"].astype(str).apply(clean_teks)

    # Prediksi sentimen menggunakan IndoBERT
    sentiment_pipeline, label_index = get_sentiment_pipeline()
    texts = df["cleaned_text"].tolist()
    results = sentiment_pipeline(texts, truncation=True)

    df["label_raw"] = [r["label"] for r in results]
    df["score"] = [r["score"] for r in results]
    df["sentimen"] = df["label_raw"].map(label_index)

    return df


def generate_wordcloud(text: str, title: str):
    """
    Membuat dan menampilkan wordcloud dari teks yang diberikan.
    """
    if not text.strip():
        st.info("Teks kosong / belum ada data yang memenuhi kriteria filter.")
        return

    wc = WordCloud(
        width=800,
        height=400,
        background_color="white",
        collocations=False,
    ).generate(text)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(wc, interpolation="bilinear")
    ax.set_title(title)
    ax.axis("off")
    st.pyplot(fig)


# =========================
# 2. Layout halaman
# =========================

st.title("Analisis Sentimen Ulasan Popmart Menggunakan IndoBERT")
st.caption(
    "Halaman ini menyajikan ringkasan hasil analisis sentimen terhadap data scraping "
    "yang tersimpan pada berkas `skripsi.csv`."
)

with st.spinner("Memuat data dan menjalankan model IndoBERT..."):
    df_all = prepare_and_analyze()

# =========================
# 3. Ringkasan utama (KPI)
# =========================

st.subheader("Ringkasan Persebaran Sentimen")

total = len(df_all)
sent_counts = df_all["sentimen"].value_counts().to_dict()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Jumlah Ulasan", total)
col2.metric("Positif", sent_counts.get("positive", 0))
col3.metric("Netral", sent_counts.get("neutral", 0))
col4.metric("Negatif", sent_counts.get("negative", 0))

st.markdown("---")

# =========================
# 4. Visualisasi persebaran sentimen
# =========================

st.subheader("Visualisasi Persebaran Sentimen")

col_chart_1, col_chart_2 = st.columns(2)

order = ["positive", "neutral", "negative"]

with col_chart_1:
    st.markdown("**Distribusi Sentimen (Bar Chart)**")
    fig_bar, ax_bar = plt.subplots(figsize=(5, 4))
    sns.countplot(x="sentimen", data=df_all, order=order, ax=ax_bar)
    ax_bar.set_xlabel("Sentimen")
    ax_bar.set_ylabel("Jumlah Ulasan")
    ax_bar.set_title("Frekuensi Sentimen")
    for p in ax_bar.patches:
        height = int(p.get_height())
        ax_bar.annotate(
            f"{height}",
            (p.get_x() + p.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            xytext=(0, 3),
            textcoords="offset points",
        )
    st.pyplot(fig_bar)

with col_chart_2:
    st.markdown("**Distribusi Sentimen (Pie Chart)**")
    sent_counts_series = df_all["sentimen"].value_counts()
    labels = sent_counts_series.index.tolist()
    sizes = sent_counts_series.values

    fig_pie, ax_pie = plt.subplots(figsize=(5, 4))
    ax_pie.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
    )
    ax_pie.axis("equal")
    ax_pie.set_title("Proporsi Sentimen")
    st.pyplot(fig_pie)

st.markdown("---")

# =========================
# 5. Wordcloud
# =========================

st.subheader("Wordcloud Ulasan")

tab_all, tab_per_sent = st.tabs(["Seluruh Ulasan", "Per Kategori Sentimen"])

with tab_all:
    st.markdown("**Wordcloud Seluruh Ulasan (cleaned_text)**")
    text_all = " ".join(df_all["cleaned_text"].tolist())
    generate_wordcloud(text_all, "Seluruh Ulasan (cleaned_text)")

with tab_per_sent:
    st.markdown("**Wordcloud Berdasarkan Kategori Sentimen**")
    cols_wc = st.columns(3)
    labels_wc = ["positive", "neutral", "negative"]
    titles_wc = ["Positif", "Netral", "Negatif"]

    for col, label, title in zip(cols_wc, labels_wc, titles_wc):
        with col:
            st.markdown(f"**{title}**")
            text_label = " ".join(
                df_all[df_all["sentimen"] == label]["cleaned_text"].tolist()
            )
            generate_wordcloud(text_label, f"Wordcloud Sentimen {title}")

st.markdown("---")

# =========================
# 6. Bukti data ulasan
# =========================

st.subheader("Bukti Data Ulasan")

with st.expander("Penjelasan Struktur Data", expanded=False):
    st.write(
        """
        - **created_at** : waktu tweet/ulasan diambil.
        - **full_text** : teks asli hasil scraping.
        - **cleaned_text** : teks setelah proses pembersihan.
        - **sentimen** : hasil klasifikasi IndoBERT (positive / neutral / negative).
        - **score** : tingkat keyakinan (confidence score) model.
        - **tweet_url** : tautan menuju ulasan asli di platform X (Twitter).
        """
    )

col_filter_1, col_filter_2 = st.columns([2, 1])

with col_filter_1:
    pilihan_sentimen = st.multiselect(
        "Filter berdasarkan kategori sentimen",
        options=["positive", "neutral", "negative"],
        default=["positive", "neutral", "negative"],
    )

with col_filter_2:
    kata_kunci = st.text_input(
        "Pencarian kata kunci pada teks (opsional)",
        value="",
        placeholder="contoh: popmart, antri, harga",
    )

df_filtered = df_all.copy()

if pilihan_sentimen:
    df_filtered = df_filtered[df_filtered["sentimen"].isin(pilihan_sentimen)]

if kata_kunci.strip():
    mask_kw = df_filtered["cleaned_text"].str.contains(
        kata_kunci.strip().lower(), case=False, na=False
    )
    df_filtered = df_filtered[mask_kw]

st.write(f"Menampilkan **{len(df_filtered)}** dari **{total}** ulasan.")

kolom_tampil = [
    "created_at",
    "full_text",
    "cleaned_text",
    "sentimen",
    "score",
    "tweet_url",
]
kolom_tampil = [c for c in kolom_tampil if c in df_filtered.columns]

st.dataframe(df_filtered[kolom_tampil], use_container_width=True)

# Tombol unduh
csv_export = df_filtered.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Unduh Data Tersaring (CSV)",
    data=csv_export,
    file_name="hasil_analisis_sentimen_popmart.csv",
    mime="text/csv",
)
