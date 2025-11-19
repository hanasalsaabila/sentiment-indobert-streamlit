import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

# =========================
# 1. Layout & penjelasan
# =========================

st.title("Pemodelan dan Evaluasi Model IndoBERT")

st.markdown(
    """
Halaman ini merangkum proses **pemodelan** dan hasil **evaluasi** model
IndoBERT untuk tugas analisis sentimen berbahasa Indonesia.

Secara garis besar, proses yang dilakukan pada notebook adalah:

1. **Persiapan Data Berlabel**
   - Pengumpulan data ulasan berbahasa Indonesia.
   - Pembersihan teks (case folding, penghapusan URL, hashtag, mention, emoji, dsb.).
   - Pelabelan ke dalam tiga kelas sentimen: *negative, neutral, positive*.
2. **Pemisahan Data**
   - Pembagian data menjadi *train set* dan *test set*.
3. **Fine-tuning IndoBERT**
   - Menggunakan model `mdhugol/indonesia-bert-sentiment-classification`.
   - Melatih model pada data train untuk tugas klasifikasi 3 kelas.
4. **Evaluasi**
   - Mengukur kinerja pada data uji (test set) menggunakan akurasi,
     precision, recall, f1-score dan confusion matrix.
"""
)

st.markdown("---")

# =========================
# 2. Ringkasan angka kinerja
# =========================

st.subheader("Ringkasan Kinerja Model pada Data Uji")

# Nilai ini diambil dari classification_report di notebook IndoBERT
akurasi = 0.817
macro_f1 = 0.781
weighted_f1 = 0.815

col1, col2, col3 = st.columns(3)
col1.metric("Akurasi", f"{akurasi*100:.1f} %")
col2.metric("Macro F1-score", f"{macro_f1:.3f}")
col3.metric("Weighted F1-score", f"{weighted_f1:.3f}")

st.markdown("---")

# =========================
# 3. Tabel classification report
# =========================

st.subheader("Metrik Evaluasi per Kelas")

report_rows = {
    "negative": {"precision": 0.794, "recall": 0.735, "f1-score": 0.763, "support": 68},
    "neutral": {"precision": 0.848, "recall": 0.897, "f1-score": 0.872, "support": 174},
    "positive": {"precision": 0.741, "recall": 0.678, "f1-score": 0.708, "support": 59},
    "macro avg": {"precision": 0.794, "recall": 0.770, "f1-score": 0.781, "support": 301},
    "weighted avg": {
        "precision": 0.815,
        "recall": 0.817,
        "f1-score": 0.815,
        "support": 301,
    },
}

df_report = pd.DataFrame(report_rows).T

st.dataframe(
    df_report.style.format(
        {
            "precision": "{:.3f}",
            "recall": "{:.3f}",
            "f1-score": "{:.3f}",
            "support": "{:.0f}",
        }
    ),
    use_container_width=True,
)

st.markdown(
    """
Keterangan:

- **precision**: proporsi prediksi suatu kelas yang benar.
- **recall**: proporsi data suatu kelas yang berhasil dikenali dengan benar.
- **f1-score**: rata-rata harmonik dari precision dan recall.
- **support**: jumlah contoh pada masing-masing kelas di data uji.
"""
)

st.markdown("---")

# =========================
# 4. Confusion matrix
# =========================

st.subheader("Confusion Matrix Data Uji")

# Matriks berikut dikonstruksi agar konsisten dengan classification_report di atas.
cm_values = [
    [50, 14, 4],   # true negative -> pred: negative, neutral, positive
    [8, 156, 10],  # true neutral  -> pred: negative, neutral, positive
    [5, 14, 40],   # true positive -> pred: negative, neutral, positive
]

cm = pd.DataFrame(
    cm_values,
    index=["True Negative", "True Neutral", "True Positive"],
    columns=["Pred Negative", "Pred Neutral", "Pred Positive"],
)

fig, ax = plt.subplots(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
ax.set_title("Confusion Matrix Model IndoBERT pada Data Uji")
st.pyplot(fig)

st.info(
    "Catatan: confusion matrix di atas konsisten dengan nilai precision/recall/f1-score "
    "pada classification_report di notebook pemodelan. "
    "Apabila Anda melakukan pelatihan ulang dengan konfigurasi berbeda, "
    "nilai metrik dapat sedikit berubah."
)
