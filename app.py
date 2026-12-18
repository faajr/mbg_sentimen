from pathlib import Path
import pickle
import re
import string
import warnings

import matplotlib.pyplot as plt
import streamlit as st
import sklearn
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory


# -------------------------------------------------------------------
# PAGE CONFIG & DESIGN
# -------------------------------------------------------------------
st.set_page_config(
    page_title="MBG Sentiment | Analisis Komentar",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #172b3a;
        --muted: #647789;
        --line: #e5ebf0;
        --surface: #ffffff;
        --canvas: #f4f7f9;
        --accent: #087e78;
        --accent-soft: #e6f4f2;
    }
    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(244,247,249,.92); }
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: var(--ink); }
    .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }
    h1, h2, h3 { color: var(--ink); letter-spacing: -0.035em; }
    p, label, li { color: #405568; }
    .eyebrow {
        color: var(--accent); font-size: .76rem; font-weight: 750;
        letter-spacing: .12em; text-transform: uppercase; margin-bottom: .45rem;
    }
    .hero-title { font-size: clamp(2rem, 4vw, 3.1rem); line-height: 1.08;
        font-weight: 780; color: var(--ink); margin: 0; }
    .hero-copy { color: var(--muted); font-size: 1.02rem; max-width: 720px;
        margin-top: .7rem; }
    .section-label { color: var(--muted); font-size: .78rem; font-weight: 700;
        letter-spacing: .09em; text-transform: uppercase; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid var(--line); border-radius: 14px;
        padding: 16px 18px; box-shadow: 0 2px 8px rgba(20,40,60,.025);
    }
    div[data-testid="stMetricLabel"] { color: var(--muted); }
    div[data-testid="stMetricValue"] { color: var(--ink); font-weight: 750; }
    .result-card {
        background: white; border: 1px solid var(--line); border-radius: 16px;
        padding: 22px 24px; margin: 12px 0;
    }
    .result-kicker { color: var(--muted); font-size: .78rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: .08em; }
    .result-word { font-size: 2rem; font-weight: 800; letter-spacing: -.04em;
        margin-top: 5px; }
    .positive { color: #087e55; }
    .negative { color: #bd3c45; }
    .neutral { color: #536b83; }
    .small-note { color: var(--muted); font-size: .86rem; }
    .sidebar-heading { font-size: .78rem; text-transform: uppercase;
        letter-spacing: .1em; color: var(--muted); font-weight: 750; }
    .stTextArea textarea {
        background: #fff !important; color: var(--ink) !important;
        border: 1px solid #d7e0e7 !important; border-radius: 12px !important;
        line-height: 1.6; padding: 14px !important;
    }
    .stTextArea textarea:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 2px rgba(8,126,120,.12) !important;
    }
    .stButton > button, .stFormSubmitButton > button {
        background: var(--accent) !important; color: white !important;
        border: 1px solid var(--accent) !important; border-radius: 10px !important;
        font-weight: 700 !important; min-height: 44px; padding: 0 22px;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background: #066a65 !important; border-color: #066a65 !important;
    }
    [data-testid="stAlert"] { border-radius: 10px; }
    hr { border-color: var(--line); }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------
# PROJECT INFORMATION
# -------------------------------------------------------------------
INFO_DATASET = "Komentar YouTube – Program MBG"
INFO_JUMLAH = "5.935 komentar"
INFO_MODEL = "Random Forest + TF-IDF"
INFO_ACCURACY = "67,54%"
INFO_SUMBER = "YouTube (scraping komentar)"
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"


# -------------------------------------------------------------------
# RESOURCES
# -------------------------------------------------------------------
@st.cache_resource
def get_sastrawi_tools():
    stemmer = StemmerFactory().create_stemmer()
    stopword = StopWordRemoverFactory().create_stop_word_remover()
    return stemmer, stopword


@st.cache_resource
def load_models():
    """Load model artifacts and return a readable error instead of crashing."""
    if not MODEL_PATH.is_file() or not VECTORIZER_PATH.is_file():
        missing = []
        if not MODEL_PATH.is_file():
            missing.append("model.pkl")
        if not VECTORIZER_PATH.is_file():
            missing.append("vectorizer.pkl")
        return None, None, f"File model tidak ditemukan: {', '.join(missing)}"

    try:
        with MODEL_PATH.open("rb") as file:
            model = pickle.load(file)
        with VECTORIZER_PATH.open("rb") as file:
            vectorizer = pickle.load(file)
        return model, vectorizer, None
    except Exception as exc:
        return None, None, (
            f"{type(exc).__name__}: {exc}"
        )


@st.cache_data(show_spinner=False)
def clean_and_stem(raw_text):
    """Keep the preprocessing sequence aligned with the original project."""
    text = str(raw_text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.encode("ascii", "ignore").decode("ascii").strip()

    stemmer, stopword = get_sastrawi_tools()
    text = stopword.remove(text)
    return stemmer.stem(text)


def predict_sentiment(raw_text, model, vectorizer):
    processed = clean_and_stem(raw_text)
    if not processed:
        return None, None, processed

    matrix = vectorizer.transform([processed])
    prediction = model.predict(matrix)[0]
    probabilities = model.predict_proba(matrix)[0]
    return prediction, probabilities, processed


# -------------------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-heading">MBG SENTIMENT</div>', unsafe_allow_html=True)
    st.markdown("## Ruang analisis")
    page = st.radio(
        "Navigasi",
        ["Analisis", "Tentang & panduan"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown('<div class="sidebar-heading">INFORMASI DATASET</div>', unsafe_allow_html=True)
    st.markdown(f"**Dataset**  \n{INFO_DATASET}")
    st.markdown(f"**Jumlah data**  \n{INFO_JUMLAH}")
    st.markdown(f"**Algoritma**  \n{INFO_MODEL}")
    st.markdown(f"**Akurasi evaluasi**  \n{INFO_ACCURACY}")
    st.markdown(f"**Sumber**  \n{INFO_SUMBER}")
    st.markdown("[Lihat sumber data](https://s.id/5QP31)")
    st.divider()
    st.caption("Prototipe analisis sentimen komentar publik tentang Program Makan Bergizi Gratis.")


# -------------------------------------------------------------------
# MAIN: ANALYSIS
# -------------------------------------------------------------------
if page == "Analisis":
    st.markdown('<div class="eyebrow">Natural language processing · Indonesia</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">Analisis Sentimen MBG</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-copy">Baca kecenderungan opini dalam komentar masyarakat. '
        'Masukkan satu komentar, lalu sistem akan mengelompokkannya ke sentimen positif, '
        'negatif, atau netral.</p>',
        unsafe_allow_html=True,
    )
    st.write("")

    model, vectorizer, model_error = load_models()
    if model_error:
        st.error("Model belum berhasil dimuat. Fitur prediksi dinonaktifkan agar aplikasi tidak berhenti dengan traceback.")
        st.markdown("**Detail teknis**")
        st.code(model_error, language="text")
        if "tree" in model_error.lower() or "dtype" in model_error.lower() or "pickle" in model_error.lower():
            st.warning(
                "Indikasi kuat: file `model.pkl` dibuat dengan versi scikit-learn yang berbeda "
                "dari versi di environment Streamlit. Samakan versi scikit-learn dengan versi "
                "saat training, atau latih ulang lalu simpan ulang model dan vectorizer."
            )
        st.markdown("**Langkah pengecekan**")
        st.markdown(
            "1. Buka notebook training dan cek versi `sklearn` saat model disimpan.\n"
            "2. Tambahkan versi tersebut ke `requirements.txt`, misalnya `scikit-learn==X.Y.Z`.\n"
            "3. Pastikan `model.pkl` dan `vectorizer.pkl` berasal dari proses training yang sama.\n"
            "4. Commit ketiga file yang sesuai ke repository, lalu reboot aplikasi Streamlit."
        )
        st.caption(f"Versi scikit-learn saat ini: {sklearn.__version__}")
    else:
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Komentar dalam dataset", INFO_JUMLAH)
        with col_b:
            st.metric("Model klasifikasi", "Random Forest")
        with col_c:
            st.metric("Akurasi evaluasi", INFO_ACCURACY)

        st.write("")
        st.markdown("### Uji satu komentar")
        st.caption("Hasil merupakan prediksi model, bukan penilaian kebenaran isi komentar.")
        with st.form("sentiment_form", clear_on_submit=False):
            user_input = st.text_area(
                "Teks komentar",
                placeholder="Contoh: Program makan bergizi ini sangat membantu anak-anak di sekolah.",
                height=145,
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button("Analisis sentimen", use_container_width=True)

        if submitted:
            if not user_input.strip():
                st.warning("Masukkan komentar terlebih dahulu.")
            else:
                try:
                    with st.spinner("Membersihkan teks dan menjalankan model..."):
                        prediction, probabilities, processed = predict_sentiment(
                            user_input, model, vectorizer
                        )

                    if prediction is None:
                        st.warning("Teks tidak memiliki kata yang tersisa setelah proses pembersihan.")
                    else:
                        label = str(prediction).strip().lower()
                        if label in ("positive", "positif"):
                            display_label, tone = "Positif", "positive"
                        elif label in ("negative", "negatif"):
                            display_label, tone = "Negatif", "negative"
                        else:
                            display_label, tone = "Netral", "neutral"

                        confidence = float(max(probabilities)) * 100
                        left, right = st.columns([1, 1.35], gap="large")
                        with left:
                            st.markdown(
                                f'<div class="result-card"><div class="result-kicker">Prediksi model</div>'
                                f'<div class="result-word {tone}">{display_label}</div>'
                                f'<p class="small-note">Skor probabilitas kelas terpilih</p>'
                                f'<h2 style="margin:0;color:#172b3a">{confidence:.1f}%</h2></div>',
                                unsafe_allow_html=True,
                            )
                        with right:
                            st.markdown("#### Distribusi probabilitas")
                            classes = list(model.classes_)
                            values = [float(value) * 100 for value in probabilities]
                            color_map = {
                                "positive": "#16865f", "positif": "#16865f",
                                "negative": "#c64d55", "negatif": "#c64d55",
                                "neutral": "#6c8298", "netral": "#6c8298",
                            }
                            colors = [color_map.get(str(c).lower(), "#087e78") for c in classes]
                            fig, ax = plt.subplots(figsize=(6.2, 2.8))
                            fig.patch.set_facecolor("#ffffff")
                            ax.set_facecolor("#ffffff")
                            bars = ax.barh([str(c).capitalize() for c in classes], values, color=colors, height=0.48)
                            ax.set_xlim(0, 108)
                            ax.set_xlabel("Probabilitas (%)", color="#647789")
                            ax.tick_params(axis="both", colors="#405568", labelsize=9, length=0)
                            ax.spines[["top", "right", "left"]].set_visible(False)
                            ax.spines["bottom"].set_color("#e5ebf0")
                            ax.grid(axis="x", color="#e9eef2", linewidth=0.8)
                            ax.set_axisbelow(True)
                            for bar, value in zip(bars, values):
                                ax.text(value + 1.2, bar.get_y() + bar.get_height()/2,
                                        f"{value:.1f}%", va="center", color="#405568", fontsize=9)
                            plt.tight_layout()
                            st.pyplot(fig, use_container_width=True)
                            plt.close(fig)

                        with st.expander("Lihat teks setelah preprocessing"):
                            st.write(processed)
                except Exception as exc:
                    st.error("Prediksi gagal dijalankan. Periksa kesesuaian model, vectorizer, dan pipeline preprocessing.")
                    st.code(f"{type(exc).__name__}: {exc}", language="text")


# -------------------------------------------------------------------
# ABOUT & USER GUIDE
# -------------------------------------------------------------------
else:
    st.markdown('<div class="eyebrow">Dokumentasi singkat</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">Tentang aplikasi</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-copy">Aplikasi ini mengklasifikasikan komentar YouTube terkait '
        'Program Makan Bergizi Gratis (MBG) menggunakan pendekatan machine learning.</p>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown("### Cara menggunakan")
    st.markdown(
        "1. Buka menu **Analisis**.\n"
        "2. Tempel atau ketik satu komentar berbahasa Indonesia.\n"
        "3. Klik **Analisis sentimen**.\n"
        "4. Baca label prediksi dan distribusi probabilitasnya.\n"
        "5. Buka bagian preprocessing bila ingin melihat teks setelah pembersihan."
    )
    st.info(
        "Catatan metodologis: probabilitas model bukan jaminan bahwa prediksi benar. "
        "Akurasi 67,54% adalah nilai evaluasi yang tercantum pada informasi proyek, "
        "bukan akurasi untuk setiap komentar."
    )
    st.markdown("### Metode yang digunakan")
    st.markdown(
        "- **Representasi teks:** TF-IDF\n"
        "- **Klasifikasi:** Random Forest\n"
        "- **Preprocessing:** pembersihan teks, stopword removal, dan stemming Sastrawi\n"
        "- **Sumber data:** komentar YouTube"
    )
    st.markdown("### Batasan")
    st.markdown(
        "Model mempelajari pola dari dataset proyek. Bahasa sarkasme, konteks percakapan, "
        "singkatan, dan istilah baru dapat memengaruhi hasil klasifikasi."
    )

st.divider()
st.caption("MBG Sentiment Analysis · Hasil prediksi bersifat indikatif dan bergantung pada kualitas dataset serta model.")
