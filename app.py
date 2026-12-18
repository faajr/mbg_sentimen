import html
import re
import string
from pathlib import Path

import numpy as np
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

from engine import SentimentEngine

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Sentimen komentar MBG",
    page_icon="🍱",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Tampilan
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;700;800&display=swap');

    :root {
        --steel: #E3E7E8;
        --panel: #F4F5F3;
        --edge: #BFC6C9;
        --ink: #1C2528;
        --muted: #55636A;
        --pos: #357F39;   --pos-tint: #D9EFC9;   /* sayur segar */
        --neu: #E3A21A;   --neu-tint: #FBEBC0;   /* kuning telur */
        --neg: #C73A24;   --neg-tint: #F8D9CE;   /* sambal cabai */
        --focus: #2E6B5B;
    }
    .stApp, .stApp p, .stApp li, .stApp label, .stApp textarea, .stApp button,
    .stApp h1, .stApp h2, .stApp h3, .stApp dl, .stApp summary p, [data-baseweb="tab"],
    .verdict, .verdict-sub, .tray, .cell, .source, .tray-note, .example-hint {
        font-family: 'Schibsted Grotesk', system-ui, -apple-system, 'Segoe UI', sans-serif;
    }
    .stApp { background: var(--steel); }
    .stApp, .stApp p, .stApp li, .stApp label, .stApp summary,
    .stApp [data-testid="stMarkdownContainer"], .stApp h1, .stApp h2, .stApp h3 { color: var(--ink); }
    .stTextArea textarea::placeholder { color: #66757B !important; opacity: 1 !important; }
    .stApp [data-baseweb="tab"], .stApp [data-baseweb="tab"] p { color: var(--muted); }
    .stApp [data-baseweb="tab"][aria-selected="true"], .stApp [data-baseweb="tab"][aria-selected="true"] p { color: var(--ink); }
    .stApp [data-baseweb="tab-border"] { background-color: var(--edge) !important; }
    .stApp [data-testid="stExpander"] { border-color: var(--edge); background: transparent; }
    .stApp [data-testid="stExpander"] summary, .stApp [data-testid="stExpander"] summary p,
    .stApp [data-testid="stExpander"] [data-testid="stMarkdownContainer"] { color: var(--ink); }
    .stApp [data-testid="stExpander"] svg { fill: var(--ink); color: var(--ink); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
    footer, #MainMenu { visibility: hidden; }
    .block-container { max-width: 760px; padding-top: 3rem; padding-bottom: 4rem; }

    h1.page-title {
        font-size: clamp(2.1rem, 5.2vw, 3.2rem); line-height: 1.04;
        font-weight: 800; letter-spacing: -0.035em; margin: 0 0 .9rem; padding: 0;
    }
    .stApp p.lede { font-size: 1.1rem; line-height: 1.55; color: var(--muted); max-width: 34rem; margin: 0 0 1.6rem; }
    h3 { font-weight: 700; letter-spacing: -0.015em; }

    /* tabs */
    .stApp [data-baseweb="tab-list"] { gap: 1.4rem; border-bottom: 1px solid var(--edge); }
    [data-baseweb="tab"] { padding-left: 0; padding-right: 0; font-weight: 500; color: var(--muted); }
    [data-baseweb="tab"][aria-selected="true"] { color: var(--ink); font-weight: 700; }
    [data-baseweb="tab-highlight"] { background: var(--ink) !important; height: 3px; }

    /* tab: selector untuk Streamlit versi baru (react-aria) */
    .stApp [role="tablist"] { gap: 1.4rem; border-bottom: 1px solid var(--edge); }
    .stApp [role="tab"], .stApp [role="tab"] p { color: var(--muted); font-weight: 500; }
    .stApp [role="tab"] { padding-left: 0; padding-right: 0; }
    .stApp [role="tab"][aria-selected="true"], .stApp [role="tab"][aria-selected="true"] p { color: var(--ink); font-weight: 700; }
    .stApp [role="tab"][aria-selected="true"] { border-bottom-color: var(--ink) !important; }
    .stApp [role="tab"] > div:not([data-testid]) { background-color: var(--ink) !important; height: 3px; }
    .stApp [role="tab"]:focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; }

    /* input */
    .stTextArea textarea {
        background: var(--panel) !important; color: var(--ink) !important;
        border: 1.5px solid var(--edge) !important; border-radius: 10px !important;
        font-size: 1.05rem; line-height: 1.6; padding: 14px 16px !important;
    }
    .stTextArea textarea:focus { border-color: var(--focus) !important; box-shadow: 0 0 0 3px rgba(46,107,91,.22) !important; }
    .stTextArea label { display: none; }

    /* tombol */
    .stApp .stButton > button, .stApp .stButton > button p {
        color: var(--ink);
    }
    .stButton > button {
        border-radius: 8px; border: 1.5px solid var(--ink); min-height: 44px;
        background: transparent; color: var(--ink); font-weight: 500; padding: 0 1rem;
    }
    .stButton > button:hover { background: var(--panel); border-color: var(--ink); color: var(--ink); }
    .stButton > button:focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; }
    .stApp .stButton > button[kind="primary"], .stApp .stButton > button[kind="primary"] p { color: #fff; }
    .stButton > button[kind="primary"] { background: var(--ink); color: #fff; font-weight: 700; padding: 0 1.6rem; }
    .stButton > button[kind="primary"]:hover { background: #2C393D; }
    .stApp .example-hint { font-size: .9rem; color: var(--muted); margin: 1.1rem 0 .35rem; }

    /* hasil: nampan */
    .verdict { font-size: clamp(1.6rem, 4vw, 2.15rem); font-weight: 800; letter-spacing: -0.03em;
        line-height: 1.12; margin: 2.2rem 0 .35rem; }
    .stApp .verdict-sub { color: var(--muted); font-size: 1rem; line-height: 1.5; margin: 0 0 1.2rem; max-width: 36rem; }
    .tray {
        display: flex; gap: 8px; padding: 10px; background: #CBD1D4;
        border: 2px solid #AEB6BA; border-radius: 22px;
        box-shadow: inset 0 2px 0 rgba(255,255,255,.55);
    }
    .cell {
        flex: 1 1 0; min-width: 4.6rem; min-height: 128px; border-radius: 12px; padding: 12px 14px;
        display: flex; flex-direction: column; justify-content: space-between;
        color: var(--ink); transition: flex-grow .5s ease;
    }
    .cell .name { font-size: .92rem; font-weight: 500; }
    .cell .pct { white-space: nowrap; font-size: 1.5rem; font-weight: 800; letter-spacing: -0.02em; }
    .cell.top .name { font-weight: 700; }
    .cell.top .pct { font-size: 2.1rem; }
    .cell.neg { background: var(--neg-tint); } .cell.neg.top { background: var(--neg); color: #fff; }
    .cell.neu { background: var(--neu-tint); } .cell.neu.top { background: var(--neu); color: var(--ink); }
    .cell.pos { background: var(--pos-tint); } .cell.pos.top { background: var(--pos); color: #fff; }
    .stApp .tray-note { font-size: .88rem; color: var(--muted); margin: .8rem 0 1.4rem; }
    .stApp .source { border-left: 3px solid var(--edge); padding: .1rem 0 .1rem .9rem; color: var(--muted);
        font-size: .95rem; margin: 2rem 0 .6rem; overflow-wrap: anywhere; }

    /* tentang */
    dl.facts { display: grid; grid-template-columns: 9.5rem 1fr; gap: 1rem 1.5rem; margin: 1.4rem 0 .5rem; }
    dl.facts dt { font-weight: 700; }
    dl.facts dd { margin: 0; line-height: 1.6; max-width: 34rem; }
    dl.facts a { color: var(--ink); }
    table.stats { border-collapse: collapse; width: 100%; max-width: 34rem; margin: .6rem 0 .3rem; font-size: .98rem; }
    .stApp table.stats, .stApp table.stats th, .stApp table.stats td { font-family: 'Schibsted Grotesk', system-ui, sans-serif; }
    .stApp table.stats th, .stApp table.stats td {
        text-align: left; padding: .55rem .9rem .55rem 0; background: transparent;
        border: 0; border-bottom: 1px solid var(--edge);
    }
    table.stats th { font-weight: 700; color: var(--ink); }
    table.stats td.num, table.stats th.num { text-align: right; padding-right: 1rem; font-variant-numeric: tabular-nums; }
    .stApp .caption { font-size: .92rem; color: var(--muted); max-width: 34rem; line-height: 1.55; margin: .9rem 0 0; }
    .stApp h3 { margin-top: 2.2rem; }
    ol.guide { padding-left: 1.3rem; line-height: 1.65; max-width: 34rem; margin: .8rem 0 1.6rem; }
    ol.guide li { padding-left: .3rem; margin-bottom: .5rem; }
    .guide-block { max-width: 34rem; line-height: 1.65; }
    @media (max-width: 560px) { dl.facts { grid-template-columns: 1fr; gap: .15rem; } dl.facts dd { margin-bottom: 1rem; } }
    @media (max-width: 560px) { .cell { padding: 10px; min-width: 4.4rem; } .cell .pct { font-size: 1.25rem; } .cell.top .pct { font-size: 1.8rem; } }
    @media (prefers-reduced-motion: reduce) { .cell { transition: none; } }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Model & pra-pemrosesan
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model…")
def load_engine():
    return SentimentEngine(BASE_DIR)


@st.cache_resource(show_spinner=False)
def get_sastrawi():
    return StemmerFactory().create_stemmer(), StopWordRemoverFactory().create_stop_word_remover()


@st.cache_data(show_spinner=False)
def preprocess(raw: str) -> str:
    """Urutan sama dengan notebook training."""
    text = str(raw).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.encode("ascii", "ignore").decode("ascii").strip()
    stemmer, stopword = get_sastrawi()
    return stemmer.stem(stopword.remove(text))


LABELS = {"Negative": ("Negatif", "neg"), "Neutral": ("Netral", "neu"), "Positive": ("Positif", "pos")}


def analyze(raw: str) -> dict:
    engine = load_engine()
    processed = preprocess(raw)
    if not processed:
        return {"source": raw, "status": "empty"}
    probs, known = engine.predict_proba(processed)
    if known == 0:
        return {"source": raw, "status": "unknown", "processed": processed}
    return {
        "source": raw, "status": "ok", "processed": processed,
        "classes": engine.classes, "probs": [float(p) for p in probs],
    }


def render_tray(classes, probs, kind="Probabilitas"):
    top = int(np.argmax(probs))
    cells = []
    for i, (cls, p) in enumerate(zip(classes, probs)):
        name, tone = LABELS.get(cls, (cls, "neu"))
        cells.append(
            f'<div class="cell {tone}{" top" if i == top else ""}" style="flex-grow:{max(p, 0.02):.4f}">'
            f'<span class="name">{name}</span><span class="pct">{p * 100:.0f}%</span></div>'
        )
    summary = ", ".join(f"{LABELS.get(c, (c,))[0]} {p * 100:.0f}%" for c, p in zip(classes, probs))
    return f'<div class="tray" role="img" aria-label="{kind}: {summary}">{"".join(cells)}</div>'


def verdict(classes, probs):
    order = np.argsort(probs)[::-1]
    t, s = int(order[0]), int(order[1])
    top_name = LABELS.get(classes[t], (classes[t],))[0]
    second_name = LABELS.get(classes[s], (classes[s],))[0]
    gap = (probs[t] - probs[s]) * 100
    if probs[t] < 0.45 or gap < 10:
        return (
            "Belum jelas condongnya",
            f"Ketiga sentimen berdekatan. {top_name} tertinggi ({probs[t] * 100:.0f}%), "
            f"hanya {gap:.0f} poin di atas {second_name.lower()}.",
        )
    return (
        f"Cenderung {top_name.lower()}",
        f"Model memberi {probs[t] * 100:.0f}% untuk {top_name.lower()}, "
        f"{gap:.0f} poin di atas {second_name.lower()}.",
    )


# ---------------------------------------------------------------------------
# Halaman
# ---------------------------------------------------------------------------
st.markdown('<h1 class="page-title">Sentimen komentar tentang MBG</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="lede">Tempel satu komentar YouTube berbahasa Indonesia. '
    "Model menaksir apakah nadanya negatif, netral, atau positif.</p>",
    unsafe_allow_html=True,
)

tab_test, tab_data, tab_guide = st.tabs(["Uji komentar", "Dataset", "Panduan"])

EXAMPLES = {
    "Gizi anak": "Anak saya jadi semangat berangkat sekolah karena ada makan siang gratis, semoga menunya terus membaik.",
    "Keracunan": "Katanya bergizi tapi lauknya sering basi dan banyak murid keracunan. Anggarannya sebenarnya ke mana?",
    "Hasilnya": "Programnya baru berjalan beberapa bulan, jadi belum bisa dinilai hasilnya.",
}


def use_example(text: str):
    st.session_state["komentar"] = text
    st.session_state["run"] = True


with tab_test:
    st.text_area(
        "Komentar",
        key="komentar",
        height=150,
        placeholder="Tulis atau tempel komentar di sini",
    )
    analyze_clicked = st.button("Analisis komentar", type="primary")

    st.markdown('<p class="example-hint">Atau coba contoh:</p>', unsafe_allow_html=True)
    cols = st.columns(len(EXAMPLES))
    for col, (label, text) in zip(cols, EXAMPLES.items()):
        col.button(label, key=f"ex_{label}", on_click=use_example, args=(text,), use_container_width=True)

    if analyze_clicked or st.session_state.pop("run", False):
        raw = st.session_state.get("komentar", "")
        st.session_state["result"] = analyze(raw) if raw.strip() else {"status": "blank"}

    result = st.session_state.get("result")
    if result:
        status = result["status"]
        if status == "blank":
            st.warning("Komentar masih kosong. Tulis atau pilih contoh dulu.")
        elif status == "empty":
            st.warning("Tidak ada kata yang tersisa setelah pembersihan teks (misalnya hanya tautan atau angka). Coba komentar yang berisi kalimat.")
        elif status == "unknown":
            st.warning("Tidak satu pun kata di komentar ini dikenal model, jadi hasilnya tidak bisa dipercaya. Coba komentar yang lebih panjang atau memakai kosakata umum.")
        else:
            title, sub = verdict(result["classes"], result["probs"])
            snippet = result["source"].strip()
            if len(snippet) > 160:
                snippet = snippet[:157].rstrip() + "…"
            st.markdown(f'<div class="source">{html.escape(snippet)}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="verdict">{title}</div><p class="verdict-sub">{sub}</p>', unsafe_allow_html=True)
            st.markdown(render_tray(result["classes"], result["probs"]), unsafe_allow_html=True)
            st.markdown(
                '<p class="tray-note">Lebar tiap kotak mengikuti probabilitasnya. '
                "Ini taksiran model, bukan penilaian atas isi komentar.</p>",
                unsafe_allow_html=True,
            )
            with st.expander("Teks yang dibaca model"):
                st.write(result["processed"])

with tab_data:
    st.markdown(
        """
        <dl class="facts">
          <dt>Sumber</dt>
          <dd>Komentar dari satu video YouTube tentang Program Makan Bergizi Gratis, diambil dengan scraping
              (urutan terbaru, batas 6.000 komentar).
              <a href="https://www.youtube.com/watch?v=SVI8xheP-j4">Buka video</a> ·
              <a href="https://s.id/5QP31">Lihat sumber data</a></dd>
          <dt>Jumlah</dt>
          <dd>5.935 komentar terkumpul. Setelah pembersihan teks, 5.896 baris dipakai untuk training dan evaluasi:
              4.716 data latih dan 1.180 data uji (pembagian 80:20).</dd>
          <dt>Label</dt>
          <dd>Dibuat otomatis oleh model <em>indonesian-roberta-base-sentiment-classifier</em>, bukan oleh manusia.
              Jadi angka akurasi di bawah mengukur seberapa cocok model ini dengan label tersebut.</dd>
          <dt>Model</dt>
          <dd>Random Forest dengan 100 pohon, di atas fitur TF-IDF berupa kata tunggal dan pasangan dua kata (104.957 fitur).</dd>
          <dt>Pembersihan teks</dt>
          <dd>Huruf kecil, hapus tautan, mention, hashtag, angka, dan tanda baca, lalu buang stopword dan ubah ke kata dasar dengan Sastrawi.</dd>
        </dl>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Sebaran label pada data uji")
    st.markdown(
        render_tray(["Negative", "Neutral", "Positive"], [692 / 1180, 247 / 1180, 241 / 1180], kind="Sebaran data uji"),
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="caption">Lebar kotak mengikuti jumlah komentar: 692 negatif, 247 netral, 241 positif.</p>',
        unsafe_allow_html=True,
    )

    st.markdown("### Hasil evaluasi")
    st.markdown(
        """
        <table class="stats">
          <thead><tr><th>Kelas</th><th class="num">Data uji</th><th class="num">Dikenali benar</th><th class="num">Tebakan tepat</th></tr></thead>
          <tbody>
            <tr><td>Negatif</td><td class="num">692</td><td class="num">95%</td><td class="num">67%</td></tr>
            <tr><td>Netral</td><td class="num">247</td><td class="num">36%</td><td class="num">67%</td></tr>
            <tr><td>Positif</td><td class="num">241</td><td class="num">22%</td><td class="num">79%</td></tr>
          </tbody>
        </table>
        <p class="caption"><b>Akurasi keseluruhan 67,54%.</b> “Dikenali benar” berarti dari semua komentar berlabel kelas itu,
        sekian persen berhasil ditebak benar. “Tebakan tepat” berarti dari semua komentar yang ditebak masuk kelas itu,
        sekian persen memang berlabel sama.</p>
        <p class="caption">Konteks: 58,6% data uji berlabel negatif, jadi menebak “negatif” untuk semuanya sudah benar sekitar 59%.
        Model ini lebih baik dari itu, tetapi condong ke negatif dan sering melewatkan komentar positif.</p>
        """,
        unsafe_allow_html=True,
    )

with tab_guide:
    st.markdown("### Cara menggunakan")
    st.markdown(
        """
        <ol class="guide">
          <li>Buka tab <b>Uji komentar</b>.</li>
          <li>Tulis atau tempel satu komentar berbahasa Indonesia, atau pilih salah satu contoh (contoh langsung dianalisis).</li>
          <li>Tekan <b>Analisis komentar</b>.</li>
          <li>Baca kesimpulan di atas nampan, lalu lihat lebar tiap kotak untuk membandingkan ketiga sentimen.</li>
          <li>Buka <b>Teks yang dibaca model</b> bila ingin melihat hasil pembersihan dan stemming.</li>
        </ol>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Cara membaca hasil")
    st.markdown(
        """
        <div class="guide-block">
        <p>Angka di tiap kotak adalah probabilitas yang diberikan model untuk kelas itu. Kotak yang paling lebar adalah tebakan model.</p>
        <p><b>Cenderung negatif / netral / positif</b> muncul bila kelas teratas minimal 45% dan unggul sedikitnya 10 poin dari kelas kedua.</p>
        <p><b>Belum jelas condongnya</b> muncul bila syarat itu tidak terpenuhi. Model sendiri ragu, jadi jangan dibaca sebagai vonis.</p>
        <p>Komentar yang utuh berupa kalimat memberi hasil lebih stabil daripada satu atau dua kata.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Keterbatasan")
    st.markdown(
        """
        <div class="guide-block">
        <p>Sarkasme, konteks percakapan, singkatan, dan bahasa gaul sering membuat model keliru.
        Data berasal dari satu video YouTube dan labelnya dibuat model lain, jadi hasilnya belum tentu mewakili opini publik secara umum
        atau cocok untuk jenis teks lain.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
