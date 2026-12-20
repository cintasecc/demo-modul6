"""
app.py — Interactive AI Testing & Demo Lab (Modul 6)
Jalankan: pdm run streamlit run src/app.py
Tiga model: Citra (ResNet101), Teks (BERT), Tabular (TabNet).
"""
import random
import pandas as pd
import streamlit as st
from PIL import Image

import predictors as P

st.set_page_config(page_title="AI Testing & Demo Lab", page_icon="🧪", layout="wide")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
st.session_state.setdefault("rps_score", {"menang": 0, "kalah": 0, "seri": 0})
st.session_state.setdefault("sent_history", [])

RPS_BEATS = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
EMOJI = {"rock": "✊", "paper": "✋", "scissors": "✌️"}
RESULT_MSG = {"menang": "🎉 Kamu MENANG!", "kalah": "😤 Kamu kalah.", "seri": "🤝 Seri."}


def rps_result(player, bot):
    if player == bot:
        return "seri"
    return "menang" if RPS_BEATS.get(player) == bot else "kalah"


# ===========================================================================
# PAGE: OVERVIEW
# ===========================================================================
def page_overview():
    st.title("🧪 Interactive AI Testing & Demo Lab")
    st.write("Tiga model dalam satu dashboard, masing-masing dengan mode uji interaktif.")

    cols = st.columns(3)
    cards = [
        ("🖼️ Citra — ResNet101", "rock / paper / scissors",
         "Upload atau kamera, prediksi + mini-game suit lawan bot.", P.image_model_available()),
        ("💬 Teks — BERT", "negative / neutral / positive",
         "Prediksi tunggal, riwayat sesi, dan batch CSV.", P.sentiment_model_available()),
        ("📊 Tabular — TabNet", "Adult Income (<=50K / >50K)",
         "Form fitur, prediksi penghasilan + probabilitas.", P.tabular_model_available()),
    ]
    for col, (title, sub, desc, ok) in zip(cols, cards):
        with col:
            st.subheader(title)
            st.caption(sub)
            st.write(desc)
            if ok:
                st.success("Model terdeteksi")
            else:
                st.warning("Model belum ada")

    st.markdown("---")
    st.subheader("Status File Model")
    status = {
        "ResNet101 (citra_resnet101.keras)": P.image_model_available(),
        "BERT (folder bert_sentiment/)": P.sentiment_model_available(),
        "TabNet (tabular_tabnet.zip + scaler/encoders/meta)": P.tabular_model_available(),
        "Penguin — tambahan (penguins_model.pkl + scaler/meta)": P.penguin_model_available(),
    }
    df = pd.DataFrame(
        [{"Komponen": k, "Status": "✅ Ada" if v else "❌ Belum ada"} for k, v in status.items()]
    )
    st.table(df)


# ===========================================================================
# PAGE: CITRA (ResNet101)
# ===========================================================================
def page_citra():
    st.title("🖼️ Klasifikasi Citra — ResNet101")
    st.caption("Kelas: rock · paper · scissors")

    if not P.image_model_available():
        st.warning("File model belum ditemukan di `src/models/citra_resnet101.keras`.")
        return

    source = st.radio("Sumber gambar", ["Upload File", "Kamera Snapshot"], horizontal=True)
    if source == "Upload File":
        buf = st.file_uploader("Pilih gambar tangan", type=["jpg", "jpeg", "png"])
    else:
        buf = st.camera_input("Ambil snapshot gestur tangan")

    if buf is None:
        st.info("Belum ada gambar. Upload atau ambil snapshot untuk memulai.")
        return

    pil_image = Image.open(buf).convert("RGB")
    left, right = st.columns(2)
    with left:
        st.image(pil_image, caption="Gambar input", width=320)
    with right:
        with st.spinner("Memproses..."):
            model = P.load_image_model()
            label, probs = P.predict_image(model, pil_image)
        st.metric("Prediksi", f"{EMOJI.get(label, '')} {label.upper()}",
                  f"{probs.max() * 100:.1f}% yakin")
        st.bar_chart(pd.DataFrame({"probabilitas": probs}, index=P.IMAGE_CLASSES))

    st.markdown("### Mini-Game Suit vs Bot")
    st.write(f"Model mendeteksi gestur kamu: **{label}**")
    if st.button("Main lawan Bot"):
        bot = random.choice(["rock", "paper", "scissors"])
        outcome = rps_result(label, bot)
        st.session_state.rps_score[outcome] += 1
        st.session_state["last_round"] = (label, bot, outcome)
    if "last_round" in st.session_state:
        p, b, o = st.session_state["last_round"]
        st.info(f"Kamu {EMOJI[p]} vs Bot {EMOJI[b]} → {RESULT_MSG[o]}")
    s = st.session_state.rps_score
    c1, c2, c3 = st.columns(3)
    c1.metric("Menang", s["menang"])
    c2.metric("Kalah", s["kalah"])
    c3.metric("Seri", s["seri"])
    if st.button("Reset skor"):
        st.session_state.rps_score = {"menang": 0, "kalah": 0, "seri": 0}
        st.session_state.pop("last_round", None)
        st.rerun()


# ===========================================================================
# PAGE: TEKS (BERT)
# ===========================================================================
def page_teks():
    st.title("💬 Analisis Sentimen — BERT")
    st.caption("Kelas: negative · neutral · positive")

    if not P.sentiment_model_available():
        st.warning("Folder model belum ditemukan di `src/models/bert_sentiment/`.")
        return
    try:
        model, tokenizer = P.load_sentiment_model()
    except Exception as e:
        st.error(f"Gagal memuat model BERT: {e}")
        return

    tab_single, tab_batch = st.tabs(["Prediksi Tunggal", "Batch Analysis (CSV)"])

    with tab_single:
        left, right = st.columns(2)
        with left:
            st.subheader("Input")
            examples = {
                "Contoh Positif": "I really love this product, it works wonderfully!",
                "Contoh Netral": "The package arrived on Tuesday as scheduled.",
                "Contoh Negatif": "This is the worst experience I have ever had.",
            }
            ex_cols = st.columns(3)
            for col, (name, txt) in zip(ex_cols, examples.items()):
                if col.button(name, use_container_width=True):
                    st.session_state["sent_text"] = txt
            text = st.text_area("Teks untuk dianalisis", key="sent_text", height=150)
            go = st.button("Analisis Sentimen", type="primary", use_container_width=True)

        with right:
            st.subheader("Hasil")
            if go:
                if not text or not text.strip():
                    st.warning("Teks tidak boleh kosong.")
                else:
                    label, probs = P.predict_sentiment(model, tokenizer, text.strip())
                    st.metric("Sentimen", label.upper(), f"{probs.max() * 100:.1f}%")
                    st.bar_chart(pd.DataFrame({"probabilitas": probs}, index=P.SENTIMENT_CLASSES))
                    st.session_state.sent_history.insert(0, {
                        "teks": text.strip()[:80],
                        "sentimen": label,
                        **{c: round(float(p), 3) for c, p in zip(P.SENTIMENT_CLASSES, probs)},
                    })

        st.markdown("### 📜 Riwayat Sesi")
        if st.session_state.sent_history:
            st.dataframe(pd.DataFrame(st.session_state.sent_history), use_container_width=True)
            if st.button("Bersihkan riwayat"):
                st.session_state.sent_history = []
                st.rerun()
        else:
            st.caption("Belum ada riwayat. Lakukan prediksi untuk mengisi tabel ini.")

    with tab_batch:
        st.subheader("Batch Analysis dari CSV")
        up = st.file_uploader("Upload file .csv", type=["csv"], key="batch_csv")
        if up is None:
            st.info("Upload file CSV berisi minimal satu kolom teks.")
            return
        try:
            df = pd.read_csv(up)
        except Exception as e:
            st.error(f"Gagal membaca CSV: {e}")
            return
        st.write("Pratinjau data:")
        st.dataframe(df.head(), use_container_width=True)
        text_col = st.selectbox("Pilih kolom teks", df.columns.tolist())
        if st.button("Jalankan Batch Prediksi", type="primary"):
            with st.spinner("Memprediksi semua baris..."):
                res = P.predict_sentiment_batch(model, tokenizer, df[text_col].tolist())
            df = df.copy()
            df["sentimen"] = [r[0] for r in res]
            for i, c in enumerate(P.SENTIMENT_CLASSES):
                df[f"prob_{c}"] = [round(float(r[1][i]), 3) for r in res]

            st.success(f"Selesai memprediksi {len(df)} baris.")
            counts = df["sentimen"].value_counts()
            cc1, cc2 = st.columns(2)
            with cc1:
                st.write("Jumlah per sentimen")
                st.bar_chart(counts)
            with cc2:
                st.write("Persentase (%)")
                st.dataframe((counts / counts.sum() * 100).round(1).rename("persen (%)"))
            st.dataframe(df, use_container_width=True)
            st.download_button("⬇️ Download hasil (.csv)",
                               df.to_csv(index=False).encode("utf-8"),
                               file_name="hasil_sentimen.csv", mime="text/csv")


# ===========================================================================
# PAGE: TABULAR (TabNet — Adult Income)
# ===========================================================================
def page_tabular():
    st.title("📊 Klasifikasi Tabular — TabNet")
    st.caption("Adult Income — prediksi apakah penghasilan >50K atau <=50K per tahun")

    if not P.tabular_model_available():
        st.warning("Model TabNet belum lengkap di `src/models/`. Perlu 4 file: "
                   "`tabular_tabnet.zip`, `tab_scaler.pkl`, `tab_encoders.pkl`, `tab_meta.json`.")
        return
    try:
        bundle = P.load_tabular_model()
    except Exception as e:
        st.error(f"Gagal memuat model TabNet: {e}")
        return
    meta = bundle[3]
    opts = meta["cat_options"]

    left, right = st.columns(2)
    with left:
        st.subheader("Input Fitur")
        with st.form("tab_form"):
            c1, c2 = st.columns(2)
            age = c1.number_input("Age", 17, 90, 38)
            edu_num = c2.number_input("Education num (1–16)", 1, 16, 10)
            hours = c1.number_input("Hours per week", 1, 99, 40)
            cap_gain = c2.number_input("Capital gain", 0, 99999, 0)
            cap_loss = c1.number_input("Capital loss", 0, 4356, 0)
            workclass = c2.selectbox("Workclass", opts["workclass"])
            marital = c1.selectbox("Marital status", opts["marital-status"])
            occupation = c2.selectbox("Occupation", opts["occupation"])
            relationship = c1.selectbox("Relationship", opts["relationship"])
            race = c2.selectbox("Race", opts["race"])
            gender = c1.selectbox("Gender", opts["gender"])
            native = c2.selectbox("Native country", opts["native-country"])
            submitted = st.form_submit_button("Prediksi", use_container_width=True)

    with right:
        st.subheader("Hasil")
        if not submitted:
            st.info("Isi fitur lalu tekan Prediksi.")
        else:
            raw = {
                "age": age, "workclass": workclass, "educational-num": edu_num,
                "marital-status": marital, "occupation": occupation,
                "relationship": relationship, "race": race, "gender": gender,
                "capital-gain": cap_gain, "capital-loss": cap_loss,
                "hours-per-week": hours, "native-country": native,
            }
            try:
                label, proba = P.predict_tabular(bundle, raw)
                st.metric("Prediksi Penghasilan", label, f"{proba.max() * 100:.1f}%")
                st.bar_chart(pd.DataFrame({"probabilitas": proba}, index=meta["classes"]))
            except Exception as e:
                st.error(f"Gagal memprediksi: {e}")


# ===========================================================================
# PAGE: PENGUIN (model tambahan)
# ===========================================================================
def page_penguin():
    st.title("🐧 Klasifikasi Penguin — Model Tambahan")
    st.caption("Palmer Penguins — tebak spesies (Adelie / Chinstrap / Gentoo) dari ukuran tubuh")

    if not P.penguin_model_available():
        st.warning("Model Penguin belum ada di `src/models/`. Perlu 3 file: "
                   "`penguins_model.pkl`, `penguins_scaler.pkl`, `penguins_meta.json`.")
        return
    try:
        bundle = P.load_penguin_model()
    except Exception as e:
        st.error(f"Gagal memuat model Penguin: {e}")
        return
    meta = bundle[2]

    left, right = st.columns(2)
    with left:
        st.subheader("Input Ukuran Tubuh")
        with st.form("peng_form"):
            bl = st.number_input("Bill length / panjang paruh (mm)", 30.0, 60.0, 44.0)
            bd = st.number_input("Bill depth / kedalaman paruh (mm)", 13.0, 22.0, 17.0)
            fl = st.number_input("Flipper length / panjang sirip (mm)", 170.0, 235.0, 200.0)
            bm = st.number_input("Body mass / berat badan (g)", 2700.0, 6300.0, 4200.0)
            submitted = st.form_submit_button("Prediksi", use_container_width=True)

    with right:
        st.subheader("Hasil")
        if not submitted:
            st.info("Isi ukuran tubuh lalu tekan Prediksi.")
        else:
            try:
                label, proba = P.predict_penguin(bundle, [bl, bd, fl, bm])
                st.metric("Spesies", label, f"{proba.max() * 100:.1f}%")
                st.bar_chart(pd.DataFrame({"probabilitas": proba}, index=meta["classes"]))
            except Exception as e:
                st.error(f"Gagal memprediksi: {e}")


# ===========================================================================
# ROUTER / SIDEBAR
# ===========================================================================
PAGES = {
    "Overview": page_overview,
    "Citra (ResNet101)": page_citra,
    "Teks (BERT)": page_teks,
    "Tabular (TabNet)": page_tabular,
    "Penguin (Tambahan)": page_penguin,
}

st.sidebar.title("🧪 Demo Lab")
choice = st.sidebar.radio("Navigasi", list(PAGES.keys()))
st.sidebar.markdown("---")
st.sidebar.caption("Interactive AI Testing & Demo Lab · Modul 6")

PAGES[choice]()
