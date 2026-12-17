"""Streamlit front end for the sentiment API.

Run from the project root:  streamlit run app/dashboard.py
The API must be running first:  uvicorn app.api:app --port 8000
"""
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict"

EXAMPLES = [
    "bravo m3allem yesser 7elwa",
    "ماسط و هو باش يخسر البرنامج",
    "mamsto",
]

# verdict -> (strong color, soft background, title)
THEME = {
    "positive": ("#0F8A68", "#E6F6F0", "Positive"),
    "negative": ("#D13B45", "#FDECEE", "Negative"),
    "uncertain": ("#B7791F", "#FFF4DB", "Uncertain"),
}

REASONS = {
    "low_confidence": "The model is not confident enough for a firm answer. "
                      "Very short comments and unusual spellings are the hardest cases.",
    "models_disagree": "The two models give different answers, so treat this result with caution.",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;800&family=Noto+Sans+Arabic:wght@400;600&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Manrope', 'Noto Sans Arabic', system-ui, sans-serif;
    color: #1B1B3A;
}
.stApp { background: #F6F7FD; }
.block-container { max-width: 720px; padding-top: 3.5rem; padding-bottom: 3rem; }

#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }
header[data-testid="stHeader"] { background: transparent; }

.title { font-size: 2.4rem; font-weight: 800; letter-spacing: -0.02em; margin: 0 0 .35rem 0; color: #1B1B3A; }
.lead { font-size: 1.05rem; line-height: 1.55; color: #55587A; margin: 0 0 1.6rem 0; max-width: 34em; }

.stTextArea textarea {
    font-family: 'Manrope', 'Noto Sans Arabic', system-ui, sans-serif;
    font-size: 1.12rem; line-height: 1.6; padding: 16px 18px;
    background: #FFFFFF; color: #1B1B3A;
    border: 1.5px solid #D9DCF0; border-radius: 14px;
    unicode-bidi: plaintext; text-align: start;
}
.stTextArea textarea:focus { border-color: #4F46E5; box-shadow: 0 0 0 4px rgba(79, 70, 229, .14); }
.stTextArea textarea::placeholder { color: #9A9DBA; }

.try { font-size: .9rem; font-weight: 600; color: #55587A; margin: .9rem 0 .35rem 0; }

.stButton > button { width: 100%; border-radius: 12px; font-weight: 600; transition: background .15s, border-color .15s; }
.stButton > button[kind="secondary"], .stButton > button[data-testid="stBaseButton-secondary"] {
    background: #FFFFFF; color: #34366B; border: 1.5px solid #D9DCF0; font-weight: 500;
}
.stButton > button[kind="secondary"]:hover, .stButton > button[data-testid="stBaseButton-secondary"]:hover {
    border-color: #4F46E5; color: #4F46E5; background: #F0EFFE;
}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
    background: #4F46E5; color: #FFFFFF; border: none; padding: .7rem 1rem; font-size: 1.02rem;
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: #4038C9; color: #FFFFFF;
}
.stButton > button:focus-visible { outline: 3px solid rgba(79, 70, 229, .45); outline-offset: 2px; }

.result { border-radius: 18px; padding: 1.5rem 1.7rem 1.4rem 1.7rem; margin-top: 1.6rem; }
.result .verdict { font-size: 2.7rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1; margin: 0; }
.result .sub { font-size: 1rem; font-weight: 600; margin: .25rem 0 1.1rem 0; opacity: .85; }
.result .bar { display: flex; height: 12px; border-radius: 99px; overflow: hidden; background: #FFFFFF; }
.result .bar .neg { background: #D13B45; }
.result .bar .pos { background: #0F8A68; }
.result .legend { display: flex; justify-content: space-between; font-size: .92rem; font-weight: 600; margin-top: .5rem; color: #34366B; }
.result .note { font-size: .95rem; line-height: 1.55; color: #34366B; margin: 1rem 0 0 0; }
.second { font-size: .9rem; color: #55587A; margin: .9rem 0 0 .2rem; }
.foot { font-size: .82rem; color: #8A8DAD; margin-top: 2.2rem; line-height: 1.5; }
</style>
"""


def set_text(value):
    st.session_state["text"] = value


def pct(x):
    return round(x * 100)


def result_card(res):
    verdict = res["verdict"]
    color, soft, title = THEME[verdict]
    pos, neg = pct(res["p_positive"]), pct(res["p_negative"])
    if verdict == "uncertain":
        sub = f"Leaning {res['label']}, {pct(res['score'])}% sure"
        note = REASONS.get(res.get("reason"), "")
    else:
        sub = f"{pct(res['score'])}% sure"
        note = "Both models agree." if res.get("baseline") else ""
    html = (
        f'<div class="result" style="background:{soft}">'
        f'<p class="verdict" style="color:{color}">{title}</p>'
        f'<p class="sub" style="color:{color}">{sub}</p>'
        f'<div class="bar"><div class="neg" style="width:{neg}%"></div>'
        f'<div class="pos" style="width:{pos}%"></div></div>'
        f'<div class="legend"><span>Negative {neg}%</span><span>Positive {pos}%</span></div>'
        + (f'<p class="note">{note}</p>' if note else "")
        + "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)
    base = res.get("baseline")
    if base:
        b_label = base["label"]
        b_pct = pct(base["p_positive"] if b_label == "positive" else 1 - base["p_positive"])
        st.markdown(
            f'<p class="second">Second opinion (TF-IDF model): {b_label}, {b_pct}%</p>',
            unsafe_allow_html=True,
        )


st.set_page_config(page_title="Tunisian sentiment analysis", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<h1 class="title">Tunisian sentiment analysis</h1>'
    '<p class="lead">Paste a comment in Arabic script or Arabizi. '
    "You will see whether it sounds positive or negative, and how sure the model is.</p>",
    unsafe_allow_html=True,
)

st.session_state.setdefault("text", "")
st.text_area(
    "Comment",
    key="text",
    height=130,
    placeholder="Write or paste a comment here",
    label_visibility="collapsed",
)

st.markdown('<p class="try">Try an example</p>', unsafe_allow_html=True)
cols = st.columns(len(EXAMPLES))
for col, example in zip(cols, EXAMPLES):
    col.button(example, key=f"ex_{example}", on_click=set_text, args=(example,))

st.write("")
analyze = st.button("Analyze comment", type="primary")

if analyze:
    comment = st.session_state["text"].strip()
    if not comment:
        st.warning("Write or paste a comment first.")
    else:
        try:
            with st.spinner("Analyzing"):
                response = requests.post(API_URL, json={"text": comment}, timeout=60)
        except requests.exceptions.RequestException:
            st.error("The analysis service is not running. Start it with: uvicorn app.api:app --port 8000")
            st.stop()
        if response.status_code == 422:
            st.warning("The comment needs at least two letters or digits.")
        elif not response.ok:
            st.error(f"The service returned an error (code {response.status_code}). Check the API window.")
        else:
            result_card(response.json())

st.markdown(
    '<p class="foot">Model: XLM-RoBERTa fine-tuned on Tunisian comments, checked against a TF-IDF model. '
    "Results can be wrong, especially for very short comments.</p>",
    unsafe_allow_html=True,
)
