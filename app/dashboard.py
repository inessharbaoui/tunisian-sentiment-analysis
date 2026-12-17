import requests
import streamlit as st

st.title("Tunisian sentiment analysis")
text = st.text_area("Comment (Arabic script or Arabizi)", max_chars=2000)

if st.button("Analyze") and text.strip():
    try:
        r = requests.post("http://127.0.0.1:8000/predict",
                          json={"text": text}, timeout=60)
        r.raise_for_status()
        result = r.json()
        st.metric("Sentiment", result["label"])
        st.write(f"Model score: {result['score']:.2f}")
    except requests.RequestException as e:
        st.error(f"The API did not answer: {e}")
