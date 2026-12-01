import json, re
from pathlib import Path
import numpy as np, streamlit as st, tensorflow as tf
st.set_page_config(page_title="Sentiment Analysis",page_icon="💬")
st.title("💬 Movie Review Sentiment Analysis Using LSTM")
st.write("Enter an English movie review to estimate whether its sentiment is positive or negative.")
@st.cache_resource
def load():
    model=tf.keras.models.load_model("models/sentiment_lstm.keras")
    with open("models/word_index.json") as f: wi=json.load(f)
    return model,wi
if not Path("models/sentiment_lstm.keras").exists() or not Path("models/word_index.json").exists():
    st.error("Model files missing. Run python train.py first."); st.stop()
model,word_index=load()
text=st.text_area("Enter your movie review",height=150,placeholder="The movie was engaging and the performances were excellent...")
def encode_review(s):
    tokens=re.findall(r"[a-zA-Z']+",s.lower())
    seq=[1]
    for token in tokens:
        idx=word_index.get(token)
        seq.append(idx+3 if idx is not None and idx+3<10000 else 2)
    return tf.keras.preprocessing.sequence.pad_sequences([seq],maxlen=200)
if st.button("Analyze sentiment",type="primary"):
    if not text.strip(): st.warning("Please enter a review.")
    else:
        score=float(model.predict(encode_review(text),verbose=0)[0][0])
        label="Positive" if score>=.5 else "Negative"
        st.success(f"Predicted sentiment: {label}")
        st.metric("Positive sentiment score",f"{score*100:.2f}%")
        st.caption("This model was trained on IMDB movie reviews in English. It may misunderstand sarcasm, mixed opinions, or topics outside its training domain.")
