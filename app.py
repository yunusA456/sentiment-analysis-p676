import streamlit as st
import pickle
import re
import nltk
import time
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ── PAGE CONFIGURATION ─────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analysis | P676",
    page_icon="💬",
    layout="centered"
)

# Render the title first so the page is never blank
st.title("💬 Sentiment Analysis Dashboard")
st.markdown("**Project P676 — NLP | SVM + TF-IDF**")
st.markdown("---")

# ── LOAD MODEL AND VECTORIZER ─────────────────────────────────
@st.cache_resource
def load_model_and_vectorizer():
    """Safely load the pickle model brain from the folder."""
    try:
        with open('svm_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        return model, tfidf
    except Exception as e:
        st.error(f"❌ Error loading model files: {e}")
        st.info("Make sure 'svm_model.pkl' and 'tfidf_vectorizer.pkl' are inside your 'MySentimentApp' folder!")
        return None, None

model, tfidf = load_model_and_vectorizer()

# If the files are found, load the rest of the application interface
if model is not None and tfidf is not None:
    st.success("🤖 AI Model & Vectorizer loaded successfully!")

    # ── TEXT PREPROCESSING ─────────────────────────────────────
    # Safe check for stopwords without forcing internet connection at startup
    try:
        stop_words = set(stopwords.words('english'))
    except LookupError:
        nltk.download('stopwords')
        nltk.download('punkt')
        nltk.download('punkt_tab')
        stop_words = set(stopwords.words('english'))

    def clean_text(text: str) -> str:
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z]', ' ', text)
        words = word_tokenize(text)
        words = [w for w in words if w not in stop_words]
        return ' '.join(words)

    def predict_sentiment(text: str):
        cleaned = clean_text(text)
        features = tfidf.transform([cleaned])
        prediction = model.predict(features)[0]
        return prediction, cleaned

    # ── SINGLE REVIEW ANALYSER ──────────────────────────────────
    st.write("### ✍️ Enter a Single Review")
    
    if 'sample_text' not in st.session_state:
        st.session_state['sample_text'] = ""
        
    user_input = st.text_area(
        label="Type or paste a product review below:",
        value=st.session_state['sample_text'],
        height=130,
        placeholder="e.g., The camera quality is absolutely amazing and the battery life is great..."
    )

    if st.button("🔍 Analyse Sentiment", type="primary", use_container_width=True):
        if not user_input.strip():
            st.warning("⚠️ Please type or paste a review first!")
        else:
            with st.spinner("Analyzing sentiment..."):
                label, cleaned = predict_sentiment(user_input)
                
            st.markdown("#### 📊 Result:")
            if label == "Positive":
                st.success(f"😊 **POSITIVE** — This review expresses a satisfied sentiment.")
            else:
                st.error(f"😞 **NEGATIVE** — This review expresses a critical or negative sentiment.")
                
            with st.expander("🔬 See text cleaning details"):
                st.write("**Words sent to the AI Model after removing punctuation and stopwords:**")
                st.code(cleaned)

    # ── BATCH PREDICTION SECTION ───────────────────────────────
    st.markdown("---")
    st.write("### 📂 Batch Prediction (Multiple Reviews)")
    st.write("Paste multiple reviews below — **one review per line**:")
    
    batch_input = st.text_area(
        label="Enter reviews (one per line):",
        height=130,
        placeholder="Great phone, loved it!\nWorst purchase ever, it keeps lagging.\nBattery is okay."
    )
    
    if st.button("📊 Analyse All Reviews", use_container_width=True):
        lines = [line.strip() for line in batch_input.split("\n") if line.strip()]
        if not lines:
            st.warning("⚠️ Please enter some lines of text first.")
        else:
            results = []
            for line in lines:
                lbl, _ = predict_sentiment(line)
                results.append({"Review Text": line, "Predicted Sentiment": lbl})
            
            import pandas as pd
            res_df = pd.DataFrame(results)
            st.dataframe(res_df, use_container_width=True, hide_index=True)
            
            # Create a clean downloadable file button
            csv_data = res_df.to_csv(index=False)
            st.download_button("⬇️ Download Batch Results as CSV", csv_data, "sentiment_predictions.csv", "text/csv")

    # ── SIDEBAR QUICK SAMPLES ──────────────────────────────────
    with st.sidebar:
        st.header("🧪 Quick Test Samples")
        st.write("Click a button below to quickly load a sample:")
        if st.button("😊 Load Positive Sample", use_container_width=True):
            st.session_state['sample_text'] = "The display is absolutely beautiful and the performance is super fast!"
            st.rerun()
        if st.button("😡 Load Negative Sample", use_container_width=True):
            st.session_state['sample_text'] = "Terrible phone. It overheats within 10 minutes of use and drains the battery fast."
            st.rerun()

else:
    st.stop()