# app.py
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
import io

# ---------------------------
# App config
# ---------------------------
st.set_page_config(page_title="Advanced Spam Defence", page_icon="🛡️", layout="wide")

# ---------------------------
# NLTK resources
# ---------------------------
@st.cache_resource
def ensure_nltk_resources():
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
    except Exception:
        # If download fails (e.g., offline), app still runs but preprocessing may fail for missing resources.
        pass

ensure_nltk_resources()

# ---------------------------
# Text preprocessing
# ---------------------------
def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)            # remove non-letter characters
    tokens = nltk.word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(t) for t in tokens]
    return ' '.join(tokens)

# ---------------------------
# Model load/save utilities
# ---------------------------
MODEL_FILE = 'spam_model.pkl'
VECT_FILE = 'tfidf_vectorizer.pkl'

@st.cache_resource
def load_model_and_vectorizer():
    try:
        with open(MODEL_FILE, 'rb') as f:
            model = pickle.load(f)
        with open(VECT_FILE, 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError:
        return None, None
    except Exception as e:
        st.error(f"Error loading model files: {e}")
        return None, None

def save_model_and_vectorizer(model, vectorizer):
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    with open(VECT_FILE, 'wb') as f:
        pickle.dump(vectorizer, f)

# ---------------------------
# Prediction helper
# ---------------------------
def predict_spam(text: str, model, vectorizer):
    if model is None or vectorizer is None:
        return None, None
    processed = preprocess_text(text)
    vec = vectorizer.transform([processed])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    # Return label and probability array [p_not_spam, p_spam] if available
    return int(pred), proba

# ---------------------------
# Training helper
# ---------------------------
def train_model_from_df(df: pd.DataFrame, max_features: int = 5000):
    # df must contain columns 'text' and 'label' where label is 1 for spam, 0 for ham
    df = df.dropna(subset=['text', 'label']).copy()
    df['processed'] = df['text'].astype(str).apply(preprocess_text)
    vectorizer = TfidfVectorizer(max_features=max_features)
    X = vectorizer.fit_transform(df['processed'])
    y = df['label'].astype(int).values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = MultinomialNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    acc = accuracy_score(y_test, y_pred)
    return model, vectorizer, report, acc

# ---------------------------
# UI layout
# ---------------------------
st.title("Advanced Spam Defence System 🛡️")
st.markdown(
    "A performant spam-classification engine with TF-IDF features, Naive Bayes classifier, "
    "and an interactive Streamlit interface for prediction and custom training."
)

tab1, tab2, tab3 = st.tabs(["Spam Detection", "Train Model", "About / Notes"])

with tab1:
    st.header("Spam Detection")
    model, vectorizer = load_model_and_vectorizer()
    if model is None:
        st.warning("No pre-trained model found. Please train a model in the 'Train Model' tab or upload model files.")
    text_input = st.text_area("Enter message to classify", height=160, placeholder="Type or paste a message...")
    col1, col2 = st.columns([1, 2])
    with col1:
        if st.button("Classify Message"):
            if not text_input:
                st.error("Please enter a message first.")
            else:
                if model is None:
                    st.error("Model unavailable. Train or upload model files first.")
                else:
                    with st.spinner("Analyzing..."):
                        label, proba = predict_spam(text_input, model, vectorizer)
                        if label is None:
                            st.error("Prediction failed.")
                        else:
                            spam_prob = float(proba[1]) if len(proba) > 1 else None
                            if label == 1:
                                st.markdown(f"### 🔴 SPAM — Confidence: **{spam_prob:.2%}**")
                            else:
                                notspam_prob = float(proba[0]) if len(proba) > 1 else None
                                st.markdown(f"### 🟢 NOT SPAM — Confidence: **{notspam_prob:.2%}**")
    with col2:
        st.subheader("Analysis / Features")
        if text_input:
            processed = preprocess_text(text_input)
            st.write("**Processed text:**")
            st.code(processed)
            if vectorizer is not None:
                vec = vectorizer.transform([processed])
                feature_names = vectorizer.get_feature_names_out()
                nz = vec.nonzero()[1]
                features = [{'feature': feature_names[i], 'tfidf': float(vec[0, i])} for i in nz]
                features = sorted(features, key=lambda x: x['tfidf'], reverse=True)[:10]
                if features:
                    st.write("**Top TF-IDF features:**")
                    st.table(pd.DataFrame(features))
                else:
                    st.info("No vector features found for this message (maybe preprocessing removed text).")

with tab2:
    st.header("Train a Custom Model")
    st.markdown("Upload a CSV with `text` and `label` columns (`label`: 1 for spam, 0 for ham).")
    uploaded = st.file_uploader("Upload dataset CSV", type=['csv'])
    max_features = st.slider("Max TF-IDF features", min_value=1000, max_value=20000, value=5000, step=500)
    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            st.write(f"Loaded dataset — {len(df)} rows")
            st.dataframe(df.head())
            if 'text' not in df.columns or 'label' not in df.columns:
                st.error("CSV must include 'text' and 'label' columns.")
            else:
                if st.button("Train Model from CSV"):
                    with st.spinner("Training model..."):
                        model, vectorizer, report, acc = train_model_from_df(df, max_features=max_features)
                        save_model_and_vectorizer(model, vectorizer)
                        st.success(f"Model trained and saved. Validation accuracy: {acc:.2%}")
                        report_df = pd.DataFrame(report).transpose()
                        # show only spam/ham rows if present
                        rows_to_show = [r for r in ['0','1'] if r in report_df.index]
                        if rows_to_show:
                            st.table(report_df.loc[rows_to_show, ['precision','recall','f1-score','support']])
                        else:
                            st.dataframe(report_df)
        except Exception as e:
            st.error(f"Failed to load or process CSV: {e}")

    st.markdown("---")
    st.subheader("Upload pre-trained artifacts (optional)")
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        vect_file = st.file_uploader("Upload vectorizer (.pkl)", type=['pkl'], key='vect')
    with col_u2:
        model_file = st.file_uploader("Upload model (.pkl)", type=['pkl'], key='model')

    if vect_file and model_file:
        if st.button("Save uploaded artifacts"):
            try:
                # read uploaded files and save to disk
                vect_bytes = vect_file.read()
                model_bytes = model_file.read()
                with open(VECT_FILE, 'wb') as f:
                    f.write(vect_bytes)
                with open(MODEL_FILE, 'wb') as f:
                    f.write(model_bytes)
                st.success("Uploaded artifacts saved successfully.")
            except Exception as e:
                st.error(f"Failed to save uploaded files: {e}")

with tab3:
    st.header("About / Notes")
    st.markdown("""
    **How it works (brief):**
    1. Preprocess text (lowercase, remove specials, tokenization, stopword removal, stemming).  
    2. Convert text to TF-IDF features with a vectorizer.  
    3. Classify with Multinomial Naive Bayes (effective for text tasks).  

    **Tips**
    - Provide a balanced dataset for better results.
    - Use a larger dataset and tune `max_features` to improve performance.
    - This tool is intended for educational and prototyping use; no spam filter is perfect.

    **CSV format example**
    ```
    text,label
    "Congratulations, you won a prize!",1
    "Hey, are we meeting tomorrow?",0
    ```

    """)
    st.info("This application saves model artifacts to the working directory as 'spam_model.pkl' and 'tfidf_vectorizer.pkl'.")

# End of app
