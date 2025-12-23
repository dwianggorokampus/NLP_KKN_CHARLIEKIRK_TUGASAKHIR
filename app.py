import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from export_model import preprocess_text, get_sentiment  # Re-use functions from the script

# Page Configuration
st.set_page_config(
    page_title="Charlie Kirk Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

# Load resources (Lazy loading)
@st.cache_resource
def load_models():
    try:
        knn = joblib.load('sentiment_knn_model.pkl')
        tfidf = joblib.load('tfidf_vectorizer.pkl')
        return knn, tfidf
    except FileNotFoundError:
        return None, None

def load_metrics():
    try:
        with open('model_metrics.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None

# Sidebar Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Dashboard", "Model Specs", "Predict"])

# --- Page 1: Dashboard ---
if page == "Dashboard":
    st.title("📊 Sentiment Analysis Dashboard")
    st.subheader("Analysis of Charlie Kirk's YouTube Comments")
    
    st.markdown("""
    ### Project Overview
    This application demonstrates a **Sentiment Analysis** system trained on YouTube comments related to Charlie Kirk. 
    The goal is to classify public opinion into three distinct categories:
    
    - **Positive**: Supportive or agreeing comments.
    - **Negative**: Critical or disagreeing comments.
    - **Neutral**: Objective observations or irrelevant chatter.
    
    ### Intention of the Model
    Understanding sentiment in social media comments is crucial for gauging public reception. 
    This model aims to automate the process of categorizing thousands of comments to provide quantitative insights into the audience's reaction.
    
    ### Methodology
    - **Algorithm**: K-Nearest Neighbors (KNN)
    - **Feature Extraction**: TF-IDF (Term Frequency-Inverse Document Frequency)
    - **Preprocessing**: Stemming, Stopword Removal, Regex Cleaning
    """)
    
    st.info("Navigate to 'Model Specs' to see performance metrics or 'Predict' to test the model yourself.")

# --- Page 2: Model Specs ---
elif page == "Model Specs":
    st.title("📈 Model Specifications")
    
    # Load Metrics
    metrics = load_metrics()
    if metrics:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Model Accuracy", f"{metrics['accuracy']*100:.2f}%")
        with col2:
            st.metric("K Neighbors", metrics['k'])
    else:
        st.warning("Metrics file not found. Run the training script first.")

    st.markdown("---")
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.subheader("Class Distribution")
        st.caption("Distribution of sentiments after partial undersampling.")
        if os.path.exists('class_distribution.png'):
            st.image('class_distribution.png')
        else:
            st.warning("Plot not found.")
            
    with col_b:
        st.subheader("Confusion Matrix")
        st.caption("Performance of the model on the test set.")
        if os.path.exists('confusion_matrix.png'):
            st.image('confusion_matrix.png')
        else:
            st.warning("Plot not found.")

    st.markdown("""
    ### Technical Details
    - **Balancing Strategy**: Partial undersampling was applied to the 'Neutral' class (capped at 4000 samples) to prevent it from overwhelming the model, ensuring better sensitivity to 'Positive' and 'Negative' sentiments.
    - **Distance Metric**: Cosine Similarity (efficient for high-dimensional text data).
    - **Weighting**: Distance-weighted (closer neighbors have more influence).
    """)

# --- Page 3: Predict ---
elif page == "Predict":
    st.title("🔮 Make a Prediction")
    st.markdown("Enter a sentence below to see how the model classifies it.")
    
    user_input = st.text_area("Enter text here:", height=100)
    
    if st.button("Predict"):
        if user_input.strip():
            # Load models
            knn, tfidf = load_models()
            
            if knn and tfidf:
                # Step 1: Preprocessing
                cleaned_text = preprocess_text(user_input)
                
                # Step 2: Vectorization
                vectorized_text = tfidf.transform([cleaned_text]).toarray()
                
                # Step 3: Prediction
                prediction = knn.predict(vectorized_text)[0]
                
                # Step 4: Display Results
                st.subheader("Step-by-Step Analysis")
                
                c1, c2, c3 = st.columns(3)
                
                with c1:
                    st.markdown("**1. Original Input**")
                    st.info(user_input)
                    
                with c2:
                    st.markdown("**2. Cleaned Text**")
                    st.text(cleaned_text)
                    st.caption("(Lowercase, stemmed, no stopwords)")
                    
                with c3:
                    st.markdown("**3. Prediction**")
                    if prediction == "Positive":
                        st.success(f"**{prediction}**")
                    elif prediction == "Negative":
                        st.error(f"**{prediction}**")
                    else:
                        st.warning(f"**{prediction}**")
            else:
                st.error("Model files not found. Please ensure the model is trained and exported.")
        else:
            st.warning("Please enter some text to predict.")
