# import packages
import streamlit as st
import pandas as pd
import re
import os
import time
import plotly.express as px
from textblob import TextBlob
from dotenv import load_dotenv

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="GenAI Sentiment Analyzer",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    div.block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    h1 {
        color: #2c3e50;
        font-weight: 600;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #3498db;
        margin-bottom: 2rem;
    }
    h2, h3 {
        color: #34495e;
        font-weight: 500;
        margin-top: 2rem;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        font-weight: 500;
        background-color: #3498db;
        color: white;
        border: none;
        transition: background-color 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #2980b9;
    }
    .stDataFrame {
        border: 1px solid #e0e0e0;
        border-radius: 5px;
    }
    .stSelectbox>div>div {
        border-radius: 5px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
        color: #2c3e50;
        font-weight: 600;
    }
    div[data-testid="stMetricLabel"] {
        color: #7f8c8d;
        font-weight: 500;
    }
    .metric-container {
        background-color: white;
        padding: 1.5rem;
        border-radius: 5px;
        border: 1px solid #e0e0e0;
        text-align: center;
    }
    hr {
        margin: 2rem 0;
        border: none;
        height: 1px;
        background-color: #e0e0e0;
    }
    </style>
""", unsafe_allow_html=True)

# Helper function to get dataset path
def get_dataset_path():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(current_dir, "data", "customer_reviews.csv")  
    return csv_path

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return text

# Sentiment analysis function
def get_sentiment(text):
    text = clean_text(text)
    try:
        return TextBlob(text).sentiment.polarity 
    except Exception:
        return 0

# Header
st.title("🤖 GenAI Sentiment Analyzer")
st.markdown("Advanced AI-Powered Customer Review Analysis")

st.markdown("<br>", unsafe_allow_html=True)

# Layout two buttons side by side
col1, col2 = st.columns(2)

with col1:
    if st.button("📥 Load Dataset"):
        try:
            csv_path = get_dataset_path()
            df = pd.read_csv(csv_path)

            st.session_state["df"] = df.copy()
            st.success("✅ Dataset loaded successfully!")
        except FileNotFoundError:
            st.error("❌ Dataset not found. Make sure the CSV is in the /data/ folder.")
        except Exception as e:
            st.error(f"⚠️ Error loading dataset: {e}")

with col2:
    if st.button("🔍 Analyze Sentiment"):
        if "df" in st.session_state:
            with st.spinner("🔍 Analyzing sentiment... please wait"):
                df = st.session_state["df"].copy()
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.03)
                    progress_bar.progress(i + 1)

                # Validate required columns
                if "SUMMARY" not in df.columns or "PRODUCT" not in df.columns:
                    st.error("❌ The dataset must include 'SUMMARY' and 'PRODUCT' columns.")
                else:
                    # Compute sentiment score
                    df["SENTIMENT_SCORE"] = df["SUMMARY"].apply(get_sentiment)

                    # Assign sentiment labels
                    def label_sentiment(score):
                        if score > 0.2:
                            return "Positive"
                        elif score < -0.2:
                            return "Negative"
                        else:
                            return "Neutral"

                    df["SENTIMENT_LABEL"] = df["SENTIMENT_SCORE"].apply(label_sentiment)
                    st.session_state["df"] = df
                    st.success("✅ Sentiment analysis completed!")
        else:
            st.warning("⚠️ Please load the dataset first.")

st.markdown("<hr>", unsafe_allow_html=True)

# Display dataset and charts
if "df" in st.session_state:
    df = st.session_state["df"]

    # Statistics cards
    if "SENTIMENT_LABEL" in df.columns:
        st.subheader("📊 Overview")
        
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        
        with metric_col1:
            st.metric("Total Reviews", f"{len(df):,}")
        
        with metric_col2:
            positive_count = len(df[df["SENTIMENT_LABEL"] == "Positive"])
            positive_pct = (positive_count/len(df)*100)
            st.metric("Positive", f"{positive_count:,}", f"{positive_pct:.1f}%")
        
        with metric_col3:
            negative_count = len(df[df["SENTIMENT_LABEL"] == "Negative"])
            negative_pct = (negative_count/len(df)*100)
            st.metric("Negative", f"{negative_count:,}", f"{negative_pct:.1f}%")
        
        with metric_col4:
            avg_sentiment = df["SENTIMENT_SCORE"].mean()
            st.metric("Avg Score", f"{avg_sentiment:.3f}")
        
        st.markdown("<br>", unsafe_allow_html=True)

    # Filter section
    st.subheader("🔍 Filter Options")
    product_list = ["All Products"] + sorted(df["PRODUCT"].dropna().unique().tolist())
    product = st.selectbox("Select Product", product_list)

    if product != "All Products":
        filtered_df = df[df["PRODUCT"] == product]
    else:
        filtered_df = df

    st.subheader(f"📁 Reviews: {product}")
    st.dataframe(filtered_df, use_container_width=True, height=400)

    # Only show charts if sentiment analysis has been done
    if "SENTIMENT_LABEL" in df.columns and "SENTIMENT_SCORE" in df.columns:
        
        st.subheader("📈 Analytics")
        
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            st.markdown("**Average Sentiment Score by Product**")
            grouped = filtered_df.groupby("PRODUCT")["SENTIMENT_SCORE"].mean().sort_values(ascending=False)
            fig1 = px.bar(
                x=grouped.index,
                y=grouped.values,
                color=grouped.values,
                color_continuous_scale="RdYlGn",
                labels={"x": "Product", "y": "Average Sentiment Score"}
            )
            fig1.update_layout(
                plot_bgcolor='#f8f9fa',
                paper_bgcolor='#f8f9fa',
                font=dict(size=12, color='#000000'),
                showlegend=False,
                height=400,
                margin=dict(t=20, b=60, l=60, r=20),
                xaxis=dict(tickfont=dict(size=11, color='#000000')),
                yaxis=dict(tickfont=dict(size=11, color='#000000'))
            )
            st.plotly_chart(fig1, use_container_width=True)

        with chart_col2:
            st.markdown("**Sentiment Distribution**")
            sentiment_counts = filtered_df["SENTIMENT_LABEL"].value_counts()
            colors = {'Positive': '#27ae60', 'Neutral': '#95a5a6', 'Negative': '#e74c3c'}
            fig2 = px.bar(
                x=sentiment_counts.index,
                y=sentiment_counts.values,
                color=sentiment_counts.index,
                color_discrete_map=colors,
                labels={"x": "Sentiment", "y": "Count"}
            )
            fig2.update_layout(
                plot_bgcolor='#f8f9fa',
                paper_bgcolor='#f8f9fa',
                font=dict(size=12, color='#000000'),
                showlegend=False,
                height=400,
                margin=dict(t=20, b=60, l=60, r=20),
                xaxis=dict(tickfont=dict(size=11, color='#000000')),
                yaxis=dict(tickfont=dict(size=11, color='#000000'))
            )
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("ℹ️ Click **Analyze Sentiment** to generate analytics and insights.")

# Footer
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #95a5a6; font-size: 0.9em;'>Powered by GenAI • Streamlit • TextBlob</p>", unsafe_allow_html=True)