import streamlit as st
import pandas as pd
import requests
import plotly.express as px

st.set_page_config(page_title="Fake Review Detector", layout="wide")
st.title("Fake Review Detection Dashboard")

tab1, tab2, tab3 = st.tabs(["Analyze Review", "Business Trust Scores", "Data Overview"])

with tab1:
    st.header("Check a Review")
    review_text = st.text_area("Paste a review:", height=150)
    stars = st.slider("Star rating:", 1, 5, 5)

    if st.button("Analyze"):
        if review_text:
            try:
                response = requests.post("http://localhost:8000/predict", 
                    json={"text": review_text, "stars": stars})
                result = response.json()

                col1, col2 = st.columns(2)
                with col1:
                    score = result['trust_score']
                    color = "green" if score >= 60 else "orange" if score >= 40 else "red"
                    st.metric("Trust Score", f"{round(score, 1)}/100")
                    if result['suspicious']:
                        st.error("SUSPICIOUS REVIEW")
                    else:
                        st.success("LIKELY GENUINE")

                with col2:
                    st.subheader("Flags")
                    if result['flags']:
                        for flag in result['flags']:
                            st.warning(flag)
                    else:
                        st.info("No red flags detected")

            except:
                st.error("API not running. Start it with: uvicorn src.api.main:app")

with tab2:
    st.header("Business Trust Scores")
    try:
        biz = pd.read_parquet('data/processed/business_trust_scores.parquet')

        col1, col2 = st.columns(2)
        with col1:
            min_reviews = st.slider("Minimum reviews:", 1, 50, 5)
        with col2:
            sort_by = st.selectbox("Sort by:", ['suspicious_review_pct', 'avg_trust_score', 'review_count'])

        filtered = biz[biz['review_count'] >= min_reviews].sort_values(sort_by, ascending=False)
        st.dataframe(filtered.head(50), use_container_width=True)

        fig = px.histogram(filtered, x='avg_trust_score', nbins=50, title='Trust Score Distribution')
        st.plotly_chart(fig, use_container_width=True)
    except:
        st.error("Business trust scores not found. Run the ensemble notebook first.")

with tab3:
    st.header("Dataset Overview")
    try:
        df = pd.read_parquet('data/processed/reviews_with_trust_scores.parquet')

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Reviews", f"{len(df):,}")
        col2.metric("Suspicious", f"{df['suspicious'].sum():,}")
        col3.metric("Avg Trust Score", f"{df['trust_score'].mean():.1f}")

        fig = px.histogram(df, x='trust_score', nbins=50, title='Review Trust Score Distribution', color_discrete_sequence=['steelblue'])
        st.plotly_chart(fig, use_container_width=True)
    except:
        st.error("Review data not found.")
