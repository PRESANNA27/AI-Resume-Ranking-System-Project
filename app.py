import streamlit as st
import torch
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader
from model import get_embedding
import plotly.express as px

# ---------------------------
# Page Config (MUST BE FIRST STREAMLIT COMMAND)
# ---------------------------
st.set_page_config(page_title="AI Resume Ranker", layout="wide")

# ---------------------------
# Custom Styling
# ---------------------------
st.markdown("""
<style>
.main {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: white;
}

.stTextArea textarea {
    background-color: #1e293b;
    color: white;
}

.stButton>button {
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    color: white;
    font-weight: bold;
    border-radius: 10px;
    height: 3em;
    width: 100%;
}

.card {
    background: rgba(255,255,255,0.05);
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 4px 30px rgba(0,0,0,0.1);
    backdrop-filter: blur(6px);
    margin-bottom: 20px;
}

.badge {
    padding: 5px 10px;
    border-radius: 8px;
    font-weight: bold;
    color: white;
}

.good { background-color: #22c55e; }
.medium { background-color: #f59e0b; }
.low { background-color: #ef4444; }
</style>
""", unsafe_allow_html=True)

# ---------------------------
# Header
# ---------------------------
st.markdown("""
<h1 style='text-align: center; font-size: 3rem;'>
🚀 AI Resume Ranking System
</h1>
<p style='text-align: center; font-size: 1.2rem; color: #cbd5e1;'>
Semantic Matching • Skill Gap Analysis • GPU Accelerated
</p>
""", unsafe_allow_html=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
st.write("Using device:", device)

# ---------------------------
# Skill Extraction
# ---------------------------
def extract_keywords(text):
    skills = [
        "python", "sql", "machine learning", "deep learning",
        "nlp", "pytorch", "tensorflow", "data analysis",
        "react", "java", "c++", "tableau"
    ]
    text = text.lower()
    return [skill for skill in skills if skill in text]

# ---------------------------
# PDF Text Extraction
# ---------------------------
def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content
    return text

# ---------------------------
# Inputs
# ---------------------------
job_description = st.text_area("Enter Job Description")

uploaded_files = st.file_uploader(
    "Upload Resume PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

# ---------------------------
# Ranking Logic
# ---------------------------
if st.button("Rank Resumes"):

    if job_description and uploaded_files:

        with st.spinner("Analyzing resumes..."):

            jd_embedding = get_embedding(job_description)
            jd_skills = extract_keywords(job_description)

            scores = []
            progress = st.progress(0)

            for i, uploaded_file in enumerate(uploaded_files):

                resume_text = extract_text_from_pdf(uploaded_file)
                resume_embedding = get_embedding(resume_text)

                similarity = cosine_similarity(
                    jd_embedding.cpu().reshape(1, -1),
                    resume_embedding.cpu().reshape(1, -1)
                )[0][0]

                resume_skills = extract_keywords(resume_text)

                matched = list(set(jd_skills) & set(resume_skills))
                missing = list(set(jd_skills) - set(resume_skills))

                scores.append({
                    "Resume": uploaded_file.name,
                    "Score": similarity,
                    "Matched Skills": ", ".join(matched) if matched else "None",
                    "Missing Skills": ", ".join(missing) if missing else "None"
                })

                progress.progress((i + 1) / len(uploaded_files))

        # Convert to DataFrame
        df = pd.DataFrame(scores)
        df = df.sort_values(by="Score", ascending=False)

        # ---------------------------
        # Display Ranking Cards
        # ---------------------------
        st.subheader("🏆 Ranking Results")

        for index, row in df.iterrows():

            score_percent = row["Score"] * 100

            if score_percent > 75:
                badge_class = "good"
                label = "Excellent Match"
            elif score_percent > 50:
                badge_class = "medium"
                label = "Good Match"
            else:
                badge_class = "low"
                label = "Needs Improvement"

            st.markdown(f"""
            <div class="card">
                <h3>{row['Resume']}</h3>
                <span class="badge {badge_class}">{label}</span>
                <p><b>Match Score:</b> {score_percent:.2f}%</p>
                <p><b>Matched Skills:</b> {row['Matched Skills']}</p>
                <p><b>Missing Skills:</b> {row['Missing Skills']}</p>
            </div>
            """, unsafe_allow_html=True)

        # ---------------------------
        # Professional Plotly Graph
        # ---------------------------
        st.subheader("📊 Resume Match Comparison")

        chart_df = df.copy()
        chart_df["Score (%)"] = chart_df["Score"] * 100

        fig = px.bar(
            chart_df,
            x="Resume",
            y="Score (%)",
            text="Score (%)",
            color="Score (%)",
            color_continuous_scale="viridis"
        )

        fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
        fig.update_layout(
            xaxis_title="Resume",
            yaxis_title="Match Percentage",
            yaxis=dict(range=[0, 100]),
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

        # ---------------------------
        # Export CSV
        # ---------------------------
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download Results as CSV",
            csv,
            "resume_ranking_results.csv",
            "text/csv"
        )

    else:
        st.warning("Please enter job description and upload resumes.")