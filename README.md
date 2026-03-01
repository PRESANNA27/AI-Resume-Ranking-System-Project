# 🚀 AI Resume Ranking System

A GPU-Accelerated Semantic Resume Screening System built using Transformer Embeddings and Cosine Similarity.

---

## 🧠 Project Overview

This project intelligently ranks resumes based on their semantic similarity to a given job description.

Unlike traditional keyword matching systems, this application uses transformer-based embeddings to understand contextual meaning and perform accurate job-resume matching.

---

## 🔥 Key Features

- ✅ Semantic Resume Ranking using Transformer Embeddings
- ✅ GPU Acceleration (CUDA enabled)
- ✅ Skill Gap Analysis (Matched & Missing Skills)
- ✅ Interactive Web Interface (Streamlit)
- ✅ Professional Data Visualization (Plotly)
- ✅ CSV Export of Ranking Results
- ✅ Explainable ATS-Style Evaluation

---

## 🛠️ Tech Stack

- Python
- PyTorch (CUDA)
- Sentence-Transformers
- HuggingFace Transformers
- Scikit-learn
- Streamlit
- Plotly
- PyPDF2
- Git & GitHub

---

## ⚙️ How It Works

1. Convert Job Description into semantic embedding
2. Convert Resumes into semantic embeddings
3. Compute Cosine Similarity
4. Rank resumes based on similarity score
5. Perform Skill Match & Gap Analysis
6. Display results via interactive dashboard

---

## 🚀 Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/AI-Resume-Ranking-System-Project.git
cd AI-Resume-Ranking-System-Project
pip install -r requirements.txt
streamlit run app.py
