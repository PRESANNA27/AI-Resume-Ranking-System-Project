import os
import torch
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader
from model import get_embedding

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# Job Description
job_description = """
Looking for a Machine Learning Engineer skilled in Python,
Deep Learning, NLP and SQL.
Experience with PyTorch and data analysis required.
"""

jd_embedding = get_embedding(job_description)

resumes_folder = "resumes"
scores = []

def extract_text_from_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

for file in os.listdir(resumes_folder):
    if file.endswith(".pdf"):
        path = os.path.join(resumes_folder, file)

        print(f"Processing {file}...")

        resume_text = extract_text_from_pdf(path)

        resume_embedding = get_embedding(resume_text)

        similarity = cosine_similarity(
            jd_embedding.cpu().reshape(1, -1),
            resume_embedding.cpu().reshape(1, -1)
        )[0][0]

        scores.append((file, similarity))

# Sort by similarity (descending)
scores.sort(key=lambda x: x[1], reverse=True)

print("\n--- Resume Ranking ---")
for i, (file, score) in enumerate(scores, 1):
    print(f"{i}. {file} --> Score: {score:.4f}")