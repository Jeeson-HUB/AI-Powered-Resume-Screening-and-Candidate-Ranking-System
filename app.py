

import streamlit as st
import pdfplumber
import docx
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity



# Functions


def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + " "
    return text


def extract_text_from_docx(file):
    doc = docx.Document(file)
    text = ""
    for para in doc.paragraphs:
        text += para.text + " "
    return text


def extract_text(file):
    if file.name.endswith(".pdf"):
        return extract_text_from_pdf(file)
    elif file.name.endswith(".docx"):
        return extract_text_from_docx(file)
    else:
        return ""


def calculate_similarity(job_desc, resumes):
    
    documents = [job_desc] + resumes
    
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(documents)
    
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])
    
    return similarity[0]



# Streamlit UI


st.title("AI Resume Screening System")

st.write("Upload resumes and compare with Job Description")


# Job Description input
job_description = st.text_area("Enter Job Description")


# Resume upload
uploaded_files = st.file_uploader(
    "Upload Resumes (PDF or DOCX)",
    type=["pdf", "docx"],
    accept_multiple_files=True
)


if st.button("Analyze Resumes"):
    
    if job_description == "":
        st.error("Please enter Job Description")
    
    elif uploaded_files is None or len(uploaded_files) == 0:
        st.error("Please upload resumes")
    
    else:
        
        resume_texts = []
        file_names = []
        
        for file in uploaded_files:
            text = extract_text(file)
            resume_texts.append(text)
            file_names.append(file.name)
        
        
        scores = calculate_similarity(job_description, resume_texts)
        
        
        results = pd.DataFrame({
            "Resume": file_names,
            "Similarity Score": scores
        })
        
        
        results = results.sort_values(
            by="Similarity Score",
            ascending=False
        )
        
        
        st.success("Analysis Complete")
        
        
        st.dataframe(results)
        
        
        st.bar_chart(results.set_index("Resume"))