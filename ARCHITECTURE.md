# Project Architecture

## Overview

This project follows a standard Machine Learning pipeline architecture
designed for resume screening and similarity analysis.

## Architecture Components

### 1. Data Input Layer

-   Resume files (PDF/DOCX)
-   Job description input
-   Dataset loading

### 2. Data Processing Layer

-   Text extraction
-   Text cleaning
-   Stopword removal
-   Tokenization

### 3. Feature Engineering Layer

-   Text vectorization (TF-IDF / CountVectorizer)
-   Numerical feature creation

### 4. Model Layer

-   Cosine similarity calculation
-   Resume ranking algorithm

### 5. Output Layer

-   Similarity score output
-   Ranked resumes
-   Visualization

## Architecture Flow

Input → Preprocessing → Feature Engineering → Model → Output

## Technologies

-   Python
-   NLP libraries
-   Scikit-learn
-   Jupyter Notebook
