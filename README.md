# PDF Document Classifier

## Overview
This project classifies PDF documents into predefined categories using Natural Language Processing (NLP) and Machine Learning.

## Categories
- Legal
- Medical
- Research
- Invoice
- Resume
- Bank Statement
- Business Report

## Technologies Used
- Python
- pdfplumber
- NLTK
- Scikit-learn
- Pandas
- Joblib

## Workflow
1. PDF Text Extraction
2. Text Preprocessing
3. TF-IDF Vectorization
4. Multinomial Naive Bayes Classification
5. CSV Output Generation

## Output
The system generates a CSV file containing:
- PDF File Name
- Predicted Category
- Confidence Score