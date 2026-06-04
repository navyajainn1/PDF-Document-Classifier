import os
import joblib
import pandas as pd

from src.pdf_reader import extract_text_from_pdf
from src.preprocess import preprocess_text

# Load saved files
model = joblib.load("models/pdf_classifier.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

results = []

pdf_folder = "data/test_pdfs"   # put 10 PDFs here

for pdf_file in os.listdir(pdf_folder):

    if pdf_file.endswith(".pdf"):

        pdf_path = os.path.join(pdf_folder, pdf_file)

        text = extract_text_from_pdf(pdf_path)

        clean_text = preprocess_text(text)

        X = vectorizer.transform([clean_text])

        prediction = model.predict(X)[0]

        confidence = model.predict_proba(X).max()

        results.append({
            "pdf_file_name": pdf_file,
            "assigned_category": prediction,
            "confidence_score": round(confidence, 4)
        })

df = pd.DataFrame(results)

os.makedirs("output", exist_ok=True)

df.to_csv("output/predictions.csv", index=False)

print(df)
print("\nCSV saved successfully!")