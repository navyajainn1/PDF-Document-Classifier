from src.pdf_reader import load_dataset
from src.preprocess import preprocess_text
from src.Classifier import train_model, save_model

documents, labels = load_dataset("data/pdfs")

clean_documents = []

for doc in documents:
    clean_documents.append(
        preprocess_text(doc)
    )

model, vectorizer = train_model(
    clean_documents,
    labels
)

save_model(
    model,
    vectorizer
)