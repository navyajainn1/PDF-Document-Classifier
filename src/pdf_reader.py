import os
import pdfplumber


def extract_text_from_pdf(pdf_path):
    text = ""

    try:
        with pdfplumber.open(pdf_path) as pdf:

            # Handle empty PDFs
            if len(pdf.pages) == 0:
                print(f"Empty PDF: {pdf_path}")
                return ""

            for page in pdf.pages:

                page_text = page.extract_text()

                if page_text:
                    text += page_text + " "

        # Handle PDFs with no extractable text
        if not text.strip():
            print(f"No extractable text found: {pdf_path}")
            return ""

        return text.strip()

    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return ""

def load_dataset(dataset_path):

    documents = []
    labels = []

    for category in os.listdir(dataset_path):

        category_path = os.path.join(dataset_path, category)

        if os.path.isdir(category_path):

            for pdf_file in os.listdir(category_path):

                if pdf_file.endswith(".pdf"):

                    pdf_path = os.path.join(category_path, pdf_file)

                    text = extract_text_from_pdf(pdf_path)

                    # Skip completely empty PDFs
                    if text:

                        documents.append(text)
                        labels.append(category)

    return documents, labels