import pymupdf


def extract_text_from_pdf(uploaded_file):
    """Extract text from an uploaded PDF resume."""

    try:
        pdf_document = pymupdf.open(
            stream=uploaded_file.getvalue(),
            filetype="pdf"
        )

        extracted_text = ""

        for page in pdf_document:
            extracted_text += page.get_text() + "\n"

        pdf_document.close()

        if not extracted_text.strip():
            return None

        return extracted_text.strip()

    except Exception as error:
        print(f"PDF extraction error: {error}")
        return None