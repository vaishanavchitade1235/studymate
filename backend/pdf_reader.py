import fitz  # PyMuPDF


def read_pdf(path):
    """Read a PDF and return a list like [{"page": 1, "text": "..."}, ...]."""
    doc = fitz.open(path)
    pages = []
    for number, page in enumerate(doc, start=1):
        text = page.get_text()
        if text.strip():  # skip blank pages
            pages.append({"page": number, "text": text})
    doc.close()
    return pages

