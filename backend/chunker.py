def chunk_text(text, chunk_size=800, overlap=150):
    """Cut text into pieces of about 800 characters.
    Neighbouring pieces overlap by 150 characters, so a sentence that is cut
    at the edge still appears whole in the next piece."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def chunk_pages(pages, file_name):
    """Chunk every page and remember where each chunk came from."""
    all_chunks = []
    for p in pages:
        for piece in chunk_text(p["text"]):
            all_chunks.append({"text": piece, "page": p["page"], "source": file_name})
    return all_chunks
