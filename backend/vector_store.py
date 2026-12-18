import chromadb
from sentence_transformers import SentenceTransformer

# Turns text into 384 numbers that capture its meaning.
# Downloads once (about 90 MB) the first time you run the server.
model = SentenceTransformer("all-MiniLM-L6-v2")

# A database saved in the "chroma_db" folder on your computer.
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection("notes")


def add_chunks(chunks):
    """Store chunks (text + numbers + page + file name) in the database."""
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts).tolist()
    ids = [f"{c['source']}-p{c['page']}-{i}" for i, c in enumerate(chunks)]
    metadatas = [{"source": c["source"], "page": c["page"]} for c in chunks]
    collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)


def delete_document(source):
    """Remove every chunk that came from this file."""
    collection.delete(where={"source": source})


def list_documents():
    """Names of all uploaded documents."""
    data = collection.get(include=["metadatas"])
    return sorted({m["source"] for m in data["metadatas"]})


def count_chunks():
    return collection.count()


def search(question, k=4, source=None):
    """Find the k chunks closest in meaning to the question.
    If `source` is given, search only inside that document."""
    q_embedding = model.encode([question]).tolist()

    options = {"query_embeddings": q_embedding, "n_results": k}
    if source:
        options["where"] = {"source": source}

    results = collection.query(**options)

    hits = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        hits.append({"text": doc, "page": meta["page"], "source": meta["source"]})
    return hits
