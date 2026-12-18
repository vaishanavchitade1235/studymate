import os
import shutil

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from chunker import chunk_pages
from llm import answer_question
from pdf_reader import read_pdf
from vector_store import add_chunks, count_chunks, delete_document, list_documents, search

app = FastAPI(title="StudyMate")

# A browser blocks a website on one address from calling an API on another,
# unless the API allows it. These are the addresses of the React dev server.
# When you deploy later, add your real website address to this list.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


class Question(BaseModel):
    question: str
    source: str | None = None  # optional: search only inside this document


@app.get("/documents")
def documents():
    return {"documents": list_documents()}


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    name = os.path.basename(file.filename or "")
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    path = os.path.join(UPLOAD_DIR, name)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        pages = read_pdf(path)
    except Exception:
        os.remove(path)
        raise HTTPException(status_code=400, detail="This file could not be read as a PDF.")

    if not pages:
        os.remove(path)
        raise HTTPException(
            status_code=400,
            detail="No readable text found. Scanned PDFs are not supported yet.",
        )

    chunks = chunk_pages(pages, name)
    delete_document(name)  # remove the old version first, so re-uploads never mix
    add_chunks(chunks)

    return {"message": "Uploaded", "name": name, "pages": len(pages), "chunks": len(chunks)}


@app.delete("/documents/{name}")
def remove_document(name: str):
    name = os.path.basename(name)
    delete_document(name)
    path = os.path.join(UPLOAD_DIR, name)
    if os.path.exists(path):
        os.remove(path)
    return {"message": "Deleted", "name": name}


@app.post("/ask")
def ask(body: Question):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")
    if count_chunks() == 0:
        raise HTTPException(status_code=400, detail="Upload a document first.")

    hits = search(question, source=body.source)
    if not hits:
        return {"answer": "I could not find this in your notes.", "sources": []}

    try:
        answer = answer_question(question, hits)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"AI service error: {e}")

    # one entry per (file, page), sorted
    seen = set()
    sources = []
    for h in hits:
        key = (h["source"], h["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"source": h["source"], "page": h["page"]})
    sources.sort(key=lambda s: (s["source"], s["page"]))

    return {"answer": answer, "sources": sources}
