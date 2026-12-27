import os, glob, re
import numpy as np, faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

CATEGORIES = {
    "sample_1.pdf": "Fixed Deposits & Wealth",
    "sample_2.pdf": "Payments, UPI & Refunds",
    "sample_3.pdf": "Credit Cards",
    "sample_4.pdf": "Savings Accounts",
    "sample_5.pdf": "Personal Loans",
    "sample_6.pdf": "KYC, Compliance & Security",
}

def clean(text):
    text = re.sub(r"\s+", " ", text or "")
    return text.strip()

def chunk_text(text, size=800, overlap=100):
    chunks, start = [], 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if len(piece) > 80:
            chunks.append(piece)
        start += size - overlap
    return chunks

model = None
index = None
chunks, sources = [], []

def load_rag():
    global model, index, chunks, sources
    if index is not None:
        return
    model = SentenceTransformer("all-MiniLM-L6-v2")
    chunks, sources = [], []

    for path in sorted(glob.glob("data/*.pdf")):
        name = os.path.basename(path)
        reader = PdfReader(path)
        for i, page in enumerate(reader.pages):
            for piece in chunk_text(clean(page.extract_text())):
                chunks.append(piece)
                sources.append({
                    "document": name,
                    "category": CATEGORIES.get(name, "General"),
                    "page": i + 1,
                })

    embeddings = model.encode(chunks, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    print("Loaded chunks:", len(chunks))


import threading
threading.Thread(target=load_rag, daemon=True).start()

app = FastAPI(title="FinBase Customer Support Assistant")

from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
history = {}

class Query(BaseModel):
    question: str
    conversation_id: str = "default"

@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(chunks), "documents": 6}

@app.post("/api/chat")
def chat(q: Query):
    load_rag()
    question = q.question.strip()
    if not question:
        return {"answer": "Please enter a question.", "sources": [], "grounded": False}

    # Follow-up handling: combine with previous question for retrieval
    prev = history.get(q.conversation_id, "")
    search_text = (prev + " " + question) if len(question.split()) <= 6 and prev else question

    qv = model.encode([search_text], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(qv, 4)

    if float(scores[0][0]) < 0.35:
        return {
            "answer": "I could not find this information in the provided FinBase knowledge base. Please contact FinBase customer support for clarification.",
            "sources": [], "grounded": False,
        }

    results, seen = [], set()
    for score, idx in zip(scores[0], ids[0]):
        src = sources[idx]
        key = (src["document"], src["page"])
        if key in seen:
            continue
        seen.add(key)
        results.append((float(score), chunks[idx], src))

    best_score, best_chunk, best_src = results[0]
    answer = best_chunk[:700]
    history[q.conversation_id] = question

    return {
        "answer": answer,
        "sources": [
            {**src, "relevance": round(score, 3)}
            for score, _, src in results
        ],
        "grounded": True,
        "confidence": round(best_score, 3),
    }

from fastapi.staticfiles import StaticFiles
if os.path.isdir("frontend/dist"):
    app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="frontend")
else:
    @app.get("/", response_class=HTMLResponse)
    def home():
        return open("index.html", encoding="utf-8").read()
