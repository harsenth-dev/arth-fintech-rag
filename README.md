# FinBase Customer Support Assistant (RAG)

AI-powered FinTech customer support assistant that answers questions only from the
provided FinBase knowledge base (6 PDFs), with source citations.

## Problem
Customers ask about FD rates, UPI refunds, credit card fees, savings rules,
personal loans and KYC. A normal chatbot may invent financial values. This
assistant retrieves the relevant policy first and answers only from it.

## Architecture
```
6 PDFs -> text extraction (pypdf) -> cleaning -> chunking (800 chars, 100 overlap)
       -> embeddings (all-MiniLM-L6-v2) -> FAISS vector index
Question -> query embedding -> top-4 similarity search -> relevance check
         -> grounded answer + sources (document, category, page)
```

## Datasets
| File | Category |
|---|---|
| sample_1.pdf | Fixed Deposits & Wealth |
| sample_2.pdf | Payments, UPI & Refunds |
| sample_3.pdf | Credit Cards |
| sample_4.pdf | Savings Accounts |
| sample_5.pdf | Personal Loans |
| sample_6.pdf | KYC, Compliance & Security |

## Key decisions
- **Chunking:** 800 characters with 100 overlap keeps policy values with their context.
- **Embeddings:** `all-MiniLM-L6-v2` (local, free, fast) for semantic matching.
- **Vector store:** FAISS `IndexFlatIP` with normalized vectors (cosine similarity).
- **Hallucination prevention:** if best similarity < 0.35, the assistant says the
  information is not in the knowledge base instead of inventing an answer.
- **Citations:** built from retrieved metadata (document, category, page), never invented.
- **Follow-ups:** short follow-up questions are combined with the previous question
  for retrieval, using a conversation id.
- **Answer style:** extractive from the retrieved chunk, so financial values stay exact.

## Run locally
```bash
pip install -r requirements.txt
python -m uvicorn app:app --reload
```
Open http://127.0.0.1:8000

## API
- `GET /health` -> status, chunk count
- `POST /api/chat` with `{"question": "...", "conversation_id": "web"}`
  returns `answer`, `sources`, `grounded`, `confidence`

## Evaluation
```bash
python evaluate.py
```
Checks one known question per PDF (correct document retrieved) plus an
unsupported home-loan question that must not be invented. Reports retrieval accuracy.

## Limitations & future work
- Extractive answers; an LLM (Gemini/OpenAI) with a grounded prompt can rewrite
  answers more naturally.
- React frontend, hybrid keyword+vector search, reranking and persistent vector
  DB (Chroma) are natural next steps.
