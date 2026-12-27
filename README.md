# FinBase Customer Support Assistant

A small retrieval-augmented customer support application over the six supplied FinBase PDFs. It retrieves source passages before answering, returns document and page references, and abstains when the best retrieval score is below a configurable threshold.

## RAG architecture

The presentation-ready black-and-white diagram is available as [`architecture.svg`](architecture.svg).

```mermaid
flowchart LR
  subgraph Ingestion[Offline ingestion]
    PDF[Six policy PDFs] --> Extract[pypdf page text extraction]
    Extract --> Clean[Whitespace cleanup]
    Clean --> Chunk[800-character chunks, 100-character overlap]
    Chunk --> Metadata[Attach document, category, page]
    Metadata --> Embed[FastEmbed ONNX embeddings, normalized]
    Embed --> FAISS[FAISS IndexFlatIP + chunks.pkl]
  end
  subgraph Request[Question answering]
    UI[React customer support UI] --> API[FastAPI /api/chat]
    API --> Query[Embed question with recent conversation context]
    Query --> Search[FAISS top-k cosine similarity]
    FAISS --> Search
    Search --> Gate{Best score >= threshold?}
    Gate -->|No| Abstain[Say information was not found]
    Gate -->|Yes| Context[Retrieved passages + metadata]
    Context --> LLM[Grounded LLM, when configured]
    Context --> Fallback[Extractive passage fallback]
    LLM --> Response[Answer + source references]
    Fallback --> Response
    Abstain --> API
    Response --> API --> UI
  end
```

The vector index and chunk metadata are saved locally as `index.faiss` and `chunks.pkl`. On startup the app loads those files, or builds them from `data/*.pdf` if either file is absent. Delete both files to rebuild the index after changing the PDFs or chunking settings.

## Technology choices

- **Extraction and preprocessing:** `pypdf` extracts each PDF page. Whitespace is normalized, and each chunk retains its source filename, category, and page number.
- **Chunking:** fixed 800-character chunks with 100-character overlap. This is a simple baseline that preserves nearby policy details; section-aware chunking would be a useful improvement if the PDFs have reliable headings.
- **Embeddings:** FastEmbed runs the ONNX export of `sentence-transformers/all-MiniLM-L6-v2`; this keeps the same 384-dimensional embedding family while using a lighter runtime than PyTorch. No embedding API key is needed.
- **Vector search:** FAISS `IndexFlatIP`; vectors are normalized, so inner product ranks cosine similarity. The API returns up to four distinct document/page results.
- **Answer generation:** set `GEMINI_API_KEY` to enable Gemini generation through the `google-genai` SDK (default model `gemini-2.5-flash`). The prompt restricts answers to retrieved context and asks for `[S1]` style citations. Without a key, the service returns the best retrieved passage. If the provider call fails, it falls back to that passage.
- **Abstention:** if the top retrieval score is below `MIN_RELEVANCE` (default `0.35`), the system returns a not-found response without calling the LLM.
- **Follow-ups:** recent user and assistant turns are kept in process memory per conversation ID. Recent user questions are included in the retrieval query; the turns are also passed to the LLM for conversational context.

## Run locally

Use Python 3.10 or newer. The lightweight ONNX embedding model loads on the first question. From the project root:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Open `http://127.0.0.1:8000`. For the React development server, start the backend, then run `npm install` and `npm run dev` from `frontend/`. The existing Vite config proxies `/api` requests to `http://127.0.0.1:8000`.

## Deploy to Render

The repository includes [`render.yaml`](render.yaml) for a single Python web service. Push the project (including `data/`, `index.faiss`, and `chunks.pkl`) to a GitHub, GitLab, or Bitbucket repository, connect that repository in Render, and apply the Blueprint. Set `GEMINI_API_KEY` as a secret in Render; do not commit `.env`.

### Environment variables

Copy `.env.example` to `.env` and load it in your shell or deployment environment. The app reads environment variables directly; it does not automatically load `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | empty | Enables Gemini generation; keep the key server-side. |
| `LLM_MODEL` | `gemini-2.5-flash` | Gemini model name. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | FastEmbed ONNX embedding model. |
| `EMBEDDING_LOCAL_ONLY` | `false` | Set to `true` to require the model to already exist in FastEmbed's local cache. |
| `RETRIEVAL_TOP_K` | `4` | Maximum nearest neighbors requested from FAISS. |
| `MIN_RELEVANCE` | `0.35` | Minimum top cosine score required to answer. Tune on evaluation questions. |

## API

- `GET /health` returns status, loaded chunk and document counts, and `answer_mode` (`llm` or `extractive`).
- `POST /api/chat` accepts `{"question":"What is the minimum fixed deposit amount?","conversation_id":"web"}` and returns `answer`, `sources`, `grounded`, `confidence`, and `answer_mode`.
- `sources` contains document, category, page, and retrieval relevance. LLM answers may refer to these results as `[S1]`, `[S2]`, and so on.

## Evaluation

Run `python evaluate.py`. The small evaluation set checks expected source-document retrieval for one question per PDF, basic answer keyword coverage, and abstention on an unsupported home-loan question. It reports Recall@4, grounded response rate, keyword coverage, and abstention.

This is a smoke evaluation, not a rigorous correctness benchmark: keyword checks can miss correct paraphrases and do not verify every financial value or citation claim. For a stronger evaluation, label a larger set with expected passages and answer facts, then score retrieval precision/recall, factual correctness, groundedness, citation precision, and unsupported-question abstention. Review threshold changes against both relevant and irrelevant queries.

## Dataset

| File | Category |
|---|---|
| `sample_1.pdf` | Fixed Deposits & Wealth |
| `sample_2.pdf` | Payments, UPI & Refunds |
| `sample_3.pdf` | Credit Cards |
| `sample_4.pdf` | Savings Accounts |
| `sample_5.pdf` | Personal Loans |
| `sample_6.pdf` | KYC, Compliance & Security |

## Known limitations

- Retrieval is semantic-only; lexical search and reranking may help exact policy terms and numbers.
- Conversation history and chat state live in process memory and reset when the server restarts.
- The relevance threshold is a heuristic and should be calibrated with a representative labeled set.
- FAISS uses a local flat index, suitable for this small dataset but not a multi-user hosted vector service.
- LLM source markers are prompted and the UI lists retrieved references, but citation entailment is not automatically verified.
