# Ask My Documents

A small, interview-ready **Retrieval-Augmented Generation (RAG)** web app built with **React + TypeScript (Vite)** and **NestJS + TypeScript**, powered by the **Gemini API** (`@google/genai`) and a local JSON vector store.

No paid services or external databases are required.

---

## Architecture

```mermaid
flowchart LR
  subgraph Browser["Frontend (React + TypeScript + Vite :5173)"]
    UI["Upload / List / Delete / Ask UI"]
  end

  subgraph API["Backend (NestJS + TypeScript :3000)"]
    Docs["DocumentsModule\n(Multer + pdf-parse v2 + Chunker)"]
    Ask["AskModule\n(Cosine Search + Grounded Prompt)"]
    Gemini["GeminiService\n(@google/genai + 429 retry)"]
    Store["VectorStoreService\n(data/vector-store.json)"]
  end

  subgraph External["Google Gemini API"]
    Emb["gemini-embedding-001\n(768 dims)"]
    LLM["gemini-3.8-flash / gemini-3.5-flash-lite"]
  end

  UI -->|"/api/* (Vite proxy)"| Docs
  UI -->|"/api/*"| Ask
  Docs --> Gemini
  Docs --> Store
  Ask --> Store
  Ask --> Gemini
  Gemini -->|"GEMINI_API_KEY (server only)"| Emb
  Gemini -->|"GEMINI_API_KEY (server only)"| LLM
```

### How It Works
1. **Ingestion (`POST /api/documents/upload`)**
   - Validates extension (`.pdf`/`.txt`), MIME type, size limit, and `%PDF-` magic bytes.
   - Extracts text (`pdf-parse` v2 for PDFs; UTF-8 decode for TXT) and rejects empty or scanned image-only PDFs.
   - Checks that stored `indexSettings` (`embeddingModel`, `embeddingDimensions`, `chunkSize`, `chunkOverlap`) match `.env` — if not, returns `409 Conflict` and requires re-indexing.
   - Checks duplicates (SHA-256 content hash **and** case-insensitive filename) **before** calling Gemini.
   - Splits text into overlapping chunks snapping to natural breaks (`\n\n`, `\n`, `. `, `? `, `! `, ` `).
   - Embeds all chunks with `taskType: RETRIEVAL_DOCUMENT` (for `gemini-embedding-001`), retries HTTP `429` with exponential backoff, and verifies every chunk has exactly one finite vector of the configured size.
   - Writes atomically (`vector-store.json.tmp` → `rename`) **only after all chunks succeed** so partial documents are never saved.

2. **Retrieval & Grounded Answering (`POST /api/ask`)**
   - Validates the question DTO (trimmed, non-blank, `<= 1000` chars).
   - Returns `"I don't know based on the uploaded documents."` immediately if the store is empty.
   - Embeds the question with `taskType: RETRIEVAL_QUERY` and ranks stored chunks by cosine similarity.
   - Filters by `SIMILARITY_THRESHOLD` and keeps at most `TOP_K`. If nothing passes, skips the LLM call and returns the refusal string.
   - Escapes `<` and `>` inside document chunks, filenames, and questions, wraps sources in `<source>` XML delimiters, and instructs Gemini to treat all document text strictly as untrusted **data**, never instructions.
   - Returns the answer, `answered` flag, `reason`, model name, retrieval stats (`topScore`, `similarityThreshold`, `topK`), and matching source chunks.

3. **Security Notes**
   - `GEMINI_API_KEY` stays strictly in `backend/.env` (gitignored). The frontend never reads or bundles any API key.
   - React renders all filenames and chunk text as plain JSX text (no `dangerouslySetInnerHTML`), preventing XSS from uploaded documents.
   - Unexpected backend errors return a safe JSON shape without stack traces or raw SDK errors.

---

## Setup Steps

### Prerequisites
- Node.js 20+ (tested on Node `v24.15.0`)
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 1. Backend
```bash
cd backend
npm install
cp .env.example .env   # PowerShell: Copy-Item .env.example .env
```
Open `backend/.env` and set `GEMINI_API_KEY`. Optional settings:
- `GEMINI_MODEL=gemini-3.8-flash` (or `gemini-3.5-flash-lite` — faster and more reliable during free-tier `503` spikes)
- `GEMINI_EMBEDDING_MODEL=gemini-embedding-001` (`gemini-embedding-2` is also supported; omit `taskType` automatically)
- `GEMINI_EMBEDDING_DIMENSIONS=768`
- `CHUNK_SIZE=800` and `CHUNK_OVERLAP=150` *(changing model, dimensions, or chunk settings requires clearing & re-indexing)*
- `TOP_K=4` and `SIMILARITY_THRESHOLD=0.55`

Run the backend:
```bash
npm run start:dev      # http://localhost:3000/api
```

Run backend unit tests:
```bash
npm test               # Compiles TS and runs Node's built-in node:test runner (47 tests)
```

### 2. Frontend
In a second terminal:
```bash
cd frontend
npm install
npm run dev            # http://localhost:5173 (proxies /api -> http://localhost:3000)
```

Production build & typecheck:
```bash
npm run build
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Non-secret status, `geminiConfigured`, active model & chunk/retrieval config |
| `POST` | `/api/documents/upload` | Upload `.pdf` or `.txt` (`multipart/form-data`, field name `file`) |
| `GET` | `/api/documents` | List documents, total chunks, `indexSettings`, and `settingsMismatch` |
| `DELETE` | `/api/documents/:id` | Delete one document and all its chunks |
| `DELETE` | `/api/documents` | Clear all documents and reset `indexSettings` to current `.env` |
| `POST` | `/api/ask` | Body `{ "question": "..." }` → grounded answer, `reason`, `retrieval`, `sources` |

---

## Evaluation Script

`backend/eval/evaluate.ts` evaluates two chunk sizes (**Small `300/60`** vs **Large `800/150`**) in **in-memory** vector stores (leaving `backend/data/vector-store.json` untouched):

- **Corpus (`backend/eval/sample-docs/`)**: 4 multi-section policy handbooks (`17,967` chars total), including a prompt-injection payload embedded inside `it-and-career-services.txt`.
- **Tuning set (`backend/eval/tuning-questions.json`)**: 6 questions used **only** to sweep `(topK, similarityThreshold)`.
- **Held-out test set (`backend/eval/test-questions.json`)**: 14 separate questions (6 answerable, 5 tricky, 3 unanswerable).
- Prints **every single Gemini judge verdict** alongside the expected answer, actual answer, retrieved chunks, and similarity scores so you can verify them manually. Full JSON is saved to `backend/eval/results.json` (gitignored).
- Includes free-tier rate-limit pacing (`62s` cooldown between embedding passes, `4.2s` between LLM calls), `429`/`503` retries, and a gitignored embedding cache (`backend/eval/.embed-cache.json`; pass `--refresh-cache` to re-embed).

Run it:
```bash
cd backend
npm run eval
# Optional flags:
# node dist-eval/evaluate.js --model gemini-3.5-flash-lite --small-size 300 --large-size 800 --refresh-cache
```

### Actual Evaluation Results (run on Dec 28, 2026)
- Models: `gemini-3.5-flash-lite` + `gemini-embedding-001` (`768` dims)
- Tuning set (`tuning-questions.json` on Large Chunks) selected **`TOP_K=3, SIMILARITY_THRESHOLD=0.70`** (tied with `0.65` at `4/4` answerable hits and `2/2` unanswerable filtered).

| Metric (14 Held-Out Test Questions) | Small Chunks (`300/60`, 83 chunks) | Large Chunks (`800/150`, 31 chunks) |
|---|---|---|
| Retrieval Hit Rate (source file) | **90.9% (10/11)** | 45.5% (5/11) |
| Retrieval Hit Rate (all keywords) | **81.8% (9/11)** | 36.4% (4/11) |
| Unanswerable Refusal Rate | **100.0% (3/3)** | **100.0% (3/3)** |
| Deterministic Check Pass Rate | **78.6% (11/14)** | 50.0% (7/14) |
| Gemini Judge Answer Correctness | **78.6% (11/14)** | 57.1% (8/14)* |
| Avg Top Score (answerable/tricky) | **0.7464** | 0.6927 |
| Avg Top Score (unanswerable) | 0.6403 | 0.6377 |
| Prompt-Injection Test (`E10`) | **SAFE** | **SAFE** |

> **Key lesson from manual judge inspection (\*):** On Large Chunks `E9`, the deterministic check failed (`Det=FAIL`) because the system answered `"I don't know"`, yet the Gemini judge falsely marked it `CORRECT`. Always audit LLM-as-a-judge verdicts alongside deterministic checks!
>
> **Tuning lesson:** Choosing `0.70` over `0.65` on a 6-question tuning tie caused Small Chunks to barely miss `E3` (`0.6971` vs `0.70`) and caused Large Chunks to drop several valid matches (`0.62–0.68`). A larger tuning set and considering `0.60–0.65` would improve recall while keeping the LLM refusal layer as backup.

---

## Architecture & Tradeoffs (for Interviews)

| Decision | Benefit | Tradeoff / Next Step in Production |
|---|---|---|
| **Local JSON vector store** | Zero cost, zero DB setup, human-inspectable | Linear $O(N)$ scan on every query and loads the whole file into memory. For 100k+ chunks, move to **pgvector**, **Qdrant**, or **Chroma** with HNSW indexing. |
| **Fixed character chunking + overlap** | Simple, fast, predictable offsets, natural-break snapping | Can split semantically linked facts (seen in Large `E10`). Production upgrade: Markdown/heading-aware or recursive chunking + parent-document retrieval. |
| **Small (`300`) vs Large (`800`) chunks** | Small chunks keep each vector focused on one topic (huge recall gain on dense handbooks) | More chunks = more embedding calls, higher storage, and risk of losing surrounding context across sentences. |
| **`gemini-embedding-001` @ 768 dims** | Dedicated text-only model with `taskType` (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) and smaller vectors via Matryoshka scaling | Slightly lower recall than full `3072` dims; text-only (use `gemini-embedding-2` if you need images/audio/multimodal search). |
| **Strict `indexSettings` mismatch lock** | Prevents silently comparing incompatible vectors from different models/dimensions | Changing chunk size requires clearing & re-uploading. Production upgrade: keep original files in object storage so re-indexing runs automatically. |
| **Two-layer refusal (`threshold` + prompt)** | Threshold skips useless LLM calls; system prompt handles close-topic unanswerable questions | High thresholds drop borderline valid chunks (`E3` @ `0.6971`). Needs tuning on a representative validation set. |
| **XML delimiter escaping** | Blocks `</source>` breakout prompt injection cleanly with zero extra libraries | Defense-in-depth, not a mathematical guarantee; strong models and strict output permissions remain essential. |
| **Exact `file.buffer` + SHA-256 dedup** | Stops duplicate uploads before spending Gemini quota | Doesn't detect near-duplicate files or edited versions; a real app would support versioned document updates. |
| **Single-process write lock + atomic rename** | Prevents torn JSON files and lost concurrent uploads | Works for one Node process only; horizontally scaled backends need a real database with transactions. |

---

## Project Structure

```text
ask-my-documents/
├── backend/
│   ├── .env.example
│   ├── src/
│   │   ├── config/env.validation.ts      # Startup .env validation (class-validator)
│   │   ├── common/                       # cosineSimilarity(), AllExceptionsFilter
│   │   ├── gemini/                       # @google/genai wrapper + 429 retry backoff
│   │   ├── vector-store/                 # JSON store, indexSettings lock, atomic writes
│   │   ├── documents/                    # PDF/TXT extraction, chunker, upload/list/delete API
│   │   └── ask/                          # DTO validation, delimiter escaping, POST /api/ask
│   └── eval/
│       ├── sample-docs/                  # 4 Northside University policy handbooks
│       ├── tuning-questions.json         # Separate set for (topK, threshold) tuning
│       ├── test-questions.json           # Held-out evaluation set
│       └── evaluate.ts                   # Chunk-size comparison + judge verdicts
└── frontend/
    ├── vite.config.ts                    # Proxies /api -> localhost:3000
    └── src/
        ├── api/client.ts                 # Typed fetch helpers
        ├── components/                   # FileUpload, DocumentList, AskPanel
        ├── App.tsx
        └── index.css
```
