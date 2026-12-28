# Ask My Documents (RAG Web App)

A small Retrieval-Augmented Generation (RAG) web app built with **React + TypeScript (Vite)** and **NestJS + TypeScript**, powered by the **Gemini API** (`@google/genai`) and a simple local JSON vector store.

> Status: **Milestone 1 (Backend foundation)** — this README will be completed with full architecture diagrams, evaluation numbers, and tradeoffs in Milestone 5.

## Setup (Current — Milestone 1)

### Prerequisites
- Node.js 20+ (tested on Node `v24.15.0`)
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/) (needed starting in Milestone 2)

### Backend
```bash
cd backend
npm install
cp .env.example .env   # On Windows PowerShell: Copy-Item .env.example .env
npm run start:dev
```

Check the health endpoint:
```bash
curl http://localhost:3000/api/health
```

### Environment Variables
See [`backend/.env.example`](backend/.env.example) for all options. **Never commit `backend/.env`.**

- Primary LLM: `gemini-3.8-flash`
- Alternative LLM: `gemini-3.5-flash-lite`
- Embedding model: `gemini-embedding-001` (`GEMINI_EMBEDDING_DIMENSIONS=768`)
- Chunk settings (`CHUNK_SIZE`, `CHUNK_OVERLAP`) are stored with the vector index in Milestone 2; changing model, dimensions, or chunk settings requires re-indexing.
- Retrieval settings (`TOP_K`, `SIMILARITY_THRESHOLD`) are configurable and will be tuned on a separate tuning question set from the final evaluation.
