# RAG_PROJECT — Context-Aware RAG Search Engine

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

A Retrieval-Augmented Generation (RAG) system built with Python, LangChain, a vector database, and LLMs. Upload documents, ask questions, and get answers grounded in semantic search over your own content.

## Features

- Upload and process documents (PDF / text)
- Generate embeddings and store them in a vector database (ChromaDB / FAISS)
- Retrieve relevant text chunks with semantic search
- Generate context-aware answers with an LLM
- FastAPI API endpoints (Uvicorn)
- Optional Streamlit UI
- Notebook walkthrough in [`Notebook/RAG_CHAT.ipynb`](Notebook/RAG_CHAT.ipynb)

## Architecture

```text
Documents (PDF/text)
      |
      v
Loader (PyPDF) -> Chunker -> Embeddings
                                  |
                                  v
                          Vector store (ChromaDB / FAISS)
                                  |
Question -> Embed -> Semantic search -> Top-k chunks
                                  |
                                  v
                    LLM (LangChain) -> Grounded answer
                                  |
                                  v
                         FastAPI API / Streamlit UI
```

## Tech stack

Python, LangChain, ChromaDB, FAISS, FastAPI, Uvicorn, PyPDF, OpenAI / Hugging Face models, sentence-transformers, Streamlit.

## Setup

```bash
git clone https://github.com/Jenilprajapati01/RAG_PROJECT.git
cd RAG_PROJECT
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file (never commit real keys):

```text
OPENAI_API_KEY=your_key_here
```

## Usage

1. Open `Notebook/RAG_CHAT.ipynb` and run the cells to ingest documents and ask questions, or
2. Run the API service with Uvicorn once your app entrypoint is configured:

```bash
uvicorn app.main:app --reload
```

> The notebook remains a walkthrough; the same chain is packaged in `app/` (`GET /health`, `POST /chat` with `{"question": "..."}`). Copy `.env.example` to `.env` and set `GOOGLE_API_KEY` before calling `/chat`. Smoke tests need no key: `pip install fastapi httpx pytest && pytest`.

## Evaluating answers

Pair this project with [rag-eval-lite](https://github.com/Jenilprajapati01/rag-eval-lite) to measure faithfulness and context relevance of generated answers before shipping changes.

## Roadmap

- [x] Package the notebook into an `app/` FastAPI module
- [ ] Multiple document uploads and per-document collections
- [ ] Conversation memory
- [ ] Docker support and cloud deployment guide
- [ ] Evaluation report in CI with rag-eval-lite
- [ ] Hybrid search (keyword + vector)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Issues and pull requests are welcome — check `good first issue` labels to get started.

## Author

Jenil Prajapati — AI Engineer
- GitHub: https://github.com/Jenilprajapati01
- LinkedIn: https://www.linkedin.com/in/jenil-prajapati-4560702a6/
- Email: jenilprajapatiy@gmail.com

## License

[MIT](LICENSE)
