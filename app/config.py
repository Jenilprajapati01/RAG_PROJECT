"""Environment-based settings.

Mirrors the values that were hard-coded in ``Notebook/RAG_CHAT.ipynb``
(model names, Chroma path, retriever ``k``) so the packaged app can be
configured without editing code. No secrets live in the repo: copy
``.env.example`` to ``.env`` and fill in your own key.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    google_api_key: str | None = None
    chat_model: str = "gemini-2.5-flash"
    embedding_model: str = "models/gemini-embedding-001"
    chroma_path: str = "chroma_data"
    reviews_csv_path: str | None = None
    retriever_k: int = 10
    temperature: float = 0.0

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            google_api_key=os.getenv("GOOGLE_API_KEY") or None,
            chat_model=os.getenv("CHAT_MODEL", cls.chat_model),
            embedding_model=os.getenv("EMBEDDING_MODEL", cls.embedding_model),
            chroma_path=os.getenv("CHROMA_PATH", cls.chroma_path),
            reviews_csv_path=os.getenv("REVIEWS_CSV_PATH") or None,
            retriever_k=int(os.getenv("RETRIEVER_K", cls.retriever_k)),
            temperature=float(os.getenv("TEMPERATURE", cls.temperature)),
        )
