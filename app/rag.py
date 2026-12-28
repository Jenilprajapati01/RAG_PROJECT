"""RAG chain extracted from ``Notebook/RAG_CHAT.ipynb``.

The notebook builds: Chroma retriever (k=10) -> review prompt template ->
Gemini chat model -> string output. This module keeps that exact prompt and
flow, but behind small injectable callables so the API can be smoke-tested
without API keys or network access. The LangChain/Google imports happen
lazily inside :func:`build_default_service`, so importing this package never
requires those heavy dependencies.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

from .config import Settings

# Same instruction text as the notebook's review_template_str.
SYSTEM_TEMPLATE = """Your job is to use patient reviews to answer questions about their experience at a hospital.
Use the following context to answer questions. Be as detailed as possible, but don't make up any information that's not from the context.
If you don't know an answer, say you don't know.

{context}
"""

Retriever = Callable[[str, int], Sequence[str]]
LLM = Callable[[str, str], str]  # (system_prompt, question) -> answer


class ChatService(Protocol):
    def answer(self, question: str, k: int | None = None) -> tuple[str, list[str]]:
        ...


class RagService:
    """Retrieve reviews, build the notebook prompt, ask the LLM."""

    def __init__(self, retriever: Retriever, llm: LLM, default_k: int = 10) -> None:
        self._retriever = retriever
        self._llm = llm
        self._default_k = default_k

    def answer(self, question: str, k: int | None = None) -> tuple[str, list[str]]:
        sources = list(self._retriever(question, k or self._default_k))
        context = "\n\n".join(sources)
        system_prompt = SYSTEM_TEMPLATE.format(context=context)
        return self._llm(system_prompt, question), sources


class NotConfiguredError(RuntimeError):
    pass


def build_default_service(settings: Settings) -> RagService:
    """Build the real Chroma + Gemini service (lazy heavy imports)."""
    if not settings.google_api_key:
        raise NotConfiguredError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    try:
        from langchain_chroma import Chroma
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise NotConfiguredError(
            "Missing LangChain dependencies. Run: pip install -r requirements.txt"
        ) from exc

    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model, google_api_key=settings.google_api_key
    )
    vector_db = Chroma(persist_directory=settings.chroma_path, embedding_function=embeddings)
    chat_model = ChatGoogleGenerativeAI(
        model=settings.chat_model,
        temperature=settings.temperature,
        google_api_key=settings.google_api_key,
    )

    def retriever(question: str, k: int) -> list[str]:
        return [doc.page_content for doc in vector_db.similarity_search(question, k=k)]

    def llm(system_prompt: str, question: str) -> str:
        result = chat_model.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=question)]
        )
        return str(result.content)

    return RagService(retriever, llm, default_k=settings.retriever_k)
