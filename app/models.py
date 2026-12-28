"""Typed request/response models for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, examples=["Has anyone complained about communication with the hospital staff?"])
    k: int | None = Field(default=None, ge=1, le=50, description="Number of reviews to retrieve (defaults to RETRIEVER_K).")


class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list, description="Retrieved review texts used as context.")


class HealthResponse(BaseModel):
    status: str = "ok"
    configured: bool = Field(description="True when a GOOGLE_API_KEY is set and /chat can call the LLM.")
