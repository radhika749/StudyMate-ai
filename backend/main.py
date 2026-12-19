"""FastAPI application entry point and API route registration."""

from fastapi import FastAPI

from backend import (
    config,
    document_processor,
    llm_service,
    quiz_service,
    rag_engine,
    study_service,
)
