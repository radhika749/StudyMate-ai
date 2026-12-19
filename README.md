# StudyMate AI

StudyMate AI is an AI-powered study assistant designed to help students upload course materials, ask grounded questions via Retrieval-Augmented Generation (RAG), generate study guides and summaries, and practice with interactive quizzes.

> **Status:** Initial project scaffold only. Application functionality has not been implemented yet.

## Project Structure

```text
StudyMate_AI/
├── app.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── document_processor.py
│   ├── rag_engine.py
│   ├── llm_service.py
│   ├── study_service.py
│   ├── quiz_service.py
│   └── prompts.py
├── frontend/
│   ├── __init__.py
│   ├── dashboard.py
│   ├── chat.py
│   └── components.py
├── data/
│   ├── uploads/
│   └── vector_db/
└── tests/
    ├── __init__.py
    ├── test_documents.py
    └── test_rag.py
```

## Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables by copying `.env.example` to `.env` (or editing `.env`) and setting your API credentials.

## Planned Architecture

- **`backend/`**: FastAPI server, environment configuration, document ingestion/chunking, RAG retrieval engine, LLM integration, study/quiz services, and prompt templates.
- **`frontend/`**: Streamlit UI modules for the dashboard, chat interface, and reusable components.
- **`data/`**: Local storage for uploaded study documents (`uploads/`) and persistent vector embeddings (`vector_db/`). Both are git-ignored.
- **`tests/`**: Automated pytest suites covering document processing and RAG retrieval.
