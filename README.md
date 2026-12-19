# Indexora

**AI-powered Document Q&A using Retrieval-Augmented Generation (RAG).**

Indexora is a Python-based document question-answering application that allows users to upload PDF documents, process their contents, search them semantically, and ask questions using an LLM.

It uses local embeddings for document vectorization, ChromaDB for vector storage, and Google's Gemini API to generate answers grounded in retrieved document content.

## Features

### Document Processing

- **PDF Upload:** Upload PDF documents with file validation and configurable size limits.
- **Text Extraction:** Extract text and page information from PDFs using PyMuPDF.
- **Document Chunking:** Split extracted text into smaller chunks for efficient retrieval.
- **Local Embeddings:** Generate vector embeddings using Sentence Transformers.
- **Vector Storage:** Store and retrieve document embeddings using ChromaDB.
f
### Retrieval and Question Answering

- **Semantic Search:** Find relevant document content based on natural-language queries.
- **AI-powered Q&A:** Generate context-aware answers using Gemini.
- **Source Citations:** Return source information, including document names and page numbers, associated with retrieved content.
- **Follow-up Questions:** Maintain conversation context to understand follow-up questions.
- **Streaming Responses:** Stream generated answers to the web interface as they are produced.
- **Conversation Management:** Create, view, and delete conversations.

### Web Interface

- **Dashboard:** View document-related application information.
- **Document Management:** Upload, list, process, and delete PDF documents.
- **Interactive Updates:** Use HTMX to update document lists and processing statuses without full page reloads.
- **Interactive Chat:** Ask questions and receive streamed responses.
- **Conversation Sidebar:** Access recent conversations and switch between them.
- **Delete Confirmation:** Confirm document and conversation deletion before removing them.

### Backend and Quality

- **REST API:** Access document management, semantic search, question-answering, and conversation functionality through FastAPI.
- **Health Monitoring:** Check the health of application components, including database and provider configuration.
- **Dependency Injection:** Manage application dependencies and provider instances.
- **Automated Testing:** Unit and API tests using pytest and HTTPX.

## Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.14.7+ |
| Package Management | uv |
| Backend Framework | FastAPI |
| Data Validation | Pydantic |
| Relational Database | SQLite |
| ORM | SQLAlchemy (Async) |
| Async Database Driver | aiosqlite |
| Vector Database | ChromaDB |
| PDF Processing | PyMuPDF |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| LLM Provider | Google Gemini |
| Frontend Templates | Jinja2 |
| Frontend Interactions | HTMX and JavaScript |
| Styling | Tailwind CSS |
| Testing | pytest, pytest-asyncio, HTTPX |
| Code Quality | Ruff |

## Architecture

Indexora follows a layered architecture:

**Router → Service → Repository**

The application also uses provider abstractions, dependency injection, and a shared service layer for its REST API and web interface.

- **API Layer:** Handles REST API requests, validation, and responses.
- **Web Layer:** Handles browser-based requests and renders server-side HTML templates.
- **Service Layer:** Contains document processing, semantic search, and question-answering business logic.
- **Repository Layer:** Handles relational database and vector database operations.
- **Provider Layer:** Abstracts embedding and LLM integrations.
- **Storage Layer:** Manages uploaded PDF files.

The web interface and REST API reuse the same service functions, avoiding duplicated business logic.

### Document Processing Workflow

1. User uploads a PDF document.
2. The application validates the uploaded file.
3. Document metadata is stored in SQLite.
4. Text is extracted from the PDF.
5. Extracted text is divided into smaller chunks.
6. Sentence Transformers generates embeddings locally.
7. Embeddings and associated metadata are stored in ChromaDB.
8. Document processing status is updated.

### Question Answering Workflow

1. User submits a natural-language question.
2. For follow-up questions, the application uses conversation history to rewrite the question into a standalone query.
3. The question is converted into an embedding using the local embedding model.
4. ChromaDB retrieves relevant document chunks using semantic similarity.
5. Retrieved content is assembled into context.
6. The context, question, and relevant conversation history are passed to Gemini.
7. Gemini generates an answer grounded in the retrieved document content.
8. The response is streamed to the client along with source information.

## Getting Started

### Prerequisites

- Python 3.14.7 or newer
- [uv](https://docs.astral.sh/uv/)
- Google Gemini API key (optional for application startup and semantic search; required for AI-powered answers)

### 1. Clone the repository

```bash
git clone https://github.com/Rishabh-Jain21/Indexora
cd indexora
```

### 2. Install dependencies

```bash
uv sync
```

This installs the project dependencies and development dependencies defined in `pyproject.toml`.

### 3. Configure environment variables

Create a `.env` file in the project root.

```dotenv
APP_NAME=indexora
ENVIRONMENT=development

DATABASE_URL=sqlite+aiosqlite:///./data/indexora.db

GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.8-flash

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

LOG_LEVEL=INFO
```

Configure `GEMINI_API_KEY` with your Google Gemini API key to enable AI-powered question answering.

The Gemini integration is optional during application startup. Document upload, processing, and semantic search can work without it. AI-powered question answering requires a configured LLM provider.

### 4. Run the application

```bash
uv run uvicorn app.main:app --reload
```

The application will be available at:

```text
http://127.0.0.1:8000
```

### 5. Access the application

**Web Interface**

```text
http://127.0.0.1:8000
```

**Swagger UI**

```text
http://127.0.0.1:8000/docs
```

**ReDoc**

```text
http://127.0.0.1:8000/redoc
```

The web interface provides browser-based document management and conversational Q&A, while Swagger UI provides interactive access to the REST API.

**Note:** On the first startup, Sentence Transformers may download the embedding model if it is not already available locally.

## API Endpoints

The document endpoints are available under `/api/v1/documents`.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v1/documents/` | List uploaded documents with pagination |
| GET | `/api/v1/documents/{document_id}` | Retrieve document details |
| POST | `/api/v1/documents/upload` | Upload a PDF document |
| POST | `/api/v1/documents/{document_id}/process` | Extract, chunk, embed, and index a document |
| POST | `/api/v1/documents/search` | Perform semantic search |
| POST | `/api/v1/documents/ask` | Ask questions using retrieved document context |
| DELETE | `/api/v1/documents/{document_id}` | Delete a document and its associated data |

### Conversation Endpoints

The conversation endpoints are available under `/api/v1/conversations`.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v1/conversations` | List conversations |
| POST | `/api/v1/conversations` | Create a conversation |
| GET | `/api/v1/conversations/{conversation_id}` | Retrieve a conversation and its messages |
| DELETE | `/api/v1/conversations/{conversation_id}` | Delete a conversation |
| POST | `/api/v1/conversations/{conversation_id}/stream` | Submit a question and stream the response |

### Health Endpoint

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check application component health |

### Example: Upload a PDF

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/documents/upload" \
  -F "file=@sample.pdf"
```

### Example: Process a document

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/documents/{document_id}/process"
```

### Example: Semantic Search

Request payload:

```json
{
    "question": "What are the main topics discussed in this document?",
    "n_results": 5
}
```

Send this payload to:

```text
POST /api/v1/documents/search
```

### Example: Ask a Question

Use the same request structure with:

```text
POST /api/v1/documents/ask
```

The application retrieves relevant document chunks and uses Gemini to generate an answer with source information.

## Testing

Run the complete test suite:

```bash
uv run pytest
```

Run tests with coverage:

```bash
uv run pytest --cov=app --cov-report=term-missing
```

Run Ruff checks:

```bash
uv run ruff check .
```

## Current Limitations

The current implementation focuses on a single-user MVP.

- Supports text-based PDF documents.
- Scanned PDFs and OCR are not currently supported.
- Document processing runs synchronously within the request lifecycle.
- No authentication or multi-user support.
- Conversation history is stored in memory and is lost when the application restarts.
- The in-memory conversation manager assumes a single application process; multiple workers or application instances are not supported for shared conversation state.
- Gemini is the currently implemented LLM provider.
- SQLite is used for relational metadata storage.
- The application is not yet designed for distributed or horizontally scaled deployment.

## Future Improvements

- PostgreSQL support for production deployments.
- Background document processing using a task queue.
- OCR support for scanned PDFs.
- Authentication and multi-user support.
- Persistent conversation storage.
- Additional LLM providers.
- Improved retrieval strategies and reranking.
- User-defined document metadata and metadata-based filtering for targeted retrieval.

## License

This project is licensed under the [MIT License](LICENSE).
