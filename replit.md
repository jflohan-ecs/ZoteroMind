# Zotero LLM Assistant

## Overview
A FastAPI application that enables AI-powered search and question-answering over your Zotero library PDFs with page-level citations. The app provides a hybrid approach: fast metadata search using Zotero's API, and deep Q&A over selected documents using vector embeddings and LLMs.

## Recent Changes (October 2, 2025)
- Initial project setup with FastAPI backend
- Implemented four core endpoints: health check, library search, PDF ingestion, and chat Q&A
- Created three-panel frontend interface (Library Search, Selected for Ingestion, Chat)
- Configured Chroma persistent vector storage for embeddings
- Added PyPDF2 fallback extraction with optional ThePipe API support
- Set up OpenAI integration for embeddings and chat completions
- **Improved multi-document retrieval**: Implemented diversity-aware round-robin retrieval algorithm
  - Retrieves from multiple documents (up to 3) instead of single source
  - Round-robin interleaving prevents any document from dominating results
  - Adaptive min_docs calculation based on n_results
  - Increased default n_results from 5 to 12 for better coverage

## Project Architecture

### Backend (FastAPI)
- **main.py**: Single-file FastAPI application with all endpoints
- **Endpoints**:
  - GET `/health`: Service status and configuration check
  - GET `/search`: Search Zotero library with filters (query, itemType, tag, qmode)
  - POST `/ingest`: Download PDFs, extract text, chunk, and index to Chroma
  - POST `/chat`: Query documents and get AI answers with citations
  - GET `/`: Serve frontend HTML

### Frontend (Vanilla HTML/JS)
- **static/index.html**: Single-page interface with three panels
- No build step required
- Direct API calls to backend

### Storage
- **Chroma PersistentClient**: Vector store at `./storage/chroma`
- Embeddings persist across restarts

### Key Features
1. **Discovery**: Search Zotero library by author, title, year, tags, itemType
2. **Ingestion**: Download PDFs, extract text (ThePipe or PyPDF2), chunk, and index with metadata
3. **Citations**: Page-level citations with zotero:// links and web URLs
4. **Metadata**: Stores item_key, title, creators, year, page numbers, Zotero links

## Environment Configuration

Required secrets (set in Replit Secrets):
- `OPENAI_API_KEY`: OpenAI API key for embeddings and chat
- `ZOTERO_API_KEY`: Zotero read-only API key
- `ZOTERO_USER_ID`: Your Zotero user ID (numeric)

Optional secrets:
- `ZOTERO_LIBRARY_TYPE`: "user" or "group" (default: user)
- `THEPIPE_API_KEY`: ThePipe API for high-quality PDF extraction (configured)
- `LLM_BASE_URL`: Custom LLM endpoint (e.g., OpenRouter)
- `LLM_MODEL`: Model name (default: gpt-4o-mini)
- `CHROMA_PATH`: Vector store path (default: ./storage/chroma)

## User Preferences
None specified yet.

## How to Use
1. Set required environment secrets (OPENAI_API_KEY, ZOTERO_API_KEY, ZOTERO_USER_ID)
2. Server runs automatically on port 5000
3. Open the webview to access the interface
4. Search your Zotero library in the left panel
5. Click items to select them for ingestion (middle panel)
6. Click "Ingest Selected PDFs" to process them
7. Ask questions in the right panel and get answers with citations

## Deployment Notes
- Portable design: can run locally or on Replit
- Chroma data persists in `./storage/chroma` directory
- No database setup required
- Single Python file for easy maintenance
- All secrets managed through environment variables

## Dependencies
- fastapi, uvicorn: Web framework and server
- pyzotero: Zotero API client
- chromadb: Vector database for embeddings
- openai: LLM client (supports OpenRouter via base_url)
- PyPDF2: PDF text extraction fallback
- httpx: HTTP client for ThePipe API
- python-dotenv: Environment variable management
