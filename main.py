import os
import tempfile
from typing import List, Optional
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from pyzotero import zotero
from openai import OpenAI
import httpx
from PyPDF2 import PdfReader

# the newest OpenAI model is "gpt-5" which was released August 7, 2025.
# do not change this unless explicitly requested by the user

app = FastAPI(title="Zotero LLM Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ZOTERO_API_KEY = os.getenv("ZOTERO_API_KEY")
ZOTERO_USER_ID = os.getenv("ZOTERO_USER_ID")
ZOTERO_LIBRARY_TYPE = os.getenv("ZOTERO_LIBRARY_TYPE", "user")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./storage/chroma")
THEPIPE_API_KEY = os.getenv("THEPIPE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

Path(CHROMA_PATH).mkdir(parents=True, exist_ok=True)

zot = None
if ZOTERO_API_KEY and ZOTERO_USER_ID:
    zot = zotero.Zotero(ZOTERO_USER_ID, ZOTERO_LIBRARY_TYPE, ZOTERO_API_KEY)

openai_client = None
if OPENAI_API_KEY:
    openai_client = OpenAI(
        api_key=OPENAI_API_KEY,
        base_url=LLM_BASE_URL if LLM_BASE_URL else None
    )

openai_ef = None
if OPENAI_API_KEY:
    openai_ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=OPENAI_API_KEY,
        model_name="text-embedding-3-small"
    )

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

try:
    collection = chroma_client.get_or_create_collection(
        name="zotero_docs",
        embedding_function=openai_ef,
        metadata={"hnsw:space": "cosine"}
    )
except ValueError as e:
    if "embedding function" in str(e).lower():
        print(f"Detected embedding function conflict. Recreating collection with OpenAI embeddings...")
        try:
            chroma_client.delete_collection(name="zotero_docs")
        except:
            pass
        collection = chroma_client.create_collection(
            name="zotero_docs",
            embedding_function=openai_ef,
            metadata={"hnsw:space": "cosine"}
        )
        print("Collection recreated successfully with OpenAI embeddings.")
    else:
        raise


class SearchResponse(BaseModel):
    item_key: str
    title: str
    creators: str
    year: Optional[str]
    item_type: str
    tags: List[str]
    has_pdf: bool
    zotero_web_url: str
    zotero_select_link: str


class IngestRequest(BaseModel):
    item_keys: List[str]


class IngestResponse(BaseModel):
    item_key: str
    status: str
    chunks_indexed: int
    message: Optional[str] = None


class ChatRequest(BaseModel):
    question: str
    n_results: int = 12


class Citation(BaseModel):
    title: str
    year: Optional[str]
    page: Optional[int]
    zotero_select_link: str
    zotero_web_url: str


class ChatResponse(BaseModel):
    answer: str
    citations: List[Citation]


@app.get("/health")
def health_check():
    """
    Health check endpoint to verify service status and configuration.
    """
    return {
        "status": "healthy",
        "zotero_configured": zot is not None,
        "openai_configured": openai_client is not None,
        "chroma_path": CHROMA_PATH,
        "collection_count": collection.count()
    }


@app.get("/search", response_model=List[SearchResponse])
def search_library(
    q: str = Query(..., description="Search query"),
    itemType: Optional[str] = Query(None, description="Filter by item type"),
    tag: Optional[str] = Query(None, description="Filter by tag"),
    qmode: Optional[str] = Query("everything", description="Query mode: everything, titleCreatorYear, etc.")
):
    """
    Search Zotero library using PyZotero.
    Returns list of items with metadata and PDF availability.
    """
    if not zot:
        raise HTTPException(status_code=503, detail="Zotero not configured. Set ZOTERO_API_KEY and ZOTERO_USER_ID.")
    
    try:
        params = {"q": q, "qmode": qmode}
        if itemType:
            params["itemType"] = itemType
        if tag:
            params["tag"] = tag
        
        items = zot.items(**params)
        
        results = []
        for item in items:
            if isinstance(item, str):
                continue
            data = item.get("data", {}) if isinstance(item, dict) else {}
            item_key = data.get("key") if isinstance(data, dict) else None
            
            creators_list = data.get("creators", [])
            creators_str = "; ".join([
                f"{c.get('lastName', '')}, {c.get('firstName', '')}" 
                if c.get("lastName") else c.get("name", "")
                for c in creators_list
            ])
            
            tags_list = [t.get("tag") for t in data.get("tags", [])]
            
            item_type = data.get("itemType", "")
            has_pdf = False
            
            if item_type == "attachment" and data.get("contentType") == "application/pdf":
                has_pdf = True
            elif item_type not in ["attachment", "note"] and item_key:
                try:
                    children = zot.children(item_key)
                    has_pdf = any(
                        isinstance(child, dict) and child.get("data", {}).get("contentType") == "application/pdf"
                        for child in children
                    )
                except Exception:
                    has_pdf = False
            
            year = data.get("date", "")[:4] if data.get("date") else None
            
            if not item_key:
                continue
            
            results.append(SearchResponse(
                item_key=item_key,
                title=data.get("title", "Untitled"),
                creators=creators_str,
                year=year,
                item_type=item_type,
                tags=tags_list,
                has_pdf=has_pdf,
                zotero_web_url=f"https://www.zotero.org/{ZOTERO_LIBRARY_TYPE}s/{ZOTERO_USER_ID}/items/{item_key}",
                zotero_select_link=f"zotero://select/library/items/{item_key}"
            ))
        
        return results
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


def extract_text_from_pdf_fallback(pdf_path: str) -> List[tuple]:
    """
    Extract text from PDF using PyPDF2 as fallback.
    Returns list of (page_number, text) tuples.
    """
    pages = []
    with open(pdf_path, 'rb') as file:
        reader = PdfReader(file)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text.strip():
                pages.append((page_num, text))
    return pages


def extract_text_thepipe(pdf_path: str) -> List[tuple]:
    """
    Extract text from PDF using ThePipe API if available.
    Returns list of (page_number, text) tuples.
    """
    if not THEPIPE_API_KEY:
        return extract_text_from_pdf_fallback(pdf_path)
    
    try:
        with open(pdf_path, 'rb') as f:
            files = {'file': f}
            headers = {'Authorization': f'Bearer {THEPIPE_API_KEY}'}
            response = httpx.post(
                'https://thepi.pe/api/extract',
                files=files,
                headers=headers,
                timeout=120.0
            )
            response.raise_for_status()
            data = response.json()
            
            pages = []
            for chunk in data.get('chunks', []):
                page_num = chunk.get('metadata', {}).get('page', 1)
                text = chunk.get('text', '')
                if text.strip():
                    pages.append((page_num, text))
            
            return pages if pages else extract_text_from_pdf_fallback(pdf_path)
    
    except Exception:
        return extract_text_from_pdf_fallback(pdf_path)


@app.post("/ingest", response_model=List[IngestResponse])
def ingest_items(request: IngestRequest):
    """
    Ingest PDF attachments from selected Zotero items into Chroma.
    Downloads PDFs, extracts text, chunks, and indexes with metadata.
    """
    if not zot:
        raise HTTPException(status_code=503, detail="Zotero not configured.")
    
    if not openai_client:
        raise HTTPException(status_code=503, detail="OpenAI not configured for embeddings.")
    
    results = []
    
    for item_key in request.item_keys:
        try:
            item = zot.item(item_key)
            item_data = item.get("data", {}) if isinstance(item, dict) else {}
            
            title = item_data.get("title", "Untitled")
            creators_list = item_data.get("creators", [])
            creators_str = "; ".join([
                f"{c.get('lastName', '')}, {c.get('firstName', '')}"
                if c.get("lastName") else c.get("name", "")
                for c in creators_list
            ])
            year = item_data.get("date", "")[:4] if item_data.get("date") else None
            item_type = item_data.get("itemType", "")
            
            pdf_attachment = None
            pdf_key = None
            
            if item_type == "attachment" and item_data.get("contentType") == "application/pdf":
                pdf_attachment = item
                pdf_key = item_key
            else:
                try:
                    children = zot.children(item_key)
                    for child in children:
                        if not isinstance(child, dict):
                            continue
                        child_data = child.get("data", {})
                        if child_data.get("contentType") == "application/pdf":
                            pdf_attachment = child
                            pdf_key = child.get("key")
                            break
                except Exception:
                    pass
            
            if not pdf_attachment or not pdf_key:
                results.append(IngestResponse(
                    item_key=item_key,
                    status="skipped",
                    chunks_indexed=0,
                    message="No PDF attachment found"
                ))
                continue
            
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
                tmp_path = tmp_file.name
            
            try:
                pdf_file = zot.file(pdf_key)
                with open(tmp_path, 'wb') as f:
                    f.write(pdf_file)
            except Exception as download_error:
                results.append(IngestResponse(
                    item_key=item_key,
                    status="error",
                    chunks_indexed=0,
                    message=f"Failed to download PDF: {str(download_error)}"
                ))
                Path(tmp_path).unlink(missing_ok=True)
                continue
            
            try:
                pages = extract_text_thepipe(tmp_path)
                
                if not pages:
                    results.append(IngestResponse(
                        item_key=item_key,
                        status="failed",
                        chunks_indexed=0,
                        message="Failed to extract text from PDF"
                    ))
                    continue
                
                chunk_ids = []
                chunk_texts = []
                chunk_metadatas = []
                
                for page_num, text in pages:
                    chunk_size = 1000
                    overlap = 100
                    
                    for i in range(0, len(text), chunk_size - overlap):
                        chunk = text[i:i + chunk_size]
                        if len(chunk.strip()) < 50:
                            continue
                        
                        chunk_id = f"{item_key}_p{page_num}_c{i}"
                        chunk_ids.append(chunk_id)
                        chunk_texts.append(chunk)
                        chunk_metadatas.append({
                            "item_key": item_key,
                            "title": title,
                            "creators": creators_str,
                            "year": year or "",
                            "page": page_num,
                            "zotero_select_link": f"zotero://select/library/items/{item_key}",
                            "zotero_web_url": f"https://www.zotero.org/{ZOTERO_LIBRARY_TYPE}s/{ZOTERO_USER_ID}/items/{item_key}"
                        })
                
                if chunk_ids:
                    collection.add(
                        ids=chunk_ids,
                        documents=chunk_texts,
                        metadatas=chunk_metadatas
                    )
                
                results.append(IngestResponse(
                    item_key=item_key,
                    status="success",
                    chunks_indexed=len(chunk_ids),
                    message=f"Indexed {len(pages)} pages"
                ))
            
            finally:
                Path(tmp_path).unlink(missing_ok=True)
        
        except Exception as e:
            results.append(IngestResponse(
                item_key=item_key,
                status="error",
                chunks_indexed=0,
                message=str(e)
            ))
    
    return results


@app.post("/chat", response_model=ChatResponse)
def chat_with_documents(request: ChatRequest):
    """
    Answer questions using retrieved document chunks from Chroma.
    Returns answer with page-level citations.
    Uses diversity-aware retrieval to ensure multiple documents are consulted.
    """
    if not openai_client:
        raise HTTPException(status_code=503, detail="OpenAI not configured.")
    
    try:
        initial_n = max(request.n_results * 3, 20)
        
        results = collection.query(
            query_texts=[request.question],
            n_results=initial_n,
            include=["documents", "metadatas", "distances"]
        )
        
        if not results or not results.get("documents") or not results["documents"][0]:
            return ChatResponse(
                answer="I don't have enough information to answer this question. Please ingest relevant documents first.",
                citations=[]
            )
        
        docs_by_item = {}
        for doc, metadata, distance in zip(
            results["documents"][0], 
            results["metadatas"][0],
            results.get("distances", [[]])[0] or [0] * len(results["documents"][0])
        ):
            item_key = metadata.get("item_key")
            if item_key:
                if item_key not in docs_by_item:
                    docs_by_item[item_key] = []
                docs_by_item[item_key].append({
                    "doc": doc,
                    "metadata": metadata,
                    "distance": distance
                })
        
        chunks_per_doc = 2
        min_docs = min(3, len(docs_by_item), max(1, request.n_results // 2))
        
        doc_chunk_queues = []
        for item_key, chunks in sorted(docs_by_item.items(), key=lambda x: min(c["distance"] for c in x[1])):
            sorted_chunks = sorted(chunks, key=lambda x: x["distance"])[:chunks_per_doc]
            doc_chunk_queues.append((item_key, sorted_chunks))
        
        selected_chunks = []
        round_idx = 0
        while len(selected_chunks) < request.n_results and doc_chunk_queues:
            docs_with_chunks = [
                (doc_id, chunks) for doc_id, chunks in doc_chunk_queues 
                if round_idx < len(chunks)
            ]
            if not docs_with_chunks:
                break
            
            for doc_id, chunks in docs_with_chunks[:min_docs]:
                if len(selected_chunks) >= request.n_results:
                    break
                selected_chunks.append(chunks[round_idx])
            
            round_idx += 1
        
        context_parts = []
        citations_data = {}
        
        for chunk_info in selected_chunks:
            metadata = chunk_info["metadata"]
            doc = chunk_info["doc"]
            page = metadata.get("page", "")
            title = metadata.get("title", "")
            item_key = metadata.get("item_key")
            
            context_parts.append(f"[{title}, p. {page}]\n{doc}\n")
            
            if item_key:
                if item_key not in citations_data:
                    citations_data[item_key] = {
                        "metadata": metadata,
                        "pages": set()
                    }
                citations_data[item_key]["pages"].add(page)
        
        context = "\n\n".join(context_parts)
        
        system_prompt = """You are a careful research assistant. Use only the provided context to answer questions.
When citing information, always include page-level citations in the format [Title, Year, p. X].
If the answer is not fully supported by the context, say so explicitly.
Be precise and quote minimally."""
        
        response = openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {request.question}"}
            ],
            temperature=0.2,
            max_tokens=1000
        )
        
        answer = response.choices[0].message.content or "No answer generated."
        
        citations = []
        for item_key, data in citations_data.items():
            meta = data["metadata"]
            pages = sorted(data["pages"])
            for page in pages:
                citations.append(Citation(
                    title=meta.get("title", ""),
                    year=meta.get("year"),
                    page=page,
                    zotero_select_link=meta.get("zotero_select_link", ""),
                    zotero_web_url=meta.get("zotero_web_url", "")
                ))
        
        return ChatResponse(answer=answer, citations=citations)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")


@app.get("/")
def serve_frontend():
    """Serve the frontend HTML page."""
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")
