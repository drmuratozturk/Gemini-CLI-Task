from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Dict, Any
from contextlib import asynccontextmanager
import shutil
import os
import chromadb

# Import application modules
from app.stt.service import transcribe_audio
from app.rag import service as rag_service

# --- Dependency for ChromaDB ---
# This setup allows us to easily override the dependency for testing
def get_chroma_client():
    # In a real-world scenario, you might have more complex logic here,
    # like getting a client from a connection pool.
    # For testing, we will override this function to yield an in-memory client.
    return app.state.chroma_client

# --- Lifespan Management ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handle application startup and shutdown events.
    """
    # Startup: Initialize the persistent ChromaDB client and index the data.
    print("Application startup: Initializing ChromaDB Persistent Client...")
    persistent_client = chromadb.PersistentClient(path="chroma_data")
    app.state.chroma_client = persistent_client
    
    print("Indexing campaign data...")
    rag_service.index_campaigns(client=app.state.chroma_client)
    
    print("Application startup complete.")
    yield
    # Shutdown: Clean up resources if needed.
    print("Application shutdown.")
    app.state.chroma_client = None

# --- FastAPI App Initialization ---
app = FastAPI(
    title="TEBARF AI Engineer Case Study",
    description="An integrated STT and RAG service for CEPTETEB campaigns.",
    version="0.1.0",
    lifespan=lifespan,
)

# --- Pydantic Models ---
class TranscriptionResponse(BaseModel):
    text: str
    language: str

class RAGQueryRequest(BaseModel):
    query: str
    top_k: int = 3

class RAGSearchResult(BaseModel):
    documents: List[str]
    metadatas: List[Dict[str, Any]]
    generated_response: str

class STTRAGResponse(RAGSearchResult):
    transcribed_query: str

# --- API Endpoints ---
@app.get("/")
def read_root():
    return {"message": "Welcome to the STT-RAG Integration Service"}

# --- Integrated STT-RAG Endpoint ---
@app.post("/api/v1/stt-rag/query", response_model=STTRAGResponse)
async def stt_rag_query_endpoint(
    file: UploadFile = File(...),
    chroma_client: chromadb.Client = Depends(get_chroma_client)
):
    temp_dir = "temp_audio_integrated"
    os.makedirs(temp_dir, exist_ok=True)
    temp_file_path = os.path.join(temp_dir, file.filename)

    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        stt_result = transcribe_audio(temp_file_path)
        transcribed_text = stt_result.get("text")

        if not transcribed_text or not transcribed_text.strip():
            raise HTTPException(status_code=400, detail="Audio could not be transcribed or resulted in empty text.")

        rag_results = rag_service.search_campaigns(
            client=chroma_client, 
            query=transcribed_text, 
            n_results=3
        )
        
        return STTRAGResponse(
            transcribed_query=transcribed_text,
            documents=rag_results["documents"],
            metadatas=rag_results["metadatas"],
            generated_response=rag_results["generated_response"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An integrated query error occurred: {str(e)}")
    finally:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

# --- Individual Service Endpoints (for debugging and granular access) ---
@app.post("/api/v1/stt/transcribe", response_model=TranscriptionResponse, tags=["Individual Services"])
async def transcribe_audio_endpoint(file: UploadFile = File(...)):
    temp_dir = "temp_audio_stt"
    os.makedirs(temp_dir, exist_ok=True)
    temp_file_path = os.path.join(temp_dir, file.filename)
    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        result = transcribe_audio(temp_file_path)
        return TranscriptionResponse(text=result.get("text", ""), language=result.get("language", "unknown"))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during transcription: {str(e)}")
    finally:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

@app.post("/api/v1/rag/search", response_model=RAGSearchResult, tags=["Individual Services"])
def search_campaigns_endpoint(
    request: RAGQueryRequest,
    chroma_client: chromadb.Client = Depends(get_chroma_client)
):
    try:
        results = rag_service.search_campaigns(
            client=chroma_client, 
            query=request.query, 
            n_results=request.top_k
        )
        return RAGSearchResult(
            documents=results["documents"],
            metadatas=results["metadatas"],
            generated_response=results["generated_response"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during search: {str(e)}")
