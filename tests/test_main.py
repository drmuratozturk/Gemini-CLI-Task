from fastapi.testclient import TestClient
from app.main import app, get_chroma_client
from app.rag import service as rag_service
import pytest
import chromadb
import os
import wave
import struct
from unittest.mock import patch

# --- Fixtures ---

@pytest.fixture(scope="module")
def test_client():
    """Create a TestClient for the application."""
    with TestClient(app) as client:
        yield client

@pytest.fixture(scope="function")
def chroma_client_fixture():
    """
    Sets up an in-memory ChromaDB client for a test, overriding the app's dependency.
    """
    client = chromadb.Client()
    rag_service.index_campaigns(client=client, force_reindex=True)
    app.dependency_overrides[get_chroma_client] = lambda: client
    yield client
    app.dependency_overrides.clear()

@pytest.fixture(scope="module")
def dummy_audio_file():
    """
    Generates a silent dummy WAV file for testing uploads.
    """
    filename = "test_silent.wav"
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b'\x00\x00' * 16000) # 1 second of silence
    yield filename
    os.remove(filename)

# --- Test Cases ---

def test_read_root(test_client):
    response = test_client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to the STT-RAG Integration Service"}

# --- RAG Endpoint Tests ---
def test_rag_search_valid_query(test_client, chroma_client_fixture):
    response = test_client.post("/api/v1/rag/search", json={"query": "ihtiyaç kredisi"})
    assert response.status_code == 200
    data = response.json()
    assert "documents" in data
    assert len(data["documents"]) > 0
    assert "kredi" in data["documents"][0].lower()

def test_rag_search_invalid_body(test_client, chroma_client_fixture):
    response = test_client.post("/api/v1/rag/search", json={"text": "some query"})
    assert response.status_code == 422

# --- Audio Endpoint Tests with Mocking ---

@patch('app.main.transcribe_audio')
def test_stt_transcribe_endpoint(mock_transcribe_audio, test_client, dummy_audio_file):
    """Test the STT endpoint with a mocked transcription service."""
    mock_transcribe_audio.return_value = {"text": "Bu bir test metnidir.", "language": "tr"}

    with open(dummy_audio_file, "rb") as audio:
        files = {"file": (dummy_audio_file, audio, "audio/wav")}
        response = test_client.post("/api/v1/stt/transcribe", files=files)
    
    assert response.status_code == 200
    data = response.json()
    assert data["text"] == "Bu bir test metnidir."
    assert data["language"] == "tr"
    mock_transcribe_audio.assert_called_once()

@patch('app.main.transcribe_audio')
def test_stt_rag_integrated_endpoint(mock_transcribe_audio, test_client, dummy_audio_file, chroma_client_fixture):
    """Test the integrated STT-RAG endpoint with a mocked transcription service."""
    mock_transcribe_audio.return_value = {"text": "kira ödemeleri için kampanya var mı", "language": "tr"}

    with open(dummy_audio_file, "rb") as audio:
        files = {"file": (dummy_audio_file, audio, "audio/wav")}
        response = test_client.post("/api/v1/stt-rag/query", files=files)

    assert response.status_code == 200
    data = response.json()
    assert data["transcribed_query"] == "kira ödemeleri için kampanya var mı"
    assert len(data["documents"]) > 0
    assert "kira" in data["documents"][0].lower()
    mock_transcribe_audio.assert_called_once()

