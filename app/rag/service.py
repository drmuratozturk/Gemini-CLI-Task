import json
import chromadb
from sentence_transformers import SentenceTransformer
from functools import lru_cache
from typing import List, Dict, Any

from app.llm.gemini_service import GeminiModel, get_gemini_api_key

DATA_PATH = "data/mock_campaigns.json"
COLLECTION_NAME = "campaigns"

@lru_cache(maxsize=1)
def get_embedding_model():
    """Loads and caches the SentenceTransformer model."""
    print("Loading SentenceTransformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("SentenceTransformer model loaded.")
    return model

@lru_cache(maxsize=1)
def get_gemini_model():
    """Loads and caches the Gemini model."""
    print("Loading Gemini model...")
    api_key = get_gemini_api_key()
    model = GeminiModel(api_key=api_key)
    print("Gemini model loaded.")
    return model

def load_campaign_data():
    """Loads campaign data from the JSON file."""
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

def index_campaigns(client: chromadb.Client, force_reindex: bool = False):
    """
    Loads, chunks, embeds, and indexes the campaign data into the provided ChromaDB client.
    - client: An instance of a ChromaDB client.
    - force_reindex: If True, it will delete the old collection and re-index.
    """
    model = get_embedding_model()

    if force_reindex:
        try:
            client.delete_collection(name=COLLECTION_NAME)
            print(f"Deleted existing collection: {COLLECTION_NAME}")
        except Exception as e:
            print(f"Could not delete collection (it might not exist yet): {e}")

    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    
    if collection.count() > 0 and not force_reindex:
        print("Campaigns already indexed. Skipping.")
        return

    print("Starting campaign indexing...")
    campaigns = load_campaign_data()
    
    documents, metadatas, ids = [], [], []
    for campaign in campaigns:
        doc_content = f"Başlık: {campaign['title']}. Açıklama: {campaign['description']}"
        documents.append(doc_content)
        metadatas.append({'id': campaign['id'], 'title': campaign['title'], 'category': campaign['category']})
        ids.append(campaign['id'])

    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    print(f"Successfully indexed {len(ids)} campaigns.")

def generate_response_from_documents(query: str, documents: List[str]) -> str:
    """
    Generates a response from the provided documents using the Gemini model.
    """
    if not documents:
        return "İlgili bir kampanya bulunamadı."

    context = "\n".join(documents)
    prompt = f"""
    You are a helpful assistant for CEPTETEB. Your task is to answer the user's query based on the provided campaign information.

    User Query: "{query}"

    Campaign Information:
    {context}

    Based on the campaign information, please provide a clear and concise answer to the user's query. If the information is not sufficient to answer the query, please state that.
    """
    
    gemini_model = get_gemini_model()
    response = gemini_model.generate_text(prompt)
    return response

def search_campaigns(client: chromadb.Client, query: str, n_results: int = 3):
    """
    Searches for campaigns using the provided ChromaDB client and generates a response.
    - client: An instance of a ChromaDB client.
    - query: The user's question.
    - n_results: The number of top results to return.
    """
    model = get_embedding_model()
    collection = client.get_collection(name=COLLECTION_NAME)
    
    query_embedding = model.encode([query]).tolist()
    
    results = collection.query(query_embeddings=query_embedding, n_results=n_results)
    
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    generated_response = generate_response_from_documents(query, documents)

    return {
        "documents": documents,
        "metadatas": metadatas,
        "generated_response": generated_response,
    }
