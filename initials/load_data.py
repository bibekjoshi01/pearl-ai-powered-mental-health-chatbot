import os
from dotenv import load_dotenv
from pathlib import Path

from .ingest import load_and_chunk_pdf
from src.embeddings import get_hf_embeddings
from .vector_store import build_faiss_index
from .custom_exception import ErrorWithPDFLoading


load_dotenv()

DATA_PATH = os.getenv("DATA_PATH", "data/")
DB_PATH = os.getenv("VECTOR_DB_PATH", "db/knowledge_base")
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


VECTOR_DIR = Path(DB_PATH)
VECTOR_DIR.mkdir(parents=True, exist_ok=True)


def prepare_knowledge_base():
    """
    Main entrypoint for building or updating the vector database.
    Run this whenever you deploy or update your knowledge base.
    """
    print("Starting data loading pipeline...")

    # Step 1: Load and chunk data
    try:
        chunks = load_and_chunk_pdf()
    except ErrorWithPDFLoading as e:
        print(f"PDF loading failed: {e}")
        return

    # Step 2: Create embeddings
    embeddings = get_hf_embeddings(model_name=MODEL_NAME)

    # Step 3: Build / update vector store
    vector_store = build_faiss_index(
        docs=chunks, embeddings=embeddings, persist_directory=VECTOR_DIR
    )

    print("Knowledge base built successfully!")

    return vector_store
