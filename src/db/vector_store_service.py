from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from src.config import settings


embeddings = OpenAIEmbeddings(openai_api_key=settings.open_api_key)
vector_store = None

VECTOR_DIR = Path("vector_db")
VECTOR_DIR.mkdir(exist_ok=True)


# Initialize Chroma vector store
vector_store = Chroma(embedding_function=embeddings, persist_directory=str(VECTOR_DIR))


def create_vector_store(documents: list[str]):
    vector_store.add_documents(documents)
    vector_store.persist()
    return vector_store


def perform_vector_search(query: str, k=2):
    return vector_store.similarity_search(query=query, k=k)
