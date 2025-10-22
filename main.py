from fastapi import FastAPI
from contextlib import asynccontextmanager
import os
from initials.load_data import MODEL_NAME, prepare_knowledge_base
from src.api.chat import router as chat_router
from src.database import init_db
from langchain_community.vectorstores import FAISS
from fastapi.middleware.cors import CORSMiddleware

from src.embeddings import get_hf_embeddings


def load_vector_store():
    store_path = "db/knowledge_base"
    embeddings = get_hf_embeddings(model_name=MODEL_NAME)
    index_name = "mh_kb"  # Important: matches your saved files

    faiss_index_file = os.path.join(store_path, f"{index_name}.faiss")
    pkl_file = os.path.join(store_path, f"{index_name}.pkl")

    if os.path.exists(faiss_index_file) and os.path.exists(pkl_file):
        print("🔄 Loading existing FAISS vector store...")
        vectorstore = FAISS.load_local(
            store_path,
            embeddings,
            index_name=index_name,
            allow_dangerous_deserialization=True,
        )
    else:
        print("⚠️ No existing FAISS store found, building new one...")
        vectorstore = prepare_knowledge_base()

    return vectorstore


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.vector_store = load_vector_store()
    init_db()
    yield
    print("Stopped ...")


app = FastAPI(title="LLM Chatbot API", lifespan=lifespan)

origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router, prefix="/api")


@app.get("/health")
async def healthcheck(request):
    return {"status": "ok"}
