from fastapi import FastAPI
from contextlib import asynccontextmanager

from initials.load_data import prepare_knowledge_base
from src.api.chat import router as chat_router
from src.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.vector_store = prepare_knowledge_base()
    init_db()
    yield
    print("Stopped ...")


app = FastAPI(title="LLM Chatbot API", lifespan=lifespan)

app.include_router(chat_router, prefix="/api")


@app.get("/health")
async def healthcheck(request):
    return {"status": "ok"}
