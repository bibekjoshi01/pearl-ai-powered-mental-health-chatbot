from fastapi import FastAPI
from src.api.chat import router as chat_router

app = FastAPI(title="LLM Chatbot API")

app.include_router(chat_router, prefix="/api")


@app.get("/health")
async def healthcheck():
    return {"status": "ok"}
