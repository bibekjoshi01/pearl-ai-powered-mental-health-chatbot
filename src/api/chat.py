from fastapi import APIRouter, Request
from pydantic import BaseModel
from src.rag_chain import ChatbotRAG

router = APIRouter()


class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    response: str


@router.post("/chat", response_model=ChatResponse)
async def chat(request: Request, body: ChatRequest):
    vectorstore = request.app.state.vectorstore
    chatbot = ChatbotRAG(vectorstore)

    response = chatbot.ask(body.query)
    return {"answer": response}
