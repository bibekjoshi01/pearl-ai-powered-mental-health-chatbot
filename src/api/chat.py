from fastapi import APIRouter, Request
from pydantic import BaseModel
from src.db_utils import get_conversation
from src.rag_chain import MentalHealthAI
from datetime import datetime

router = APIRouter()


class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    response: str


@router.post("/chat", response_model=ChatResponse)
async def chat(request: Request, body: ChatRequest):
    vectorstore = request.app.state.vector_store
    chatbot = MentalHealthAI(vectorstore)

    _, response = chatbot.ask(body.query)
    return {"response": response}


@router.get("/conversations")
def get_all_conversations(limit: int = 500):
    """
    Return all chat messages (single conversation)
    in frontend-friendly format.
    """
    messages = get_conversation(limit=limit)
    if not messages:
        return []

    conversation = {
        "id": 101,  # Constant for single conversation
        "title": "Ongoing Chat Session",
        "updatedAt": datetime.now().isoformat(),
        "messageCount": len(messages),
        "preview": (messages[-1]["content"][:80] + "..." if messages else ""),
        "pinned": False,
        "folder": "General",
        "messages": messages,
    }

    return [conversation]
