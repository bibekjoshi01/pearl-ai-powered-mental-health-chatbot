from fastapi import APIRouter
from pydantic import BaseModel
from src.services.llm_service import get_llm_response

router = APIRouter()


class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    response: str


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    answer = get_llm_response(request.query)
    return {"response": answer}
