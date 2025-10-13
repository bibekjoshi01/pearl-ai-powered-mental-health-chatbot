import os
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from .config import settings

load_dotenv()


def get_llm(repo_id: str = "meta-llama/Meta-Llama-3-8B-Instruct") -> ChatHuggingFace:
    """Initialize HuggingFace LLM"""

    repo_id = repo_id or os.getenv("HF_LLM_REPO_ID")
    endpoint = HuggingFaceEndpoint(
        repo_id=repo_id,
        task="text-generation",
        huggingfacehub_api_token=settings.hf_token,
        max_new_tokens=1000,
        do_sample=False,
        temperature=0.7,
        top_p=0.9,
    )

    return ChatHuggingFace(llm=endpoint)
