from typing import List
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from .retrievers import retrieve_context, get_compression_retriever

# -------------------------
# Default Prompt Template
# -------------------------
DEFAULT_PROMPT = """
You are a mental health assistant. Use the provided context to answer the user's question. 
If the context does not contain the answer, provide a helpful and supportive response.

Context:
{context}

User Question:
{question}

Answer:
"""


def get_llm(repo_id: str = "mistralai/Mistral-7B-Instruct-v0.3") -> ChatHuggingFace:
    """Initialize HuggingFace LLM"""
    endpoint = HuggingFaceEndpoint(repo_id=repo_id)
    return ChatHuggingFace(llm=endpoint)


class ChatbotRAG:
    def __init__(self, vectorstore, llm=None, prompt_template: str = DEFAULT_PROMPT):
        self.vectorstore = vectorstore
        self.llm = llm or get_llm()
        self.prompt_template = PromptTemplate(
            input_variables=["context", "question"], template=prompt_template
        )

    def get_context(self, query: str, top_k: int = 5) -> List[Document]:
        retriever = get_compression_retriever(
            self.vectorstore, llm_model=self.llm, k=top_k
        )
        return retrieve_context(retriever, query)

    def generate_prompt(self, context_docs: List[Document], question: str) -> str:
        context_text = "\n\n".join([d.page_content for d in context_docs])
        return self.prompt_template.format(context=context_text, question=question)

    def ask(self, query: str, top_k: int = 5) -> str:
        context_docs = self.get_context(query, top_k=top_k)
        prompt = self.generate_prompt(context_docs, query)
        response = self.llm.invoke(prompt)
        return response
