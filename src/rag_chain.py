from typing import List
from langchain.schema import Document
from langchain.prompts import PromptTemplate

from src.db_utils import add_message, get_conversation
from src.llms import get_llm
from .retrievers import retrieve_context, get_vector_store_retriever

# -------------------------
# Default Prompt Template
# -------------------------
DEFAULT_PROMPT = """
You are a mental health assistant. Use the context and conversation history to answer the user's question.
If context does not have enough info, provide a helpful, supportive, and empathetic response.

Conversation History:
{chat_history}

Context for Reference:
{context}

User Question:
{question}

Answer:
"""


class ChatbotRAG:
    def __init__(self, vectorstore, llm=None, prompt_template: str = DEFAULT_PROMPT):
        self.vectorstore = vectorstore
        self.llm = llm or get_llm()
        self.prompt_template = PromptTemplate(
            input_variables=["context", "question"], template=prompt_template
        )

    def get_context(self, query: str, top_k: int = 5) -> List[Document]:
        retriever = get_vector_store_retriever(self.vectorstore, k=top_k)
        return retrieve_context(retriever, query)

    def generate_prompt(
        self, query: str, context_docs: List[Document], chat_history: List[dict]
    ) -> str:
        context_text = "\n\n".join([d.page_content for d in context_docs])
        chat_text = "\n".join([f"{m['role']}: {m['message']}" for m in chat_history])
        return self.prompt_template.format(
            chat_history=chat_text, context=context_text, question=query
        )

    def ask(self, query: str, top_k: int = 5) -> str:
        add_message("user", query)

        context_docs = self.get_context(query, top_k=top_k)
        chat_history = get_conversation(limit=20)
        prompt = self.generate_prompt(query, context_docs, chat_history)

        response = self.llm.invoke(prompt)

        add_message("assistant", response.content)

        return response.content
