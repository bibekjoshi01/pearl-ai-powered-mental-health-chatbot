from typing import List
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from .db_utils import load_summary, save_summary

from src.db_utils import add_message, get_conversation
from src.llms import get_llm
from .retrievers import (
    multiquery_retrieve,
    retrieve_context,
)


class MemoryManager:
    def __init__(self, llm, session_id: str = "default"):
        self.llm = llm
        self.session_id = session_id
        self.short_term = get_conversation(limit=20)
        self.long_term_summary = load_summary(session_id) or ""

    def add_message(self, role: str, message: str):
        self.short_term.append({"role": role, "message": message})
        add_message(role, message, self.session_id)

        # Summarize if too many short-term messages
        if len(self.short_term) > 20:
            self.summarize_memory()

    def summarize_memory(self):
        text = "\n".join([f"{m['role']}: {m['message']}" for m in self.short_term])
        prompt = f"Summarize this conversation briefly, keeping key facts and context:\n{text}\nSummary:"
        summary = self.llm.invoke(prompt).content

        # Update long-term summary and persist
        self.long_term_summary += "\n" + summary
        save_summary(self.session_id, self.long_term_summary)
        self.short_term = self.short_term[-5:]

    def get_context(self):
        chat_history = "\n".join(
            [f"{m['role']}: {m['message']}" for m in self.short_term]
        )
        return self.long_term_summary, chat_history


# Default Prompt Template
# -------------------------
DEFAULT_PROMPT = """
You are a mental health assistant. Use the context and conversation history to answer the user's question.
If context does not have enough info, provide a helpful, supportive, and empathetic response.
Use ONLY the context below to answer the question. If you don’t know the answer from the context, say "I don't know."
Cite your sources in parentheses like (Source [1]) when you use them.

Conversation Summary:
{long_term}

Recent Chat History:
{chat_history}

Retrieved Knowledge Context:
{context}

User Question:
{question}

Answer:
"""


# Chatbot RAG
# -------------------------
class ChatbotRAG:
    def __init__(self, vectorstore, llm=None, prompt_template=DEFAULT_PROMPT):
        self.vectorstore = vectorstore
        self.llm = llm or get_llm()
        self.prompt_template = PromptTemplate(
            input_variables=["long_term", "chat_history", "context", "question"],
            template=prompt_template,
        )

    def get_context(self, query: str, top_k: int = 5) -> List[Document]:
        retriever = multiquery_retrieve(self.vectorstore, query, k=top_k)
        return retrieve_context(retriever, query)

    def generate_prompt(
        self,
        query: str,
        context_docs: List[Document],
        long_term: str,
        chat_history: str,
    ) -> str:
        context_text = "\n\n".join([d.page_content for d in context_docs])
        return self.prompt_template.format(
            long_term=long_term,
            chat_history=chat_history,
            context=context_text,
            question=query,
        )


# Combined Mental Health AI
# -------------------------
class MentalHealthAI:
    def __init__(self, vectorstore, llm=None, session_id: str = "default"):
        self.llm = llm or get_llm(repo_id="meta-llama/Meta-Llama-3-8B-Instruct")
        self.memory = MemoryManager(self.llm, session_id=session_id)
        self.chatbot = ChatbotRAG(vectorstore, self.llm)

    def ask(self, query: str, top_k: int = 5):
        self.memory.add_message("user", query)

        context_docs = self.chatbot.get_context(query, top_k=top_k)

        # Get memory (long-term + short-term)
        long_term, chat_history = self.memory.get_context()

        prompt = self.chatbot.generate_prompt(
            query, context_docs, long_term, chat_history
        )

        response = self.llm.invoke(prompt)
        answer = response.content

        self.memory.add_message("assistant", answer)

        return answer
