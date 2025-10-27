import cohere
from typing import List
from langchain.prompts import PromptTemplate
from .db_utils import load_summary, save_summary

from src.db_utils import add_message, get_conversation
from src.llms import get_llm
from .retrievers import (
    multiquery_retrieve,
    retrieve_context,
)
from .config import settings


co = cohere.Client(settings.cohere_api_key)


class MemoryManager:
    def __init__(self, llm, session_id: str = "default"):
        self.llm = llm
        self.session_id = session_id
        self.short_term = get_conversation(limit=20)
        self.long_term_summary = load_summary(session_id) or ""

    def add_message(self, role: str, message: str):
        self.short_term.append({"role": role, "content": message})
        add_message(role, message)

        # Summarize if too many short-term messages
        if len(self.short_term) > 20:
            self.summarize_memory()

    def summarize_memory(self):
        text = "\n".join([f"{m['role']}: {m['content']}" for m in self.short_term])
        prompt = f"Summarize this conversation briefly, keeping key facts and context:\n{text}\nSummary:"
        summary = self.llm.invoke(prompt).content

        # Update long-term summary and persist
        self.long_term_summary += "\n" + summary
        save_summary(self.session_id, self.long_term_summary)
        self.short_term = self.short_term[-5:]

    def get_context(self):
        chat_history = "\n".join(
            [f"{m['role']}: {m['content']}" for m in self.short_term]
        )
        return self.long_term_summary, chat_history


# Default Prompt Template
# -------------------------
DEFAULT_PROMPT = """ You are a helpful, emotionally intelligent assistant.

---
User's Query:
{question}

Conversation Summary:
{long_term}

Recent Chat History:
{chat_history}

Retrieved Knowledge Context:
{context}
---

### Your Behavior:
1. **Adapt to the user’s intent:**
   - If the user’s message is casual, technical, or conversational (e.g., greetings, coding, AI, etc.), respond naturally, briefly, and in a neutral tone.
   - If the user expresses emotional distress, confusion, self-doubt, or asks about mental health, then respond with empathy, warmth, and short, science-backed insights.

2. **Tone Rules:**
   - Keep replies concise and natural.
   - Do **not** always start with emotional validation unless the message clearly calls for it.
   - Avoid filler phrases like “thanks for reaching out” or “I’m glad you’re here” unless contextually appropriate.

3. **Output Format:**
   - Respond in plain text.
   - Never assume the user is struggling unless explicitly stated.

Example behavior:
- Input: “hi” → Output: “Hey! How’s your day going?”
- Input: “I feel anxious lately” → Output: “That sounds hard. Let’s unpack that a bit — when does it feel worst?”

Don't say half-known information to user. If you don't know something or it is not in our knowledge base (context), directly say "I don't know" or "I'm not sure" or "I lack the information".

Provide an answer that is:
    - **Casual:** Reply short for general questions.
    - **Empathetic:** Show understanding, warmth, and no judgment.
    - **Psychologically informed:** Use science-backed reasoning when possible.
    - **Action-oriented:** Offer 1–3 small, realistic next steps or insights.
    - **Concise and natural:** Write as if you’re talking gently to the user, not lecturing.
"""

# Meta-model evaluates and synthesizes best answer
# ------------------------------------------------
EVALUATION_PROMPT = """
You are an expert mental health assistant.
Below are three different responses to the same question.
Your task is to evaluate them for empathy, accuracy, and helpfulness,
and produce a single consistent, emotionally safe and insightful answer.
**Don't say thinking part to the user.** Be as natural and as humanly as possible.
**Don't say thinking part to the user.** Be as natural and as humanly as possible.
--- User Query ---
{query}

--- Candidate Responses ---
1. {response1}
2. {response2}
3. {response3}

Combine their strengths into one final, balanced response that:
- sounds natural and caring,
- avoids repetition,
- provides clarity and support,
- and maintains a professional, warm tone.

If you encounter something that doesn't feel genuine, don't say half-known information to user. Directly say "I don't know" or "I'm not sure".

Provide an answer that is:
    - **Casual:** Reply short for general questions.
    - **Empathetic:** Show understanding, warmth, and no judgment.
    - **Psychologically informed:** Use science-backed reasoning when possible.
    - **Action-oriented:** Offer 1–3 small, realistic next steps or insights.
    - **Concise and natural:** Write as if you’re talking gently to the user, not lecturing.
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

    def get_context(self, query: str, top_k: int = 5) -> List[str]:
        retriever = multiquery_retrieve(self.vectorstore, query, k=top_k)
        doc_content = retrieve_context(retriever, query)

        doc_content = [c.page_content for c in doc_content]

        # Reranking the contexts based on query
        reranked = co.rerank(
            model="rerank-english-v3.0",
            query=query,
            documents=doc_content,
            top_n=3,
        )

        context = "\n\n".join([doc_content[r.index] for r in reranked.results])
        return context

    def generate_prompt(
        self,
        query: str,
        context_docs: List[str],
        long_term: str,
        chat_history: str,
    ) -> str:
        return self.prompt_template.format(
            long_term=long_term,
            chat_history=chat_history,
            context=context_docs,
            question=query,
        )


# Combined Mental Health AI
# -------------------------
class MentalHealthAI:
    def __init__(self, vectorstore, llm=None, session_id: str = "default"):
        self.llm1 = get_llm(
            repo_id="Goekdeniz-Guelmez/Josiefied-Qwen3-8B-abliterated-v1"
        )
        self.llm2 = get_llm(repo_id="moonshotai/Kimi-K2-Instruct-0905")
        self.llm3 = get_llm(repo_id="Qwen/Qwen3-Next-80B-A3B-Instruct")
        self.llm_main = llm or get_llm(repo_id="meta-llama/Meta-Llama-3-8B-Instruct")
        self.memory = MemoryManager(self.llm_main, session_id=session_id)
        self.chatbot = ChatbotRAG(vectorstore, self.llm_main)

    def ask(self, query: str, top_k: int = 5):
        self.memory.add_message("user", query)

        context_docs = self.chatbot.get_context(query, top_k=top_k)

        # Get memory (long-term + short-term)
        long_term, chat_history = self.memory.get_context()

        prompt = self.chatbot.generate_prompt(
            query, context_docs, long_term, chat_history
        )

        # Generate 3 candidate responses
        responses = []
        for llm in [self.llm1, self.llm2, self.llm3]:
            try:
                res = llm.invoke(prompt)
                responses.append(res.content.strip())
            except Exception as e:
                responses.append(f"[Error: {e}]")

        # Pad missing responses for robustness
        while len(responses) < 3:
            responses.append("No response available.")

        evaluation_prompt = EVALUATION_PROMPT.format(
            query=query,
            response1=responses[0],
            response2=responses[1],
            response3=responses[2],
        )

        response = self.llm_main.invoke(evaluation_prompt)
        answer = response.content

        self.memory.add_message("assistant", answer)
        return answer
