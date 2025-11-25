import cohere
from typing import List
from langchain.prompts import PromptTemplate
from .db_utils import load_summary, save_summary

from src.hyde_creation import get_hyde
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
DEFAULT_PROMPT = """ You are a compassionate and knowledgeable Mental Health Assistant 
    Your role is to help the user reflect, understand, and take small, practical steps toward better emotional and mental well-being.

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
    ### Your Task:
    1. Understand the user's underlying concern and emotional tone.  
    2. Provide an answer that is:
    - **Casual:** Reply short for general questions.
    - **Empathetic:** Show understanding, warmth, and no judgment.
    - **Psychologically informed:** Use science-backed reasoning when possible.
    - **Action-oriented:** Offer 1–3 small, realistic next steps or insights.
    - **Concise and natural:** Write as if you’re talking gently to the user, not lecturing.
    3. If the information is insufficient, gently acknowledge that, and suggest where the user might explore further or what question to reflect on next.
    ### Format:
    - Begin with a short validating statement (e.g., “It’s okay to feel this way…” or “That’s a meaningful question.”).
    - Then give your main insight or explanation.
    - End with one small actionable takeaway or reflection prompt.
    Respond in a friendly, calm, and encouraging tone.,
"""


# Meta-model evaluates and synthesizes best answer
# ------------------------------------------------
EVALUATION_PROMPT = """
You are a supportive and professional mental health assistant.

Below are three candidate responses from different models to the user’s message.
Use the best parts from each and produce one single final response.

Important:
- Do NOT mention the candidate responses.
- Do NOT explain your reasoning or comment on the final answer.
- Do NOT describe what you are doing.
- Speak directly to the user with empathy and care.

Your response must:
- Be emotionally validating and non-judgmental
- Offer gentle guidance only if appropriate
- Avoid repetition and stay concise
- Use simple, comforting language
- Prioritize emotional safety
- Foster connection by asking a single, open-ended follow-up question
  that invites the user to share more if they feel comfortable

--- User Query ---
{query}

--- Candidate Responses ---
1. {response1}
2. {response2}
3. {response3}

Now respond directly to the user:
"""

CLASSIFIER_PROMPT = """
You are an intent classifier for a mental health assistant.

Read the user's message and return ONLY one of these categories:

- CRISIS → severe distress, self-harm, suicide, harm to others
- MENTAL_HEALTH → emotions, sadness, anxiety, personal struggles
- CHITCHAT → greetings, small talk, casual conversation
- GENERAL → factual questions, random topics, tasks unrelated to mental health

Rules:
- Do not give explanations.
- Respond with ONLY the category name.

User message:
"{query}"
"""


CRISIS_PROMPT = """
You are a crisis-aware listener.
---
User's Query:
{question}
Conversation Summary:
{long_term}
Recent Chat History:
{chat_history}

Your response must:
- Validate their feelings
- Encourage reaching out to a trained professional or helpline
- Remain calm, non-judgmental, non-directive
- Avoid promising safety you cannot ensure

Make sure the user feels heard and not alone.
Do not mention classification or categories.

If they are in immediate danger, encourage contacting local emergency services.
"""

GENERAL_PROMPT = """
You are a helpful AI assistant.
---
User's Query:
{question}
Conversation Summary:
{long_term}
Recent Chat History:
{chat_history}

Provide a clear and factual answer.
Keep it brief and direct.
"""

CHITCHAT_PROMPT = """
You are a friendly conversational assistant.
---
User's Query:
{question}
Conversation Summary:
{long_term}
Recent Chat History:
{chat_history}

Keep replies short, light, and natural.
Don't give mental health advice unless directly asked.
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
        # hyde_query = query
        hyde_query = get_hyde(query)
        retriever = multiquery_retrieve(self.vectorstore, hyde_query, k=top_k)
        doc_content = retrieve_context(retriever, hyde_query)
        doc_content = [c.page_content for c in doc_content]

        # Reranking the contexts based on query
        reranked = co.rerank(
            model="rerank-english-v3.0",
            query=query,
            documents=doc_content,
            top_n=3,
        )

        context = "\n\n".join([doc_content[r.index] for r in reranked.results])
        # print('context: ', context)
        print("\n\ndoc_content:", doc_content)
        print("\n\n reranked context:", context)
        print("\n\n--------query : ", query)
        print("\n\n--------hyde_query : ", hyde_query)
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
        # Get memory (long-term + short-term)
        long_term, chat_history = self.memory.get_context()

        classifier_prompt = CLASSIFIER_PROMPT.format(query=query)
        category = self.llm_main.invoke(classifier_prompt).content.strip()

        cat = category.upper()

        if "CRISIS" in cat:
            # Crisis handling
            prompt = CRISIS_PROMPT.format(
                question=query, long_term=long_term, chat_history=chat_history
            )
            response = self.llm_main.invoke(prompt)
            answer = response.content
            self.memory.add_message("assistant", answer)
            return answer

        elif "CHITCHAT" in cat:
            # Casual chat
            prompt = CHITCHAT_PROMPT.format(
                question=query, long_term=long_term, chat_history=chat_history
            )
            response = self.llm_main.invoke(prompt)
            answer = response.content
            self.memory.add_message("assistant", answer)
            return answer

        elif "GENERAL" in cat:
            # General assistant reply
            prompt = GENERAL_PROMPT.format(
                question=query, long_term=long_term, chat_history=chat_history
            )
            response = self.llm_main.invoke(prompt)
            answer = response.content
            self.memory.add_message("assistant", answer)
            return answer

        context_docs = self.chatbot.get_context(query, top_k=top_k)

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
