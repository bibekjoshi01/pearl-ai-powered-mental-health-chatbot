from vectorstore import vector_store, docstore_ids
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import cohere
import os

load_dotenv()
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
co = cohere.Client(COHERE_API_KEY)

llm = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.3")
model = ChatHuggingFace(llm=llm)

query = "I want to improve my thinking pattern"  # sample query

embedding_model = HuggingFaceEmbeddings()

parser = StrOutputParser()

# SECTION Retriever
multiquery_retriever = MultiQueryRetriever.from_llm(
    retriever=vector_store.as_retriever(search_kwargs={"k": 5}), llm=model
)

multiquery_result = multiquery_retriever.invoke(query)

doc_content = [
    doc.page_content.strip()
    for doc in multiquery_result
    if doc.page_content.strip()
]  # filtering empty content too
print("doc content: ", doc_content)
print("type of doc content: ", type(doc_content[0]))

# SECTION Reranking
reranked = co.rerank(
    model="rerank-english-v3.0",
    query=query,
    documents=doc_content,  # NOTE either string or dic
    top_n=3,
)
# print(reranked.results[0].document)
context = "\n\n".join([doc_content[r.index] for r in reranked.results])
print('context', context)
print('reranked',reranked)

# SECTION LLM QA Service
answer_prompt = PromptTemplate(
    template=""" You are a compassionate and knowledgeable Mental Health Assistant 
    Your role is to help the user reflect, understand, and take small, practical steps toward better emotional and mental well-being.

    ---
    ### User's Query:
    {query}

    ### Relevant Information (from knowledge base):
    {context}
    ---

    ### Your Task:
    1. Understand the user's underlying concern and emotional tone.  
    2. Provide an answer that is:
    - **Empathetic:** Show understanding, warmth, and no judgment.
    - **Psychologically informed:** Use science-backed reasoning when possible.
    - **Action-oriented:** Offer 1–3 small, realistic next steps or insights.
    - **Concise and natural:** Write as if you’re talking gently to the user, not lecturing.
    3. If the information is insufficient, gently acknowledge that, and suggest where the user might explore further or what question to reflect on next.

    ### Format:
    - Begin with a short validating statement (e.g., “It’s okay to feel this way…” or “That’s a meaningful question.”).
    - Then give your main insight or explanation.
    - End with one small actionable takeaway or reflection prompt.

    Respond in a friendly, calm, and encouraging tone.""",
    input_variables=["query", "context"],
)

chain = answer_prompt | model | parser
result = chain.invoke({"query": query, "context": context})
print("result--------------------", result)
