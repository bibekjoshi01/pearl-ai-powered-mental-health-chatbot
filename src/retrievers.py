from initials.vector_store import vector_store, docstore_ids
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.3")
model = ChatHuggingFace(llm = llm)

query = "I want to improve my thinking pattern" # sample query

embedding_model = HuggingFaceEmbeddings()

parser = StrOutputParser()

# SECTION Retriever
multiquery_retriever = MultiQueryRetriever.from_llm(
    retriever = vector_store.as_retriever(search_kwargs={"k":5}),
    llm = model
)

multiquery_result = multiquery_retriever.invoke(query)

doc_content = [doc.page_content for doc in multiquery_result if doc.page_content.strip()] # filtering empty content too
  
# SECTION LLM QA Service
answer_prompt = PromptTemplate(
    template=""" You are a helpful Mental Health Assistant. 
    The user asks: {query} \n\n
    Based on the information below, answer in a **concise, friendly, and actionable way**: \n
    {content}
    
    \n You can say you don't know if you don't have sufficient information. """,
    input_variables=['query', 'content']
)

chain = answer_prompt | model | parser
result = chain.invoke({"query": query,"content": doc_content})
print("result--------------------", result)