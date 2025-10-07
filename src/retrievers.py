import os
from dotenv import load_dotenv
from langchain_huggingface import (
    HuggingFaceEndpoint,
    ChatHuggingFace,
)
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.retrievers.wikipedia import WikipediaRetriever

load_dotenv()


def get_llm(repo_id: str = None):
    """
    Initialize HuggingFace endpoint or ChatHuggingFace model.
    """
    repo_id = repo_id or os.getenv("HF_LLM_REPO_ID")
    llm_endpoint = HuggingFaceEndpoint(repo_id=repo_id)
    return ChatHuggingFace(llm=llm_endpoint)


def get_vector_store_retriever(vectorstore, k: int = 5, search_type: str = "mmr"):
    """
    Returns a retriever object for RAG.

    Args:
        vectorstore: FAISS or Chroma vector store
        k: number of top relevant chunks to retrieve
    """
    return vectorstore.as_retriever(
        search_type=search_type, search_kwargs={"k": k, "lambda_mult": 0.5}
    )


def get_compression_retriever(vectorstore, llm_model=None, k: int = 5):
    """
    Use ContextualCompressionRetriever to compress large context before sending to LLM.
    """
    if llm_model is None:
        llm_model = get_llm()

    base_retriever = get_vector_store_retriever(vectorstore, k=k)
    return ContextualCompressionRetriever(
        base_compressor=llm_model, base_retriever=base_retriever
    )


def get_wikipedia_retriever():
    """
    Return a Wikipedia API retriever
    """
    return WikipediaRetriever(top_k_results=5, lang="en")


def multiquery_retrieve(vectorstore, query: str, llm_model=None, k: int = 5):
    """
    Use MultiQueryRetriever to retrieve diverse relevant documents.

    Args:
        vectorstore: FAISS or Chroma vector store
        query: user query string
        llm_model: ChatHuggingFace or other LLM instance
        k: number of top relevant chunks

    Returns:
        List of Document objects
    """
    if llm_model is None:
        llm_model = get_llm()

    retriever = get_vector_store_retriever(vectorstore, k=k)
    return MultiQueryRetriever.from_llm(retriever=retriever, llm=llm_model)


def retrieve_context(retriever, query: str):
    """
    Retrieve documents for a given query from any retriever type
    """
    if isinstance(retriever, MultiQueryRetriever):
        results = retriever.invoke(query)

        # filter empty contents
        return [doc for doc in results if doc.page_content.strip()]

    return retriever.invoke(query)
