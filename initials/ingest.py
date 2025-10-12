from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os

from .custom_exception import ErrorWithPDFLoading


def load_and_chunk_pdf(chunk_size=1000, chunk_overlap=200):
    loader = DirectoryLoader(
        path="test_data/",
        glob="*.*",
        loader_cls=PyPDFLoader,
    )  # from our knowledge base

    try:
        docs = loader.load()
    except Exception as e:
        raise ErrorWithPDFLoading(f"Loader failed: {e}") from e

    for d in docs:
        d.metadata["source_type"] = "pdf"
        d.metadata["tags"] = ["knowledge-base", "fellowship-project"]
        d.metadata["filename"], d.metadata["extension"] = os.path.splitext(
            d.metadata.get("source", "")
        )
        # if "source" not found returns "" instead of raising key error

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    chunks = splitter.split_documents(docs)
    return chunks
