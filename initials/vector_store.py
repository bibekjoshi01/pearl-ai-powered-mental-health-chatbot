import os
from langchain_community.vectorstores import Chroma, FAISS
from langchain_core.embeddings import Embeddings
from langchain.schema import Document


def build_chroma_index(
    docs,
    embeddings: Embeddings,
    persist_directory,
    collection_name="mh_kb",
):
    # docs: list of langchain Document objects (from ingest)
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    # vectorstore.persist()  # Chroma persists automatically when provided a persist_directory
    return vectorstore


def build_faiss_index(
    docs: list[Document],
    embeddings: Embeddings,
    persist_directory: str,
    index_name="mh_kb",
):
    """Build and persist a FAISS index from LangChain documents."""
    os.makedirs(persist_directory, exist_ok=True)

    # Create index
    vectorstore = FAISS.from_documents(docs, embeddings)

    # Save index and metadata
    os.path.join(persist_directory, f"{index_name}.faiss")
    os.path.join(persist_directory, f"{index_name}.pkl")

    vectorstore.save_local(folder_path=persist_directory, index_name=index_name)

    print(f"Total vectors stored: {vectorstore.index.ntotal}")

    return vectorstore
