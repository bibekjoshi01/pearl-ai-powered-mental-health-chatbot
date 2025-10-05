from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from customException import ErrorWithPDFLoading

# Loader
def loader_chunker():
    loader = DirectoryLoader(
        path="data/",
        glob="*.*",
        loader_cls=PyPDFLoader,
    )  # from our knowledge base


    try:
        try:
            docs = loader.load()
        except Exception as e:
            raise ErrorWithPDFLoading(f"Loader failed: {e}") from e
        print("no. of documents: ", len(docs))

        # adding metadata---
        for d in docs:
            d.metadata["source_type"] = "pdf"
            d.metadata["tags"] = ["knowledge-base", "fellowship-project"]
            d.metadata["filename"], d.metadata["extension"] = os.path.splitext(d.metadata.get("source", ""))
            # if "source" not found returns "" instead of raising key error
        
        # Splitter
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=0)

        chunks = splitter.split_documents(docs)
        print("no. of chunks: ", len(chunks))
        return chunks
    
    except ErrorWithPDFLoading as e:
        print("Error with PDF loading. \n",e)
