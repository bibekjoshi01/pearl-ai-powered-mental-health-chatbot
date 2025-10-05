from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
import loader

chunks = loader.loader_chunker() # list of documents
# print(type(chunks))
# print(chunks)

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2") 
# print(embedding_model.embed_query("test"))
vector_store = FAISS.from_documents(chunks, embedding_model)

docstore_ids = vector_store.index_to_docstore_id

# print(docstore_ids)
print("storeeeeeeeee processed")