from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Loader
loader = DirectoryLoader(
    path = 'data/',
    glob='*.pdf',
    loader_cls=PyPDFLoader
)  # from our knowledge base

docs = loader.load()
print("no. of documents: ", len(docs))

# Splitter
splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=0)

chunks = splitter.split_documents(docs)
print("no. of chunks: ", len(chunks))
