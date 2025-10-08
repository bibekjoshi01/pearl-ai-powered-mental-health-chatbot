from langchain_huggingface import HuggingFaceEmbeddings

def get_hf_embeddings(model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu"):
    # model_name can be changed to any sentence-transformers model or hosted embedding endpoint
    embeddings = HuggingFaceEmbeddings(model_name=model_name, model_kwargs={"device": device})
    return embeddings


#busy embedding