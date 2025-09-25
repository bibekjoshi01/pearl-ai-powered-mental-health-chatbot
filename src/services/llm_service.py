from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from src.config import settings

model = ChatOpenAI(
    openai_api_key=settings.openai_api_key, model_name="gpt-4", temperature=0.7
)

prompt_template = PromptTemplate(
    input_variables=["question"],
    template="Answer the following question concisely and clearly:\n\n{question}",
)

chain = model | prompt_template


def get_llm_response(query: str) -> str:
    return chain.invoke(query)
