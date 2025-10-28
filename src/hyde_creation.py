from src.embeddings import get_hf_embeddings
from src.llms import get_llm
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

## HyDE Prompt
##--------------------------

hyde_prompt = """
        You are an empathetic and psychologically-informed assistant helping build a mental health chatbot.

        Your task is to generate a **Hypothetical Document (HyDE)** — a detailed, compassionate, and helpful response that might exist in a real mental health resource, article, or therapy note — based on the user’s query below.

        This hypothetical document will not be shown directly to users. It is used internally to retrieve relevant real documents from a knowledge base. Therefore, it should be factual in tone, well-structured, and representative of what an ideal, expert-written response *would look like*.

        ---

        ### User Query:
        {user_query}

        ---

        ### Instructions:
        1. Write in **neutral, informative, and empathetic** language.
        2. Do **not** include phrases like “As an AI...” or “I am not a therapist.”  
        3. Focus on the **underlying emotional and cognitive themes** of the query.
        4. Expand on possible **causes, feelings, coping strategies, and psychological insights** related to the issue.
        5. Include gentle, factual explanations that a mental health professional might offer.
        6. Keep it between **150–300 words**.
        7. Do **not** fabricate statistics or cite non-existent studies.

        ---

        ### Output Format:
        A single, coherent paragraph (no lists or bullet points) describing a hypothetical, well-informed response that could exist in a mental health support document.
        """

parser = StrOutputParser()

def get_hyde(user_query):
    prompt = PromptTemplate(template=hyde_prompt, input_variables=["user_query"])
    model = get_llm()
    # embeddings = get_hf_embeddings()
    
    chain = prompt | model | parser
    
    result = chain.invoke({'user_query': user_query})
    # # print(result)
    # query_embeddings = embeddings.embed_query(result)
    # # print("query embeddings = ", query_embeddings)
    # return query_embeddings
    return result
