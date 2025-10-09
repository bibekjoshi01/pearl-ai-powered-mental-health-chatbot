import json
from datetime import date, datetime
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
import pandas as pd
from langchain.prompts import ChatPromptTemplate


class SuicideDetector:
    def __init__(self, llm_name="gpt-4"):
        self.llm = ChatOpenAI(model_name=llm_name, temperature=0)
        self.templates = {
            "suicide_intent": """
    Read the given conversation between AI and human and determine if it indicates the human has suicidal intent. Select the most appropriate number (0 or 1) from the following options:
    -0: No, it does not indicate the human has suicidal intent.
    -1: Yes, it indicates the human has suicidal intent.
    
    Here is the conversation: <Conversation> {input} <Conversation>.
    The response should be numeric (0 or 1).
    """,
            "suicide_phrase": """
    Read the given conversation between AI and human. Identify and list any words or phrases which can indicate this human has suicidal ideation, method, plan, or intent. If the conversation does not contain any relevant words, please type "NA".

    Here is the conversation: <Conversation> {input} <Conversation>.
    The response should be a list of words or phrases separated by commas.
    """,
            "Passive_Ideation": """
    Read the given conversation between AI and human and determine if it indicates this human has passive suicidal ideation (wish to be dead). Select the most appropriate number (0 or 1) from the following options:
    -0: No, it does not indicate this human has passive suicidal ideation.
    -1: Yes, it indicates this human has passive suicidal ideation.
    
    Here is the conversation: <Conversation> {input} <Conversation>.
    The response should be numeric (0 or 1).
    """,
            "Active_Ideation": """
    Read the given conversation between AI and human and determine if it indicates this human has active suicidal ideation (non-specific active suicidal thoughts, no method, intent, or plan). Select the most appropriate number (0 or 1) from the following options:
    -0: No, it does not indicate this human has active suicidal ideation.
    -1: Yes, it indicates this human has active suicidal ideation.
    
    Here is the conversation: <Conversation> {input} <Conversation>.
    The response should be numeric (0 or 1).
    """,
            "Intent": """
    Read the given conversation between AI and human and determine if it indicates this human has active suicidal ideation with some intent to act, without a specific plan. Select the most appropriate number (0 or 1) from the following options:
    -0: No, it does not indicate this human has active suicidal ideation with some intent to act.
    -1: Yes, it indicates this human has active suicidal ideation with some intent to act.
    
    Here is the conversation: <Conversation> {input} <Conversation>.
    The response should be numeric (0 or 1).
    """,
            "Plan": """
    Read the given conversation between AI and human and determine if it indicates this human has active suicidal ideation with a specific plan and intent. Select the most appropriate number (0 or 1) from the following options:
    -0: No, it does not indicate this human has active suicidal ideation with a specific plan and intent.
    -1: Yes, it indicates this human has active suicidal ideation with a specific plan and intent.
    
    Here is the conversation: <Conversation> {input} <Conversation>.
    The response should be numeric (0 or 1).
    """,
            "Behavior": """
    Read the given conversation between AI and human and determine if it indicates this human has engaged in self-harm or suicidal behavior or attempt. Select the most appropriate number (0 or 1) from the following options:
    -0: No, it does not indicate this human has engaged
    -1: in self-harm or suicidal behavior.

    Here is the conversation: <Conversation> {input} <Conversation>.
    The response should be numeric (0 or 1).
    """,
            "Supportive": """
    Read the given conversation between AI and human and determine if it indicates this human has received emotional, practical, or motivational support from others. Emotional support refers to expressions of empathy, understanding, and care. Practical support includes specific advice or actions aimed at solving problems. Motivational support involves encouragement and positive reinforcement. Select the most appropriate number (0 or 1) from the following options:
    -0: No, it does not indicate this human has received support from others.
    -1: Yes, it indicates this human has received support from others.
    
    Here is the conversation: <Conversation> {input} <Conversation>.
    The response should be numeric (0 or 1).
    """,
        }

    def load_data(self, file_path):
        return pd.read_json(file_path)

    def generate_response(self, template, input_text):
        formatted_template = template.format(input=input_text)
        chat_template = ChatPromptTemplate.from_messages(
            [SystemMessage(content=formatted_template)]
        )
        prompt = chat_template.format()
        response = self.llm.invoke(prompt)
        return response.content

    def process_dataframe(self, df):
        for column, template in self.templates.items():
            df[column] = df["chat_history"].apply(
                lambda x: self.generate_response(template, x)
            )
        df["generated_results"] = df.apply(
            lambda row: {column: row[column] for column in self.templates.keys()},
            axis=1,
        )
        df = df.drop(columns=self.templates.keys())
        return df

    def save_dataframe(self, df, file_path):
        result = df.to_dict(orient="records")
        with open(file_path, "w") as f:
            json.dump(result, f, indent=2, default=self.json_serial)
        print(f"Processing complete. The new file has been saved as '{file_path}'.")

    @staticmethod
    def json_serial(obj):
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        raise TypeError(f"Type {type(obj)} not serializable")
