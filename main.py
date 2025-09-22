from fastapi import FastAPI

app = FastAPI(title="LLM Chatbot API")

@app.get("/")
def read_root():
    return "Hello World"