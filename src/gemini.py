import os

from langchain_google_genai import ChatGoogleGenerativeAI


def call_gemini(prompt: str) -> str:
    model = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0,
    )
    return model.invoke(prompt).text
