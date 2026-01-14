import os

def get_llm_client():
    provider = os.getenv("LLM_PROVIDER", "groq")
    api_key = os.getenv("LLM_API_KEY")
    model = os.getenv("LLM_MODEL")

    if provider == "groq":
        from groq import Groq
        return ("groq", Groq(api_key=api_key), model)

    if provider == "openai":
        from openai import OpenAI
        return ("openai", OpenAI(api_key=api_key), model)

    if provider == "anthropic":
        from anthropic import Anthropic
        return ("anthropic", Anthropic(api_key=api_key), model)

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
