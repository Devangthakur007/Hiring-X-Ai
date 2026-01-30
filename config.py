import os
from dotenv import load_dotenv

load_dotenv()

def get_openrouter_key():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not found in .env")
    return api_key