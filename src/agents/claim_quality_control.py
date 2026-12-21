import json
from pathlib import Path

from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
import os

load_dotenv()

model_name = os.getenv("NVIDIA_MODEL")

if not model_name:
    raise ValueError("NVIDIA_MODEL is missing from the .env file.")

llm = ChatNVIDIA(
    model=model_name,
    temperature=0,
    timeout=180
)