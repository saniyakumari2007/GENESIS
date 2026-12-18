from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatNVIDIA(
    model="nvidia/nemotron-3.5-super-vl-120b-a12b",
    api_key=os.getenv("NVIDIA_API_KEY"),
    temperature=0
)


def extract_claims(paper_text):

    # Limit input temporarily for testing
    paper_text = paper_text[:12000]

    print(f"Sending {len(paper_text)} characters to NVIDIA...")

    prompt = f"""
    You are a scientific claim extraction agent.

    Read the research paper text below.

    Identify the important scientific claims made by the authors.

    For each claim:
    1. Extract the claim clearly.
    2. Keep the original meaning.
    3. Do not invent information.
    4. Return only claims supported by the paper.

    Research Paper:
    {paper_text}
    """

    response = llm.invoke(prompt)

    return response.content