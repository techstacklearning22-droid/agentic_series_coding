"""STEP 1 - Say hello to Azure OpenAI (smoke test)."""
import os

from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv()

client = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
)
DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]  # deployment name, NOT model name

response = client.chat.completions.create(
    model=DEPLOYMENT,
    messages=[{"role": "user", "content": "Say hello to Tech Stack Learning viewers in one line."}],
)
print(response.choices[0].message.content)
