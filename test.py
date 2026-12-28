
import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise ValueError("HF_TOKEN not found!")

client = InferenceClient(
    provider="auto",
    api_key=HF_TOKEN
)

response = client.chat_completion(
    model="meta-llama/Llama-3.1-8B-Instruct",
    messages=[
        {
            "role": "user",
            "content": "Explain machine learning in three lines."
        }
    ],
    max_tokens=150
)

print(response.choices[0].message.content)
