
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
import os

load_dotenv()

client = InferenceClient(
    # api_key=os.getenv("HF_TOKEN"),
    api_key="<API_KEY>",
    provider="auto",
)

user_input = input("Ask anything: ")

completion = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V3-0324",
    messages=[
        {"role": "user", "content": user_input}
    ]
)

print("\nBot:", completion.choices[0].message.content)