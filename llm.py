from huggingface_hub import InferenceClient
from dotenv import load_dotenv
import os

load_dotenv()

client = InferenceClient(
    api_key=os.getenv("HF_TOKEN"),
    provider="auto",
)

messages = [
                # {"role": "user", 
                #  "content": "My name is Anish"},
                #  {
                #      "role": "assistant",
                #      "content": "Nice to meet you, Anish! 😊 How can I assist you today? Whether you have questions, need help with something, or just want to chat—I'm here for it! Let me know what's on your mind."
                #  },
                #  {
                #      "role": "user",
                #      "content": "Can you tell me my name?"
                #  }
                 
            ]



while True:

    user_input = input("You: ")
    messages.append({"role": "user", "content": user_input})
    completion = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-V3-0324",
        messages = messages
    )

    response = completion.choices[0].message.content

    messages.append({"role": "assistant", "content": response})

    print(completion.choices[0].message.content)

    print("========================================")