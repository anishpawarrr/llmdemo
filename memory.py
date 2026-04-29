
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
import os

load_dotenv()

client = InferenceClient(
    api_key=os.getenv("HF_TOKEN"),
    provider="auto",
)


messages = [
    {
        "role": "system",
        "content": (
            "You are a friendly and encouraging study buddy. "
            "Remember the student's name and the subjects they mention. "
            "Keep your answers clear and easy to understand. "
            "When quizzing, give one question at a time."
        )
    }
]

print("Study Buddy Bot 🤖  (type 'quit' to exit, 'reset' to clear memory)\n")

while True:
    user_input = input("You: ").strip()

    if user_input.lower() == "quit":
        print("Bye! Keep studying! 💪")
        break

    if user_input.lower() == "reset":
        # Clear memory (keep system message)
        messages = [messages[0]]
        print("🔄 Memory cleared! Starting fresh.\n")
        continue

    if not user_input:
        continue

    # Step 1: Add user message to memory
    messages.append({"role": "user", "content": user_input})

    # Step 2: Send the FULL history every time — this is how memory works
    completion = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-V3-0324",
        messages=messages          # <-- entire conversation history
    )

    response = completion.choices[0].message.content

    # Step 3: Save the bot's reply to memory too
    messages.append({"role": "assistant", "content": response})

    print(f"\nBot: {response}")
    print(f"(Memory: {len(messages)} messages stored)\n")

# 1. "My name is Anish and I'm studying Python"
# 2. "What's my name?"
# 3. "What subject am I studying?"
# 4. "Quiz me on Python basics"
# 5. Type 'reset' then ask "What's my name?" — the bot forgets!