# ============================================================
# PART 3: API Inference + Memory + RAG (Full Study Buddy Bot)
# Study Buddy Bot — Step 3: Bot that reads your notes!
# ============================================================
# Install: pip install huggingface_hub python-dotenv chromadb sentence-transformers
#
# NOTE: First run downloads the embedding model (~90 MB).
#       Run this once before class to cache it:
#       python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
# ============================================================

from huggingface_hub import InferenceClient
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
import os

load_dotenv()


client = InferenceClient(
    api_key=os.getenv("HF_TOKEN"),
    provider="auto",
)

embedder = SentenceTransformer("all-MiniLM-L6-v2")


documents = [
    "Python lists are ordered, mutable collections that allow duplicate values.",
    "A Python function is defined using the 'def' keyword followed by the function name.",
    "pip is the package manager used to install Python libraries from PyPI.",
    "A dictionary in Python stores key-value pairs and is defined using curly braces {}.",
    "The 'for' loop in Python is used to iterate over a sequence like a list or string.",
    "f-strings (f'...') are a way to embed variables directly inside a string in Python.",
    "A class in Python is a blueprint for creating objects, defined with the 'class' keyword.",
    "The 'import' statement is used to bring in external modules or libraries into your script.",
]

print("📚 Building knowledge base...")

chroma_client = chromadb.Client()
collection = chroma_client.create_collection("study_notes")

embeddings = embedder.encode(documents).tolist()

collection.add(
    documents=documents,
    embeddings=embeddings,
    ids=[f"doc{i}" for i in range(len(documents))]
)

print(f"✅ Knowledge base ready! ({len(documents)} notes stored)\n")

messages = [
    {
        "role": "system",
        "content": (
            "You are a friendly and encouraging study buddy. "
            "You will be given relevant notes as context before each question. "
            "Use the context to answer accurately. "
            "If the answer is not in the context, say so honestly. "
            "Remember the student's name and previous questions."
        )
    }
]

print("Study Buddy Bot 🤖  (with RAG — I can read your notes!)")
print("Type 'quit' to exit | 'reset' to clear memory | 'notes' to see all notes\n")


while True:
    user_input = input("You: ").strip()

    if user_input.lower() == "quit":
        print("Bye! Keep studying! 💪")
        break

    if user_input.lower() == "reset":
        messages = [messages[0]]
        print("🔄 Memory cleared!\n")
        continue

    if user_input.lower() == "notes":
        print("\n📋 Your notes:")
        for i, doc in enumerate(documents, 1):
            print(f"  {i}. {doc}")
        print()
        continue

    if not user_input:
        continue

    query_embedding = embedder.encode([user_input]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=2          
    )
    retrieved_chunks = results["documents"][0]

    context = "\n".join(f"- {chunk}" for chunk in retrieved_chunks)
    augmented_prompt = (
        f"Use the context below to answer the question.\n\n"
        f"Context (from study notes):\n{context}\n\n"
        f"Question: {user_input}"
    )

    messages.append({"role": "user", "content": augmented_prompt})

    completion = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-V3-0324",
        messages=messages
    )

    response = completion.choices[0].message.content
    messages.append({"role": "assistant", "content": response})

    print(f"\n🔍 Retrieved notes:")
    for chunk in retrieved_chunks:
        print(f"   → {chunk[:80]}...")
    print(f"\nBot: {response}\n")


# 1. "What is a Python list?"             (in notes — should answer well)
# 2. "How do I define a function?"        (in notes — should answer well)
# 3. "What is a neural network?"          (NOT in notes — should say so!)
# 4. "My name is Anish, quiz me on dicts" (tests memory + RAG together)
#
# ── Bonus: Load notes from a file ────────────────────────────
# Replace the documents list above with:
#
#   with open("my_notes.txt") as f:
#       content = f.read()
#   documents = [line.strip() for line in content.split("\n") if line.strip()]