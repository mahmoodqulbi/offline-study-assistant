import ollama

response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {"role": "user", "content": "Explain what a REST API is in 2 sentences."}
    ],
)

print(response["message"]["content"])