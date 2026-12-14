
import gradio as gr
import requests
import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent.parent / "db_advanced"
client = chromadb.PersistentClient(path=str(DB_PATH))

# Embedding model: Nomic
ef = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text",
    url="http://localhost:11434/api/embeddings"
)

collection = client.get_collection(
    name="frankenstein",
    embedding_function=ef
)


def query_advanced(question):
    # Retrieve top 3 chunks
    results = collection.query(
        query_texts=[question],
        n_results=3
    )

    context = "\n\n".join(results["documents"][0])

    prompt = f"""Using ONLY this context:
{context}

Question: {question}

Answer:"""

    # Generate using the installed Ollama model
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen2.5:0.5b",
            "prompt": prompt,
            "stream": False
        },
        timeout=180
    )

    if response.status_code != 200:
        print("Ollama Error:", response.text)
        return f"Ollama Error: {response.text}", context

    return response.json().get("response", "Error"), context


gui = gr.Interface(
    fn=query_advanced,
    inputs="text",
    outputs=[
        gr.Textbox(label="Answer"),
        gr.Textbox(label="Context Used", lines=25)
    ],
    title="Frankenstein RAG",
    description="Ask a question. Uses Ollama for Embeddings (Nomic) and Generation (Ollama)."
)

gui.launch(server_port=8002)
