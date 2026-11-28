
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
import requests

BASE_DIR = Path(__file__).parent
DB_DIR = BASE_DIR / "chroma_db"

print("Загружаю модель поиска...")
embedding_model = SentenceTransformer("intfloat/multilingual-e5-small")

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection("projectmentor_knowledge")

question = input("\nЗадай вопрос: ")

# Ищем подходящую информацию в базе знаний
query_embedding = embedding_model.encode(
    ["query: " + question],
    normalize_embeddings=True
).tolist()

results = collection.query(
    query_embeddings=query_embedding,
    n_results=3
)

context = "\n\n".join(results["documents"][0])

# Передаём найденную информацию модели Mistral
prompt = f"""
Ты — ProjectMentor, помощник по проектной деятельности.

Отвечай только на русском языке.
Используй информацию из базы знаний ниже.
Не выдумывай факты.
Если информации недостаточно, честно сообщи об этом.

БАЗА ЗНАНИЙ:
{context}

ВОПРОС:
{question}

ОТВЕТ:
"""

print("\nГенерирую ответ...")

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "mistral:7b-instruct",
        "prompt": prompt,
        "stream": False
    },
    timeout=180
)

response.raise_for_status()
answer = response.json()["response"]

print("\nОтвет ProjectMentor:\n")
print(answer)
