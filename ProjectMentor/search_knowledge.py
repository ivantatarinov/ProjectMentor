
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).parent
DB_DIR = BASE_DIR / "chroma_db"

print("Загружаю модель...")
model = SentenceTransformer("intfloat/multilingual-e5-small")

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection("projectmentor_knowledge")

question = input("\nВведи вопрос: ")

query_embedding = model.encode(
    ["query: " + question],
    normalize_embeddings=True
).tolist()

results = collection.query(
    query_embeddings=query_embedding,
    n_results=3
)

print("\nНайденная информация:\n")

for i, document in enumerate(results["documents"][0], 1):
    print(f"Фрагмент {i}:")
    print(document)
    print("-" * 50)
