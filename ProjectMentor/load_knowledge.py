
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

# Пути к файлам
BASE_DIR = Path(__file__).parent
KNOWLEDGE_FILE = BASE_DIR / "knowledge_base" / "scrum.txt"
DB_DIR = BASE_DIR / "chroma_db"

# Модель для русского и других языков
print("Загружаю модель...")
model = SentenceTransformer("intfloat/multilingual-e5-small")

# Читаем базу знаний
text = KNOWLEDGE_FILE.read_text(encoding="utf-8-sig")

# Разбиваем текст на фрагменты
paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

chunks = []
current = ""

for paragraph in paragraphs:
    if len(current) + len(paragraph) > 1200 and current:
        chunks.append(current)
        current = paragraph
    else:
        current = (current + "\n\n" + paragraph).strip()

if current:
    chunks.append(current)

# Создаём векторную базу
client = chromadb.PersistentClient(path=str(DB_DIR))

# Пересоздаём коллекцию при повторном запуске
try:
    client.delete_collection("projectmentor_knowledge")
except Exception:
    pass

collection = client.create_collection(
    name="projectmentor_knowledge"
)

# Создаём векторы
print("Преобразую текст в векторы...")
embeddings = model.encode(
    ["passage: " + chunk for chunk in chunks],
    normalize_embeddings=True
).tolist()

# Сохраняем информацию
collection.add(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings,
    metadatas=[
        {"source": "scrum.txt"} for _ in chunks
    ]
)

print("Готово!")
print("Количество фрагментов:", collection.count())
print("База знаний сохранена в chroma_db")
