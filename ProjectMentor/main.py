
import asyncio
from pathlib import Path

import chromadb
import requests
from sentence_transformers import SentenceTransformer

from aiogram import Bot, Dispatcher
from aiogram.filters import CommandStart
from aiogram.types import Message


TOKEN = "9132500447:AAHaBU45Rv0OsVSYqZu2WKrGnAicir0nUCE"

BASE_DIR = Path(__file__).parent
DB_DIR = BASE_DIR / "chroma_db"

bot = Bot(token=TOKEN)
dp = Dispatcher()

print("Загружаю модель поиска...")
embedding_model = SentenceTransformer(
    "intfloat/multilingual-e5-small"
)

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection("projectmentor_knowledge")

print("ProjectMentor готов к работе!")


def generate_answer(question: str) -> str:
    # Ищем информацию в базе знаний
    query_embedding = embedding_model.encode(
        ["query: " + question],
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    context = "\n\n".join(results["documents"][0])

    # Формируем запрос для Mistral
    prompt = f"""
Ты — ProjectMentor, ИИ-помощник студентов
по проектной деятельности.

Отвечай только на русском языке.
Используй информацию из базы знаний.
Не выдумывай факты.
Если информации недостаточно, сообщи об этом.
Не отвечай на вопросы, не относящиеся к твоей специализации.

БАЗА ЗНАНИЙ:
{context}

ВОПРОС:
{question}

ОТВЕТ:
"""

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
    return response.json()["response"]


@dp.message(CommandStart())
async def start(message: Message):
    await message.answer(
        "Привет! 👋\n"
        "Я ProjectMentor — ИИ-помощник "
        "по управлению студенческими проектами.\n\n"
        "Задавай свои вопросы!"
    )


@dp.message()
async def answer(message: Message):
    if not message.text:
        return

    await message.answer("Изучаю вопрос и готовлю ответ...")

    try:
        result = await asyncio.to_thread(
            generate_answer,
            message.text
        )

        await message.answer(result)

    except Exception as error:
        print("Ошибка:", error)
        await message.answer(
            "Не удалось подготовить ответ. "
            "Попробуй немного позже."
        )


async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
