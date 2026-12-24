import time
from openai import OpenAI

# Инициализируем клиент для прямого взаимодействия с локальным API Ollama
client = OpenAI(
    base_url="http://127.0.0.1:11434/v1",
    api_key="ollama_local_secret",
)


def run_benchmark(prompt_text: str):
    """Функция профилирования временных характеристик инференса LLM"""
    print("--- ЗАПУСК ПРОФИЛИРОВАНИЯ ---")
    print(f"Длина входного промпта: {len(prompt_text)} символов.")
    # Точка T0: фиксируем время отправки запроса на сервер
    start_time = time.time()
    stream = client.chat.completions.create(
        model="mlops-bot",
        messages=[{"role": "user", "content": prompt_text}],
        stream=True,
    )
    ttft = None  # Сюда запишем время до прилета первого слова
    token_count = 0  # Счетчик выданных токенов
    # Начинаем итерацию по входящему потоку Server-Sent Events
    for chunk in stream:
        text_delta = chunk.choices[0].delta.content
        if text_delta:
            # Если это самый первый текстовый чанк – фиксируем время TTFT
            if ttft is None:
                ttft = time.time() - start_time
            # Инкрементируем счетчик токенов
            token_count += 1
    end_time = time.time()
    total_duration = end_time - start_time  # Общее время транзакции
    # Чистая длительность фазы Decoding (исключая время Prefill фазы)
    decoding_duration = total_duration - (ttft if ttft is not None else 0)
    # Вычисляем скорость: количество токенов делим на время декодирования
    tokens_per_second = token_count / decoding_duration if decoding_duration > 0 else 0
    print(f"Метрика TTFT (Время до первого токена): {ttft:.4f} сек.")
    print(f"Общее время генерации всего ответа: {total_duration:.2f} сек.")
    print(f"Всего сгенерировано выходных токенов: {token_count}")
    print(f"Чистая скорость генерации: {tokens_per_second:.2f} токенов/сек.")
    print("-" * 45 + "\n")
    return ttft, tokens_per_second


if __name__ == "__main__":
    run_benchmark("Привет! Назови столицу Франции одной строкой.")
