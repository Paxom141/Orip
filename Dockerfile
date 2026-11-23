# === ЭТАП 1: Сборщик (Builder) ===
FROM python:3.14-slim AS builder
WORKDIR /build

# Устанавливаем системные инструменты компиляции (gcc, g++ и др.)
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Копируем файл зависимостей и собираем wheels
COPY requirements.txt .
RUN pip wheel --no-cache-dir --wheel-dir=/build/wheels -r requirements.txt

# === ЭТАП 2: Финальный продакшен-образ ===
FROM python:3.14-slim
WORKDIR /app

# Извлекаем готовые скомпилированные библиотеки и манифест, игнорируя
# мусор сборщика
COPY --from=builder /build/wheels /wheels
COPY --from=builder /build/requirements.txt .

# Устанавливаем пакеты строго из локальных wheels без обращения к интернету,
# после чего удаляем временную папку
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels

# Копируем файл модели перед кодом для оптимизации кэширования
COPY iris_model.onnx .
COPY main.py .

# Команда запуска сервера Uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]