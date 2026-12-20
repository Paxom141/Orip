import time
from contextlib import asynccontextmanager
from typing import List

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field


# Схема входящего запроса
class IrisRequestData(BaseModel):
    sepal_length: float = Field(
        ..., gt=0, description="Длина чашелистика в см", example=5.1
    )
    sepal_width: float = Field(
        ..., gt=0, description="Ширина чашелистика в см", example=3.5
    )
    petal_length: float = Field(
        ..., gt=0, description="Длина лепестка в см", example=1.4
    )
    petal_width: float = Field(
        ..., gt=0, description="Ширина лепестка в см", example=0.2
    )


# Схема исходящего ответа
class IrisResponseData(BaseModel):
    predicted_class: int = Field(
        ..., description="Индекс предсказанного класса (0, 1 или 2)"
    )
    probabilities: List[float] = Field(
        ..., description="Вектор вероятностей по классам"
    )
    model_status: str = Field(
        ..., description="Статус и версия модели"
    )


# Единая сессия ONNX Runtime
onnx_session = None


# Управление жизненным циклом приложения
@asynccontextmanager
async def lifespan(app: FastAPI):
    global onnx_session

    print("Инициализация сервера: загрузка графа ONNX в оперативную память...")
    onnx_session = ort.InferenceSession("iris_model.onnx")

    yield

    print("Остановка сервера: освобождение ресурсов памяти...")
    onnx_session = None


# Создание приложения FastAPI
app = FastAPI(lifespan=lifespan)


# Версия модели: используется и в ответе API, и в метках телеметрии
MODEL_VERSION = "iris_onnx_v1.1_updated"

# Счетчик запросов и распределения предсказанных классов
PREDICTIONS_COUNTER = Counter(
    "predictions_total",
    "Суммарное количество обработанных запросов на инференс",
    labelnames=["predicted_class", "model_version"],
)

# Гистограмма задержки инференса с кастомными бакетами
INFERENCE_LATENCY = Histogram(
    "inference_duration_seconds",
    "Время выполнения полного цикла инференса модели в секундах",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, float("inf")],
)


# Эндпоинт предсказания
@app.post("/v1/predict", response_model=IrisResponseData)
def predict(data: IrisRequestData):
    start_time = time.time()  # Фиксируем время начала обработки запроса

    input_array = np.array([[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]], dtype=np.float32)

    input_name = onnx_session.get_inputs()[0].name
    raw_predictions = onnx_session.run(None, {input_name: input_array})

    predicted_class = int(raw_predictions[0][0])
    probabilities = list(raw_predictions[1][0].values())

    # Считаем длительность инференса и записываем её в гистограмму
    duration = time.time() - start_time
    INFERENCE_LATENCY.observe(duration)

    # Увеличиваем счетчик, привязывая метки к текущей транзакции
    PREDICTIONS_COUNTER.labels(
        predicted_class=str(predicted_class),
        model_version=MODEL_VERSION,
    ).inc()

    return {
        "predicted_class": predicted_class,
        "probabilities": probabilities,
        "model_status": MODEL_VERSION
    }


# Технический эндпоинт для сбора телеметрии Prometheus
@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )
