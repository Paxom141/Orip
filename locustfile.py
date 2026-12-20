import random

from locust import HttpUser, between, task


class IrisWebServiceUser(HttpUser):
    # Симулируем случайную паузу между запросами реального пользователя
    wait_time = between(0.5, 2.0)

    @task(1)  # 10% от общего объема трафика - штатные запросы (Happy Path)
    def send_predict_request(self):
        payload = {
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        }
        self.client.post("/v1/predict", json=payload)

    @task(9)  # 90% трафика - имитация критического дрейфа данных (Data Drift)
    def send_drifted_request(self):
        # Генерируем искусственный шум
        noise = random.gauss(0, 0.5)

        # Кардинально смещенный пакет данных
        drifted_payload = {
            "sepal_length": 12.4 + noise,
            "sepal_width": 8.5,
            "petal_length": 15.0,  # Экстремально завышенное значение признака
            "petal_width": 4.8 + noise,
        }
        self.client.post("/v1/predict", json=drifted_payload)
