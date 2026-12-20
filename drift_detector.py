import json
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

FEATURE_NAMES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
PROJECT_DIR = Path(__file__).resolve().parent
REFERENCE_PATH = PROJECT_DIR / "data" / "Iris.csv"
REPORT_HTML_PATH = PROJECT_DIR / "data_drift_report.html"

# Порог срабатывания триггера - 50% сдрейфовавших фичей
ALERT_THRESHOLD = 0.50


def load_reference_data() -> pd.DataFrame:
    """Загружаем эталонную выборку из ЛР1 (data/Iris.csv)."""
    raw = pd.read_csv(REFERENCE_PATH)
    reference_data = raw.rename(columns={
        "SepalLengthCm": "sepal_length",
        "SepalWidthCm": "sepal_width",
        "PetalLengthCm": "petal_length",
        "PetalWidthCm": "petal_width",
    })
    return reference_data[FEATURE_NAMES].astype(float)


def build_current_data(
    reference_data: pd.DataFrame,
    n_drifted: int = 180,
    n_normal: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Имитируем срез логов инференса после стресс-теста Locust (шаг 4.3).

    90% запросов - смещённые признаки (Data Drift), 10% - штатные запросы.
    """
    rng = np.random.default_rng(seed)

    drifted = pd.DataFrame({
        "sepal_length": 12.4 + rng.normal(0.0, 0.5, n_drifted),
        "sepal_width": np.full(n_drifted, 8.5),
        "petal_length": np.full(n_drifted, 15.0),
        "petal_width": 4.8 + rng.normal(0.0, 0.5, n_drifted),
    })
    normal = reference_data.sample(n=n_normal, random_state=seed).reset_index(drop=True)

    current_data = pd.concat([drifted, normal], ignore_index=True)
    return current_data.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def detect_drift():
    print("Инициализация математического аудита стабильности признаков...\n")

    reference_data = load_reference_data()
    current_data = build_current_data(reference_data)

    print(f"Эталонная выборка: {len(reference_data)} наблюдений")
    print(f"Текущая выборка (логи инференса): {len(current_data)} наблюдений\n")

    # Инициализируем аналитический отчёт Evidently AI для поиска дрейфа данных
    drift_report = Report(metrics=[DataDriftPreset()])

    # Запускаем расчёт статистических тестов (тест Колмогорова-Смирнова)
    report = drift_report.run(
        reference_data=reference_data,
        current_data=current_data,
    )
    return report


if __name__ == "__main__":
    # Получаем рассчитанный отчет из функции
    report = detect_drift()

    # 1. Экспортируем интерактивный визуальный отчёт в формате HTML
    report.save_html(str(REPORT_HTML_PATH))
    print(f"Успех: Визуальный отчет сгенерирован и сохранен по пути: '{REPORT_HTML_PATH.name}'\n")

    # 2. Выгружаем данные отчёта в JSON для автоматического парсинга
    report_json = json.loads(report.json())

    # В Evidently 0.7 сводная метрика дрейфа - DriftedColumnsCount
    drift_summary = next(
        metric for metric in report_json["metrics"]
        if metric["config"]["type"].endswith("DriftedColumnsCount")
    )
    number_of_features = len(FEATURE_NAMES)
    number_of_drifted_features = int(drift_summary["value"]["count"])
    share_of_drifted_features = float(drift_summary["value"]["share"])

    print("Результаты теста Колмогорова-Смирнова по признакам:")
    for metric in report_json["metrics"]:
        if metric["config"]["type"].endswith("ValueDrift"):
            column = metric["config"]["column"]
            p_value = float(metric["value"])
            status = "ДРЕЙФ" if p_value < 0.05 else "стабильно"
            print(f"  {column:<14} p-value = {p_value:.4g}  -> {status}")
    print()

    print(f"Всего проанализировано признаков: {number_of_features}")
    print(f"Количество признаков с зафиксированным дрейфом: {number_of_drifted_features}")
    print(f"Доля сдрейфовавших признаков: {share_of_drifted_features:.2%}")

    # 3. Контур автоматического реагирования и алертинга
    print("\nПроверка контура безопасности ИИ-системы...")
    if share_of_drifted_features >= ALERT_THRESHOLD:
        print("=" * 70)
        print("!!! КРИТИЧЕСКИЙ АЛЕРТ: ОБНАРУЖЕН СДВИГ КОВАРИАТ (DATA DRIFT) !!!")
        print(
            f"ВНИМАНИЕ: Доля дефектных фичей ({share_of_drifted_features:.2%}) "
            f"превысила порог {ALERT_THRESHOLD:.2%}"
        )
        print("Высокий риск молчаливого отказа (Silent Failure) модели в продакшене!")
        print("Рекомендация: Немедленно запустить конвейер Continuous Training для переобучения.")
        print("=" * 70)
    else:
        print("Контур безопасности в норме. Распределение стабильно, инференс адекватен.")
