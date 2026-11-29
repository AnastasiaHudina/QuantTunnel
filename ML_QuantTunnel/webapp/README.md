set DDE_BACKEND=pytorch          # Windows; Linux: export DDE_BACKEND=pytorch
uvicorn webapp.backend:app --host 127.0.0.1 --port 8000# QuantTunnel — веб-приложение

Интерактивный симулятор квантового туннелирования на основе PINN.
Архитектура (по карточке проекта): **FastAPI-бэкенд** (инференс обученных
моделей, JSON) + **Streamlit-фронтенд** (панель управления, графики,
анимация, режим верификации).

## Состав

- `model_service.py` — загрузка обученных PINN-моделей (Тесты 1–4),
  мгновенный инференс Ψ(x,t), расчёт |Ψ|², нормы, D(t); эталонное
  решение (split-operator FFT) для верификации; кэширование.
- `backend.py` — FastAPI: `/api/scenarios`, `/api/evolution/{key}`,
  `/api/field/{key}`, `/api/resonance`, `/api/health`.
- `frontend.py` — Streamlit: выбор потенциала/сценария, режимы
  отображения (|Ψ|², Re, Im, |Ψ|, фаза), анимация пакета, D(t),
  резонансы D(ε), информационная панель, чекбокс верификации.

## Запуск

Из директории `ML_QuantTunnel` в двух терминалах:

```bash
# 1. Бэкенд (загружает модели)
set DDE_BACKEND=pytorch          # Windows; Linux: export DDE_BACKEND=pytorch
uvicorn webapp.backend:app --host 127.0.0.1 --port 8000

# 2. Фронтенд
streamlit run webapp/frontend.py
```

Открыть http://localhost:8501. Бэкенд должен быть запущен первым
(фронтенд обращается к нему по HTTP; адрес — переменная `QUANTTUNNEL_API`).

## Сценарии

Модели обучены под фиксированные конфигурации (пройденные тесты
валидации): свободное движение, барьер (туннелирование ε<W и
надбарьерное ε>W), яма (резонанс n=2). Произвольные параметры
требуют дообучения модели (параметрический PINN — направление развития).

## Зависимости

`fastapi`, `uvicorn`, `streamlit`, `plotly`, `requests`, `deepxde`,
`torch`, `numpy`, `scipy` (см. корневой `requirements.txt`).