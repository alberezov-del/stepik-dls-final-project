# DLS Final Project: Bone Fracture Detection

Итоговый проект для курса Deep Learning School, весна 2026.

Выбранная тема: **Detection, продуктовый трек**. Идея проекта: MVP веб-сервиса, который находит возможные переломы на рентгеновских снимках и показывает bounding boxes. Это хорошо ложится в портфолио AI/software-инженера: есть модель, backend, frontend, сравнение двух весов и понятная прикладная область рядом с биологическим бэкграундом.

## Цель проекта

Собрать рабочее ML-приложение:

1. Обучить detector на датасете рентгеновских снимков.
2. Добиться осмысленной метрики `mAP@0.5`, целевой ориентир - не ниже `0.6`.
3. Сделать backend API для инференса.
4. Сделать web-интерфейс для загрузки снимка и просмотра результата.
5. Добавить выбор из двух моделей: быстрая и более точная.
6. Подготовить репозиторий, отчет, короткое демо-видео и вариант деплоя.

## Оценивание

План привязан к критериям продуктового трека Detection:

| Блок | Баллы | Как закрываем |
|---|---:|---|
| Тюнинг модели | 1-4 | YOLO baseline, затем сравнение `yolov8n` и `yolov8s`/другой модели |
| Backend | 3 | FastAPI endpoint `/predict` |
| Frontend | 2 | Streamlit UI |
| Выбор модели | 4 | `fast` и `accurate` в UI/API |
| GitHub | 1 | Готовая структура репозитория |
| Видео | 2 | Скрипт демонстрации после MVP |
| Deploy | 4 | Streamlit Cloud/Render/Hugging Face Space, выбрать после первой рабочей версии |

## Данные

Основной датасет из темы проекта:

- Kaggle: <https://www.kaggle.com/datasets/pkdarabi/bone-fracture-detection-computer-vision-project>

Запасной источник, если Kaggle будет неудобен:

- Roboflow Universe fracture datasets: <https://universe.roboflow.com/search?q=class%3Afracture>
- GRAZPEDWRI-DX YOLOv8 baseline repo: <https://github.com/RuiyangJu/Bone_Fracture_Detection_YOLOv8>

Локальный датасет скачивается в `data/raw/kaggle-bone-fracture/` и не хранится в Git. Для обучения используется переносимый конфиг:

```text
data/bone-fracture/
  data.yaml
```

Проверенная структура после скачивания:

| Split | Images | Labels |
|---|---:|---:|
| train | 3631 | 3631 |
| valid | 348 | 348 |
| test | 169 | 169 |

## Быстрый старт

```bash
cd /home/alexander/projects/stepik-dls-final-project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Проверить датасет:

```bash
python scripts/inspect_dataset.py --data data/bone-fracture/data.yaml
```

Скачать датасет через Kaggle CLI:

```bash
python scripts/download_kaggle_dataset.py
```

Демо-режим без полного датасета:

```bash
python scripts/download_demo_assets.py
python scripts/smoke_predict.py --image data/samples/collesfracture_wikimedia.jpg --model accurate
```

Эта команда скачивает public pretrained checkpoint из GRAZPEDWRI-DX YOLOv8 repo в `models/accurate.pt`, CSV/metadata, публичные reference figures и открытый X-ray sample `collesfracture_wikimedia.jpg` из Wikimedia Commons. Это нужно для проверки backend/frontend и примера инференса. Для финальной сдачи pretrained checkpoint не считается собственным обучением: после получения датасета нужно обучить `models/fast.pt` и финальный `models/accurate.pt` самостоятельно.

Sanity-проверка обучения на CPU:

```bash
python scripts/train_yolo.py \
  --data data/bone-fracture/data.yaml \
  --model yolov8n.pt \
  --epochs 1 \
  --imgsz 320 \
  --batch 8 \
  --workers 2 \
  --fraction 0.05 \
  --device cpu \
  --registry-key fast \
  --name sanity-yolov8n-1ep
```

Эта команда проверяет training pipeline и сохраняет `models/fast.pt`, но не является финальным обучением для сдачи.

Обучить быструю модель:

```bash
python scripts/train_yolo.py \
  --data data/bone-fracture/data.yaml \
  --model yolov8n.pt \
  --epochs 30 \
  --imgsz 640 \
  --registry-key fast \
  --name bone-fracture-yolov8n
```

Обучить более точную модель:

```bash
python scripts/train_yolo.py \
  --data data/bone-fracture/data.yaml \
  --model yolov8s.pt \
  --epochs 50 \
  --imgsz 640 \
  --registry-key accurate \
  --name bone-fracture-yolov8s
```

Запустить backend:

```bash
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Запустить frontend:

```bash
streamlit run app/frontend.py
```

## Структура

```text
app/
  api.py            # FastAPI backend
  frontend.py       # Streamlit frontend
scripts/
  inspect_dataset.py
  download_demo_assets.py
  smoke_predict.py
  train_yolo.py
  evaluate_yolo.py
src/dls_fracture_detection/
  config.py
  model_registry.py
  predict.py
reports/
  report.md
```

## Текущий статус

- [x] Выбрана тема проекта.
- [x] Создана структура репозитория.
- [x] Добавлен код для backend/frontend.
- [x] Добавлены скрипты обучения и оценки.
- [x] Добавлен демо-режим с pretrained checkpoint для smoke test.
- [x] Скачать и проверить датасет.
- [x] Запустить sanity baseline training на 5% датасета.
- [ ] Запустить полноценный baseline training.
- [ ] Сравнить минимум две модели.
- [ ] Заполнить отчет результатами.
- [ ] Записать короткое видео.
- [ ] Задеплоить MVP.
