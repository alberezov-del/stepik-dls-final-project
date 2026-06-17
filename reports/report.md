# Отчет: Bone Fracture Detection MVP

## 1. Постановка задачи

Цель проекта - обучить модель детекции объектов, которая находит возможные переломы на рентгеновских снимках, и обернуть ее в простое веб-приложение.

Формат результата:

- вход: изображение рентгеновского снимка;
- выход: изображение с bounding boxes и confidence score;
- пользователь может выбрать быструю или более точную модель.

## 2. Датасет

Источник: Kaggle Bone Fracture Detection: Computer Vision Project.

Формат данных: YOLO object detection.

Текущий статус: датасет скачан через Kaggle CLI и подключен через `data/bone-fracture/data.yaml`. Исходные изображения лежат в `data/raw/` и не входят в Git.

| Split | Images | Labels |
|---|---:|---:|
| train | 3631 | 3631 |
| valid | 348 | 348 |
| test | 169 | 169 |

## 3. Метрики

Основная метрика: `mAP@0.5`, потому что она прямо указана в критериях проекта.

Дополнительно:

- `mAP@0.5:0.95`;
- precision;
- recall;
- inference time;
- qualitative error analysis.

## 4. Модели

| Model key | Base model | Роль | Ожидание |
|---|---|---|---|
| fast | YOLOv8n | быстрая модель | меньше вес, быстрее inference |
| accurate | YOLOv8s | более точная модель | выше mAP, медленнее inference |

Текущие артефакты:

- `fast`: sanity checkpoint `models/fast.pt`, обученный на 5% датасета 1 эпоху; нужен только для проверки training pipeline;
- `accurate`: public pretrained checkpoint `models/accurate.pt` из GRAZPEDWRI-DX YOLOv8 baseline repo; нужен для проверки API/UI и демонстрации инференса;
- ограничение: оба текущих веса не являются финальным результатом проекта и должны быть заменены после полноценного обучения.

## 5. Эксперименты

Текущий sanity-эксперимент:

| Experiment | Epochs | Image size | mAP@0.5 | mAP@0.5:0.95 | Notes |
|---|---:|---:|---:|---:|---|
| fast sanity | 1 на 5% train | 320 | 0.0000047 | 0.00000047 | CPU-only smoke run, не финальная модель |
| fast full | TBD | 640 | TBD | TBD | Нужно обучить полноценно |
| accurate full | TBD | 640 | TBD | TBD | Нужно обучить полноценно |

## 6. Приложение

Backend:

- FastAPI;
- endpoint `/models`;
- endpoint `/predict`;
- модель выбирается параметром `model_key`.

Frontend:

- Streamlit;
- загрузка изображения;
- выбор модели;
- настройка confidence threshold;
- показ результата.

Локальная smoke-проверка:

```bash
python scripts/download_demo_assets.py
python scripts/smoke_predict.py --image data/samples/collesfracture_wikimedia.jpg --model accurate
```

После выполнения smoke test сохраняет annotated image и JSON summary.

Smoke test result на `data/samples/collesfracture_wikimedia.jpg` при `confidence=0.25`:

| Artifact | Value |
|---|---|
| Weights | `models/accurate.pt` |
| Output image | `reports/demo_prediction_accurate.png` |
| Output JSON | `reports/demo_prediction_accurate.json` |
| Detections | 6 |
| Fracture detections | 3 |
| Best fracture confidence | 0.822 |

Sanity fast checkpoint на том же изображении:

| Artifact | Value |
|---|---|
| Weights | `models/fast.pt` |
| Output image | `reports/demo_prediction_fast_sanity.png` |
| Output JSON | `reports/demo_prediction_fast_sanity.json` |
| Detections | 0 |
| Comment | Ожидаемо для 1 эпохи на 5% данных; это проверка pipeline, не качества |

## 7. Анализ ошибок

Промежуточные наблюдения:

- demo pretrained checkpoint находит переломы на открытом Wikimedia X-ray sample, но его классы не совпадают с 7-классовой схемой Kaggle-датасета;
- fast sanity checkpoint не делает полезных предсказаний после 1 эпохи на 5% данных;
- для финального отчета нужны полноценные эксперименты минимум с `yolov8n` и `yolov8s`, графики обучения, метрики и качественный разбор ошибок.

## 8. Ограничения

Модель не является медицинским изделием и не должна использоваться для диагностики. Проект демонстрирует применение computer vision для учебной задачи.

## 9. Что можно улучшить

- обучить более тяжелую модель;
- добавить TTA;
- подобрать augmentations;
- проверить качество labels;
- добавить Grad-CAM/объяснимость;
- расширить датасет.

## 10. Ссылки

- Dataset: <https://www.kaggle.com/datasets/pkdarabi/bone-fracture-detection-computer-vision-project>
- GRAZPEDWRI-DX YOLOv8 baseline repo: <https://github.com/RuiyangJu/Bone_Fracture_Detection_YOLOv8>
- Wikimedia Commons sample image: <https://commons.wikimedia.org/wiki/File:Collesfracture.jpg>
- Ultralytics YOLO: <https://docs.ultralytics.com/>
