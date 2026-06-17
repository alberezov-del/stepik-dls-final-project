# Project Plan

## Выбор темы

Тема: **Detection, продуктовый трек**.

Рабочее название: **Bone Fracture Detection MVP**.

Почему этот вариант:

- быстрее довести до рабочего приложения, чем исследовательский проект;
- хорошо подходит под портфолио AI/software-инженера;
- медицинская область естественно связывается с биологическим образованием;
- критерии оценивания понятные и закрываются инженерным MVP.

## Минимальная версия на зачет

Чтобы проект точно выглядел сданным, нужен набор:

1. Обученная модель детекции.
2. Метрика `mAP@0.5` и короткий анализ результата.
3. Backend API для инференса.
4. Web UI для загрузки снимка.
5. Репозиторий с README и отчетом.

## Целевая версия на высокий балл

1. Две модели:
   - `fast`: маленькая, быстрая, например `yolov8n`.
   - `accurate`: более тяжелая, например `yolov8s` или `yolov8m`.
2. UI с выбором модели и confidence threshold.
3. Таблица сравнения моделей:
   - `mAP@0.5`;
   - `mAP@0.5:0.95`;
   - время инференса;
   - размер весов;
   - качественные ошибки на примерах.
4. Короткое видео: загрузка снимка, выбор модели, результат.
5. Деплой демо.

## Milestones

### M0. Каркас проекта

Статус: done.

Результат:

- структура репозитория;
- README;
- план;
- backend/frontend;
- training/evaluation scripts;
- шаблон отчета.

### M1. Данные

Статус: done.

Результат:

- выбран датасет;
- датасет приведен к YOLO-формату;
- `data.yaml` лежит в `data/bone-fracture/data.yaml`;
- `scripts/inspect_dataset.py` показывает количество изображений и labels.
- проверенная структура: train 3631 images/labels, valid 348 images/labels, test 169 images/labels.
- доступен demo-only smoke test с pretrained checkpoint для проверки приложения.

Проверка:

```bash
python scripts/inspect_dataset.py --data data/bone-fracture/data.yaml
```

Промежуточная проверка приложения без датасета:

```bash
python scripts/download_demo_assets.py
python scripts/smoke_predict.py --image data/samples/collesfracture_wikimedia.jpg --model accurate
```

### M2. Baseline

Статус: in progress.

Результат:

- выполнен sanity-run `yolov8n` на 5% датасета, 1 эпоха, CPU;
- сохранены sanity-веса в `models/fast.pt`;
- сохранены sanity-метрики в `reports/metrics_sanity_fast.json`;
- полноценное обучение baseline еще нужно выполнить.

Команда:

```bash
python scripts/train_yolo.py --data data/bone-fracture/data.yaml --model yolov8n.pt --epochs 30 --registry-key fast
python scripts/evaluate_yolo.py --data data/bone-fracture/data.yaml --model models/fast.pt --output reports/metrics_fast.json
```

### M3. Вторая модель

Результат:

- обучена `yolov8s` или другая более точная модель;
- сохранены веса в `models/accurate.pt`;
- сохранены метрики в `reports/metrics_accurate.json`.

Команда:

```bash
python scripts/train_yolo.py --data data/bone-fracture/data.yaml --model yolov8s.pt --epochs 50 --registry-key accurate
python scripts/evaluate_yolo.py --data data/bone-fracture/data.yaml --model models/accurate.pt --output reports/metrics_accurate.json
```

### M4. Приложение

Результат:

- backend запускается через FastAPI;
- frontend запускается через Streamlit;
- можно загрузить снимок и получить изображение с bounding boxes;
- пользователь выбирает `fast` или `accurate`.
- есть local smoke test с сохранением `reports/demo_prediction.png`.

Проверка:

```bash
uvicorn app.api:app --host 127.0.0.1 --port 8000
streamlit run app/frontend.py
```

### M5. Отчет и сдача

Результат:

- заполнен `reports/report.md`;
- есть скриншоты/картинки с результатами;
- есть GitHub/GDrive ссылка или архив;
- записано короткое видео.

Важно: финальную отправку на Stepik делать вручную после просмотра материалов.

## Риски

| Риск | Что делать |
|---|---|
| Kaggle попросит токен | Скачать вручную через браузер или взять Roboflow fallback |
| Метрика ниже 0.6 | Больше эпох, augmentations, `yolov8s`, проверить labels/splits |
| GPU есть, но PyTorch в `.venv` CPU-only | Для быстрых экспериментов поставить CUDA-сборку PyTorch или обучать в Colab/Kaggle Notebook |
| Streamlit Cloud не подходит | Деплой на Hugging Face Spaces или Render |
| Модель ошибается на X-ray | В отчете честно разобрать false positives/false negatives |
