# Data

Основной путь проекта ожидает YOLO-разметку здесь:

```text
data/bone-fracture/data.yaml
```

## Основной датасет

Kaggle:

<https://www.kaggle.com/datasets/pkdarabi/bone-fracture-detection-computer-vision-project>

Если настроен Kaggle CLI:

```bash
mkdir -p data/raw
kaggle datasets download \
  -d pkdarabi/bone-fracture-detection-computer-vision-project \
  -p data/raw \
  --unzip
```

Или через проектный скрипт:

```bash
python scripts/download_kaggle_dataset.py
```

После скачивания нужно проверить, где лежит `data.yaml`, и при необходимости переложить/переименовать папку в:

```text
data/bone-fracture/
```

## Fallback

Если Kaggle не скачивается без ручного логина, можно взять YOLO-export из Roboflow Universe:

<https://universe.roboflow.com/search?q=class%3Afracture>

Важно сохранить итоговый `data.yaml` и train/valid/test split в проектной папке `data/bone-fracture/`.

## Demo assets

Для проверки приложения до скачивания полного датасета есть отдельный демо-набор:

```bash
python scripts/download_demo_assets.py
python scripts/smoke_predict.py --image data/samples/collesfracture_wikimedia.jpg --model accurate
```

Скрипт скачивает:

- `models/accurate.pt` - public pretrained YOLOv8 checkpoint из GRAZPEDWRI-DX baseline repo;
- `data/grazpedwri/meta.yaml` - metadata/classes для GRAZPEDWRI-DX;
- `data/raw/grazpedwri_csv/*.csv` - split/index CSV из public repo;
- `data/samples/collesfracture_wikimedia.jpg` - открытый X-ray sample из Wikimedia Commons;
- `data/samples/figure_*.jpg` - reference figures из GRAZPEDWRI-DX baseline repo.

Источник Wikimedia sample:

<https://commons.wikimedia.org/wiki/File:Collesfracture.jpg>

Это не заменяет полноценный training dataset. Для финальных метрик нужно скачать основной датасет, проверить `data.yaml`, обучить свои веса и оценить их на validation/test split.

## Проверка

```bash
python scripts/inspect_dataset.py --data data/bone-fracture/data.yaml
```
