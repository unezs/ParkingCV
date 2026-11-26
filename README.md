# Определение свободных парковочных мест

## Быстрый запуск на Windows

Установите Python 3.12, если его ещё нет. Скачайте репозиторий через **Code → Download ZIP** и распакуйте, либо выполните:

```powershell
git clone https://github.com/unezs/ParkingCV.git
cd ParkingCV
```

Запустите `start.bat` двойным щелчком. При первом запуске он установит зависимости, затем запустит сайт с готовой моделью на CPU. Откройте [localhost:5000](http://127.0.0.1:5000). Загрузите JPG или PNG до 10 МБ кнопкой или вставьте изображение через Ctrl+V.

Для ручного запуска из папки проекта:

```powershell
python -m pip install -r requirements.txt
python app.py
```

## Обучение

Повторить последний этап можно при наличии локальной выборки `data/detector` и указанного чекпоинта. Готовые веса для сайта входят в репозиторий. Выборку можно подготовить отдельно по инструкциям ниже.

```powershell
python -m pip install -r requirements-train.txt
python train_detector.py --prepared --weights data/runs/parking_multiview/weights/best.pt --extra-split train_extra --extra-split train_cnr --extra-split train_open --extra-val-split valid_open --name parking_open --epochs 6 --size 512 --freeze 0 --lr 0.00045 --warmup 1 --degrees 7
```

Скрипт сохраняет чекпоинты в `data/runs` и экспортирует лучшую модель в `model/detector.onnx`. После обучения перезапустите приложение. Чтобы сохранить новый ONNX в другой папке, передайте `--output путь`. Для обучения на CUDA с GPU-сборкой PyTorch можно передать `--device 0`.

## Подготовка данных

- `download_sample.py` загружает выборку [PKLot с Kaggle](https://www.kaggle.com/datasets/blanderbuss/parking-lot-dataset). Подготовленные кадры камер PUCPR и UFPR05 лежат в `data/PUCPR` и `data/UFPR05`.
- `download_cnr_sample.py` готовит кадры [CNRPark-EXT](https://cnrpark.it/) с [разметкой MetaPKLot](https://github.com/DSBD-Research/MetaPKLot-Dataset).
- `download_open_parking.py` готовит кадры [Open-Space Parking](https://github.com/bermalA/open-space-parking-dataset).
- Для подготовки основной выборки `data/detector` из исходных файлов сохраните [архив ACPDS](https://github.com/martin-marek/parking-space-occupancy#dataset) как `data/acpds.zip` и запустите `train_detector.py` без `--prepared`. Начальные веса [YOLO11n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) скрипт ожидает в `data/yolo11n.pt`.
