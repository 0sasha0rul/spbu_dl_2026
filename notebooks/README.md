# Решения семинаров

Выполнены и запущены:

- [Введение в PyTorch](pytorch_intro.ipynb).
- [Свёртки](cnn_intro.ipynb).
- [Простая CNN](simple_cnn_model.ipynb).
- [Transformer-энкодер](transformer_encoder.ipynb).

- [Сегментация](segmentation.ipynb).

В ноутбуках сохранены фактические результаты, графики и короткие выводы. Решения подготовлены по [шаблонам преподавателя](https://github.com/nuvard/spbu_dl_2026/tree/master/notebooks).

Запускать ячейки из папки `notebooks`. Зависимости перечислены в `requirements.txt`; поддерживаются CPU, CUDA и Apple MPS.

В папке `data/` нужны:

- `FashionMNIST/raw/` — распакованные train/test IDX-файлы [FashionMNIST](https://github.com/zalandoresearch/fashion-mnist). Их загружает стандартный `torchvision.datasets.FashionMNIST` с `download=True` для train и test.
- `kitten.jpg` и `akakiy.jpeg` из [images преподавательского репозитория](https://github.com/nuvard/spbu_dl_2026/tree/master/images).
- `rureviews.csv` — файл [women-clothing-accessories.3-class.balanced.csv](https://raw.githubusercontent.com/sismetanin/rureviews/master/women-clothing-accessories.3-class.balanced.csv), сохранённый под этим именем.

Данные и веса не включены в репозиторий. Каждый ноутбук содержит обучение; запуск всех ячеек повторяет расчёты.

Для сегментации нужен [Aeroscapes](https://github.com/ishann/aeroscapes) в `data/aeroscapes/`: `JPEGImages`, `SegmentationClass`, `ImageSets/trn.txt`, `ImageSets/val.txt`. Использованы все исходные 2621 train и 648 val изображений; из train выделена внутренняя validation.
