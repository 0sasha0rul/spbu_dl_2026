# Решения семинаров

Выполнены и запущены:

- [Введение в PyTorch](pytorch_intro.ipynb).
- [Свёртки](cnn_intro.ipynb).
- [Простая CNN](simple_cnn_model.ipynb).
- [Transformer-энкодер](transformer_encoder.ipynb).

- [Сегментация](segmentation.ipynb).

- [Transfer learning](cnn_transfer-students.ipynb).
- [GPT-2 и русский BPE](llm.ipynb).

В ноутбуках сохранены фактические результаты, графики и короткие выводы. Решения подготовлены по [шаблонам преподавателя](https://github.com/nuvard/spbu_dl_2026/tree/master/notebooks).

Запускать ячейки из папки `notebooks`. Зависимости перечислены в `requirements.txt`; поддерживаются CPU, CUDA и Apple MPS.

В папке `data/` нужны:

- `FashionMNIST/raw/` — распакованные train/test IDX-файлы [FashionMNIST](https://github.com/zalandoresearch/fashion-mnist). Их загружает стандартный `torchvision.datasets.FashionMNIST` с `download=True` для train и test.
- `kitten.jpg` и `akakiy.jpeg` из [images преподавательского репозитория](https://github.com/nuvard/spbu_dl_2026/tree/master/images).
- `rureviews.csv` — файл [women-clothing-accessories.3-class.balanced.csv](https://raw.githubusercontent.com/sismetanin/rureviews/master/women-clothing-accessories.3-class.balanced.csv), сохранённый под этим именем.

Данные и веса не включены в репозиторий. Каждый ноутбук содержит обучение; запуск всех ячеек повторяет расчёты.

Для сегментации нужен [Aeroscapes](https://github.com/ishann/aeroscapes) в `data/aeroscapes/`: `JPEGImages`, `SegmentationClass`, `ImageSets/trn.txt`, `ImageSets/val.txt`. Использованы все исходные 2621 train и 648 val изображений; из train выделена внутренняя validation.

Для transfer learning нужен [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) в `data/oxford-iiit-pet/`, совместимый с `torchvision.datasets.OxfordIIITPet`. В локальном запуске исходные 3680 trainval и 3669 test изображений получены из [зеркала timm](https://huggingface.co/datasets/timm/oxford-iiit-pet). Каждый нейросетевой эксперимент обучался по 3 эпохи.

Для GPT-2 нужен [корпус Достоевского](https://gitlab.com/z00logist/artificial-dostoevsky/-/raw/main/data/corpus.txt), сохранённый в `data/corpus.txt`. Веса GPT-2 автоматически загружаются из Hugging Face в `data/gpt2/`. Русский BPE обучается только на train; выполнен короткий прогон на 500 обновлений с длиной последовательности 256. Токенизатор и обученная модель сохраняются в `models/`.
