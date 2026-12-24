# DRAM: сегментация картин

> [Соревнование Art Segmentation](https://www.kaggle.com/competitions/art-segmentation). Здесь опубликованы исходники, самодостаточный Kaggle-ноутбук и отчёт фактически выполненного локального запуска. Данные, веса и submission в репозиторий не входят.

Воспроизводимый baseline: U-Net / ResNet34, обучение на предоставленных масках Grounded SAM-2,
artist-grouped validation и экспорт строго по актуальному Evaluation.
Код не использует готовые маски оригинального DRAM: они могут раскрыть competition test.

**Статус:** получен `art-segmentation.zip`: 5677 изображений train с масками и 718 test.
Обучение завершено локально на Apple M2 Pro (MPS); журналы и checkpoint сохранены в `runs/`.
После первой стадии добавлена балансировка CE, поскольку модель выделяла почти только людей.
В train полностью отсутствует class 11 (dining table). Проверки описаны в `VERIFICATION.md`.
Качество на leaderboard и получение бонусов не заявляются.

**Готовые файлы:** `submission.csv`, `report.md`, `submission.validation.json`,
checkpoint `runs/mps_balanced_320_seed42/best.pt`.
CSV проверен: 8616 строк. Непустых масок 434, все относятся к class 15 (person);
остальные 11 классов модель на test не выделила. Это существенное ограничение текущего результата.
Общая validation-метрика повышается также за счёт пустых пар; present-pair Dice составляет 0.3080.

## Самый короткий запуск: Kaggle

1. Импортировать `dram_kaggle.ipynb` в Kaggle Notebook этого соревнования и добавить competition data.
2. Включить GPU и Internet. Ноутбук содержит весь исходный код и фиксированные зависимости.
3. Выполнить Run All. Папка данных определяется автоматически; если найдено несколько,
   указать нужный `DATA_ROOT` в конфигурационной ячейке.
4. Забрать `/kaggle/working/submission.csv` и каталог `/kaggle/working/dram_result/`.
   В нём находятся модель, конфигурация, split, hashes, метрики, журнал и короткий отчёт.

Notebook запускает `reproduce.py`: 5 эпох обычного обучения (LR schedule на 24 эпохи),
затем 11 эпох из лучшего checkpoint с балансировкой CE, LR=0.0005 (LR schedule на 16 эпох).
Обе стадии: 320 px, batch 8, seed 42. Фактическая вторая стадия остановилась по patience=6
после 11 эпох; для воспроизведения число эпох фиксировано через `--stop-after 11`.
Выбрана эпоха 5 второй стадии и horizontal flip TTA. Validation Dice: **0.9134638401**,
present-pair Dice: **0.3080355830**. В финальном инференсе размер 320, порог p > 0.5.
Подбор других размеров и дальнейшие эксперименты прекращены по просьбе пользователя.
Test не участвовал в выборе.
Режим scratch доступен отдельно через `run.py train --init scratch`; текущая отправка
использует ImageNet и не претендует на бонус за обучение с нуля.

Ноутбук подготовлен, но в Kaggle пока не исполнялся. Локальное обучение и инференс выполнены.
Публикация notebook/repo и отправка на
leaderboard автоматически не выполняются. Для проверки воспроизводимости нужно опубликовать
исполненный notebook вместе с отчётом и артефактами, соблюдая правила соревнования.

## Локальный / серверный запуск

Python 3.9–3.12. Основной сценарий рассчитан на NVIDIA GPU; CPU и Apple MPS поддержаны для
проверок и небольших запусков. В проекте зависимости изолированы в `.venv39`.
На другом компьютере создать отдельное окружение:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m unittest -v test_pipeline
```

Полное воспроизведение фактически выбранного pipeline одной командой:

```bash
python reproduce.py --data data --out runs/reproduced --device cuda
```

Для Apple GPU заменить `cuda` на `mps`. Результат — `runs/reproduced/submission.csv`,
итоговые метрики и отчёт — в `runs/reproduced/balanced/`.
Далее приведены отдельные команды для базового одностадийного эксперимента.

Структура данных (пути масок зеркалят train с заменой `.jpg` на `.png`):

```text
data/
  train/<style>/<artist>/<painting>.jpg
  train_labels/<style>/<artist>/<painting>.png
  test/<style>/<artist>/<painting>.jpg
  test/unseen/<style>/<artist>/<painting>.jpg
```

```bash
python run.py audit --data data --out audit.json
python run.py train --data data --out runs/imagenet --init imagenet --epochs 30 --device cuda
python run.py predict --test-dir data/test --checkpoint runs/imagenet/best.pt --out submission.csv --device cuda
python run.py validate --test-dir data/test --submission submission.csv
```

Режим с нуля: та же команда train с `--init scratch --epochs 80 --out runs/scratch`.
Для предсказаний этой модели использовать именно `runs/scratch/best.pt` и другой каталог CSV.
`--amp` ускоряет CUDA-обучение; по умолчанию используется float32. Архитектура содержит
25 824 525 параметров. Предобучение только ImageNet-1K энкодера, декодер всегда случайный.
Источник весов и описание ResNet34: [официальная документация torchvision](https://docs.pytorch.org/vision/0.20/models/generated/torchvision.models.resnet34.html).

## Метод и границы валидации

- Метки VOC преобразуются в 13 последовательных каналов: `[0,3,4,5,8,9,10,11,12,13,15,16,17]`.
  PNG читаются как индексы, в том числе палитровые; неизвестные значения вызывают ошибку.
- Train и validation разделены по художникам. Точные дубликаты изображения также остаются
  в одной части. Разделение выбирается детерминированно с учётом встречаемости классов.
  Это проверка точных дубликатов, а не гарантия отсутствия переизданий/кропов той же картины.
- Аудит проверяет размер и значения масок и останавливается при точном пересечении train/test.
  Test используется только для проверки состава/размеров и финального инференса.
- Loss: CE + foreground Dice; label smoothing 0.05 смягчает уверенность в шумных метках.
  Во второй стадии CE использует обратную корневую частоту пикселей train с весами [0.25, 5].
  Преобразования train: горизонтальное отражение, color jitter, grayscale, масштабирование
  с сохранением пропорций и padding. Маски интерполируются nearest, padding/void=255 игнорируются.
- AdamW, warmup и cosine LR. В pretrained-режиме LR энкодера в 5 раз ниже; BatchNorm running
  statistics заморожены для маленьких batch. В scratch BatchNorm обучается.
- Лучшая эпоха выбирается по mean Dice validation. Затем сравниваются обычный инференс
  и horizontal flip TTA на том же validation; выбранный вариант записывается в checkpoint.
- Вероятности сначала возвращаются к исходному размеру, затем применяется `p > 0.5`.
  В метрике усредняются **все image × 12 class пары**, а не batch Dice или global Dice.
  Две пустые маски дают 1; фон не оценивается как отдельный класс, но FP на фоне учитываются.
- Сохраняются per-class Dice, present-pair Dice, all-empty baseline и частота FP на отсутствующих
  классах. Эти диагностические показатели не используются вместо официальной метрики.
- Validation имеет ту же автоматическую разметку, что train. Его score не является оценкой
  на чистых test labels. Train probe — первые 128 train-изображений по пути, отдельная диагностика
  переобучения. Test Dice до ответа Kaggle неизвестен.

## Контракт submission.csv

Ровно `Id,EncodedPixel`, **718 × 12 = 8616 строк**. Class 11 (dining table) включён.
Путь относительно `test/`, без расширения, с сохранением `unseen/`, затем `_<VOC id>`.
RLE: column-major / Fortran, 1-based start/length. Пустая маска — строго `-`.
Клетки с пустыми строками/null запрещены. Предоставленный старый трёхколоночный генератор
не используется, потому что противоречит актуальному Evaluation.

Экспорт сначала пишет `.partial`, проверяет все ID, покрытие классов, заголовок, дубликаты,
границы RLE и число строк, затем переименовывает в финальный CSV. Файл `.validation.json`
содержит итог проверки и SHA256 CSV и checkpoint. Существующий CSV не перезаписывается.
`--expected-test` нужен только для синтетических тестов; в соревновании оставить 718.

## Воспроизводимость и раскрытие pipeline

Артефакты запуска: `config.json`, `environment.json`, `source_hashes.json`, `manifest.json`,
`split.json`, `history.json`, `metrics.json`, `best.pt`, `report.md`.
Manifest содержит хеши изображений и масок, split — точный список train/validation.
Пустой output-каталог обязателен: случайное смешивание экспериментов запрещено.

Seed Python/NumPy/PyTorch и DataLoader фиксируется; CUDA deterministic algorithms включены,
TF32 и cuDNN benchmark отключены. На MPS для отсутствующих deterministic kernels допускаются
предупреждения. Два повторных CPU-запуска проверяются тестом на точное совпадение весов и метрик.
Между разными платформами/релизами побитовое совпадение не гарантируется
([ограничения PyTorch](https://docs.pytorch.org/docs/stable/notes/randomness.html)).
CUDA/Kaggle потребуют отдельного полного запуска; локальные проверки не заменяют его.

Дополнительные размеченные изображения, style transfer и knowledge distillation не применяются.
Режим imagenet использует общедоступные encoder weights, scratch — никакие внешние веса.
В отдельном пилоте проверялся ансамбль с полностью предобученной моделью DeepLabV3 ResNet50,
включая segmentation head ([torchvision COCO/VOC weights](https://docs.pytorch.org/vision/0.20/models/generated/torchvision.models.segmentation.deeplabv3_resnet50.html)).
Пилот дал validation Dice 0.910368, ниже выбранной итоговой U-Net; **COCO-модель в submission.csv не используется**.
`transfer.py` и `select_inference.py` сохранены как вспомогательный экспериментальный код;
`reproduce.py` их не запускает. Дополнительные train-изображения не загружались.
Агент Codex/Стефания выбрала baseline и написала архитектуру, обучение, аудит, разбиение,
метрики, RLE, тесты, notebook и инструкции. Пользователь предоставил условия соревнования.
Фактические исполнения и ограничения перечислены в `VERIFICATION.md` и артефактах запусков.
Бонус посещения выставки требует реальных материалов пользователя и не относится к коду.

## Инструкции для воспроизводящего агента

1. Прочитать этот README; использовать только competition train/train_labels/test, не загружать
   исходную human-labeled версию DRAM и не размечать test.
2. Создать окружение с `requirements-lock.txt`; выполнить тесты.
3. Запустить audit, затем train с нужным `--init` в пустой каталог. Не считать synthetic tests
   доказательством качества модели на DRAM. Проверить per-class поддержку, особенно class 11.
4. Выполнить predict и validate без изменения `--expected-test=718`.
5. Передать CSV, отчёт и артефакты; test score записывать только после реального ответа Kaggle.
   Публикацию и отправку в Kaggle выполнять только по явной команде пользователя.
