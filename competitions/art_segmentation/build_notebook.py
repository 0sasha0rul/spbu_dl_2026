"""Package the current source into a standalone Kaggle notebook (stdlib only)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def cell(kind, source):
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def main():
    names = ["core.py", "network.py", "run.py", "select_inference.py", "transfer.py", "reproduce.py", "test_pipeline.py", "requirements-lock.txt",
             "requirements.txt", "README.md", "VERIFICATION.md"]
    sources = {name: (ROOT / name).read_text(encoding="utf-8") for name in names}
    unpack = """import json, sys, subprocess
from pathlib import Path
WORK = Path('/kaggle/working/dram_solution')
WORK.mkdir(parents=True, exist_ok=True)
SOURCES = json.loads(PAYLOAD)
for name, source in SOURCES.items():
    path = WORK / name
    if path.exists() and path.read_text(encoding='utf-8') != source:
        raise RuntimeError(f'Refusing to overwrite changed code: {path}')
    path.write_text(source, encoding='utf-8')
print('Extracted', len(SOURCES), 'files to', WORK)
""".replace("PAYLOAD", repr(json.dumps(sources, ensure_ascii=False)))
    cells = [cell("markdown", """# DRAM semantic segmentation

Самостоятельный воспроизводимый notebook: **U-Net / ResNet34 → 8616-row submission.csv**.
Добавьте competition data, включите GPU и Internet и выполните Run All.
Код подготовлен агентом Codex/Стефания. Notebook воспроизводит двухстадийное обучение на DRAM.
Первая стадия: 5 эпох с обычным CE. Вторая: 11 эпох с балансировкой CE по частотам train.
По validation выбираются checkpoint и flip TTA. Используются только ImageNet-веса энкодера.
Дополнительный COCO-эксперт проверялся отдельно, но в итоговой отправке не используется.
Test labels, дополнительная разметка test и оригинальные размеченные данные DRAM не используются.
"""), cell("code", unpack), cell("code", """subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                '-r', str(WORK / 'requirements-lock.txt')], check=True)
subprocess.run([sys.executable, '-m', 'unittest', '-v', 'test_pipeline'], cwd=WORK, check=True)
"""), cell("code", """# Configuration. Set DATA_ROOT explicitly only if autodetection is ambiguous.
DATA_ROOT = None
DEVICE = 'cuda'
if DATA_ROOT is None:
    candidates = sorted({p.parent for p in Path('/kaggle/input').rglob('train_labels')
                         if p.is_dir() and (p.parent / 'train').is_dir() and (p.parent / 'test').is_dir()})
    if len(candidates) != 1:
        raise RuntimeError(f'Set DATA_ROOT to the competition folder; found: {candidates}')
    DATA_ROOT = candidates[0]
DATA_ROOT = Path(DATA_ROOT)
RUN = Path('/kaggle/working/dram_result')
print('Dataset:', DATA_ROOT, 'Output:', RUN)
"""), cell("code", """subprocess.run([sys.executable, str(WORK / 'reproduce.py'), '--data', str(DATA_ROOT),
                '--out', str(RUN), '--device', DEVICE], check=True)
"""), cell("code", """SUBMISSION = Path('/kaggle/working/submission.csv')
if SUBMISSION.exists():
    raise RuntimeError('submission.csv already exists; inspect before replacing it')
import shutil
shutil.copy2(RUN / 'submission.csv', SUBMISSION)
subprocess.run([sys.executable, str(WORK / 'run.py'), 'validate', '--test-dir', str(DATA_ROOT / 'test'),
                '--submission', str(SUBMISSION)], check=True)
from IPython.display import display, Markdown, FileLink
display(Markdown((RUN / 'balanced' / 'report.md').read_text(encoding='utf-8')))
display(FileLink(str(SUBMISSION)))
""")]
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}}, "cells": cells}
    for i, c in enumerate(cells):
        c["id"] = f"dram-cell-{i}"
    (ROOT / "dram_kaggle.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
