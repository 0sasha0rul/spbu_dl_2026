"""Validation-selected ensemble with a public COCO/VOC segmentation expert.

No DRAM test labels or additional images are used. The trained U-Net always
contributes at least 25%; alpha=1 is evaluated only as a diagnostic control.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights

from core import CLASS_IDS, dice_pairs, image_id, images, rle_encode, save_json, summarize_scores, validate_submission
from network import letterbox, probabilities_at_original_size
from run import get_device, load_model, seed_everything

WEIGHTS = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1


def expert(device):
    assert WEIGHTS.meta["categories"][11] == "diningtable"
    assert WEIGHTS.meta["categories"][15] == "person"
    return deeplabv3_resnet50(weights=WEIGHTS, progress=False).to(device).eval()


@torch.inference_mode()
def expert_probabilities(model, image, device, size=512):
    x, (h, w) = letterbox(image, size)
    logits = model(x[None].to(device))["out"]
    probabilities = logits.float().softmax(1)[:, list(CLASS_IDS), :h, :w]
    probabilities = F.interpolate(probabilities, (image.height, image.width), mode="bilinear", align_corners=False)
    return probabilities[0].cpu().numpy()


def select(args):
    device = get_device(args.device)
    seed_everything(42, device)
    model, state = load_model(args.checkpoint, device)
    teacher = expert(device)
    run = Path(args.split_run)
    manifest = json.loads((run / "manifest.json").read_text())
    split = json.loads((run / "split.json").read_text())
    val_ids = set(split["validation"])
    records = [r for r in manifest["train"] if r["image"] in val_ids]
    alphas = [0., .25, .5, .75, 1.]
    scores = {a: [] for a in alphas}
    predicted = {a: [] for a in alphas}
    present = []
    root = Path(args.data)
    for i, r in enumerate(records, 1):
        with Image.open(root / "train" / r["image"]) as im:
            im = im.convert("RGB")
        with Image.open(root / r["label"]) as mask:
            target = np.asarray(mask)
        student = probabilities_at_original_size(model, im, state["size"], device, state.get("flip_tta", False))
        other = expert_probabilities(teacher, im, device)
        for alpha in alphas:
            d, p, pp = dice_pairs(((1 - alpha) * student + alpha * other) > .5, target)
            scores[alpha].append(d)
            predicted[alpha].append(pp)
        present.append(p)
        if i % 100 == 0:
            print(f"Expert validation: {i}/{len(records)}", flush=True)
    results = {str(a): summarize_scores(scores[a], present, predicted[a]) for a in alphas}
    alpha = max(alphas[:-1], key=lambda a: results[str(a)]["mean_dice"])
    train_ids = set(split["train"])
    probe = sorted((r for r in manifest["train"] if r["image"] in train_ids), key=lambda r: r["image"])[:128]
    probe_scores, probe_present, probe_predictions = [], [], []
    for r in probe:
        with Image.open(root / "train" / r["image"]) as im:
            im = im.convert("RGB")
        with Image.open(root / r["label"]) as mask:
            target = np.asarray(mask)
        probs = probabilities_at_original_size(model, im, state["size"], device, state.get("flip_tta", False))
        if alpha:
            probs = (1 - alpha) * probs + alpha * expert_probabilities(teacher, im, device)
        d, p, pp = dice_pairs(probs > .5, target)
        probe_scores.append(d)
        probe_present.append(p)
        probe_predictions.append(pp)
    output = {
        "student_checkpoint": str(Path(args.checkpoint).resolve()),
        "student_checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        "teacher": "torchvision.deeplabv3_resnet50.COCO_WITH_VOC_LABELS_V1",
        "teacher_weights_url": WEIGHTS.url, "teacher_size": 512,
        "student_epoch": state["epoch"], "student_init": state["init"],
        "student_size": state["size"], "student_flip_tta": state.get("flip_tta", False),
        "training_images": len(train_ids), "validation_images": len(records),
        "train_probe": summarize_scores(probe_scores, probe_present, probe_predictions),
        "selected_teacher_weight": alpha, "validation": results[str(alpha)], "candidates": results,
        "selection": "Held-out training artists only; alpha=1 is an ineligible diagnostic control.",
    }
    selection_path = Path(args.checkpoint).parent / "selection.json"
    stage_paths = [Path(args.checkpoint).parent]
    if selection_path.exists():
        stage_paths = [Path(s) for s in dict.fromkeys(r["run"] for r in json.loads(selection_path.read_text()))]
    stages = []
    for directory in stage_paths:
        history_path, config_path = directory / "history.json", directory / "config.json"
        if not history_path.exists() or not config_path.exists():
            continue
        history = json.loads(history_path.read_text())
        stage_config = json.loads(config_path.read_text())
        best = max(history, key=lambda row: row["validation"]["mean_dice"])
        stages.append({"run": str(directory), "epochs_completed": len(history), "best_epoch": best["epoch"],
                       "train_loss_at_best_epoch": best["train_loss"], "validation_at_training_size": best["validation"]["mean_dice"],
                       "class_balance": stage_config.get("class_balance", False)})
    output["training_stages"] = stages
    save_json(args.out, output)
    print(json.dumps({"selected_teacher_weight": alpha, "dice": results[str(alpha)]["mean_dice"],
                      "candidates": {a: m["mean_dice"] for a, m in results.items()}}), flush=True)


def predict(args):
    config = json.loads(Path(args.config).read_text())
    checkpoint = Path(args.checkpoint) if args.checkpoint else Path(config["student_checkpoint"])
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != config["student_checkpoint_sha256"]:
        raise ValueError("Checkpoint does not match the validation-selected ensemble")
    device = get_device(args.device)
    seed_everything(42, device)
    model, state = load_model(checkpoint, device)
    alpha = config["selected_teacher_weight"]
    teacher = expert(device) if alpha else None
    root, out = Path(args.test_dir), Path(args.out)
    paths = images(root)
    if len(paths) != 718:
        raise ValueError(f"Expected 718 test images, got {len(paths)}")
    if out.exists():
        raise ValueError("Refusing to overwrite an existing submission")
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Id", "EncodedPixel"])
        for i, path in enumerate(paths, 1):
            with Image.open(path) as im:
                im = im.convert("RGB")
            probs = probabilities_at_original_size(model, im, state["size"], device, state.get("flip_tta", False))
            if alpha:
                probs = (1 - alpha) * probs + alpha * expert_probabilities(teacher, im, device, config["teacher_size"])
            for cls, p in zip(CLASS_IDS, probs):
                writer.writerow([image_id(path, root, cls), rle_encode(p > .5)])
            if i % 100 == 0:
                print(f"Prediction: {i}/{len(paths)}", flush=True)
    report = validate_submission(partial, root)
    partial.replace(out)
    report.update(csv_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                  checkpoint_sha256=config["student_checkpoint_sha256"], teacher_weight=alpha)
    save_json(out.with_suffix(".validation.json"), report)
    write_final_report(out.with_suffix(".report.md"), config, report)
    print(json.dumps(report), flush=True)


def write_final_report(path, config, validation_check):
    m, t = config["validation"], config["train_probe"]
    rows = ["# DRAM: итоговый отчёт", "",
            f"Submission: {validation_check['rows']} строк, {validation_check['images']} test-изображений; формат проверен.",
            f"CSV SHA256: `{validation_check['csv_sha256']}`.", "",
            f"Train: {config['training_images']}; validation: {config['validation_images']}; split по художникам и точным дубликатам.",
            f"Validation mean Dice: **{m['mean_dice']:.6f}**; present-pair Dice: **{m['present_pair_dice']:.6f}**.",
            f"All-empty validation baseline: {m['all_empty_baseline']:.6f}.",
            f"Train probe (первые {t['images']} train-изображений по пути): mean Dice {t['mean_dice']:.6f}, present-pair Dice {t['present_pair_dice']}.",
            "Train probe — диагностика на обучающих данных, не независимая оценка.",
            "**Test Dice неизвестен до ответа Kaggle.** Test labels не читались; валидация использует шумные автоматические train labels.", "",
            "## Pipeline", "",
            "U-Net / ResNet34 с ImageNet-энкодером обучена на competition train. Первый этап: обычный CE + Dice;",
            "второй этап: warm start и CE с ограниченными весами обратной корневой частоты классов train.",
            "Параметры, число эпох, история и лучший checkpoint каждого этапа сохранены. Условия остановки заданы в reproduce.py.",
            "Аугментации train: отражение, color jitter, grayscale, изменение масштаба и padding. Void=255 исключён из loss/метрики.",
            f"Выбранная эпоха внутри стадии: {config['student_epoch']}; inference size: {config['student_size']}; flip TTA: {config['student_flip_tta']}.",
            f"Дополнительный эксперт: torchvision DeepLabV3 ResNet50 COCO_WITH_VOC_LABELS_V1; вес **{config['selected_teacher_weight']}**, размер 512.",
            "Это публичная модель сегментации, предобученная на COCO с VOC-классами, включая её segmentation head,",
            "а не только ImageNet-энкодер: [источник весов и описание](https://docs.pytorch.org/vision/0.20/models/generated/torchvision.models.segmentation.deeplabv3_resnet50.html).",
            "Вероятности двух моделей усредняются с указанными весами; итоговые маски получают порогом p > 0.5 после resize в исходный размер.",
            "Размер, отражение, checkpoint и вес эксперта выбраны только на validation. Вклад обученной U-Net всегда не меньше 25%.",
            "Пикселей class 11 (dining table) в train нет; возможные предсказания этого класса опираются на публичного эксперта.",
            "Дополнительные изображения в train не добавлялись; test не использовался для обучения, настройки или ручной разметки.",
            "Пайплайн использует предобученные веса и не претендует на бонус за обучение с нуля.", "",
            "## Метрика по классам", "", "| VOC | Class | Dice | Nonempty images | Nonempty Dice |", "|---|---|---|---|---|"]
    for cls in CLASS_IDS:
        row = m["per_class"][str(cls)]
        rows.append(f"| {cls} | {row['name']} | {row['dice']:.6f} | {row['present_images']} | {row['present_dice']} |")
    rows += ["", "## Воспроизведение и вклад агента", "",
             "Команда полного запуска: `python reproduce.py --data data --out runs/reproduced --device cuda` (или `mps`).",
             "Seed=42, версии зависимостей зафиксированы. На MPS побитовое совпадение не гарантируется; разные устройства/версии также могут различаться.",
             "Codex/Стефания написала и проверила код, выполнила аудит данных, выбрала алгоритм и параметры по validation,",
             "запустила обучение и инференс, подготовила CSV, отчёт и воспроизводящий notebook. Визуальный QA выполнялся только на train.",
             "Пользователь предоставил условия и архив данных. Тестовые метрики не выдумывались; отправка в Kaggle автоматически не выполнялась."]
    rows += ["", "## Фактическое обучение", ""]
    for stage in config.get("training_stages", []):
        rows.append(f"- `{stage['run']}`: {stage['epochs_completed']} полных эпох, лучшая {stage['best_epoch']}; "
                    f"train loss на лучшей эпохе {stage['train_loss_at_best_epoch']:.6f}; "
                    f"validation Dice до выбора параметров инференса {stage['validation_at_training_size']:.6f}; "
                    f"балансировка CE: {stage['class_balance']}.")
    rows.append("Train loss посчитан по всем batch соответствующей эпохи. Loss разных стадий имеет разные веса и напрямую не сравнивается.")
    Path(path).write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select")
    s.add_argument("--data", required=True)
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--split-run", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(func=select)
    s = sub.add_parser("predict")
    s.add_argument("--config", required=True)
    s.add_argument("--checkpoint", help="Override location; SHA256 must still match")
    s.add_argument("--test-dir", required=True)
    s.add_argument("--out", default="submission.csv")
    s.set_defaults(func=predict)
    for s in sub.choices.values():
        s.add_argument("--device", default="auto")
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
