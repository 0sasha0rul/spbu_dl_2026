"""Train, infer and validate a DRAM competition submission. Run with --help."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from PIL import Image
import PIL
import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision

from core import (CLASS_IDS, CLASS_NAMES, audit_dataset, dice_pairs, grouped_split,
                  image_id, images, rle_encode, save_json, summarize_scores, validate_submission)
from network import PaintingDataset, UNet, probabilities_at_original_size, segmentation_loss


def seed_everything(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # MPS lacks some deterministic kernels. This limitation is disclosed in the report.
    torch.use_deterministic_algorithms(True, warn_only=device.type == "mps")


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def get_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but unavailable")
    return torch.device(name)


def environment(device):
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
            "numpy": np.__version__, "pillow": PIL.__version__, "device": str(device),
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
            "deterministic_algorithms": True, "determinism_warn_only": device.type == "mps"}


def training_class_weights(records):
    """Inverse square-root pixel frequency, computed from training masks only."""
    foreground = np.asarray([r["class_pixels"] for r in records], dtype=np.float64).sum(0)
    background = sum(r["height"] * r["width"] - sum(r["class_pixels"]) - r.get("void_pixels", 0)
                     for r in records)
    counts = np.concatenate(([background], foreground))
    reference = max(float(foreground.max()), 1.)
    weights = np.clip(np.sqrt(reference / np.maximum(counts, 1)), .25, 5.)
    weights[counts == 0] = 1.  # Missing class 11 cannot be learnt by reweighting.
    return torch.tensor(weights, dtype=torch.float32)


@torch.inference_mode()
def evaluate(model, root, records, size, device, flip=False):
    model.eval()
    scores, present, predicted_present = [], [], []
    for record in records:
        with Image.open(root / "train" / record["image"]) as source:
            image = source.convert("RGB")
        with Image.open(root / record["label"]) as source:
            target = np.asarray(source)
        probs = probabilities_at_original_size(model, image, size, device, flip)
        d, p, pp = dice_pairs(probs > .5, target)
        scores.append(d)
        present.append(p)
        predicted_present.append(pp)
    return summarize_scores(scores, present, predicted_present)


def load_model(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["classes"] != list(CLASS_IDS):
        raise ValueError("Checkpoint class mapping differs from competition")
    model = UNet(pretrained=False)
    model.load_state_dict(state["state_dict"], strict=True)
    return model.to(device).eval(), state


def train(args):
    root, out = Path(args.data), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output directory must be empty to avoid mixing experiments: {out}")
    if args.size < 64 or args.size % 32 or args.batch_size < 2 or args.epochs < 1:
        raise ValueError("Use size >=64 divisible by 32, batch size >=2, epochs >=1")
    device = get_device(args.device)
    seed_everything(args.seed, device)
    manifest = audit_dataset(root, args.expected_test)
    training, validation = grouped_split(manifest["train"], args.val_fraction, args.seed)
    if len(training) < 2:
        raise ValueError("Need at least two training images after grouped split")
    out.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items() if k != "func"}
    config["data"] = str(root.resolve())
    if args.warm_start:
        config["warm_start_sha256"] = hashlib.sha256(Path(args.warm_start).read_bytes()).hexdigest()
    save_json(out / "config.json", config)
    save_json(out / "environment.json", environment(device))
    save_json(out / "manifest.json", manifest)
    split = {"train": [r["image"] for r in training], "validation": [r["image"] for r in validation]}
    save_json(out / "split.json", split)
    save_json(out / "source_hashes.json", {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")})
    print(f"Device={device}; train={len(training)}, validation={len(validation)}, test={len(manifest['test'])}", flush=True)
    dataset = PaintingDataset(root, training, args.size)
    batch_size = min(args.batch_size, len(dataset))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=args.workers,
                        pin_memory=device.type == "cuda", drop_last=len(dataset) % batch_size == 1,
                        worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(args.seed))
    pretrained = args.init == "imagenet"
    if args.warm_start:
        model, initial = load_model(args.warm_start, device)
        if initial["init"] != args.init:
            raise ValueError("Warm-start initialization must match --init; pretrained weights are not scratch")
    else:
        model = UNet(pretrained=pretrained).to(device)
    class_weights = training_class_weights(training).to(device) if args.class_balance else None
    save_json(out / "class_weights.json", class_weights.cpu().tolist() if class_weights is not None else None)
    encoder, decoder = [], []
    for name, parameter in model.named_parameters():
        (encoder if name.startswith(("stem.", "enc")) else decoder).append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": encoder, "lr": args.lr * (.2 if pretrained else 1)},
        {"params": decoder, "lr": args.lr}], weight_decay=1e-4)
    warmup = min(3, max(1, args.epochs // 10))

    def lr_scale(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(args.epochs - warmup, 1)
        return .05 + .95 * .5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    # Float32 is the reproducible default; AMP must be explicitly enabled on CUDA.
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_epoch = -1., 0
    history = []
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        model.train()
        if pretrained:
            # Small batches: retain ImageNet running stats, train affine BN parameters.
            for module in model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        total_loss, seen = 0., 0
        for step, (batch, target) in enumerate(loader, 1):
            batch, target = batch.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = segmentation_loss(model(batch), target, class_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(batch)
            seen += len(batch)
            if step % 50 == 0:
                print(f"epoch {epoch}/{args.epochs}, step {step}/{len(loader)}, loss {total_loss / seen:.4f}", flush=True)
        metrics = evaluate(model, root, validation, args.size, device)
        entry = {"epoch": epoch, "train_loss": total_loss / seen, "validation": metrics,
                 "seconds": time.monotonic() - started, "lr": optimizer.param_groups[1]["lr"]}
        history.append(entry)
        save_json(out / "history.json", history)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        if metrics["mean_dice"] > best:
            best, best_epoch = metrics["mean_dice"], epoch
            # Store CPU tensors for loading on CPU, CUDA or MPS without downloading weights.
            checkpoint = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                          "classes": list(CLASS_IDS), "size": args.size, "init": args.init,
                          "seed": args.seed, "epoch": epoch, "validation": metrics}
            torch.save(checkpoint, out / "best.pt")
        scheduler.step()
        if (args.stop_after and epoch >= args.stop_after) or (args.patience and epoch - best_epoch >= args.patience):
            print(f"Stopping after {epoch} completed epochs; best epoch {best_epoch}", flush=True)
            break
    del optimizer, model
    model, checkpoint = load_model(out / "best.pt", device)
    plain = checkpoint["validation"]
    flipped = evaluate(model, root, validation, args.size, device, flip=True)
    use_flip = flipped["mean_dice"] > plain["mean_dice"]
    checkpoint["flip_tta"] = use_flip
    checkpoint["validation_with_selected_tta"] = flipped if use_flip else plain
    torch.save(checkpoint, out / "best.pt")
    # Fixed, disclosed sample for train metrics; full train loss is stored each epoch.
    probe = sorted(training, key=lambda r: r["image"])[:128]
    train_metrics = evaluate(model, root, probe, args.size, device, flip=use_flip)
    result = {"best_epoch": best_epoch, "validation": checkpoint["validation_with_selected_tta"],
              "validation_without_tta": plain, "validation_flip_tta": flipped, "flip_tta": use_flip,
              "train_probe_first_n": len(probe), "train_probe": train_metrics,
              "test_dice": None, "test_dice_reason": "Test labels are not available; obtain from Kaggle only.",
              "train_images": len(training), "validation_images": len(validation),
              "test_images": len(manifest["test"]), "init": args.init,
              "epochs_completed": len(history), "class_balance": args.class_balance,
              "warm_start": args.warm_start}
    save_json(out / "metrics.json", result)
    write_report(out, result)
    print(f"Saved {out / 'best.pt'}", flush=True)


def write_report(out, result):
    m = result["validation"]
    lines = ["# DRAM: отчёт о запуске", "",
             f"Инициализация: {result['init']}. U-Net / ResNet34, 13 softmax-каналов (фон + 12 классов).",
             "Обучение: CE с label smoothing 0.05 + Dice по присутствующим foreground-классам; AdamW, cosine LR.",
             f"Балансировка CE по частотам train: {result.get('class_balance', False)}; веса ограничены [0.25, 5].",
             f"Warm start: {result.get('warm_start')}; завершено эпох в этой стадии: {result.get('epochs_completed', 'see history.json')}.",
             "Аугментации только train: отражение, яркость/контраст/насыщенность/тон, grayscale, масштаб и padding.",
             "Внешние изображения, разметка test, ручное исправление test и дообучение на test не использованы.",
             "ImageNet-веса энкодера используются только в режиме imagenet; scratch не загружает весов.",
             f"Train: {result['train_images']}; validation: {result['validation_images']}; test: {result['test_images']}.",
             "Разделение по художникам и точным дубликатам; состав, хеши изображений и масок сохранены.",
             "Validation использует автоматическую разметку train: это proxy, а не оценка на чистой разметке test.",
             f"Лучшая эпоха: {result['best_epoch']}; horizontal flip TTA: {result['flip_tta']} (выбрано на validation).",
             f"Validation mean Dice: {m['mean_dice']:.6f}; all-empty baseline: {m['all_empty_baseline']:.6f}.",
             f"Validation present-pair Dice: {m['present_pair_dice']}.",
             f"Train probe ({result['train_probe_first_n']} первых по пути изображений): mean Dice {result['train_probe']['mean_dice']:.6f}.",
             "Train probe измерен после обучения и не является независимой оценкой качества.",
             "Test Dice: неизвестен до оценки Kaggle; test labels не загружались.", "",
             "| VOC id | Класс | Val Dice | Непустых изображений | Dice непустых |", "|---|---|---|---|---|"]
    for cls in CLASS_IDS:
        row = m["per_class"][str(cls)]
        lines.append(f"| {cls} | {row['name']} | {row['dice']:.6f} | {row['present_images']} | {row['present_dice']} |")
    lines += ["", "Метрика: resize вероятностей до исходного размера, p > 0.5, Dice по каждой паре image/class;",
              "empty/empty = 1. Фон не отдельный scored-класс, но ложные срабатывания на фоне входят в FP.",
              "Void=255 исключается из loss и локальной метрики. Пустые маски CSV записываются как `-`.",
              "", "Воспроизведение: config.json, environment.json, manifest.json, split.json, source_hashes.json, history.json, best.pt.",
              "Seed фиксирован, deterministic algorithms включены. На MPS недетерминированные операции дают предупреждение;",
              "побитовое совпадение между разными версиями библиотек и устройствами не гарантируется.",
              "", "Вклад агента: Codex/Стефания разработала код, loss, split, метрику, RLE-валидатор, тесты и инструкции.",
              "История фактически выполненных проверок приведена в VERIFICATION.md. Запуск обучения фиксируется артефактами этого каталога.",
              "Выбор архитектуры и параметров сделан агентом; пользователь предоставил условия и данные."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def predict(args):
    device = get_device(args.device)
    seed_everything(42, device)
    model, checkpoint = load_model(args.checkpoint, device)
    test_dir, out = Path(args.test_dir), Path(args.out)
    paths = images(test_dir)
    if len(paths) != args.expected_test:
        raise ValueError(f"Expected {args.expected_test} test images, found {len(paths)}")
    if out.exists():
        raise ValueError(f"Refusing to overwrite {out}; choose another output path")
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Id", "EncodedPixel"])
        for i, path in enumerate(paths, 1):
            with Image.open(path) as source:
                image = source.convert("RGB")
            probabilities = probabilities_at_original_size(model, image, checkpoint["size"], device,
                                                           flip=checkpoint.get("flip_tta", False))
            for cls, probability in zip(CLASS_IDS, probabilities):
                writer.writerow([image_id(path, test_dir, cls), rle_encode(probability > .5)])
            if i % 50 == 0:
                print(f"Predicted {i}/{len(paths)}", flush=True)
    check = validate_submission(temporary, test_dir, args.expected_test)
    temporary.replace(out)
    check["csv_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    check["checkpoint_sha256"] = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    save_json(out.with_suffix(".validation.json"), check)
    print(json.dumps(check), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--data", required=True, help="Folder containing train/, train_labels/, test/")
    p.add_argument("--out", required=True)
    p.add_argument("--init", choices=("imagenet", "scratch"), default="imagenet")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--size", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-fraction", type=float, default=.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--class-balance", action="store_true")
    p.add_argument("--warm-start", help="Checkpoint for fine-tuning with a fresh optimizer")
    p.add_argument("--stop-after", type=int, default=0, help="Stop early without changing the planned LR schedule")
    p.add_argument("--patience", type=int, default=0, help="Stop after this many epochs without a better validation Dice")
    p.set_defaults(func=train)
    p = sub.add_parser("predict")
    p.add_argument("--test-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="submission.csv")
    p.set_defaults(func=predict)
    p = sub.add_parser("validate")
    p.add_argument("--test-dir", required=True)
    p.add_argument("--submission", required=True)
    p.set_defaults(func=lambda a: print(json.dumps(validate_submission(a.submission, a.test_dir, a.expected_test))))
    p = sub.add_parser("audit")
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="audit.json")
    p.set_defaults(func=lambda a: save_json(a.out, audit_dataset(a.data, a.expected_test)))
    for p in sub.choices.values():
        p.add_argument("--expected-test", type=int, default=718, help="Override only for synthetic tests")
        if p.prog.endswith(("train", "predict")):
            p.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
