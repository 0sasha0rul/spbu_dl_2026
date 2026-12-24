"""Choose checkpoint, resolution and flip TTA using only the held-out training fold."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from core import save_json
from run import evaluate, get_device, load_model, seed_everything, write_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sizes", nargs="+", type=int, default=[320, 384])
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    root, out = Path(args.data), Path(args.out)
    if any(size < 64 or size % 32 for size in args.sizes):
        raise ValueError("Sizes must be >=64 and divisible by 32")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Selection output directory must be empty")
    out.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    seed_everything(42, device)
    split = json.loads((Path(args.runs[0]) / "split.json").read_text())
    manifest = json.loads((Path(args.runs[0]) / "manifest.json").read_text())
    validation_ids = set(split["validation"])
    validation = [r for r in manifest["train"] if r["image"] in validation_ids]
    training_ids = set(split["train"])
    training = [r for r in manifest["train"] if r["image"] in training_ids]
    best, candidates = None, []
    for directory in map(Path, args.runs):
        if json.loads((directory / "split.json").read_text()) != split:
            raise ValueError("Candidate checkpoints must use the same training/validation split")
        model, checkpoint = load_model(directory / "best.pt", device)
        completed_metrics_path = directory / "metrics.json"
        completed_metrics = json.loads(completed_metrics_path.read_text()) if completed_metrics_path.exists() else {}
        for size in args.sizes:
            for flip in (False, True):
                cached = None
                if size == checkpoint["size"]:
                    if not flip:
                        cached = checkpoint["validation"]
                    elif completed_metrics.get("best_epoch") == checkpoint["epoch"]:
                        cached = completed_metrics.get("validation_flip_tta")
                metrics = cached if cached is not None else evaluate(model, root, validation, size, device, flip=flip)
                row = {"run": str(directory), "size": size, "flip_tta": flip, "validation": metrics,
                       "reused_saved_validation": cached is not None}
                candidates.append(row)
                save_json(out / "selection.json", candidates)
                print(json.dumps({"run": str(directory), "size": size, "flip": flip,
                                  "dice": metrics["mean_dice"], "present_dice": metrics["present_pair_dice"]}), flush=True)
                if best is None or metrics["mean_dice"] > best["validation"]["mean_dice"]:
                    best = row
                    selected = dict(checkpoint)
                    selected.update(size=size, flip_tta=flip,
                                    validation_with_selected_tta=metrics,
                                    selection_source_sha256=hashlib.sha256((directory / "best.pt").read_bytes()).hexdigest())
                    torch.save(selected, out / "selected.pt")
        del model, checkpoint
        if device.type == "mps":
            torch.mps.empty_cache()
    model, checkpoint = load_model(out / "selected.pt", device)
    probe = sorted(training, key=lambda r: r["image"])[:128]
    train_metrics = evaluate(model, root, probe, best["size"], device, flip=best["flip_tta"])
    config = json.loads((Path(best["run"]) / "config.json").read_text())
    history = json.loads((Path(best["run"]) / "history.json").read_text())
    result = {"best_epoch": checkpoint["epoch"], "validation": best["validation"],
              "flip_tta": best["flip_tta"], "inference_size": best["size"],
              "train_probe_first_n": len(probe), "train_probe": train_metrics,
              "train_images": len(training), "validation_images": len(validation),
              "test_images": len(manifest["test"]), "init": checkpoint["init"],
              "epochs_completed": len(history), "class_balance": config.get("class_balance", False),
              "warm_start": config.get("warm_start"), "selected_run": best["run"],
              "test_dice": None, "test_dice_reason": "Unknown until Kaggle scoring; no test labels used."}
    save_json(out / "metrics.json", result)
    write_report(out, result)
    with (out / "report.md").open("a", encoding="utf-8") as handle:
        handle.write(f"\nВыбран запуск `{best['run']}`, inference size {best['size']}, flip TTA {best['flip_tta']}.\n")
        handle.write("Выбор по validation; варианты и все scores сохранены в selection.json.\n")
        handle.write("Важное ограничение: во всём train отсутствуют пиксели class 11 (dining table).\n")
        handle.write("Их отсутствие на validation не подтверждает качество распознавания столов на test.\n")
    print("Selected:", best["run"], best["size"], best["flip_tta"], flush=True)


if __name__ == "__main__":
    main()
