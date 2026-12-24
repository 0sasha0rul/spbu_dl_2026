"""Competition contract, data audit, grouped split and strict CSV validation."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_IDS = (3, 4, 5, 8, 9, 10, 11, 12, 13, 15, 16, 17)
CLASS_NAMES = ("bird", "boat", "bottle", "cat", "chair", "cow", "dining table",
               "dog", "horse", "person", "potted plant", "sheep")
VOC_IDS = (0,) + CLASS_IDS
IGNORE = 255
LUT = np.full(256, IGNORE, dtype=np.int64)
LUT[list(VOC_IDS)] = np.arange(len(VOC_IDS))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def images(root):
    root = Path(root)
    result = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg"))
    if not result:
        raise ValueError(f"No JPEG images in {root}")
    keys = [p.relative_to(root).with_suffix("").as_posix() for p in result]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate image identifiers after removing extension")
    return result


def image_id(path, root, cls):
    return f"{Path(path).relative_to(root).with_suffix('').as_posix()}_{cls}"


def rle_encode(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
        raise ValueError("RLE expects a two-dimensional binary mask")
    pixels = np.pad(mask.astype(np.uint8).ravel(order="F"), (1, 1))
    runs = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs)) if runs.size else "-"


def rle_decode(rle, shape):
    if not isinstance(rle, str) or not rle.strip():
        raise ValueError("Empty/null RLE is forbidden; use '-' instead")
    mask = np.zeros(int(np.prod(shape)), dtype=np.uint8)
    if rle == "-":
        return mask.reshape(shape, order="F")
    tokens = rle.split()
    if len(tokens) % 2 or any(not t.isdecimal() for t in tokens):
        raise ValueError("RLE must contain positive integer start/length pairs")
    previous_end = 0
    for a, b in zip(tokens[::2], tokens[1::2]):
        start, length = int(a), int(b)
        end = start - 1 + length
        if start < 1 or length < 1 or end > mask.size or start <= previous_end:
            raise ValueError("RLE runs are invalid, overlapping, unordered or out of bounds")
        mask[start - 1:end] = 1
        previous_end = end
    return mask.reshape(shape, order="F")


def dice_pairs(predicted, target):
    """12 binary masks vs VOC labels. Background counts in FP; only 255 is ignored."""
    predicted = np.asarray(predicted, dtype=bool)
    if predicted.shape != (len(CLASS_IDS), *target.shape):
        raise ValueError("Expected 12 masks at ground-truth resolution")
    valid = target != IGNORE
    if not valid.any():
        raise ValueError("No valid pixels in target")
    gt = np.asarray([target == cls for cls in CLASS_IDS])
    predicted = predicted & valid[None]
    intersection = (predicted & gt).sum(axis=(1, 2))
    denominator = predicted.sum(axis=(1, 2)) + gt.sum(axis=(1, 2))
    dice = np.divide(2 * intersection, denominator, out=np.ones(12), where=denominator != 0)
    return dice, gt.any(axis=(1, 2)), predicted.any(axis=(1, 2))


def summarize_scores(scores, present, predicted_present):
    scores, present, predicted_present = map(np.asarray, (scores, present, predicted_present))
    result = {
        "mean_dice": float(scores.mean()),
        "present_pair_dice": float(scores[present].mean()) if present.any() else None,
        "all_empty_baseline": float((~present).mean()),
        "absent_pair_false_positive_rate": float(predicted_present[~present].mean()) if (~present).any() else None,
        "images": len(scores), "pairs": int(scores.size), "per_class": {},
    }
    for k, (cls, name) in enumerate(zip(CLASS_IDS, CLASS_NAMES)):
        result["per_class"][str(cls)] = {
            "name": name, "dice": float(scores[:, k].mean()),
            "present_images": int(present[:, k].sum()),
            "present_dice": float(scores[present[:, k], k].mean()) if present[:, k].any() else None,
        }
    return result


def decoded_hash(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def audit_dataset(root, expected_test=718):
    root = Path(root)
    train, test = images(root / "train"), images(root / "test")
    if len(test) != expected_test:
        raise ValueError(f"Expected {expected_test} test images, found {len(test)}")
    records = []
    for path in train:
        rel = path.relative_to(root / "train")
        label = root / "train_labels" / rel.with_suffix(".png")
        if not label.is_file():
            raise ValueError(f"Missing label: {label}; expected mirrored paths and .png labels")
        with Image.open(path) as image, Image.open(label) as mask_image:
            mask = np.asarray(mask_image)
            if mask.ndim != 2 or mask.shape != (image.height, image.width):
                raise ValueError(f"Mask must contain class indices at original resolution: {label}")
            allowed = set(VOC_IDS) | {IGNORE}
            if not set(np.unique(mask)).issubset(allowed):
                raise ValueError(f"Unexpected class values in {label}: {np.unique(mask).tolist()}")
            if not np.any(mask != IGNORE):
                raise ValueError(f"All-void training mask: {label}")
            if len(rel.parts) < 3:
                raise ValueError(f"Expected style/artist/painting.jpg: {rel}")
            records.append({
                "image": rel.as_posix(), "label": label.relative_to(root).as_posix(),
                "artist": rel.parts[-2], "style": "/".join(rel.parts[:-2]),
                "height": image.height, "width": image.width, "sha256": decoded_hash(path),
                "label_sha256": hashlib.sha256(label.read_bytes()).hexdigest(),
                "class_pixels": [int((mask == c).sum()) for c in CLASS_IDS],
                "void_pixels": int((mask == IGNORE).sum()),
            })
    test_records = []
    train_hashes = {r["sha256"] for r in records}
    for path in test:
        digest = decoded_hash(path)
        if digest in train_hashes:
            raise ValueError(f"Train/test exact image overlap: {path}; resolve before training")
        with Image.open(path) as image:
            test_records.append({"image": path.relative_to(root / "test").as_posix(),
                                 "width": image.width, "height": image.height, "sha256": digest})
    return {"train": records, "test": test_records, "classes": list(CLASS_IDS)}


def grouped_split(records, fraction=0.2, seed=42):
    """Keep an artist and exact duplicate artwork in one fold; stratify class presence."""
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between zero and one")
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owners = {}
    for i, r in enumerate(records):
        for key in (("artist", r["artist"]), ("hash", r["sha256"])):
            if key in owners:
                parent[find(i)] = find(owners[key])
            owners[key] = i
    groups = {}
    for i in range(len(records)):
        groups.setdefault(find(i), []).append(i)
    groups = list(groups.values())
    if len(groups) < 2:
        raise ValueError("Need at least two independent artist/duplicate groups")
    presence = np.asarray([r["class_pixels"] for r in records]) > 0
    total = presence.sum(0)
    rng, best = np.random.default_rng(seed), None
    for _ in range(256):
        selected = []
        for g in rng.permutation(len(groups))[:-1]:
            selected.extend(groups[g])
            if len(selected) >= len(records) * fraction:
                break
        val_count = presence[selected].sum(0)
        cost = abs(len(selected) / len(records) - fraction)
        cost += float(np.abs(val_count - total * fraction).sum() / max(total.sum(), 1))
        # A rare class missing in TRAIN is more harmful than missing in validation.
        cost += 2 * int(((total > 0) & (val_count == total)).sum())
        cost += .2 * int(((total >= 2) & (val_count == 0)).sum())
        if best is None or cost < best[0]:
            best = (cost, sorted(selected))
    val_ids = set(best[1])
    return ([r for i, r in enumerate(records) if i not in val_ids],
            [r for i, r in enumerate(records) if i in val_ids])


def validate_submission(csv_path, test_dir, expected_test=718):
    test_dir = Path(test_dir)
    paths = images(test_dir)
    if len(paths) != expected_test:
        raise ValueError(f"Expected {expected_test} test images, found {len(paths)}")
    expected = {}
    for path in paths:
        with Image.open(path) as image:
            for cls in CLASS_IDS:
                expected[image_id(path, test_dir, cls)] = (image.height, image.width)
    seen, nonempty = set(), 0
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        if next(reader, None) != ["Id", "EncodedPixel"]:
            raise ValueError("Header must be exactly Id,EncodedPixel")
        for row in reader:
            if len(row) != 2:
                raise ValueError("Each row must contain exactly two columns")
            key, encoded = row
            if key not in expected or key in seen:
                raise ValueError(f"Unexpected or duplicate Id: {key}")
            mask = rle_decode(encoded, expected[key])
            if rle_encode(mask) != encoded:
                raise ValueError(f"Noncanonical RLE: {key}")
            nonempty += encoded != "-"
            seen.add(key)
    if seen != set(expected):
        raise ValueError(f"Missing {len(set(expected) - seen)} image/class rows")
    return {"images": len(paths), "rows": len(seen), "nonempty_rows": nonempty,
            "empty_rows": len(seen) - nonempty, "valid": True}
