"""Encode descriptions and posters locally. Store only fixed, label-free features."""
import io
import json
import sys
import time
import zipfile

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

from common import ARCHIVE, CACHE, ROOT, read_data
from models import MODELS

# Ordered translations of the 22 genres in train.csv.
GENRES = [
    "biographical drama", "action", "western", "war", "mystery detective", "documentary",
    "drama", "historical", "comedy", "crime", "romance", "music", "animated", "musical", "adventure",
    "family", "sports", "thriller", "horror", "science fiction", "film noir", "fantasy",
]
TEMPLATES = [
    "a movie poster for a {} film.", "a classic {} movie.", "a {} film poster.",
    "a scene from a {} movie.", "an old {} movie on DVD.",
]


def batch_text(key, model, tok, rows, device):
    prefix = "query: " if key == "e5" else "clustering: "
    texts = [prefix + " ".join(r["Description"].split()) for r in rows]
    tokens = tok(texts, padding=False, truncation=True, max_length=512, return_token_type_ids=False)["input_ids"]
    indices = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    vectors = []
    step = 0
    start = time.monotonic()
    while step < len(indices):
        batch_ids = indices[step:step + 32]
        length = len(tokens[batch_ids[-1]])
        if length > 256:
            batch_ids = batch_ids[:12]
        # Bucketing limits the number of MPS graph shapes.
        length = (len(tokens[batch_ids[-1]]) + 31) // 32 * 32
        ids = np.full((len(batch_ids), length), tok.pad_token_id, dtype=np.int64)
        mask = np.zeros_like(ids)
        for k, i in enumerate(batch_ids):
            ids[k, :len(tokens[i])] = tokens[i]
            mask[k, :len(tokens[i])] = 1
        mask = torch.tensor(mask, device=device)
        hidden = model(input_ids=torch.tensor(ids, device=device), attention_mask=mask).last_hidden_state.float()
        if key == "e5":
            v = (hidden * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        else:
            v = hidden[:, 0]
        vectors.append(normalize(v).cpu().numpy())
        step += len(batch_ids)
        if step % 1024 == 0 or step == len(indices):
            print(key, step, "/", len(rows), round(time.monotonic() - start, 1), "sec", flush=True)
    return {"x": np.concatenate(vectors)[np.argsort(indices)]}


def batch_posters(key, model, tok, posters, device, dtype):
    config = json.loads((ROOT / "inputs" / key / "preprocessor_config.json").read_text())
    size = int(model.config.vision_config.image_size)
    # Retain credits and layout near the top and bottom of the vertical artwork.
    mean = torch.tensor(config["image_mean"], device=device)
    std = torch.tensor(config["image_std"], device=device)
    prompts = [t.format(g) for g in GENRES for t in TEMPLATES]
    inputs = tok(prompts, max_length=64, padding="max_length", truncation=True, return_tensors="pt")
    kwargs = {"input_ids": inputs.input_ids.to(device)}
    if key == "clip":
        kwargs["attention_mask"] = inputs.attention_mask.to(device)
    text = normalize(model.get_text_features(**kwargs).float())
    text = normalize(text.view(len(GENRES), len(TEMPLATES), -1).mean(1))
    vectors, sims = [], []
    start = time.monotonic()
    with zipfile.ZipFile(ARCHIVE) as z:
        for i in range(0, len(posters), 24):
            batch = []
            for name in posters[i:i+24]:
                with Image.open(io.BytesIO(z.read(name))) as im:
                    batch.append(np.asarray(im.convert("RGB").resize((size, size), config["resample"])))
            pixels = torch.from_numpy(np.stack(batch)).to(device).float()
            pixels = ((pixels / 255 - mean) / std).permute(0, 3, 1, 2).contiguous().to(dtype)
            v = normalize(model.get_image_features(pixel_values=pixels).float())
            vectors.append(v.cpu().numpy())
            sims.append((v @ text.T).cpu().numpy())
            if i % 960 == 0 or i + 24 >= len(posters):
                print(key, min(i + 24, len(posters)), "/", len(posters), round(time.monotonic()-start,1), "sec", flush=True)
    return {"x": np.concatenate(vectors), "prompts": np.concatenate(sims)}


@torch.inference_mode()
def encode(key):
    rows, labels, _, _, posters = read_data()
    assert len(labels) == len(GENRES) and labels.tolist() == (
        "биография боевик вестерн военный детектив документальный драма история комедия криминал "
        "мелодрама музыка мультфильм мюзикл приключения семейный спорт триллер ужасы фантастика фильм-нуар фэнтези"
    ).split()
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if dev == "cpu" or key in ("e5", "ros") else torch.float16
    folder = ROOT / "inputs" / key
    CACHE.mkdir(exist_ok=True)
    path = CACHE / (key + ".npz")
    if path.exists():
        raise FileExistsError(path)
    print("Starting", key, dev, dtype, flush=True)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                      torch_dtype=dtype, attn_implementation="eager").to(dev).eval()
    if key in ("clip", "siglip"):
        features = batch_posters(key, model, tok, posters, dev, dtype)
    else:
        features = batch_text(key, model, tok, rows, dev)
    for name, x in features.items():
        assert len(x) == len(rows) and np.isfinite(x).all() and (x.std(0) > 0).any(), name
    np.testing.assert_allclose(np.linalg.norm(features["x"], axis=1), 1., atol=1e-4)
    np.savez(path, **features, ids=np.array([r["Id"] for r in rows]), encoder=MODELS[key][1])
    print("Saved", key, features["x"].shape, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for name in sys.argv[1:] or MODELS:
        encode(name)
