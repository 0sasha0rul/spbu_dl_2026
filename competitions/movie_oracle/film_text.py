"""One semantic representation of the plot, year and text visible on the poster."""
import csv
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

from common import CACHE, ROOT, read_data
from models import ADDITIONAL


def prompts(rows, captions):
    instruction = ("Instruct: Identify the main and supporting film genres from the original movie "
                   "title, release year and Russian plot synopsis. Focus on the story, setting, "
                   "tone and genre conventions.\nQuery: ")
    result = []
    for row, cap in zip(rows, captions):
        if row["Id"] != cap["Id"]:
            raise ValueError("Poster text order does not match the movie table")
        title = cap["OCR"].strip()[:170].replace(" | ", " ")
        text = " ".join(row["Description"].split())
        result.append(f"{instruction}{title} ({row['Year']}). {text}")
    return result


@torch.inference_mode()
def encode():
    rows, _, _, _, _ = read_data()
    with (CACHE / "poster_text.csv").open(encoding="utf-8", newline="") as src:
        captions = list(csv.DictReader(src))
    assert len(rows) == len(captions)
    folder = ROOT / "inputs" / "qwen"
    path = CACHE / "qwen_ocr.npz"
    if path.exists():
        raise FileExistsError(path)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    tokens = tokenizer(prompts(rows, captions), max_length=512, truncation=True, padding=False)["input_ids"]
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if dev == "cpu" else torch.float16
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                      torch_dtype=dtype, attn_implementation="sdpa").eval().to(dev)
    print("Qwen", dev, dtype, "token percentiles", np.percentile(list(map(len, tokens)), [10, 50, 90, 100]), flush=True)
    # Right padding of a causal model cannot affect the last real token.
    order = np.argsort(list(map(len, tokens)), kind="stable")
    start = time.monotonic()
    out = []
    for i in range(0, len(rows), 16):
        batch = [tokens[j] for j in order[i:i+16]]
        width = ((len(batch[-1]) + 31) // 32) * 32
        ids = np.full((len(batch), width), tokenizer.pad_token_id, dtype=np.int64)
        for j, t in enumerate(batch):
            ids[j, :len(t)] = t
        hidden = model(input_ids=torch.as_tensor(ids, device=dev), use_cache=False).last_hidden_state
        ix = torch.tensor([len(t) - 1 for t in batch], device=dev)
        x = normalize(hidden[torch.arange(len(batch), device=dev), ix].float())
        arr = x.cpu().numpy()
        if not np.isfinite(arr).all():
            raise ValueError(f"Nonfinite input batch {i}")
        out.append(arr)
        if i % 640 == 0 or i + 16 >= len(rows):
            print("Qwen", i + len(batch), "of", len(rows), round(time.monotonic() - start, 1), "sec", flush=True)
    x = np.concatenate(out)[np.argsort(order)]
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-4)
    np.savez(path, x=x, ids=np.asarray([r["Id"] for r in rows]), encoder=ADDITIONAL["qwen"][1])


if __name__ == "__main__":
    torch.set_num_threads(4)
    encode()
