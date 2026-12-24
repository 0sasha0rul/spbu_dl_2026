"""Download pinned public encoder files only. No dataset content leaves the machine."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sys
import time

import requests

MODELS = {
    "clip": ("openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41"),
    "e5": ("intfloat/multilingual-e5-large", "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3"),
    "siglip": ("google/siglip2-large-patch16-256", "787800c8990e6f058423089178e718139608408c"),
    "ros": ("ai-forever/ru-en-RoSBERTa", "89fb1651989adbb1cfcfdedafd7d102951ad0555"),
}
ADDITIONAL = {
    "qwen": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    "critic": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
}
ROOT = Path(__file__).resolve().parent


def fetch(key):
    repo, rev = (MODELS | ADDITIONAL)[key]
    folder = ROOT / "inputs" / key
    folder.mkdir(parents=True, exist_ok=True)
    temporary = ROOT / "inputs" / "derived" / "movie-oracle"
    temporary.mkdir(parents=True, exist_ok=True)
    names = ["config.json", "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json"]
    if key in ("clip", "siglip"):
        names.append("preprocessor_config.json")
    if key in ("qwen","critic"):
        names.remove("special_tokens_map.json")
    if key in ("clip", "ros", "qwen", "critic"):
        names.extend(["vocab.json", "merges.txt"])
    if key == "critic":
        names.extend(["generation_config.json", "model.safetensors.index.json",
                      "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
    else:
        names.append("model.safetensors")
    for name in names:
        dest = folder / name
        if dest.exists():
            continue
        partial = temporary / (key + "-" + name + ".part")
        for retry in range(3):
            try:
                url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
                with requests.get(url, stream=True, timeout=(20, 100)) as response:
                    if response.status_code != 200:
                        raise ValueError(f"HTTP {response.status_code}")
                    etags = [r.headers.get("X-Linked-Etag", "").strip('"') for r in response.history]
                    digest = hashlib.sha256()
                    with partial.open("wb") as file:
                        for chunk in response.iter_content(2**20):
                            file.write(chunk)
                            digest.update(chunk)
                    if partial.stat().st_size != int(response.headers.get("Content-Length", partial.stat().st_size)):
                        raise ValueError("Content length mismatch")
                    if any(len(tag) == 64 and tag != digest.hexdigest() for tag in etags):
                        raise ValueError("Checksum mismatch")
                    if name.endswith(".safetensors"):
                        from safetensors import safe_open
                        with safe_open(str(partial), framework="np") as weights:
                            assert weights.keys()
                        print(key, name, partial.stat().st_size, digest.hexdigest(), flush=True)
                    partial.replace(dest)
                break
            except Exception as exc:
                print(key, name, type(exc).__name__, str(exc) if isinstance(exc, ValueError) else "", flush=True)
                if retry == 2:
                    raise RuntimeError(f"Could not download {key}/{name}") from None
                time.sleep(2 + retry)
    print(key, "ready", flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, sys.argv[1:] or MODELS))
