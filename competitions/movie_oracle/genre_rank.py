"""Second Movie Oracle experiment. Keep the previous run fixed, tune on dev only."""
import argparse
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from common import CACHE, ROOT, SEED, ap3, rank, read_data
from models import ADDITIONAL
from train import arrays, normalized_blocks, subsets

BASE = ROOT / "runs" / "multimodal"
WORK = ROOT / "inputs" / "derived" / "movie-genre"
KEYS = ["e5", "ros", "clip", "siglip"]
WORDS = (
    "биограф боевик вестерн военн войн фронт нацист армия сражен моряк солдат "
    "детектив документал хроник интервью драм историческ комеди смешн юмор забавн "
    "криминал бандит полиц расследова преступ мафи тюрьм мошенни ограблен "
    "мелодрам любов влюбл свадьб женит замуж романтич "
    "музык концерт певиц певец рок-груп композитор музыкант танц мюзикл мультф анимаци "
    "приключен сокровищ путешеств сказк волшебн маги чудовищ дракон призрак вампир "
    "спорт тренер футбол бейсбол матч бокс чемпион соревнован "
    "триллер ужас маньяк убийц убийств страшн кровав зомби монстр косм инопланет планет "
    "будущ робот фантастик нуар фэнтез сериал сезон эпизод экранизаци основан реальн"
).split()


def metadata(rows):
    x = []
    for r in rows:
        t = r["Description"].lower().replace("ё", "е")
        x.append([int(w in t) for w in WORDS] + [int(bool(re.search(p, t))) for p in
                  (r"\b1[89]\d\d\b", r"\b\d{2}-[ех]", r"\b[ivx]+ век", r"[a-z]{3,}", r"!|\?", r"«", r"\.\.\.")])
    return np.array(x, dtype=np.float32)


def features(rows, extra):
    blocks = arrays(rows, KEYS)
    blocks["words"] = metadata(rows)
    if extra:
        with np.load(CACHE / "qwen_ocr.npz") as f:
            assert f["ids"].tolist() == [r["Id"] for r in rows]
            assert str(f["encoder"]) == ADDITIONAL["qwen"][1]
            blocks["qwen"] = f["x"]
    return blocks


def members(names, extra):
    # Every member includes a visual and a language encoder.
    pairs = [("ros", "clip"), ("ros", "siglip"), ("e5", "clip"), ("e5", "siglip")]
    if extra:
        pairs = [("qwen", "clip"), ("qwen", "siglip"), ("qwen", "ros", "clip"),
                 ("qwen", "ros", "siglip")]
    return pairs + [tuple(k for k in ("ros", "e5", "clip", "siglip", "qwen") if k in names)]


def design(xs, pair, word_scale):
    parts = []
    for key in pair:
        weight = 1.15 if key in ("ros", "qwen") else 1.
        parts.append(24 * weight * xs[key])
        if key in ("clip", "siglip"):
            parts.append(5. * xs[key + "_prompts"])
    parts.append(5.0 * xs["year"])
    if word_scale:
        parts.append(word_scale * xs["words"])
    return np.concatenate(parts, axis=1)


def train_members(blocks, train, test, y, extra, seeds=4):
    n = len(train)
    xs = normalized_blocks(blocks, np.r_[train, test], n)
    targets = torch.tensor(y[train])
    stacked = []
    for pi, pair in enumerate(members(xs.keys(), extra)):
        outputs = []
        for seed in range(seeds):
            torch.manual_seed(SEED + 1009 * (pi + 1) + 71 * seed)
            features_np = design(xs, pair, [0., 4., 3., 0.][seed % 4])
            x = torch.from_numpy(features_np)
            width = (384, 512)[seed % 2]
            net = nn.Sequential(nn.Dropout(.40), nn.Linear(x.shape[1], width), nn.LayerNorm(width),
                                nn.GELU(), nn.Dropout(.43), nn.Linear(width, targets.shape[1]))
            optimizer = torch.optim.AdamW(net.parameters(), lr=.0023, weight_decay=.05)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 18, eta_min=.0002)
            estimates = []
            for epoch in range(18):
                net.train()
                for batch in torch.randperm(n).split(128):
                    t = targets[batch]
                    count = t.sum(1)
                    logits = net(x[batch])
                    ce = F.binary_cross_entropy_with_logits(logits, t, reduction="none").sum(1)
                    if seed % 4 in (0, 1):
                        # Compare each true label with every irrelevant label,
                        # giving extra weight to high scoring false positives.
                        competitors = logits.masked_fill(t.bool(), -torch.inf).logsumexp(1)
                        ordering = (F.softplus(competitors[:, None] - logits) * t).sum(1)
                        loss = .65 * ce + .35 * ordering
                    else:
                        loss = ce
                    if seed % 4 in (1, 3):
                        loss = loss * (2.5 / count.clamp(max=3))
                    optimizer.zero_grad(set_to_none=True)
                    loss.mean().backward()
                    optimizer.step()
                scheduler.step()
                if epoch in (8, 12, 17):
                    net.eval()
                    with torch.inference_mode():
                        estimates.append(net(x[n:]).numpy())
            outputs.append(np.mean(estimates, axis=0))
        stacked.append(np.stack(outputs))
        print("Fitted", "+".join(pair), "on", n, "films", flush=True)
    return np.stack(stacked)


def base_scores(stage, ids):
    with np.load(BASE / (stage + ".npz")) as f:
        assert np.array_equal(f["ids"], ids)
        return f["mean_nets"]


def run_part(stage, new_text, out):
    torch.set_num_threads(4)
    rows, labels, y, groups, _ = read_data()
    train, test = subsets(rows, y, groups)[stage]
    ids = np.asarray([rows[i]["Id"] for i in test])
    blocks = features(rows, new_text)
    path = out / (stage + ("_context" if new_text else "_ranking") + ".npz")
    if path.exists():
        raise FileExistsError(path)
    values = train_members(blocks, train, test, y, new_text)
    assert np.isfinite(values).all()
    np.savez(path, ids=ids, logits=values, train_ids=np.asarray([rows[i]["Id"] for i in train]))
    if stage == "tune":
        estimates = aggregate(values)
        print("Dev", {k: round(float(ap3(y[test], rank(v)).mean()), 6) for k,v in estimates.items()}, flush=True)


def aggregate(values):
    from scipy.special import expit
    return {"average": expit(values).mean((0,1)),
            "logit": expit(values.mean((0,1))),
            "ranking": expit(values[:, :2]).mean((0,1)),
            "plain": expit(values[:, 2:]).mean((0,1)),
            "keywords": expit(values[:, 1:3]).mean((0,1)),
            "no_keywords": expit(values[:, (0,3)]).mean((0,1))}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("tune", "holdout", "all"), required=True)
    p.add_argument("--context", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "genre_rank")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(4):
        run_part(args.stage, args.context, args.out)
