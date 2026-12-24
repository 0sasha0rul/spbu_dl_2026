"""Train genre rankers on frozen image/text features, select on dev, evaluate once and refit."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import solve
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from baseline import lexical_kernel
from common import ARCHIVE, CACHE, ROOT, SEED, ap3, check_csv, rank, read_data, split
from models import MODELS

# Each stage lists its evaluation rows after its training rows.
def subsets(rows, y, groups):
    a, b, hold = split(groups)
    return {"tune": (a, b), "holdout": (np.sort(np.r_[a,b]), hold),
            "all": (np.arange(len(y)), np.arange(len(y), len(rows)))}


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def lexical(rows, train, test):
    ids = np.r_[train, test]
    digest = hashlib.sha256(ids.tobytes() + len(train).to_bytes(4, "big") +
                            "".join(rows[i]["Description"] for i in ids).encode()).hexdigest()[:16]
    path = ROOT / "inputs" / "derived" / "movie-oracle" / ("tfidf-" + digest + ".npy")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        k = lexical_kernel(rows, train, ids)
        np.save(path, k)
    return np.load(path, mmap_mode="r")


def arrays(rows, keys):
    result = {}
    for key in keys:
        with np.load(CACHE / (key + ".npz")) as f:
            assert f["ids"].tolist() == [r["Id"] for r in rows] and str(f["encoder"]) == MODELS[key][1]
            result[key] = f["x"]
            if "prompts" in f:
                result[key + "_prompts"] = f["prompts"]
    year = np.array([int(r["Year"]) for r in rows], dtype=np.float32)[:, None]
    result["year"] = np.exp(-.5 * ((year - np.arange(1910, 2011, 4, dtype=np.float32)) / 6) ** 2)
    return result


def normalized_blocks(blocks, indices, n):
    # Fit all centering and standardization on this stage's training rows.
    scaled = {}
    for name, a in blocks.items():
        x = a[indices]
        if name.endswith("_prompts"):
            x = x - x.mean(1, keepdims=True)
        x = x - x[:n].mean(0)
        if name.endswith("_prompts"):
            x = np.clip(x / np.maximum(x[:n].std(0), 1e-5), -5, 5)
        scaled[name] = normalize(x).astype(np.float32)
    return scaled


def kernels(xs, n):
    def group(names):
        k = None
        for key in names:
            a = xs[key]
            if k is None:
                k = a @ a[:n].T
            else:
                k += a @ a[:n].T
        return k / len(names)
    text = [k for k in ("e5", "ros") if k in xs]
    vision = [k for k in ("clip", "siglip") if k in xs]
    out = {"text":group(text), "poster":group(vision), "year":group(["year"]),
           "prompts":group([k + "_prompts" for k in vision])}
    return out


def kernel_predict(k, n, y, alpha):
    # Solve once for all 22 labels. The constant kernel acts as an intercept.
    k = np.array(k, dtype=np.float32, order="C", copy=True)
    k += .4
    k[:n].flat[::n+1] += alpha
    return k[n:] @ solve(k[:n], y, assume_a="pos", check_finite=False)


def net_predict(xs, y, seeds, device="cpu"):
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(4)
    n = len(y)
    # Equal input scale per modality, with smaller year and zero-shot blocks.
    chunks = [v * (3.5 if k=="year" else 4.5 if k.endswith("_prompts") else 24.)
              for k, v in xs.items()]
    x = torch.tensor(np.concatenate(chunks, axis=1), device=device)
    target = torch.tensor(y, device=device)
    outputs = []
    for seed in range(seeds):
        torch.manual_seed(SEED + seed)
        model = nn.Sequential(nn.Dropout(.35), nn.Linear(x.shape[1], 384),
                              nn.LayerNorm(384), nn.GELU(), nn.Dropout(.4), nn.Linear(384, y.shape[1])).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.0025, weight_decay=.04)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=19, eta_min=.00025)
        # One half uses AP@3-normalized film weights, one half unweighted BCE.
        for epoch in range(19):
            model.train()
            for ids in torch.randperm(n, device=device).split(128):
                labels = target[ids]
                logits = model(x[ids])
                loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none").mean(1)
                if seed % 2:
                    loss = loss * (2.5 / labels.sum(1).clamp(max=3))
                opt.zero_grad(set_to_none=True)
                loss.mean().backward()
                opt.step()
            scheduler.step()
            if epoch in (8, 13, 18):
                model.eval()
                with torch.no_grad():
                    outputs.append(model(x[n:]).sigmoid().cpu().numpy())
    return np.mean(outputs, axis=0)


def expected_ap_rank(scores, joint, marginal):
    """Choose the top three using predicted AP gain for observed pairs of genres."""
    # E[AP@3] is a sum of marginal relevance and pairwise co-relevance terms.
    # Predict both normalized by min(true_count, 3), then check all ordered
    # permutations of three among the eight leading genres.
    import itertools
    index = np.argsort(-scores, axis=1, kind="stable")[:, :8]
    permutations = np.asarray(list(itertools.permutations(range(8), 3)))
    i, j, k = (index[:, positions] for positions in permutations.T)
    rows = np.arange(len(scores))[:, None]
    gain = (marginal[rows, i] + (marginal[rows, j] + joint[rows, i, j]) / 2 +
            (marginal[rows, k] + joint[rows, i, k] + joint[rows, j, k]) / 3)
    best = permutations[gain.argmax(1)]
    top = np.take_along_axis(index, best, axis=1)
    # The export also requires an ordered fourth and fifth choice.
    remaining = scores.copy()
    np.put_along_axis(remaining, top, -np.inf, axis=1)
    order = np.column_stack((top, np.argsort(-remaining, axis=1, kind="stable")[:, :2]))
    values = np.zeros_like(scores)
    np.put_along_axis(values, order, np.arange(5, 0, -1)[None, :], axis=1)
    return values


def candidates(rows, blocks, y, train, test, seeds=6):
    n = len(train)
    target = y[train]
    xs = normalized_blocks(blocks, np.r_[train,test], n)
    ks = kernels(xs, n)
    lexical_k = lexical(rows, train, test)
    base = .45 * ks["text"] + .55 * ks["poster"]
    combined = base + .07 * ks["year"] + .055 * ks["prompts"] + .20 * lexical_k
    candidates = {}
    candidates["popular"] = np.tile(target.mean(0), (len(test), 1))
    candidates["tfidf"] = kernel_predict(lexical_k, n, target, .35)
    candidates["text"] = kernel_predict(ks["text"], n, target, .6)
    candidates["poster"] = kernel_predict(ks["poster"], n, target, .6)
    candidates["text_poster"] = kernel_predict(base, n, target, .48)
    m = target.shape[1]
    weights = 1. / np.minimum(3, target.sum(1, keepdims=True))
    pair_targets = (target * weights)[:, :, None] * target[:, None, :]
    u, v = np.triu_indices(m)
    regress = kernel_predict(combined, n, np.column_stack((target, pair_targets[:, u, v])), .55)
    candidates["joint"] = regress[:, :m]
    candidates["without_year"] = kernel_predict(combined - .07 * ks["year"], n, target, .55)
    pair = np.zeros((len(test), m, m), dtype=np.float32)
    pair[:, u, v] = pair[:, v, u] = regress[:, m:]
    marginal = pair.diagonal(axis1=1, axis2=2)
    candidates["weighted"] = candidates["joint"] + 1.5 * marginal
    candidates["expected_ap"] = expected_ap_rank(candidates["weighted"], pair, marginal)
    candidates["quadratic"] = kernel_predict(combined + .25 * base**2, n, target, .25)
    del ks, base, combined
    print("Neural training on", n, "films", flush=True)
    candidates["net"] = net_predict(xs, target, seeds)
    for pct in (25, 50, 75):
        candidates[f"blend{pct}"] = candidates["net"] * (pct / 100) + (
            candidates["joint"] + candidates["quadratic"]) * (.5 * (1 - pct / 100))
    candidates["blend_weighted"] = .6 * candidates["net"] + .4 * candidates["weighted"] / 1.65
    return candidates


def evaluate(predictions, truth):
    return {name: float(ap3(truth, rank(p)).mean()) for name, p in predictions.items()}


def write_csv(path, ids, labels, ranked):
    with path.open("x", encoding="utf-8", newline="") as out:
        wr = csv.writer(out, lineterminator="\n")
        wr.writerow(["Id", "Predicted"])
        for movie, order in zip(ids, ranked):
            wr.writerow([movie, " ".join(labels[order])])
    return check_csv(path, ids, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/multimodal")
    parser.add_argument("--encoders", nargs="+", default=["e5", "ros", "clip", "siglip"])
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--cache-tfidf", action="store_true")
    parser.add_argument("--tune-only", action="store_true")
    args = parser.parse_args()
    rows, labels, y, groups, _ = read_data()
    stages = subsets(rows, y, groups)
    if args.cache_tfidf:
        for stage, (train, test) in stages.items():
            k = lexical(rows, train, test)
            print(stage, k.shape, flush=True)
        return
    blocks = arrays(rows, args.encoders)
    out = Path(args.out)
    out.mkdir(exist_ok=False, parents=True)
    details = {"config": vars(args), "zip_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
               "genres": labels.tolist(), "seed": SEED, "encoders": {k:MODELS[k] for k in args.encoders}}
    a,b,c = split(groups)
    save_json(out/"split.json", {p:[rows[i]["Id"] for i in ids] for p,ids in zip(["train", "tune", "holdout"], [a,b,c])})
    # Each candidate uses exactly the same development rows. The holdout
    # and final refits use the previously selected encoder set and rule.
    groups_to_try = [args.encoders]
    if len(args.encoders) > 2:
        groups_to_try.extend([[t, v] for t in ("e5", "ros") for v in ("clip", "siglip")
                              if t in args.encoders and v in args.encoders])
    details["comparisons"] = {}
    chosen = args.encoders

    def restrict(keys):
        return {k: v for k, v in blocks.items() if k == "year" or k.removesuffix("_prompts") in keys}

    for stage, (train, test) in stages.items():
        start = time.monotonic()
        ids = np.array([rows[i]["Id"] for i in test])
        if stage == "tune":
            best = -1.
            nets = []
            for keys in groups_to_try:
                trial = candidates(rows, restrict(keys), y, train, test, args.seeds)
                scores = evaluate(trial, y[test])
                nets.append(trial["net"])
                details["comparisons"]["+".join(keys)] = scores
                print("Development", keys, scores, flush=True)
                name = max(scores, key=scores.get)
                if scores[name] > best:
                    best, chosen, selected, pred = scores[name], keys, name, trial
            if len(nets) > 1:
                pred["mean_nets"] = np.mean(nets, axis=0)
                if ap3(y[test], rank(pred["mean_nets"])).mean() > best:
                    selected = "mean_nets"
            details["tune"] = evaluate(pred, y[test])
            details["selected_encoders"] = args.encoders if selected == "mean_nets" else chosen
            details["selected"] = selected
            details["comparison_encoders"] = chosen
            print("Selected", selected, details["selected_encoders"], details["tune"][selected], flush=True)
        else:
            pred = candidates(rows, restrict(chosen), y, train, test, args.seeds)
            if selected == "mean_nets":
                nets = []
                for keys in groups_to_try:
                    if keys == chosen:
                        nets.append(pred["net"])
                    else:
                        xs = normalized_blocks(restrict(keys), np.r_[train, test], len(train))
                        nets.append(net_predict(xs, y[train], args.seeds))
                pred["mean_nets"] = np.mean(nets, axis=0)
        assert all(p.shape == (len(test), len(labels)) and np.isfinite(p).all() for p in pred.values())
        if stage == "holdout":
            details["holdout"] = evaluate(pred, y[test])
            details["holdout_selected_map3"] = details["holdout"][selected]
            print("Holdout", details["holdout"], flush=True)
        np.savez(out / (stage + ".npz"), ids=ids, **pred)
        if stage == "all":
            details["validation"] = write_csv(out / "submission.csv", ids, labels, rank(pred[selected]))
            print(details["validation"], flush=True)
        save_json(out / "metrics.json", details)
        print(stage, "finished in", round(time.monotonic() - start,1), "s", flush=True)
        if args.tune_only:
            break


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
