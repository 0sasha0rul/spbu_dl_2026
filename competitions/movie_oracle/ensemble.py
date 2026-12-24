"""Select the genre scoring rule on development movies, then evaluate and export."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.special import expit

from common import ARCHIVE, ROOT, SEED, read_data, rank, split, ap3
from genre_rank import base_scores
from train import expected_ap_rank, save_json, subsets, write_csv

RESULT = ROOT / "runs" / "genre_rank"


def pair_moments(prob, target, strength=.5):
    """Approximate pair moments for AP@3 with shrunk training log odds ratios.

    The calibrator already gives extra weight to films with fewer than three
    genres. The pair term is a first-order adjustment around independence.
    For the chosen shrinkage the correction stays within the Frechet bounds.
    """
    assert 0 <= strength <= .5 and np.all((0 <= prob) & (prob <= 1))
    positive = target.T @ target
    prior = target.sum(0)
    agree0 = len(target) - prior[None, :] - prior[:, None] + positive
    diff = prior[:, None] - positive
    coef = np.log(((positive + 2)*(agree0+2)) / ((diff+2)*(diff.T+2))).clip(-2,2)
    np.fill_diagonal(coef,0.)
    var = prob * (1.-prob)
    joint = prob[:,:,None] * prob[:,None,:] + strength * coef * var[:,:,None] * var[:,None,:]
    return joint


def correlated_rank(prob, target, strength=.5):
    return expected_ap_rank(prob, pair_moments(prob, target, strength), prob)


def prior_probabilities(src, stage, ids, train_ids):
    def load(name):
        with np.load(src / f"{stage}_{name}.npz") as f:
            assert np.array_equal(f["ids"], ids) and np.array_equal(f["train_ids"], train_ids)
            return {k: f[k] for k in f.files if k not in ("ids", "train_ids")}

    def calibrated(name):
        m = load(name)
        return .6 * m["lr"] + .4 * m["hgb"]

    plain = calibrated("calibration")
    context = calibrated("ocr_calibration")
    phrases = expit(load("phrases")["logits"]).mean(0)
    probs = .4 * plain + .4 * context + .2 * phrases
    return probs


def stage_predictions(src, stage, ids, train_ids, target):
    baseline = base_scores(stage, ids)
    probs = prior_probabilities(src, stage, ids, train_ids)
    assert np.isfinite(probs).all() and probs.shape == baseline.shape
    ordered = correlated_rank(probs, target)
    return {"baseline": baseline, "probabilities": probs, "selected": ordered}


def paired_delta(delta, groups):
    # Resample poster groups together to account for duplicate posters.
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    total = np.bincount(inv, weights=delta)
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(50):
        ix = rng.integers(len(counts), size=(200, len(counts)))
        values.extend(total[ix].sum(1) / counts[ix].sum(1))
    return {"change": float(delta.mean()), "improved": int((delta > 0).sum()),
            "unchanged": int((delta == 0).sum()), "worse": int((delta < 0).sum()),
            "bootstrap_95": np.quantile(values,[.025,.975]).tolist()}


def export(src, out):
    rows, labels, y, groups, _ = read_data()
    ids = np.asarray([r["Id"] for r in rows])
    out.mkdir(exist_ok=True, parents=True)
    for name in ("submission.csv", "metrics.json", "split.json", "tune.npz", "holdout.npz", "all.npz"):
        if (out/name).exists():
            raise FileExistsError(out/name)
    info = {"selected": "selected", "seed": SEED, "genres": labels.tolist(),
            "zip_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
            "config": {"logistic": .6, "boosting": .4, "base": .4, "ocr": .4, "phrases": .2,
                       "inner_folds": 4, "correlation_strength": .5, "top_candidates": 8}}
    saved = {}
    for stage, (train, test) in subsets(rows, y, groups).items():
        if stage != "all":
            assert not set(groups[train]).intersection(groups[test])
        pred = stage_predictions(src, stage, ids[test], ids[train], y[train])
        saved[stage] = dict(ids=ids[test], train_ids=ids[train], **pred)
        old, new = rank(pred["baseline"]), rank(pred["selected"])
        if stage == "all":
            info["changed_top3"] = int(np.any(old[:,:3] != new[:,:3], axis=1).sum())
            info["changed_first"] = int((old[:,0] != new[:,0]).sum())
            info["validation"] = write_csv(out / "submission.csv", ids[test], labels, new)
        else:
            before, after = ap3(y[test], old), ap3(y[test], new)
            info[stage] = {"baseline": float(before.mean()), "selected": float(after.mean()),
                           "movies": len(test), "train": len(train),
                           "comparison": paired_delta(after-before, groups[test])}
        print(stage, info.get(stage, info.get("validation")), flush=True)
    info["holdout_selected_map3"] = info["holdout"]["selected"]
    save_json(out/"metrics.json", info)
    save_json(out/"split.json", {k: ids[s].tolist() for k,s in
                                zip(["train","tune","holdout"],split(groups))})
    for key, arrays in saved.items():
        np.savez(out/(key+".npz"), **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=RESULT)
    p.add_argument("--out", type=Path, default=RESULT)
    args = p.parse_args()
    export(args.source, args.out)
