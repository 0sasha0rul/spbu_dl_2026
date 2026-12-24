"""Cross-fitted film/genre relevance scores. Fit the calibrator on training folds only."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import logit, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import extra_folds, ROOT, SEED, read_data, rank, ap3
from train import kernel_predict, net_predict, normalized_blocks, subsets
from genre_rank import features


def predictors(blocks, y, train, test):
    n = len(train)
    target = y[train]
    xs = normalized_blocks(blocks, np.r_[train, test], n)
    cols = []

    def gram(k):
        return xs[k] @ xs[k][:n].T

    def add_col(x):
        cols.append(np.broadcast_to(x, (len(test), target.shape[1])))

    text = (gram("ros") + gram("e5")) * .5
    has_title = "qwen" in xs
    if has_title:
        text = .52 * text + .48 * gram("qwen")
    poster = (gram("siglip") + gram("clip")) * .5
    combo = .52 * text + .48 * poster + .06 * gram("year")
    combo += .035 * (gram("clip_prompts") + gram("siglip_prompts")) + .06 * gram("words")
    prior = target.mean(0)
    add_col(logit(prior.clip(1e-4, .9999)))
    for k in (text, poster, combo):
        p = kernel_predict(k, n, target, .65)
        add_col(p)
        similarity = k[n:]
        add_col(similarity.max(1, keepdims=True))
        add_col(softmax(23 * similarity, axis=1) @ target)
        for_mean = (similarity @ target) / np.maximum(target.sum(0), 1)
        add_col(for_mean)
    count = target.sum(1, keepdims=True)
    add_col(kernel_predict(combo + .4 * combo ** 2, n, target / count.clip(max=3), .4))
    for k in ("siglip_prompts", "clip_prompts"):
        add_col(xs[k][n:])
    for name in ("year", "words"):
        add_col(kernel_predict(gram(name), n, target, 1.))
    predictions = []
    variants = [("ros", "clip"), ("e5", "siglip"), ("ros", "e5", "clip", "siglip")]
    if has_title:
        variants = [("qwen", "clip"), ("ros", "siglip"), ("ros", "qwen", "e5", "clip", "siglip")]
    for keys in variants:
        x = {k: a for k, a in xs.items() if k == "year" or k.removesuffix("_prompts") in keys}
        pred = net_predict(x, target, 2)
        predictions.append(pred)
        add_col(logit(pred.clip(1.e-6, 1 - 1.e-6)))
    prob = np.mean(predictions, axis=0)
    add_col(logit(prob.clip(1.e-6, 1 - 1.e-6)))
    add_col(prob)
    add_col(np.std(predictions, axis=0))
    add_col(prob.sum(1, keepdims=True))
    add_col(np.sort(prob, axis=1)[:, -3:-2])
    # Is each genre compatible with the others already considered likely?
    pair = target.T @ target
    cond = (pair + 3 * prior) / (target.sum(0)[:, None] + 3)
    lift = np.log(cond / prior.clip(min=1.e-6))
    np.fill_diagonal(lift, 0)
    add_col(prob @ lift)
    add_col((prob ** 2) @ lift)
    add_col((prob * (1 - prob)).sum(1, keepdims=True))
    return np.stack(cols, axis=-1).reshape(len(test), target.shape[1], -1)


def calibrate(stage, out, context=False):
    out.mkdir(exist_ok=True, parents=True)
    dest = out / (stage + ("_ocr_calibration.npz" if context else "_calibration.npz"))
    if dest.exists():
        raise FileExistsError(dest)
    rows, labels, y, groups, _ = read_data()
    a, b = (subsets(rows, y, groups) | extra_folds(groups))[stage]
    blocks = features(rows, context)
    splitter = GroupKFold(n_splits=4, shuffle=True, random_state=SEED + int(context))
    for i, (tr, va) in enumerate(splitter.split(a, groups=groups[a])):
        assert not set(groups[a[tr]]) & set(groups[a[va]])
        x = predictors(blocks, y, a[tr], a[va])
        if i == 0:
            oof = np.zeros((len(a), *x.shape[1:]), dtype=x.dtype)
        oof[va] = x
        print("Inner fold", stage, i+1, flush=True)
    test_x = predictors(blocks, y, a, b)
    d = test_x.shape[2]
    scaler = StandardScaler()
    train_x = scaler.fit_transform(oof.reshape(-1, d))
    test_x = scaler.transform(test_x.reshape(-1, d))
    target = y[a].ravel()
    weights = np.repeat(2.5 / y[a].sum(1).clip(max=3), len(labels))
    pred = {}
    for key, model in [
        ("lr", LogisticRegression(C=.08, max_iter=500)),
        ("hgb", HistGradientBoostingClassifier(max_iter=135, early_stopping=False, max_leaf_nodes=9,
                                               learning_rate=.056, l2_regularization=7., random_state=SEED))
    ]:
        model.fit(train_x, target, sample_weight=weights)
        pred[key] = model.predict_proba(test_x)[:,1].reshape(len(b), len(labels))
    pred["net"] = test_x[:, -7].reshape(len(b),len(labels)) * scaler.scale_[-7] + scaler.mean_[-7]
    ids = np.asarray([r["Id"] for r in rows])
    np.savez(dest, ids=ids[b], train_ids=ids[a], **pred)
    if stage == "tune":
        print({k: float(ap3(y[b], rank(v)).mean()) for k,v in pred.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("tune", "holdout", "all", "check1", "check2", "check3"), required=True)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "genre_rank")
    p.add_argument("--context", action="store_true")
    args = p.parse_args()
    with threadpool_limits(4):
        calibrate(args.stage, args.out, args.context)
