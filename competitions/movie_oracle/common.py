"""Input validation, fixed splits and competition scoring."""
from pathlib import Path
import csv
import hashlib
import io
import zipfile

import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "inputs" / "movie-oracle.zip"
CACHE = ROOT / "features"
SEED = 317


def read_data():
    with zipfile.ZipFile(ARCHIVE) as z:
        def table(part):
            with io.TextIOWrapper(z.open(part + ".csv"), encoding="utf-8-sig", newline="") as src:
                return list(csv.DictReader(src))
        train, test = table("train"), table("test")
        labels = list(train[0])[4:]
        rows = train + test
        ids = np.asarray([r["Id"] for r in rows])
        if len(set(ids)) != len(rows) or not all(r["Description"].strip() for r in rows):
            raise ValueError("Duplicate Id or missing description")
        y = np.array([[int(r[g]) for g in labels] for r in train], dtype=np.float32)
        assert np.isin(y, [0, 1]).all() and (y.sum(1) >= 1).all() and (y.sum(1) <= 5).all()
        assert all({g for g in labels if r[g] == '1'} == set(r["labels"].split()) for r in train)
        posters = [f"posters/posters/{i}.jpg" for i in ids]
        groups = [z.getinfo(p).CRC for p in posters[:len(train)]]
    return rows, np.asarray(labels), y, np.asarray(groups), posters


def split(groups):
    # First fold is a held-out check, the second is for choosing a model.
    # Grouping keeps repeated posters together even if their movie IDs differ.
    folds = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    parts = [v for _, v in folds.split(groups, groups=groups)]
    return np.sort(np.concatenate(parts[2:])), parts[1], parts[0]


def extra_folds(groups):
    """Three additional validation groups drawn from the initial training pool."""
    kfold = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    parts = list(kfold.split(groups, groups=groups))
    return {"check1": parts[2], "check2": parts[3], "check3": parts[4]}


def ap3(truth, ranking):
    assert ranking.ndim == 2 and ranking.shape[1] >= 3 and len(truth) == len(ranking)
    top = ranking[:, :3]
    assert (np.diff(np.sort(top, axis=1), axis=1) > 0).all()
    hit = np.take_along_axis(truth, top, axis=1)
    return ((hit.cumsum(1) / np.arange(1, 4)) * hit).sum(1) / np.minimum(truth.sum(1), 3)


def rank(scores):
    assert np.isfinite(scores).all()
    return np.argsort(-scores, axis=1, kind="stable")[:, :5]


def check_csv(path, expected, labels):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        assert next(reader) == ["Id", "Predicted"]
        rows = list(reader)
    assert [r[0] for r in rows] == list(expected) and len(rows) == len(set(expected))
    for r in rows:
        assert len(r) == 2
        pred = r[1].split()
        assert len(pred) == len(set(pred)) == 5 and set(pred) <= set(labels)
        assert r[1] == " ".join(pred)
    return {"rows": len(rows), "unique_ids": len(set(expected)), "genres_per_movie": 5,
            "vocabulary": len(labels), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


if __name__ == "__main__":
    rows, labels, y, groups, _ = read_data()
    a, b, c = split(groups)
    assert all(not set(groups[x]) & set(groups[z]) for x, z in ((a, b), (a, c), (b, c)))
    y0 = np.array([[1, 0, 1, 1], [1, 0, 0, 0], [1, 1, 1, 1]])
    np.testing.assert_allclose(ap3(y0, np.array([[0, 1, 2], [1, 2, 0], [1, 2, 3]])), [5/9, 1/3, 1])
    print("train / tune / holdout / test:", len(a), len(b), len(c), len(rows) - len(y))
    print("MAP@3 examples and split checks passed")
