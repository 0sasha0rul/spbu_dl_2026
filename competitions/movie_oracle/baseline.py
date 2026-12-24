"""A supervised Russian text baseline with word and character features."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from common import read_data, split, ap3, rank


def lexical_kernel(rows, fit, target):
    text = [r["Description"].lower().replace("ё", "е") for r in rows]
    kernel = 0.
    for analyzer, span, weight, min_df in (("word", (1, 2), .45, 2), ("char_wb", (3, 5), .55, 3)):
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=span, min_df=min_df, max_df=.75,
                                     sublinear_tf=True, dtype=np.float32, max_features=110000)
        vectorizer.fit([text[i] for i in fit])
        x = vectorizer.transform([text[i] for i in target])
        z = vectorizer.transform([text[i] for i in fit])
        kernel = kernel + weight * (x @ z.T).toarray()
    return kernel


if __name__ == "__main__":
    rows, labels, y, groups, _ = read_data()
    train, tune, _ = split(groups)
    popularity = np.tile(y[train].mean(0), (len(tune), 1))
    print("Popularity MAP@3 (tune)", ap3(y[tune], rank(popularity)).mean())
    from scipy.linalg import solve
    k = lexical_kernel(rows, train, np.r_[train, tune])
    k += .25
    n = len(train)
    k[:n].flat[::n+1] += .35
    scores = k[n:] @ solve(k[:n], y[train], assume_a="pos")
    print("Text TF-IDF MAP@3 (tune)", ap3(y[tune], rank(scores)).mean())
