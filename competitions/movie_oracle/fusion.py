"""Cross-fitted genre cues and modality-specific classifiers."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import CACHE, ROOT, SEED, read_data, extra_folds, rank, ap3
from train import kernel_predict, net_predict, normalized_blocks, subsets
from calibrate import predictors
from genre_rank import features
from ensemble import correlated_rank

OUT = ROOT / "runs" / "genre_fusion"
TEMP = ROOT / "inputs" / "derived" / "movie-genre"


def partitions(rows, y, groups):
    return subsets(rows, y, groups) | extra_folds(groups)


def additional(blocks, cues, strings, y, train, test):
    idx = np.r_[train, test]
    n = len(train)
    target = y[train]
    xs = normalized_blocks(blocks, idx, n)
    cols = []

    def add(x):
        cols.append(np.broadcast_to(x, (len(test), y.shape[1])))

    def standardize(x):
        return ((x - x[:n].mean(0)) / np.maximum(x[:n].std(0), 1.e-6)).clip(-5., 5.)

    for key in ("e5", "ros", "clip", "siglip"):
        q = cues[key][idx]
        z = standardize(q - q.mean(1, keepdims=True))
        add(z[n:])
        add(standardize(q)[n:])
        add((z[n:] - z[n:].max(1, keepdims=True)).clip(-6, 0))
    add(cues["words"][test])
    for key in ("clip_prompts", "siglip_prompts"):
        q = blocks[key][idx]
        add(standardize(q - q.mean(1, keepdims=True))[n:])

    for text, analyzer, bounds in zip(strings, ("word", "char_wb"), ((1, 2), (3, 5))):
        vec = TfidfVectorizer(analyzer=analyzer, ngram_range=bounds, min_df=2, max_df=.6,
                              sublinear_tf=True, dtype=np.float32, max_features=50000)
        vec.fit(text[train])
        sparse = vec.transform(text[idx])
        k = (sparse @ sparse[:n].T).toarray()
        add(kernel_predict(k, n, target, .75))
        add(k[n:].max(1, keepdims=True))
        del k
    year = xs["year"]
    add((year[n:] @ year[:n].T @ target) / n)
    # Dedicated text and image networks can disagree about tone or setting.
    for keys in (("ros", "e5", "qwen"), ("siglip", "clip")):
        selected = {k:v for k,v in xs.items() if k=="year" or k.removesuffix("_prompts") in keys}
        p = net_predict(selected, target, seeds=2)
        add(logit(p.clip(1e-6, 1.-1e-6)))
        add(p.max(1, keepdims=True))
        add(p.sum(1, keepdims=True))
    return np.stack(cols, axis=2).astype(np.float32)


def create(stage):
    rows, labels, y, g, _ = read_data()
    a, b = partitions(rows, y, g)[stage]
    ids = np.asarray([r["Id"] for r in rows])
    blocks = features(rows, True)
    with np.load(CACHE / "genre_cues.npz") as f:
        assert np.array_equal(f["ids"], ids) and np.array_equal(f["labels"], labels)
        cues = {k:f[k] for k in ("ros", "e5", "clip", "siglip", "words")}
    with (CACHE / "poster_text.csv").open(encoding="utf-8", newline="") as src:
        captions = list(csv.DictReader(src))
    assert [r["Id"] for r in captions] == ids.tolist()
    strings = (np.array([r["Description"].lower().replace("ё","е") for r in rows]),
               np.array([r["OCR"].lower() for r in captions]))
    df = TEMP / (stage + "_views.npz")
    if df.exists():
        raise FileExistsError(df)
    TEMP.mkdir(parents=True, exist_ok=True)
    split = GroupKFold(n_splits=4, shuffle=True, random_state=SEED+19)
    stages = [(a[tr],a[va],va) for tr,va in split.split(a,groups=g[a])]
    stages.append((a,b,np.arange(len(a),len(a)+len(b))))
    seen = np.zeros(len(a)+len(b), dtype=int)
    for i, (tr, va, dest) in enumerate(stages):
        if i < 4 or stage != "all":
            assert not set(g[tr]).intersection(g[va])
        base = predictors(blocks, y, tr, va)
        evidence = additional(blocks, cues, strings, y, tr, va)
        x = np.concatenate((base, evidence), axis=2)
        if i == 0:
            all_x = np.zeros((len(a)+len(b), *x.shape[1:]), dtype=np.float32)
        all_x[dest] = x
        seen[dest] += 1
        print("Views", stage, i+1, "of", len(stages), x.shape, flush=True)
    assert (seen==1).all() and np.isfinite(all_x).all()
    np.savez(df, x=all_x, ids=ids[b], train_ids=ids[a], base_dim=base.shape[-1])


def arrays(stage):
    rows, labels, y, g, _ = read_data()
    a, b = partitions(rows, y, g)[stage]
    ids = np.asarray([r["Id"] for r in rows])
    with np.load(TEMP/(stage+"_views.npz")) as f:
        assert np.array_equal(f["ids"],ids[b]) and np.array_equal(f["train_ids"],ids[a])
        x = f["x"]
    n, m = len(a), len(labels)
    scale = StandardScaler()
    train_x = scale.fit_transform(x[:n].reshape(-1,x.shape[2]))
    test_x = scale.transform(x[n:].reshape(-1,x.shape[2]))
    return train_x, test_x, y[a], ids[a], ids[b], (None if stage=="all" else y[b])


def train_meta(stage, out):
    out.mkdir(parents=True, exist_ok=True)
    path = out / (stage + "_views.npz")
    if path.exists():
        raise FileExistsError(path)
    train_x, test_x, target, train_ids, test_ids, truth = arrays(stage)
    weight = np.repeat(2.5/target.sum(1).clip(max=3),target.shape[1])
    results = {}
    for key, model in [
        ("lr", LogisticRegression(C=.04, max_iter=500)),
        ("hgb", HistGradientBoostingClassifier(max_iter=155, early_stopping=False, max_leaf_nodes=11,
                         learning_rate=.055, l2_regularization=7., random_state=SEED))]:
        model.fit(train_x, target.ravel(), sample_weight=weight)
        prob = model.predict_proba(test_x)[:,1].reshape(len(test_ids), -1)
        assert np.isfinite(prob).all()
        results[key] = prob
        if stage == "tune":
            print(key, ap3(truth, rank(correlated_rank(prob,target))).mean())
    np.savez(path, ids=test_ids, train_ids=train_ids, **results)



def neural(stage, out):
    """Learn marginal and conditional genre scores from out-of-fold evidence."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(3)
    path = out / (stage + "_pairs.npz")
    if path.exists():
        raise FileExistsError(path)
    tx, vx, target, train_ids, test_ids, truth = arrays(stage)
    n, m = target.shape
    x = torch.from_numpy(np.concatenate([tx, vx]).astype(np.float32)).reshape(-1,m,tx.shape[1]).clamp(-5,5)
    y = torch.from_numpy(target)
    joint = y.T @ y
    diff = y.sum(0)[:,None] - joint
    negative = n - joint - diff - diff.T
    odds = (((joint+3)*(negative+3))/((diff+3)*(diff.T+3))).log().clamp(-2,2)
    other = 1-torch.eye(m)
    odds = odds * other

    class JointModel(nn.Module):
        def __init__(self, context):
            super().__init__()
            self.context = context
            self.label = nn.Parameter(torch.zeros(m,24))
            self.hidden = nn.Sequential(nn.Dropout(.12), nn.Linear(x.shape[2],64),
                                        nn.GELU(), nn.Dropout(.2), nn.Linear(64,24))
            self.output = nn.Sequential(nn.GELU(), nn.Dropout(.15), nn.Linear(24,1))
            self.strength = nn.Parameter(.4 * odds)
            if context:
                self.interact = nn.Linear(m, m, bias=False)
                nn.init.zeros_(self.interact.weight)

        def forward(self, z):
            h = self.hidden(z)
            logit = self.output(h + self.label).squeeze(-1)
            if self.context:
                logit = logit + F.linear(logit.detach().sigmoid(), self.interact.weight * other)
            # Entry i,j estimates P(genre i present | genre j present, observations).
            return logit, logit[:,:,None] + self.strength * other

    ps, qs = [], []
    for seed in range(8):
        torch.manual_seed(SEED+733*seed)
        model = JointModel(seed % 2)
        optim = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, 24, eta_min=.0005)
        for epoch in range(24):
            model.train()
            for batch in torch.randperm(n).split(128):
                t = y[batch]
                l, cond = model(x[batch])
                ce = F.binary_cross_entropy_with_logits(l,t,reduction="none").sum(1)
                pair = F.binary_cross_entropy_with_logits(cond,t[:,:,None].expand_as(cond),reduction="none")
                c = t.sum(1)
                aux = (pair * t[:,None,:] * other).sum((1,2)) / c
                w = 2.5 / c.clamp(max=3) if seed%4<3 else 1.
                loss = ((ce+.25*aux)*w).mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
            sched.step()
            if epoch in (11,17,23):
                model.eval()
                with torch.inference_mode():
                    l, cond = model(x[n:])
                    p = l.sigmoid()
                    q = p[:,None,:] * cond.sigmoid()
                    ps.append(p.numpy())
                    qs.append(((q+q.transpose(1,2))*.5).numpy())
    p = np.mean(ps,axis=0)
    q = np.mean(qs,axis=0)
    np.savez(path, ids=test_ids, train_ids=train_ids, p=p, q=q)
    if stage == "tune":
        from train import expected_ap_rank
        print("Neural", [ap3(truth,rank(v)).mean() for v in (p,correlated_rank(p,target),expected_ap_rank(p,q,p))])
    print("Pair model complete", stage, flush=True)

def critic_features(blocks, y, tr, va):
    """Compute label-wise evidence from the prompt and the last token's state."""
    from scipy.special import softmax
    idx = np.r_[tr, va]
    n = len(tr)
    target = y[tr]
    inputs = {k:v for k,v in blocks.items() if k != "scores"}
    x = normalized_blocks(inputs, idx, n)
    scores = blocks["scores"][idx].astype(np.float32)
    rel = scores - scores.mean(1,keepdims=True)
    z = (rel - rel[:n].mean(0)) / np.maximum(rel[:n].std(0),.01)
    cols = []

    def add(a):
        cols.append(np.broadcast_to(a, (len(va),target.shape[1])))

    add(scores[n:])
    add(rel[n:])
    add(z[n:])
    add(rel[n:]-rel[n:].max(1,keepdims=True))
    add(softmax(rel[n:]*.45,axis=1))
    add(rel[n:].std(1,keepdims=True))
    k = x["critic"] @ x["critic"][:n].T
    add(kernel_predict(k, n, target, .55))
    add(softmax(20*k[n:],axis=1) @ target)
    add(k[n:].max(1,keepdims=True))
    mix = .4*k + .2*(x["ros"]@x["ros"][:n].T) + .2*(x["clip"]@x["clip"][:n].T) + .2*(x["siglip"]@x["siglip"][:n].T)
    add(kernel_predict(mix+.32*mix**2,n,target,.45))
    add(kernel_predict(mix,n,target/target.sum(1,keepdims=True).clip(max=3),.65))
    return np.stack(cols, axis=2).astype(np.float32)


def add_critic(stage):
    from models import ADDITIONAL
    rows, labels, y, g, _ = read_data()
    a, b = partitions(rows,y,g)[stage]
    ids = np.asarray([r["Id"] for r in rows])
    blocks = features(rows, False)
    blocks = {k:blocks[k] for k in ("ros","clip","siglip")}
    with np.load(CACHE/"critic.npz") as f:
        assert np.array_equal(f["ids"], ids) and np.array_equal(f["labels"],labels)
        assert str(f["encoder"]) == ADDITIONAL["critic"][1]
        blocks["critic"] = f["x"]
        blocks["scores"] = f["scores"]
    split = GroupKFold(n_splits=4, shuffle=True, random_state=SEED+19)
    stages = [(a[tr],a[va],va) for tr,va in split.split(a,groups=g[a])]
    stages.append((a,b,np.arange(len(a),len(a)+len(b))))
    for i,(tr,va,ix) in enumerate(stages):
        if i < 4 or stage != "all":
            assert not set(g[tr]).intersection(g[va])
        extra = critic_features(blocks, y, tr, va)
        if i==0:
            all_extra = np.zeros((len(a)+len(b), *extra.shape[1:]), dtype=np.float32)
        all_extra[ix] = extra
    train_x, test_x, target, train_ids, test_ids, truth = arrays(stage)
    flat = all_extra.reshape(-1,all_extra.shape[2])
    scaler = StandardScaler()
    n = len(train_x)
    tx = np.column_stack((train_x,scaler.fit_transform(flat[:n])))
    vx = np.column_stack((test_x,scaler.transform(flat[n:])))
    p = {}
    weights = np.repeat(2.5/target.sum(1).clip(max=3),len(labels))
    path = OUT / (stage + "_critic.npz")
    if path.exists():
        raise FileExistsError(path)
    for name,model in [
        ("lr",LogisticRegression(C=.04,max_iter=500)),
        ("hgb",HistGradientBoostingClassifier(max_iter=155, early_stopping=False, max_leaf_nodes=11,
                              learning_rate=.055, l2_regularization=7., random_state=SEED))]:
        model.fit(tx,target.ravel(),sample_weight=weights)
        p[name] = model.predict_proba(vx)[:,1].reshape(len(b),-1)
        if stage=="tune":
            print(name,ap3(truth,rank(correlated_rank(p[name],target))).mean())
    np.savez(path, ids=test_ids,train_ids=train_ids,**p)
    print("LLM calibration",stage,"complete",flush=True)


STAGES = ("tune", "check1", "check2", "check3", "holdout", "all")
# Revised using tune + the three check folds. No tuning on holdout.
WEIGHTS = {"previous": .40, "pair": .30, "critic_hgb": .30}
FINAL = ROOT / "runs" / "pair_rank"


def read_scores(stage, tr_ids, va_ids):
    from ensemble import prior_probabilities, RESULT
    if stage.startswith("check"):
        old = prior_probabilities(OUT, stage, va_ids, tr_ids)
    else:
        with np.load(RESULT / (stage+".npz")) as f:
            assert np.array_equal(f["ids"], va_ids) and np.array_equal(f["train_ids"], tr_ids)
            old = f["probabilities"]
    signals = {"previous":old}
    for key in ("views", "critic"):
        with np.load(OUT / (stage + "_" + key + ".npz")) as f:
            assert np.array_equal(f["ids"],va_ids) and np.array_equal(f["train_ids"],tr_ids)
            for k in ("lr","hgb"):
                signals[key+"_"+k] = f[k]
    assert all(v.shape == old.shape and np.all((0<=v)&(v<=1)) for v in signals.values())
    with np.load(OUT / (stage + "_pairs.npz")) as f:
        assert np.array_equal(f["ids"],va_ids) and np.array_equal(f["train_ids"],tr_ids)
        signals["pair"], signals["joint"] = f["p"], f["q"]
    return signals


def rerank(p, pair, joint, target):
    """Average two estimates of covariance, then enforce probability bounds."""
    from ensemble import pair_moments
    from train import expected_ap_rank
    residual = joint - pair[:,:,None]*pair[:,None,:]
    estimates = .5*pair_moments(p,target) + .5*(p[:,:,None]*p[:,None,:] + residual)
    lower = np.maximum(0, p[:,:,None]+p[:,None,:]-1)
    upper = np.minimum(p[:,:,None],p[:,None,:])
    return expected_ap_rank(p,np.clip(estimates,lower,upper),p)


def blend(signals, weights):
    if any(w < 0 for w in weights.values()) or abs(sum(weights.values())-1)>1.e-9:
        raise ValueError("Invalid blend weights")
    return sum(signals[k]*w for k,w in weights.items())


def score_pair(truth, groups, old_order, new_order):
    from ensemble import paired_delta
    before = ap3(truth, old_order)
    after = ap3(truth, new_order)
    return dict(movies=len(truth), previous=float(before.mean()), selected=float(after.mean()),
                comparison=paired_delta(after-before,groups))


def export(out):
    import hashlib
    from common import ARCHIVE
    from train import save_json,write_csv
    rows, labels, y, groups, _ = read_data()
    ids = np.asarray([r["Id"] for r in rows])
    parts = partitions(rows,y,groups)
    out.mkdir(exist_ok=True,parents=True)
    for name in ["submission.csv","metrics.json"]+[s+".npz" for s in STAGES]:
        if (out/name).exists():
            raise FileExistsError(out/name)
    info = {"seed": SEED, "weights": WEIGHTS, "genres":labels.tolist(),
            "zip_sha256":hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()}
    checks = []
    results = {}
    for stage in STAGES:
        tr,va = parts[stage]
        signals = read_scores(stage, ids[tr], ids[va])
        p = blend(signals, WEIGHTS)
        old_score = correlated_rank(signals["previous"], y[tr])
        new_score = rerank(p, signals["pair"], signals["joint"], y[tr])
        old_order,new_order = rank(old_score),rank(new_score)
        results[stage] = dict(ids=ids[va], train_ids=ids[tr], probabilities=p,
                              previous=old_score, selected=new_score)
        if stage != "all":
            assert not set(groups[tr]).intersection(groups[va])
            info[stage] = score_pair(y[va],groups[va],old_order,new_order)
            if stage.startswith("check"):
                checks.append((va,old_order,new_order))
            print(stage,info[stage],flush=True)
        else:
            info["changed_top3"] = int(np.any(new_order[:,:3]!=old_order[:,:3],axis=1).sum())
            info["changed_first"] = int((new_order[:,0]!=old_order[:,0]).sum())
    val, old, new = [np.concatenate(d) for d in zip(*checks)]
    assert len(set(val))==len(val) and not set(groups[val]).intersection(groups[parts["tune"][1]])
    assert not set(groups[val]).intersection(groups[parts["holdout"][1]])
    info["checks"] = score_pair(y[val],groups[val],old,new)
    print("Combined checks",info["checks"],flush=True)
    info["validation"] = write_csv(out/"submission.csv",results["all"]["ids"],labels,rank(results["all"]["selected"]))
    for stage,data in results.items():
        np.savez(out/(stage+".npz"),**data)
    save_json(out/"metrics.json",info)
    print(info["validation"],info["changed_top3"],"changed top 3",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=STAGES+("export",), required=True)
    p.add_argument("--out", type=Path, default=FINAL, help="Destination for export")
    args = p.parse_args()
    with threadpool_limits(4):
        if args.stage == "export":
            export(args.out)
        else:
            create(args.stage)
            train_meta(args.stage, OUT)
            neural(args.stage, OUT)
            add_critic(args.stage)
