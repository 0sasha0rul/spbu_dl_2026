"""Cache contextual description tokens for learned genre-specific attention."""
import argparse
from pathlib import Path
from torch import nn
from torch.nn import functional as F
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from common import extra_folds, SEED, ROOT, ap3, rank, read_data
from genre_rank import WORK, design, features, normalized_blocks, subsets


@torch.inference_mode()
def extract():
    torch.set_num_threads(4)
    rows, *_ = read_data()
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    folder = ROOT / "inputs" / "ros"
    tmp = ROOT / "inputs" / "derived" / "movie-genre"
    tmp.mkdir(exist_ok=True, parents=True)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                      add_pooling_layer=False, attn_implementation="eager").eval().to(dev)
    # Pool neighboring tokens in pairs, keeping the contextual representation
    # of each phrase before the final CLS-oriented transformer blocks.
    handle_values = []
    def capture(_, inputs, output):
        handle_values.append(output[0])
    hook = model.encoder.layer[17].register_forward_hook(capture)
    tokens = tok([r["Description"] for r in rows], max_length=192, truncation=True, padding=False)["input_ids"]
    lengths = np.array([len(row) for row in tokens])
    order = lengths.argsort(kind="stable")
    dst = tmp / "phrases.npy"
    if dst.exists():
        raise FileExistsError(dst)
    buf = np.lib.format.open_memmap(dst, mode="w+", dtype="float16", shape=(len(rows), 96, 1024))
    valid = np.zeros((len(rows), 96), dtype=bool)
    for i in range(0, len(rows), 32):
        ix = order[i:i+32]
        width = ((lengths[ix].max() + 31) // 32) * 32
        ids = np.full((len(ix), width), tok.pad_token_id, dtype=np.int64)
        for j,k in enumerate(ix):
            ids[j,:lengths[k]] = tokens[k]
        mask = np.arange(width)[None,:] < lengths[ix,None]
        model(input_ids=torch.tensor(ids, device=dev), attention_mask=torch.tensor(mask.astype(np.int64), device=dev))
        h = handle_values.pop().float()
        mask[:,0] = False
        mask[np.arange(len(ix)), lengths[ix]-1] = False
        m = torch.as_tensor(mask, device=dev).float()
        counts = m.reshape(len(ix), -1, 2).sum(2)
        sums = (h * m[:,:,None]).reshape(len(ix), -1, 2, 1024).sum(2)
        pooled = (sums / counts.clamp(min=1)[:,:,None]).cpu().numpy()
        assert np.isfinite(pooled).all()
        buf[ix, :width//2] = pooled
        valid[ix,:width//2] = counts.cpu().numpy() > 0
        if i % 1024 == 0:
            print("Phrase vectors", i + len(ix), "of", len(rows), dev, flush=True)
    hook.remove()
    buf.flush()
    assert valid.any(axis=1).all()
    np.savez(tmp / "phrase_mask.npz", mask=valid, ids=[r["Id"] for r in rows])
    print("Pooled tokens", int(valid.sum()), "films", len(rows), flush=True)


class PhraseNet(nn.Module):
    """Learn a different distribution over contextual tokens for each genre."""
    def __init__(self, d, num_labels):
        super().__init__()
        self.global_branch = nn.Sequential(nn.Dropout(.4), nn.Linear(d, 384),
            nn.LayerNorm(384), nn.GELU(), nn.Dropout(.42), nn.Linear(384, num_labels))
        self.locate = nn.Sequential(nn.Dropout(.2), nn.Linear(1024, 128),
                                    nn.Tanh(), nn.Linear(128, num_labels))
        self.score = nn.Sequential(nn.Dropout(.3), nn.Linear(1024, 192),
                                   nn.GELU(), nn.Dropout(.35), nn.Linear(192, num_labels))

    def forward(self, global_x, tokens, valid):
        weights = self.locate(tokens).masked_fill(~valid.unsqueeze(2), -1e4).softmax(dim=1)
        return self.global_branch(global_x) + (weights * self.score(tokens)).sum(1)


def fit(stage, out, *, cpu=False):
    torch.set_num_threads(4)
    rows, labels, y, groups, _ = read_data()
    train, test = (subsets(rows, y, groups) | extra_folds(groups))[stage]
    n = len(train)
    out.mkdir(exist_ok=True, parents=True)
    path = out / (stage + "_phrases.npz")
    if path.exists():
        raise FileExistsError(path)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if cpu:
        dev = "cpu"
    indices = np.r_[train, test]
    xs = normalized_blocks(features(rows, False), indices, n)
    target = torch.tensor(y[train], device=dev)
    with np.load(WORK / "phrase_mask.npz") as f:
        assert f["ids"].tolist() == [r["Id"] for r in rows]
        valid = f["mask"][indices]
    tokens = np.load(WORK / "phrases.npy", mmap_mode="r")
    # Standardize contextual vectors using a subsample of training films only.
    sample = np.random.default_rng(SEED).choice(n, 384, replace=False)
    subset = tokens[train[sample]][valid[sample]].astype(np.float32)
    center = torch.tensor(subset.mean(0), device=dev)
    scale = torch.tensor(subset.std(0).clip(min=.001), device=dev)
    del subset
    x = torch.from_numpy(tokens[indices]).to(dev)
    m = torch.tensor(valid, device=dev)

    def batch_inputs(ids):
        selected = x.index_select(0, ids).float()
        return F.layer_norm((selected - center) / scale, (1024,)), m.index_select(0, ids)

    outputs = []
    for seed, pair in enumerate([("ros", "clip"), ("e5", "siglip"),
                                  ("ros", "siglip"), ("ros", "e5", "clip", "siglip")]):
        torch.manual_seed(SEED + 913 * seed)
        a = torch.from_numpy(design(xs, pair, 0.)).to(dev)
        net = PhraseNet(a.shape[1], len(labels)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=.0016, weight_decay=.05)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 13, eta_min=.00016)
        checks = []
        for epoch in range(13):
            net.train()
            for batch in torch.randperm(n).split(96):
                ids = batch.to(dev)
                t = target[ids]
                logits = net(a[ids], *batch_inputs(ids))
                loss = F.binary_cross_entropy_with_logits(logits, t, reduction="none").sum(1)
                if seed % 2:
                    loss = loss * (2.5 / t.sum(1).clamp(max=3))
                opt.zero_grad(set_to_none=True)
                loss.mean().backward()
                opt.step()
            scheduler.step()
            if epoch in (5, 9, 12):
                net.eval()
                with torch.inference_mode():
                    val = [net(a[b], *batch_inputs(b)).cpu() for b in
                           torch.arange(n, len(indices), device=dev).split(96)]
                    checks.append(torch.cat(val).numpy())
        outputs.append(np.mean(checks, axis=0))
        assert np.isfinite(outputs[-1]).all()
        print("Phrases", stage, dev, seed, "+".join(pair), flush=True)
    ids = np.asarray([r["Id"] for r in rows])
    np.savez(path, ids=ids[test], train_ids=ids[train], logits=np.stack(outputs))
    if stage == "tune":
        from scipy.special import expit
        for p in (expit(outputs).mean(0), expit(np.mean(outputs, axis=0))):
            print("Dev", ap3(y[test], rank(p)).mean(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("encode", "tune", "holdout", "all", "check1", "check2", "check3"), required=True)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "genre_rank")
    p.add_argument("--cpu", action="store_true", help="Fit on CPU even if a GPU is available")
    args = p.parse_args()
    if args.stage == "encode":
        extract()
    else:
        fit(args.stage, args.out, cpu=args.cpu)
