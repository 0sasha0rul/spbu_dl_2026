"""Evaluate continuation scores for genre words with a frozen local language model."""
import csv
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import CACHE, ROOT, read_data
from models import ADDITIONAL

NAMES = ("Biography Action Western War Mystery Documentary Drama History Comedy Crime "
         "Romance Music Animation Musical Adventure Family Sport Thriller Horror Sci-Fi Film-Noir Fantasy").split()


def inputs(tok, rows):
    with (CACHE/"poster_text.csv").open(newline="", encoding="utf-8") as f:
        captions = list(csv.DictReader(f))
    assert [r["Id"] for r in rows] == [r["Id"] for r in captions]
    # Keep the entire instruction and answer prefix even for long descriptions.
    prefix, suffix = tok.apply_chat_template([dict(role="user",content=(
        "Classify this movie. List its main IMDb-style genres in English, most likely first.\n"
        "###MOVIE###"))], tokenize=False, enable_thinking=False, add_generation_prompt=True).split("###MOVIE###")
    start = tok.encode(prefix, add_special_tokens=False)
    end = tok.encode(suffix + "Genres:", add_special_tokens=False)
    titles = [" ".join(r["OCR"].split(" | "))[:72] for r in captions]
    body = [f"{title} ({r['Year']}). {' '.join(r['Description'].split())}" for title,r in zip(titles,rows)]
    tokens = tok(body, truncation=True, max_length=208-len(start)-len(end), padding=False,
                 add_special_tokens=False)["input_ids"]
    return [start+t+end for t in tokens]


@torch.inference_mode()
def encode():
    torch.set_num_threads(4)
    folder = ROOT/"inputs"/"critic"
    dest = CACHE/"critic.npz"
    if dest.exists():
        raise FileExistsError(dest)
    rows, labels, *_ = read_data()
    assert labels.tolist()==("биография боевик вестерн военный детектив документальный драма история комедия криминал "
                            "мелодрама музыка мультфильм мюзикл приключения семейный спорт триллер ужасы фантастика фильм-нуар фэнтези").split()
    ids = np.asarray([r["Id"] for r in rows])
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    inputs_by_row = inputs(tok, rows)
    # First token after 'Genres:', summed over two capitalizations.
    pieces = [[tok.encode(" "+s,add_special_tokens=False)[0] for s in (name,name.lower())] for name in NAMES]
    assert len(set(np.ravel(pieces)))==2*len(labels)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if dev=="cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                     attn_implementation="sdpa", torch_dtype=dtype).eval().to(dev)
    weights = model.get_output_embeddings().weight[torch.tensor(pieces,device=dev)].float().flatten(0,1)
    sizes = np.asarray([len(t) for t in inputs_by_row])
    order = np.argsort(sizes, kind="stable")
    print("Genre scoring",dev,"token percentiles",np.percentile(sizes,[10,50,90]),flush=True)
    tmp = ROOT/"inputs"/"derived"/"movie-genre"
    tmp.mkdir(exist_ok=True,parents=True)
    start = time.monotonic()
    x = np.empty((len(rows), model.config.hidden_size),dtype=np.float32)
    scores = np.empty((len(rows), len(NAMES)),dtype=np.float32)
    for begin in range(0,len(order),384):
        chunk = order[begin:begin+384]
        part = tmp/f"lm_{begin}.npz"
        if part.exists():
            with np.load(part) as f:
                assert np.array_equal(f["ids"],ids[chunk])
                x[chunk], scores[chunk]=f["x"], f["scores"]
            continue
        for offset in range(0,len(chunk),16):
            ix = chunk[offset:offset+16]
            w = ((int(sizes[ix[-1]])+15)//16)*16
            batch = np.full((len(ix),w),tok.pad_token_id,dtype=np.int64)
            for i,k in enumerate(ix):
                batch[i,:sizes[k]]=inputs_by_row[k]
            # With causal attention, right padding is invisible to the real prefix.
            hidden = model.model(input_ids=torch.tensor(batch,device=dev),use_cache=False).last_hidden_state
            z = hidden[torch.arange(len(ix),device=dev),torch.tensor(sizes[ix]-1,device=dev)].float()
            raw = (z@weights.T).view(len(ix),len(labels),2).logsumexp(2)
            x[ix] = normalize(z).cpu().numpy()
            scores[ix] = raw.cpu().numpy()
            if offset==0 and begin==0:
                print("First batch",time.monotonic()-start,"s",flush=True)
        assert np.isfinite(scores[chunk]).all() and np.isfinite(x[chunk]).all()
        np.savez(part,ids=ids[chunk],x=x[chunk],scores=scores[chunk])
        print("Scored",begin+len(chunk),"of",len(rows),round(time.monotonic()-start,1),"sec",flush=True)
    np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.,atol=1.e-4)
    np.savez(dest,ids=ids,labels=labels,x=x,scores=scores,encoder=ADDITIONAL["critic"][1])


if __name__=="__main__":
    encode()
