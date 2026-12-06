import argparse
import copy
import csv
import re
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
SEED = 42
NAMES = ["World", "Sports", "Business", "Sci/Tech"]


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def vocabulary(texts):
    counts = Counter(word for text in texts for word in tokens(text))
    return {word: i + 2 for i, (word, _) in enumerate(counts.most_common(20000))}


def encode(text, vocab, size=96):
    ids = [vocab.get(w, 1) for w in tokens(text)[:size]] or [1]
    return ids + [0] * (size - len(ids))


def loader(data, vocab, shuffle=False):
    x = torch.tensor([encode(s, vocab) for s in data["text"]])
    y = torch.tensor(data["label"], dtype=torch.long)
    return DataLoader(TensorDataset(x, y), batch_size=128, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(SEED))


class TextModel(nn.Module):
    def __init__(self, vocab_size, kind):
        super().__init__()
        self.kind = kind
        self.embedding = nn.Embedding(vocab_size, 64, padding_idx=0)
        if kind != "mean":
            self.conv = nn.ModuleList(nn.Conv1d(64, 48, k, padding=k//2) for k in (3, 5, 7))
            if kind == "gated":
                self.gates = nn.ModuleList(nn.Conv1d(64, 48, k, padding=k//2) for k in (3, 5, 7))
        self.classifier = nn.Linear(64 if kind == "mean" else 144, 4)

    def forward(self, ids):
        mask = ids.ne(0)
        emb = self.embedding(ids)
        if self.kind == "mean":
            features = (emb * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        else:
            x = emb.transpose(1, 2)
            pooled = []
            for i, conv in enumerate(self.conv):
                h = torch.relu(conv(x))
                if self.kind == "gated":
                    h = h * torch.sigmoid(self.gates[i](x))
                h = h.masked_fill(~mask[:, None, :], -torch.inf).amax(dim=2)
                pooled.append(torch.where(torch.isfinite(h), h, torch.zeros_like(h)))
            features = torch.cat(pooled, dim=1)
        return self.classifier(features)


def epoch(model, batches, device, opt=None):
    model.train(opt is not None)
    loss_sum = correct = n = 0
    actual, predicted = [], []
    with torch.set_grad_enabled(opt is not None):
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            if opt is not None:
                opt.zero_grad()
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if opt is not None:
                loss.backward()
                opt.step()
            p = logits.argmax(1)
            n += y.numel()
            loss_sum += loss.item() * y.numel()
            correct += (p == y).sum().item()
            actual.extend(y.cpu().tolist())
            predicted.extend(p.cpu().tolist())
    return loss_sum/n, correct/n, actual, predicted


def smoke():
    torch.manual_seed(SEED)
    x = torch.tensor([[2, 3, 0, 0], [4, 0, 0, 0]])
    rows = []
    for kind in ("mean", "cnn", "gated"):
        model = TextModel(8, kind)
        y = model(x)
        assert y.shape == (2, 4) and torch.isfinite(y).all()
        torch.testing.assert_close(y, model(nn.functional.pad(x, (0, 3))), atol=1e-6, rtol=1e-5)
        y.sum().backward()
        assert model.embedding.weight.grad[0].abs().sum() == 0
        rows.append([kind, str(tuple(y.shape)), float((y-model(nn.functional.pad(x, (0, 3)))).abs().max().detach()), float(model.embedding.weight.grad[0].abs().sum())])
    with (OUT/"smoke_checks.csv").open("w", newline="") as f:
        w=csv.writer(f); w.writerow(["model","output_shape","max_padding_difference","padding_gradient"]); w.writerows(rows)
    print("Shape, padding and gradient checks passed.")


def main(args):
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    smoke()
    if args.smoke:
        return
    from sklearn.metrics import f1_score, confusion_matrix
    if args.train_file and args.test_file:
        import pandas as pd
        from sklearn.model_selection import train_test_split
        train_df = pd.read_parquet(args.train_file)
        test_df = pd.read_parquet(args.test_file)
        labels = train_df["label"].to_numpy()
        test_labels = test_df["label"].to_numpy()
        ids, val_ids = train_test_split(np.arange(len(train_df)), test_size=1000,
                                        random_state=SEED, stratify=labels)
        ids, _ = train_test_split(ids, train_size=6000, random_state=SEED,
                                  stratify=labels[ids])
        test_ids, _ = train_test_split(np.arange(len(test_df)), train_size=2000,
                                       random_state=SEED, stratify=test_labels)
        train = train_df.iloc[ids].to_dict("list")
        val = train_df.iloc[val_ids].to_dict("list")
        test = test_df.iloc[test_ids].to_dict("list")
        epochs = 3
    else:
        from datasets import load_dataset
        data = load_dataset("fancyzhx/ag_news", cache_dir=str(ROOT/"other"/"data"))
        if args.full:
            train_size, val_size, test_size, epochs = 108000, 12000, 7600, 10
        else:
            train_size, val_size, test_size, epochs = 12000, 2000, 2000, 5
        split = data["train"].train_test_split(test_size=val_size, seed=SEED, stratify_by_column="label")
        train = split["train"].shuffle(seed=SEED).select(range(train_size))
        val = split["test"]
        test = data["test"].shuffle(seed=SEED).select(range(test_size))
    vocab = vocabulary(train["text"])
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    rows, history = [], []
    for kind in ("mean", "cnn", "gated"):
        torch.manual_seed(SEED)
        model = TextModel(len(vocab)+2, kind).to(device)
        if kind == "cnn":
            cnn_initial = copy.deepcopy(model.state_dict())
        if kind == "gated":
            model.load_state_dict(cnn_initial, strict=False)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        train_loader = loader(train, vocab, True)
        val_loader, test_loader = loader(val, vocab), loader(test, vocab)
        best, best_loss = None, float("inf")
        start = time.perf_counter()
        for e in range(1, epochs+1):
            tl, ta, _, _ = epoch(model, train_loader, device, opt)
            vl, va, _, _ = epoch(model, val_loader, device)
            history.append([kind, e, tl, ta, vl, va])
            if vl < best_loss:
                best_loss, best = vl, copy.deepcopy(model.state_dict())
            print(kind, e, round(va, 4), flush=True)
        seconds = time.perf_counter()-start
        model.load_state_dict(best)
        loss, acc, y, p = epoch(model, test_loader, device)
        rows.append([kind, acc, f1_score(y,p,average="macro"), loss,
                     sum(v.numel() for v in model.parameters()), seconds])
        cm = confusion_matrix(y,p,labels=range(4))
        fig, ax = plt.subplots(figsize=(6,5))
        ax.imshow(cm,cmap="Blues")
        ax.set(xticks=range(4),yticks=range(4),xticklabels=NAMES,yticklabels=NAMES,
               xlabel="Predicted",ylabel="Actual",title=kind)
        for i in range(4):
            for j in range(4):
                ax.text(j,i,cm[i,j],ha="center",va="center")
        fig.tight_layout(); fig.savefig(OUT/f"confusion_{kind}.png"); plt.close(fig)
    for filename, header, records in [
        ("comparison.csv",["model","test_accuracy","macro_f1","test_loss","parameters","train_seconds"],rows),
        ("history.csv",["model","epoch","train_loss","train_accuracy","val_loss","val_accuracy"],history)]:
        with (OUT/filename).open("w",newline="") as f:
            w=csv.writer(f); w.writerow(header); w.writerows(records)
    delta = rows[2][1]-rows[1][1]
    (OUT/"ablation.txt").write_text(f"Gated minus ungated test accuracy: {delta*100:.2f} percentage points\n")
    fig,ax=plt.subplots()
    for kind in ("mean","cnn","gated"):
        h=np.array([v[1:] for v in history if v[0]==kind],float)
        ax.plot(h[:,0],h[:,4],label=kind)
    ax.set(xlabel="Epoch",ylabel="Validation accuracy"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT/"validation_accuracy.png"); plt.close(fig)
    fig,ax=plt.subplots()
    ax.bar([x[0] for x in rows],[x[1]*100 for x in rows])
    ax.set(ylabel="Test accuracy (%)",ylim=(0,100))
    fig.tight_layout(); fig.savefig(OUT/"ablation.png"); plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--full",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--train-file", type=Path)
    p.add_argument("--test-file", type=Path)
    args = p.parse_args()
    if bool(args.train_file) != bool(args.test_file):
        p.error("Supply both train and test files")
    main(args)
