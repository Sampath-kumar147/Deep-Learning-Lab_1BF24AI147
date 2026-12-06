import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
SEED = 42


class RNN:
    def __init__(self, inputs, hidden, classes, seed=SEED):
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.normal(size=(hidden, hidden)))
        self.p = {
            "Wx": rng.normal(0, 1/np.sqrt(inputs), (inputs, hidden)),
            "Wh": q * 0.9,
            "bh": np.zeros(hidden),
            "Wy": rng.normal(0, 1/np.sqrt(hidden), (hidden, classes)),
            "by": np.zeros(classes),
        }

    def forward(self, x, lengths):
        p = self.p
        h = np.zeros((len(x), x.shape[1]+1, len(p["bh"])))
        proposals = np.zeros_like(h[:,1:])
        for t in range(x.shape[1]):
            a = np.tanh(x[:,t] @ p["Wx"] + h[:,t] @ p["Wh"] + p["bh"])
            proposals[:,t] = a
            h[:,t+1] = np.where((t < lengths)[:,None], a, h[:,t])
        logits = h[:,-1] @ p["Wy"] + p["by"]
        logits -= logits.max(axis=1, keepdims=True)
        prob = np.exp(logits)
        prob /= prob.sum(axis=1, keepdims=True)
        return prob, h, proposals

    def loss_grad(self, x, lengths, y, backward=True):
        prob, h, proposals = self.forward(x, lengths)
        loss = -np.log(prob[np.arange(len(y)),y].clip(1e-15)).mean()
        if not backward:
            return loss, prob.argmax(1)
        p = self.p
        g = {name: np.zeros_like(v) for name,v in p.items()}
        d = prob.copy()
        d[np.arange(len(y)),y] -= 1
        d /= len(y)
        g["Wy"] = h[:,-1].T @ d
        g["by"] = d.sum(0)
        dh = d @ p["Wy"].T
        for t in range(x.shape[1]-1,-1,-1):
            mask = (t < lengths)[:,None]
            dz = dh * mask * (1-proposals[:,t]**2)
            g["Wx"] += x[:,t].T @ dz
            g["Wh"] += h[:,t].T @ dz
            g["bh"] += dz.sum(0)
            dh = dz @ p["Wh"].T + dh * ~mask
        return loss, g


def gradient_check():
    rng = np.random.default_rng(3)
    model = RNN(3,4,2)
    x = rng.normal(size=(2,4,3))
    lengths, y = np.array([4,2]), np.array([0,1])
    _, grads = model.loss_grad(x,lengths,y)
    rows = []
    eps = 1e-5
    for name, param in model.p.items():
        errors = []
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + eps
            plus = model.loss_grad(x,lengths,y,False)[0]
            param[idx] = old - eps
            minus = model.loss_grad(x,lengths,y,False)[0]
            param[idx] = old
            numerical = (plus-minus)/(2*eps)
            analytical = grads[name][idx]
            errors.append(abs(numerical-analytical)/max(1e-8,abs(numerical)+abs(analytical)))
        rows.append([name,len(errors),max(errors)])
    # Masked padding must not change the predictions.
    p = model.forward(x,lengths)[0]
    extended = np.concatenate([x,rng.normal(size=(2,2,3))],axis=1)
    np.testing.assert_allclose(p,model.forward(extended,lengths)[0],atol=1e-12)
    assert max(row[2] for row in rows) < 1e-4, rows
    return rows


def write_csv(name, header, rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)


def speaker_split(speakers, labels):
    unique = sorted(set(speakers.tolist()))
    if len(unique)<3:
        raise ValueError("At least three speakers are required for speaker-disjoint splits.")
    train = np.flatnonzero(~np.isin(speakers,unique[-2:]))
    val = np.flatnonzero(speakers==unique[-2])
    test = np.flatnonzero(speakers==unique[-1])
    for split in (train,val,test):
        if set(labels[split].tolist()) != set(range(10)):
            raise ValueError("Each speaker split must contain every digit.")
    return train,val,test


def batches(indices, rng=None, size=32):
    order = rng.permutation(indices) if rng is not None else indices
    for i in range(0,len(order),size):
        yield order[i:i+size]


def evaluate(model,x,lengths,y,indices):
    loss, actual, pred = 0., [], []
    for idx in batches(indices):
        l,p = model.loss_grad(x[idx,:lengths[idx].max()],lengths[idx],y[idx],False)
        loss += l*len(idx)
        actual.extend(y[idx]); pred.extend(p)
    return loss/len(indices), np.mean(np.array(actual)==pred), np.array(actual), np.array(pred)


def main(args):
    OUT.mkdir(exist_ok=True)
    rows = gradient_check()
    write_csv("gradient_check.csv",["parameter","elements_checked","max_relative_error"],rows)
    fig,ax=plt.subplots()
    ax.bar([r[0] for r in rows],[max(r[2],1e-16) for r in rows])
    ax.set(yscale="log",ylabel="Maximum relative error",title="BPTT numerical gradient check")
    fig.tight_layout(); fig.savefig(OUT/"gradient_check.png"); plt.close(fig)
    print("Numerical gradient check passed:",rows)
    if args.smoke:
        return
    if not args.mfcc.exists():
        from lab5.code.prepare_mfcc import prepare
        prepare(args.mfcc)
    with np.load(args.mfcc,allow_pickle=False) as data:
        x=data["X"].astype(np.float64)
        lengths=data["lengths"].astype(int)
        y=data["y"].astype(int)
        speakers=data["speakers"].astype(str)
    if x.ndim!=3 or not (len(x)==len(lengths)==len(y)==len(speakers)):
        raise ValueError("Expected X[N,T,F], lengths[N], y[N], speakers[N].")
    if not np.all((lengths>0)&(lengths<=x.shape[1])):
        raise ValueError("Invalid sequence lengths.")
    train,val,test=speaker_split(speakers,y)
    valid = np.arange(x.shape[1])[None,:] < lengths[:,None]
    frames=x[train][valid[train]]
    x=(x-frames.mean(0))/frames.std(0).clip(1e-6)
    x[~valid]=0
    model=RNN(x.shape[2],48,10)
    rng=np.random.default_rng(SEED)
    first={k:np.zeros_like(v) for k,v in model.p.items()}
    second={k:np.zeros_like(v) for k,v in model.p.items()}
    step=0
    history=[]
    best_loss=float("inf")
    for e in range(1,args.epochs+1):
        for idx in batches(train,rng):
            _,g=model.loss_grad(x[idx,:lengths[idx].max()],lengths[idx],y[idx])
            norm=np.sqrt(sum(np.sum(v*v) for v in g.values()))
            scale=min(1,5/(norm+1e-12))
            step+=1
            for k in model.p:
                d=g[k]*scale
                first[k]=.9*first[k]+.1*d
                second[k]=.999*second[k]+.001*d*d
                model.p[k]-=.002*(first[k]/(1-.9**step))/(np.sqrt(second[k]/(1-.999**step))+1e-8)
        tl,ta,_,_=evaluate(model,x,lengths,y,train)
        vl,va,_,_=evaluate(model,x,lengths,y,val)
        history.append([e,tl,ta,vl,va])
        if vl<best_loss:
            best_loss=vl; best_epoch=e; best={k:v.copy() for k,v in model.p.items()}
        print(f"Epoch {e}: train {ta:.3f}, val {va:.3f}",flush=True)
    model.p=best
    loss,acc,actual,pred=evaluate(model,x,lengths,y,test)
    write_csv("history.csv",["epoch","train_loss","train_accuracy","val_loss","val_accuracy"],history)
    write_csv("metrics.csv",["test_loss","test_accuracy","train_size","val_size","test_size","best_epoch"],[[loss,acc,len(train),len(val),len(test),best_epoch]])
    write_csv("speaker_split.csv",["split","speakers"],[[name,";".join(sorted(set(speakers[idx]))) ] for name,idx in [("train",train),("validation",val),("test",test)]])
    h=np.array(history)
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,a,b,title in [(axes[0],1,3,"Loss"),(axes[1],2,4,"Accuracy")]:
        ax.plot(h[:,0],h[:,a],label="Train")
        ax.plot(h[:,0],h[:,b],label="Validation")
        ax.set(xlabel="Epoch",title=title); ax.legend()
    fig.tight_layout(); fig.savefig(OUT/"training.png"); plt.close(fig)
    i=test[0]; n=lengths[i]
    prob,h,_=model.forward(x[i:i+1,:n],lengths[i:i+1])
    fig,axes=plt.subplots(2,1,figsize=(10,6))
    axes[0].imshow(x[i,:n].T,aspect="auto",cmap="coolwarm")
    axes[0].set(ylabel="MFCC coefficient",title=f"Spoken digit {y[i]}")
    im=axes[1].imshow(h[0,1:].T,aspect="auto",cmap="coolwarm",vmin=-1,vmax=1)
    axes[1].set(xlabel="Time frame",ylabel="Hidden unit",title=f"Hidden-state evolution (prediction {prob.argmax()})")
    fig.colorbar(im,ax=axes[1])
    fig.tight_layout(); fig.savefig(OUT/"hidden_states.png"); plt.close(fig)
    cm=np.zeros((10,10),int)
    np.add.at(cm,(actual,pred),1)
    np.savetxt(OUT/'confusion_matrix.csv',cm,fmt='%d',delimiter=',')
    fig,ax=plt.subplots(figsize=(6,5))
    ax.imshow(cm,cmap="Blues")
    ax.set(xticks=range(10),yticks=range(10),xlabel="Predicted digit",ylabel="Actual digit")
    for i in range(10):
        for j in range(10):
            ax.text(j,i,cm[i,j],ha="center",va="center")
    fig.tight_layout(); fig.savefig(OUT/"confusion_matrix.png"); plt.close(fig)
    print(f"Test accuracy: {acc:.2%}")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--mfcc",type=Path,default=ROOT/"other"/"data"/"mfcc.npz")
    p.add_argument("--epochs",type=int,default=20)
    args=p.parse_args()
    if args.epochs<1:
        p.error("--epochs must be positive")
    main(args)
