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
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
SEED = 42
KINDS = {"SimpleRNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}


def count(model):
    return sum(p.numel() for p in model.parameters())


def memory_data(n, length, seed):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0,2,(n,),generator=g)
    x = torch.randn(n,length,2,generator=g)*0.5
    x[:,:,1] = 0
    x[:,0,0] = y.float()*2-1
    x[:,0,1] = 1
    return TensorDataset(x,y)


class MemoryModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.recurrent = KINDS[kind](2,32,batch_first=True)
        self.head = nn.Linear(32,2)

    def forward(self,x):
        output,_ = self.recurrent(x)
        return self.head(output[:,-1])


class SentimentModel(nn.Module):
    def __init__(self,vocab_size,kind,layers=1,bidirectional=False):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,64,padding_idx=0)
        self.recurrent=KINDS[kind](64,48,num_layers=layers,batch_first=True,
                                  bidirectional=bidirectional)
        self.directions=2 if bidirectional else 1
        self.head=nn.Linear(48*self.directions,2)

    def forward(self,x,lengths):
        packed=pack_padded_sequence(self.embedding(x),lengths.cpu(),
                                    batch_first=True,enforce_sorted=False)
        _,state=self.recurrent(packed)
        h=state[0] if isinstance(state,tuple) else state
        # Last layer only. For bidirectional models keep both directions.
        return self.head(h[-self.directions:].transpose(0,1).reshape(len(x),-1))


def batch_loader(data,shuffle=False):
    return DataLoader(data,batch_size=64,shuffle=shuffle,
                      generator=torch.Generator().manual_seed(SEED))


def epoch(model,loader,device,opt=None,clip=1.0):
    model.train(opt is not None)
    loss_sum=correct=n=0
    norms=[]; clipped=0
    with torch.set_grad_enabled(opt is not None):
        for *inputs,y in loader:
            y=y.to(device)
            inputs=[v.to(device) for v in inputs]
            if opt is not None:
                opt.zero_grad()
            logits=model(*inputs)
            loss=nn.functional.cross_entropy(logits,y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            if opt is not None:
                loss.backward()
                norm=nn.utils.clip_grad_norm_(model.parameters(),clip if clip is not None else float("inf"),
                                              error_if_nonfinite=True)
                norms.append(float(norm))
                clipped += int(clip is not None and float(norm)>clip)
                opt.step()
            n+=len(y)
            loss_sum+=loss.item()*len(y)
            correct+=(logits.argmax(1)==y).sum().item()
    return loss_sum/n,correct/n,float(np.mean(norms)) if norms else 0,clipped


def fit(model,datasets,epochs,device,name,history,clip=1.0):
    model=model.to(device)
    tr,va,te=[batch_loader(d,i==0) for i,d in enumerate(datasets)]
    opt=torch.optim.Adam(model.parameters(),lr=.002)
    best_loss=float("inf"); start=time.perf_counter()
    for e in range(1,epochs+1):
        tl,ta,gn,nc=epoch(model,tr,device,opt,clip)
        vl,acc,_,_=epoch(model,va,device)
        history.append([name,e,tl,ta,vl,acc,gn,nc])
        if vl<best_loss:
            best_loss=vl
            best=copy.deepcopy(model.state_dict())
        print(f"{name} epoch {e}: validation {acc:.3f}",flush=True)
    if device.type=="cuda":
        torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    model.load_state_dict(best)
    loss,acc,_,_=epoch(model,te,device)
    return [name,acc,loss,count(model),seconds]


def state_gradients(model,x,y):
    # Unroll one step at a time to measure dL/dh_t for every hidden state.
    model.eval()
    state=None; hidden=[]
    model.zero_grad(set_to_none=True)
    for t in range(x.shape[1]):
        _,state=model.recurrent(x[:,t:t+1],state)
        h=state[0] if isinstance(state,tuple) else state
        h.retain_grad()
        hidden.append(h)
    loss=nn.functional.cross_entropy(model.head(hidden[-1][-1]),y)
    loss.backward()
    return [float(h.grad.norm()) if h.grad is not None else 0. for h in hidden]


def gradient_stress():
    # A one-unit linear recurrent chain: h_t = w * h_(t-1).
    # The same loss and start state isolate recurrent gain.
    rows=[]
    for gain in (.7,1.0,1.2):
        w=torch.tensor(gain,dtype=torch.float64,requires_grad=True)
        h=torch.tensor(1.0,dtype=torch.float64,requires_grad=True)
        states=[h]
        for _ in range(40):
            h=w*h; h.retain_grad(); states.append(h)
        h.backward()
        for t,s in enumerate(states):
            rows.append([gain,t,float(s.grad.abs())])
    write("gradient_gain.csv",["gain","time","hidden_gradient"],rows)
    fig,ax=plt.subplots()
    for gain in (.7,1.,1.2):
        a=np.array([row[1:] for row in rows if row[0]==gain])
        ax.semilogy(a[:,0],a[:,1],label=f"gain={gain}")
    ax.set(xlabel="Time step",ylabel="Absolute gradient",title="Linear recurrent chain")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT/"gradient_gain.png"); plt.close(fig)
    # Same exploding-gradient example, same weights, with/without clipping.
    clipping=[]
    for clip in (None,1.0):
        w=nn.Parameter(torch.tensor(1.2,dtype=torch.float64))
        before=float(w.detach())
        h=torch.tensor(1.,dtype=torch.float64)
        for _ in range(40):
            h=w*h
        h.backward()
        pre=float(w.grad.abs())
        if clip is not None:
            nn.utils.clip_grad_norm_([w],clip)
        post=float(w.grad.abs())
        with torch.no_grad():
            w-=.01*w.grad
        clipping.append(["unclipped" if clip is None else "clipped",pre,post,before,float(w.detach())])
    write("clipping_stress.csv",["setting","norm_before","norm_after","weight_before","weight_after"],clipping)
    fig,ax=plt.subplots()
    ax.bar(["Unclipped","Clipped"],[v[2] for v in clipping])
    ax.set(yscale="log",ylabel="Gradient norm after clipping",title="Same recurrent chain, threshold 1")
    fig.tight_layout(); fig.savefig(OUT/"gradient_clipping.png"); plt.close(fig)


def write(filename,header,rows):
    with (OUT/filename).open("w",newline="") as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)


def memory_experiments(args,device):
    sizes=(1024,256,256) if not args.full else (4096,1024,1024)
    epochs=6 if not args.full else 15
    rows,history,grads=[],[],[]
    for length in (10,40,80):
        data=[memory_data(n,length,SEED+i) for i,n in enumerate(sizes)]
        for kind in KINDS:
            torch.manual_seed(SEED)
            model=MemoryModel(kind)
            name=f"{kind}_{length}"
            rows.append([length,kind,*fit(model,data,epochs,device,name,history)[1:]])
            x,y=next(iter(batch_loader(data[1])))
            norms=state_gradients(model,x[:16].to(device),y[:16].to(device))
            grads.extend([length,kind,t+1,n] for t,n in enumerate(norms))
    write("memory_comparison.csv",["length","model","test_accuracy","test_loss","parameters","train_seconds"],rows)
    write("memory_history.csv",["model","epoch","train_loss","train_accuracy","val_loss","val_accuracy","mean_preclip_norm","clipped_batches"],history)
    write("memory_hidden_gradients.csv",["length","model","time","gradient_norm"],grads)
    fig,ax=plt.subplots()
    for kind in KINDS:
        a=[row for row in rows if row[1]==kind]
        ax.plot([r[0] for r in a],[r[2]*100 for r in a],marker="o",label=kind)
    ax.set(xlabel="Sequence length",ylabel="Test accuracy (%)",ylim=(0,100),title="Recall the first bit")
    ax.axhline(50,ls="--",color="gray",label="Chance"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT/"memory_accuracy.png"); plt.close(fig)
    fig,ax=plt.subplots()
    for kind in KINDS:
        a=[row for row in grads if row[0]==80 and row[1]==kind]
        ax.semilogy([r[2] for r in a],[max(r[3],1e-30) for r in a],label=kind)
    ax.set(xlabel="Time step",ylabel="Hidden-state gradient norm",title="Trained models, length 80")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT/"memory_gradients.png"); plt.close(fig)
    # Compare clipping and no clipping with the same initialization and data.
    data=[memory_data(n,40,SEED+i) for i,n in enumerate(sizes)]
    ch=[]; cr=[]
    for name,clip in [("unclipped",None),("clipped",1.0)]:
        torch.manual_seed(SEED)
        cr.append(fit(MemoryModel("SimpleRNN"),data,epochs,device,name,ch,clip))
    write("clipping_comparison.csv",["model","test_accuracy","test_loss","parameters","train_seconds"],cr)
    write("clipping_history.csv",["model","epoch","train_loss","train_accuracy","val_loss","val_accuracy","mean_preclip_norm","clipped_batches"],ch)


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?",text.lower().replace("<br />"," "))


def text_data(data,vocab):
    ids=[]; lengths=[]
    for text in data["text"]:
        seq=[vocab.get(w,1) for w in tokenize(text)[:128]] or [1]
        lengths.append(len(seq))
        ids.append(seq+[0]*(128-len(seq)))
    return TensorDataset(torch.tensor(ids),torch.tensor(lengths),torch.tensor(data["label"],dtype=torch.long))


def sentiment_experiments(args,device):
    if args.train_file and args.test_file:
        import pandas as pd
        from sklearn.model_selection import train_test_split
        a=pd.read_parquet(args.train_file)
        b=pd.read_parquet(args.test_file)
        ntr,nval,nte,epochs=(20000,5000,25000,8) if args.full else (2000,500,1000,3)
        ids,vi=train_test_split(np.arange(len(a)),test_size=nval,stratify=a["label"],random_state=SEED)
        if len(ids)>ntr:
            ids,_=train_test_split(ids,train_size=ntr,stratify=a["label"].to_numpy()[ids],random_state=SEED)
        ti=np.arange(len(b))
        if len(ti)>nte:
            ti,_=train_test_split(ti,train_size=nte,stratify=b["label"],random_state=SEED)
        train=a.iloc[ids].to_dict("list")
        val=a.iloc[vi].to_dict("list")
        test=b.iloc[ti].to_dict("list")
    else:
        from datasets import load_dataset
        data=load_dataset("stanfordnlp/imdb",cache_dir=str(ROOT/"other"/"data"))
        ntr,nval,nte,epochs=(20000,5000,25000,8) if args.full else (4000,1000,1000,4)
        split=data["train"].train_test_split(test_size=nval,stratify_by_column="label",seed=SEED)
        train=split["train"].shuffle(seed=SEED).select(range(ntr))
        val=split["test"]
        test=data["test"].shuffle(seed=SEED).select(range(nte))
    counts=Counter(w for s in train["text"] for w in tokenize(s))
    vocab={w:i+2 for i,(w,_) in enumerate(counts.most_common(15000))}
    ds=[text_data(s,vocab) for s in (train,val,test)]
    configs=[("SimpleRNN",1,False),("LSTM",1,False),("GRU",1,False),
             ("LSTM",2,False),("LSTM",1,True)]
    names=["SimpleRNN","LSTM","GRU","Stacked LSTM","Bidirectional LSTM"]
    rows=[]; history=[]
    for name,(kind,layers,bi) in zip(names,configs):
        torch.manual_seed(SEED)
        model=SentimentModel(len(vocab)+2,kind,layers,bi)
        rows.append(fit(model,ds,epochs,device,name,history))
    write("sentiment_comparison.csv",["model","test_accuracy","test_loss","parameters","train_seconds"],rows)
    write("sentiment_history.csv",["model","epoch","train_loss","train_accuracy","val_loss","val_accuracy","mean_preclip_norm","clipped_batches"],history)
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    for ax,col,title in zip(axes,[1,3,4],["Test accuracy","Parameters","Training seconds"]):
        ax.barh(names,[r[col]*100 if col==1 else r[col] for r in rows])
        ax.set_title(title)
        if col==1: ax.set_xlim(0,100)
    fig.tight_layout(); fig.savefig(OUT/"sentiment_comparison.png"); plt.close(fig)
    fig,ax=plt.subplots()
    for name in names:
        h=np.array([row[1:] for row in history if row[0]==name])
        ax.plot(h[:,0],h[:,4],label=name)
    ax.set(xlabel="Epoch",ylabel="Validation accuracy"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/"sentiment_curves.png"); plt.close(fig)


def smoke():
    torch.manual_seed(SEED)
    x=torch.tensor([[2,3,0,0],[4,5,6,0]])
    lengths=torch.tensor([2,3])
    for kind,layers,bi in [("SimpleRNN",1,False),("LSTM",2,False),("GRU",1,False),("LSTM",1,True)]:
        model=SentimentModel(12,kind,layers,bi).eval()
        pred=model(x,lengths)
        torch.testing.assert_close(pred,model(nn.functional.pad(x,(0,5)),lengths))
        pred.sum().backward()
        assert model.embedding.weight.grad[0].abs().sum()==0
    x,y=memory_data(4,8,SEED).tensors
    for kind in KINDS:
        model=MemoryModel(kind)
        g=state_gradients(model,x,y)
        assert len(g)==8 and np.isfinite(g).all() and g[-1]>0
    print("Masking, shape and recurrent gradient checks passed.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--part",choices=["all","memory","sentiment"],default="all")
    p.add_argument("--full",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--train-file", type=Path)
    p.add_argument("--test-file", type=Path)
    args=p.parse_args()
    if bool(args.train_file)!=bool(args.test_file):
        p.error("Supply both train and test files")
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(min(2 if args.train_file else 4,torch.get_num_threads()))
    smoke()
    gradient_stress()
    if not args.smoke:
        # CPU is used as the default for reproducible timing and packed sequences.
        device=torch.device("cpu")
        if args.part in ("all","memory"):
            memory_experiments(args,device)
        if args.part in ("all","sentiment"):
            sentiment_experiments(args,device)
