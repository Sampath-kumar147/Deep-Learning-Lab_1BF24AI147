"""Lab 03: residual CNNs, regularization, transfer learning and Grad-CAM."""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

OUT = Path(__file__).resolve().parent.parent / "output"
SEED = 42
CLASSES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]
MEAN, STD = (0.485,0.456,0.406), (0.229,0.224,0.225)
CONFIGS = [
    ("plain", False, False, False),
    ("residual", True, False, False),
    ("residual_aug", True, True, False),
    ("residual_bn", True, False, True),
    ("residual_aug_bn", True, True, True),
    ("frozen", None, True, None),
    ("partial", None, True, None),
]


class Block(nn.Module):
    def __init__(self, channels, residual, bn):
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Conv2d(channels,channels,3,padding=1,bias=not bn)
        self.conv2 = nn.Conv2d(channels,channels,3,padding=1,bias=not bn)
        self.bn1 = nn.BatchNorm2d(channels) if bn else nn.Identity()
        self.bn2 = nn.BatchNorm2d(channels) if bn else nn.Identity()
        self.relu = nn.ReLU(inplace=False)

    def forward(self,x):
        y = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
        return self.relu(y+x if self.residual else y)


class SmallCNN(nn.Module):
    def __init__(self,residual,bn):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3,32,3,padding=1,bias=not bn),
                                  nn.BatchNorm2d(32) if bn else nn.Identity(),nn.ReLU())
        self.block1 = Block(32,residual,bn)
        self.down = nn.Sequential(nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1,bias=not bn),
                                  nn.BatchNorm2d(64) if bn else nn.Identity(),nn.ReLU())
        self.block2 = Block(64,residual,bn)
        self.block3 = Block(64,residual,bn)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,10))

    def forward(self,x):
        x = self.block1(self.stem(x))
        return self.head(self.block3(self.block2(self.down(x))))


def transfer_model(partial, pretrained=True):
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    for p in model.features.parameters():
        p.requires_grad = False
    # Identical classifier and initialization for the two transfer trials.
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features,10)
    if partial:
        for p in model.features[-3:].parameters():
            p.requires_grad = True
    return model


def training_mode(model, name):
    model.train()
    if name in ("frozen","partial"):
        # Frozen backbone BN running statistics must not drift.
        model.features.eval()
        if name == "partial":
            model.features[-3:].train()


def param_count(model, trainable=False):
    return sum(p.numel() for p in model.parameters() if not trainable or p.requires_grad)


def split_indices(targets, train_per_class, val_per_class, test_targets, test_per_class):
    rng = np.random.default_rng(SEED)
    targets, test_targets = np.asarray(targets), np.asarray(test_targets)
    train, val, test = [], [], []
    for c in range(10):
        idx = rng.permutation(np.flatnonzero(targets==c))
        if len(idx)<train_per_class+val_per_class:
            raise ValueError("Insufficient training examples")
        train.extend(idx[:train_per_class])
        val.extend(idx[train_per_class:train_per_class+val_per_class])
        test.extend(rng.permutation(np.flatnonzero(test_targets==c))[:test_per_class])
    return [rng.permutation(a).tolist() for a in (train,val,test)]


class SubsetImages(Dataset):
    def __init__(self, base, indices, transform):
        self.base, self.indices, self.transform = base, indices, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self,i):
        x,y = self.base[self.indices[i]]
        return self.transform(x),y


def preprocessing(aug, transfer):
    ops = [transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip()] if aug else []
    if transfer:
        ops.append(transforms.Resize(96,antialias=True))
    return transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize(MEAN,STD)])


def make_loaders(train,test,idx,aug,transfer):
    subsets = [SubsetImages(base,i,preprocessing(aug and j==0,transfer))
               for j,(base,i) in enumerate(zip((train,train,test),idx))]
    return [DataLoader(ds,batch_size=64,shuffle=j==0,num_workers=0,
                       generator=torch.Generator().manual_seed(SEED))
            for j,ds in enumerate(subsets)]


def epoch(model,loader,device,name,optimizer=None):
    if optimizer is None:
        model.eval()
    else:
        training_mode(model,name)
    loss_sum = correct = count = 0
    ys, ps = [], []
    with torch.set_grad_enabled(optimizer is not None):
        for x,y in loader:
            x,y = x.to(device),y.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits,y)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            pred = logits.argmax(dim=1)
            count += len(y)
            correct += (pred==y).sum().item()
            loss_sum += loss.item()*len(y)
            ys.extend(y.detach().cpu().tolist())
            ps.extend(pred.detach().cpu().tolist())
    return loss_sum/count,correct/count,ys,ps


def grad_cam(model,layer,x,target=None):
    """Grad-CAM for predicted class (or an explicitly supplied target)."""
    captured = []
    hook = layer.register_forward_hook(lambda m,i,o: captured.append(o))
    try:
        model.eval()
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            logits = model(x)
            a = captured[-1]
            pred = int(logits.argmax(1).item())
            target = pred if target is None else int(target)
            g = torch.autograd.grad(logits[0,target],a)[0]
            cam = (g.mean(dim=(2,3),keepdim=True)*a).sum(1,keepdim=True).relu()
            cam = nn.functional.interpolate(cam,x.shape[-2:],mode="bilinear",align_corners=False)
            cam = cam[0,0]
            cam = cam / cam.max().clamp_min(1e-8)
        return cam.detach().cpu().numpy(),pred
    finally:
        hook.remove()


def image_array(x):
    x = x.detach().cpu()*torch.tensor(STD)[:,None,None]+torch.tensor(MEAN)[:,None,None]
    return x.permute(1,2,0).clamp(0,1).numpy()


def explain(model,loader,device,name):
    model.eval()
    x,y = next(iter(loader))
    early = model.features[1] if name in ("frozen","partial") else model.stem
    last = model.features[-1] if name in ("frozen","partial") else model.block3
    maps=[]
    h=early.register_forward_hook(lambda m,i,o: maps.append(o.detach().cpu()))
    try:
        with torch.no_grad():
            model(x[:1].to(device))
    finally:
        h.remove()
    a = maps[0][0]
    n = min(16,len(a))
    fig,axes=plt.subplots(4,4,figsize=(8,8))
    for i,ax in enumerate(axes.flat):
        if i<n:
            ax.imshow(a[i],cmap="viridis")
            ax.set_title(f"Channel {i+1}",fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{name}: early feature maps")
    fig.tight_layout(); fig.savefig(OUT/f"feature_maps_{name}.png",dpi=150); plt.close(fig)
    fig,axes=plt.subplots(3,4,figsize=(12,9))
    for i in range(4):
        cam,pred = grad_cam(model,last,x[i:i+1].to(device))
        img = image_array(x[i])
        axes[0,i].imshow(img); axes[0,i].set_title(f"True: {CLASSES[int(y[i])]}")
        axes[1,i].imshow(cam,cmap="jet",vmin=0,vmax=1); axes[1,i].set_title("Grad-CAM")
        axes[2,i].imshow(img); axes[2,i].imshow(cam,cmap="jet",alpha=.45,vmin=0,vmax=1)
        axes[2,i].set_title(f"Pred: {CLASSES[pred]}")
        for ax in axes[:,i]:
            ax.axis("off")
    fig.suptitle(f"{name}: predicted-class Grad-CAM")
    fig.tight_layout(); fig.savefig(OUT/f"gradcam_{name}.png",dpi=150); plt.close(fig)


def smoke():
    torch.manual_seed(SEED)
    x=torch.randn(2,3,32,32)
    a,b=SmallCNN(False,False),SmallCNN(True,False)
    assert param_count(a)==param_count(b)
    assert a(x).shape==b(x).shape==(2,10)
    block=Block(4,True,False)
    for p in block.parameters():
        nn.init.zeros_(p)
    z=torch.randn(1,4,8,8)
    torch.testing.assert_close(block(z),z.relu())
    f,p=transfer_model(False,False),transfer_model(True,False)
    assert all(not v.requires_grad for v in f.features.parameters())
    assert param_count(p,True)>param_count(f,True)
    training_mode(f,"frozen")
    assert not f.features.training and f.classifier.training
    training_mode(p,"partial")
    assert not p.features[0].training and p.features[-1].training
    cam,_=grad_cam(f,f.features[-1],torch.randn(1,3,96,96))
    assert cam.shape==(96,96) and np.isfinite(cam).all() and 0<=cam.min()<=cam.max()<=1.00001
    print("Smoke checks passed: residual identity, shapes, parameter parity, freeze policy and Grad-CAM")


def main(args):
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    smoke()
    if args.smoke:
        return
    device=torch.device(args.device if args.device!="auto" else
                        "cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")
    train=datasets.CIFAR10(root=args.data,train=True,download=True)
    test=datasets.CIFAR10(root=args.data,train=False,download=True)
    counts=(200,50,50) if args.mode=="quick" else (1000,200,200)
    idx=split_indices(train.targets,counts[0],counts[1],test.targets,counts[2])
    epochs=args.epochs if args.epochs else (3 if args.mode=="quick" else 10)
    summary,history=[],[]
    for name,residual,aug,bn in CONFIGS:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        is_transfer=name in ("frozen","partial")
        model=(transfer_model(name=="partial") if is_transfer else SmallCNN(residual,bn)).to(device)
        loaders=make_loaders(train,test,idx,aug,is_transfer)
        if is_transfer:
            groups=[{"params":model.classifier.parameters(),"lr":1e-3}]
            if name=="partial":
                groups.append({"params":model.features[-3:].parameters(),"lr":1e-4})
            optimizer=torch.optim.Adam(groups)
        else:
            optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
        best_loss=float("inf")
        start=time.perf_counter()
        for e in range(1,epochs+1):
            tl,ta,_,_=epoch(model,loaders[0],device,name,optimizer)
            vl,va,_,_=epoch(model,loaders[1],device,name)
            history.append([name,e,tl,ta,vl,va])
            print(f"{name} {e}/{epochs} train={ta:.3f} val={va:.3f}",flush=True)
            if vl<best_loss:
                best_loss,best_acc,best_epoch=vl,va,e
                best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(best)
        test_loss,test_acc,ys,ps=epoch(model,loaders[2],device,name)
        cm=confusion_matrix(ys,ps,labels=list(range(10)))
        np.savetxt(OUT/f"confusion_{name}.csv",cm,fmt="%d",delimiter=",")
        report=classification_report(ys,ps,labels=list(range(10)),target_names=CLASSES,output_dict=True,zero_division=0)
        (OUT/f"classification_{name}.json").write_text(json.dumps(report,indent=2))
        summary.append(dict(model=name,best_epoch=best_epoch,val_loss=best_loss,val_accuracy=best_acc,
                            test_loss=test_loss,test_accuracy=test_acc,total_params=param_count(model),
                            trainable_params=param_count(model,True),seconds=time.perf_counter()-start))
        if name in ("residual_aug_bn","frozen","partial"):
            explain(model,loaders[2],device,name)
        if name=="partial":
            fig,ax=plt.subplots(figsize=(8,7))
            im=ax.imshow(cm,cmap="Blues"); fig.colorbar(im,ax=ax)
            ax.set(xticks=range(10),yticks=range(10),xticklabels=CLASSES,yticklabels=CLASSES,
                   xlabel="Predicted",ylabel="Actual",title="Partial fine-tuning: confusion matrix")
            plt.setp(ax.get_xticklabels(),rotation=45,ha="right")
            for i in range(10):
                for j in range(10):
                    ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
            fig.tight_layout(); fig.savefig(OUT/"confusion_partial.png",dpi=150); plt.close(fig)
    with (OUT/"history.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["model","epoch","train_loss","train_accuracy","val_loss","val_accuracy"]); w.writerows(history)
    with (OUT/"comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    (OUT/"metrics.json").write_text(json.dumps(dict(mode=args.mode,seed=SEED,device=str(device),
        train_size=len(idx[0]),validation_size=len(idx[1]),test_size=len(idx[2]),epochs=epochs,models=summary),indent=2))
    groups=[("plain","residual"),("residual","residual_aug","residual_bn","residual_aug_bn"),("frozen","partial")]
    names=["plain_vs_residual","augmentation_batchnorm","transfer_learning"]
    for group,file in zip(groups,names):
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for name in group:
            a=np.asarray([row[1:] for row in history if row[0]==name],float)
            axes[0].plot(a[:,0],a[:,4],marker="o",label=name)
            axes[1].plot(a[:,0],a[:,3],marker="o",label=name)
        for ax,title in zip(axes,["Validation accuracy","Validation loss"]):
            ax.set(xlabel="Epoch",title=title); ax.legend(fontsize=8); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(OUT/f"{file}.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    ax.barh([s["model"] for s in summary],[s["test_accuracy"]*100 for s in summary])
    ax.set(xlabel="Held-out test accuracy (%)",xlim=(0,100),title="CIFAR-10 comparison")
    fig.tight_layout(); fig.savefig(OUT/"test_accuracy.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    t=[s for s in summary if s["model"] in ("frozen","partial")]
    ax.bar([s["model"] for s in t],[s["trainable_params"] for s in t])
    ax.set(ylabel="Trainable parameters",title="Transfer learning parameter comparison")
    fig.tight_layout(); fig.savefig(OUT/"trainable_parameters.png",dpi=150); plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["quick","full"],default="quick")
    p.add_argument("--epochs",type=int)
    p.add_argument("--data",default=str(Path(__file__).resolve().parent.parent / "other" / "data"))
    p.add_argument("--device",choices=["auto","cpu","cuda","mps"],default="auto")
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.epochs is not None and args.epochs<1:
        p.error("--epochs must be positive")
    main(args)
