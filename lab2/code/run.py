"""Program 2: NumPy spatial operations, Hugging Face Hub, CIFAR-10 CNN."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "output"
DATASET = "uoft-cs/cifar10"
MODEL = "google/vit-base-patch16-224"


def _output_shape(image, kernel, stride, padding):
    if image.ndim != 2 or kernel.ndim != 2:
        raise ValueError("Expected two-dimensional arrays")
    if stride < 1 or padding < 0 or min(kernel.shape) < 1:
        raise ValueError("Invalid stride, padding or kernel")
    h, w = ((n + 2 * padding - k) // stride + 1
            for n, k in zip(image.shape, kernel.shape))
    if min(h, w) < 1:
        raise ValueError("Kernel exceeds padded input")
    return h, w


def convolution(image, kernel, stride=1, padding=0):
    """CNN-style cross-correlation, without flipping the kernel."""
    image, kernel = np.asarray(image, float), np.asarray(kernel, float)
    h, w = _output_shape(image, kernel, stride, padding)
    padded = np.pad(image, padding, mode="constant")
    kh, kw = kernel.shape
    result = np.empty((h, w))
    for i in range(h):
        for j in range(w):
            window = padded[i*stride:i*stride+kh, j*stride:j*stride+kw]
            result[i, j] = np.sum(window * kernel)
    return result


def max_pooling(image, size=2, stride=2, padding=0):
    image = np.asarray(image, float)
    if size < 1:
        raise ValueError("Pooling size must be positive")
    h, w = _output_shape(image, np.ones((size, size)), stride, padding)
    padded = np.pad(image, padding, mode="constant", constant_values=-np.inf)
    return np.array([[np.max(padded[i*stride:i*stride+size,
                                   j*stride:j*stride+size])
                      for j in range(w)] for i in range(h)])


def self_test():
    a = np.arange(1, 17).reshape(4, 4)
    np.testing.assert_array_equal(convolution(a, np.ones((2, 2))),
                                  [[14,18,22],[30,34,38],[46,50,54]])
    np.testing.assert_array_equal(max_pooling(a), [[6,8],[14,16]])
    assert convolution(a, np.ones((3, 3)), padding=1).shape == (4, 4)
    assert convolution(a, np.ones((3, 3)), stride=2).shape == (1, 1)
    np.testing.assert_array_equal(max_pooling(-a, padding=1, stride=2),
                                  [[-1,-2,-4],[-5,-6,-8],[-13,-14,-16]])
    print("Five NumPy checks passed")


def plot_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def spatial_demo():
    OUT.mkdir(parents=True, exist_ok=True)
    plt = plot_setup()
    image = np.zeros((12, 12))
    image[3:9, 3:9] = 1
    edge = np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
    conv = convolution(image, edge, padding=1)
    pool = max_pooling(conv)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, arr, title in zip(axes, [image, conv, pool],
                              ["Input", "Sobel convolution", "2x2 max-pool"]):
        ax.imshow(arr, cmap="gray")
        ax.set_title(f"{title} {arr.shape}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "convolution_pooling.png", dpi=150)
    plt.close(fig)
    rows = []
    fig, axes = plt.subplots(3, 3, figsize=(10, 9))
    settings = [(k,1,0) for k in [1,3,5]] + [(3,s,1) for s in [1,2,3]] + [(3,1,p) for p in [0,1,2]]
    for ax, (k,s,p) in zip(axes.flat, settings):
        result = convolution(image, np.ones((k,k))/(k*k), s, p)
        rows.append([k,s,p,*result.shape,float(result.mean())])
        ax.imshow(result, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"K={k}, S={s}, P={p} | {result.shape}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "kernel_stride_padding.png", dpi=150)
    plt.close(fig)
    with (OUT / "spatial_results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kernel","stride","padding","height","width","mean"])
        writer.writerows(rows)


def hub_demo():
    from huggingface_hub import HfApi, hf_hub_download
    from datasets import load_dataset
    OUT.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    info = api.model_info(MODEL)
    card = Path(hf_hub_download(MODEL, "README.md")).read_text(encoding="utf-8")
    ds = load_dataset(DATASET)
    metadata = {"model": MODEL, "task": info.pipeline_tag, "library": info.library_name,
                "model_card_excerpt": card[:1500], "dataset": DATASET,
                "splits": {k: len(v) for k,v in ds.items()},
                "classes": ds["train"].features["label"].names}
    (OUT / "hub_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({k:v for k,v in metadata.items() if k!="model_card_excerpt"}, indent=2))
    return ds


def train(args, ds):
    import torch
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    from sklearn.metrics import confusion_matrix, classification_report
    plt = plot_setup()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    classes = ds["train"].features["label"].names
    split = ds["train"].train_test_split(test_size=5000, seed=42, stratify_by_column="label")
    train_data, val_data, test_data = split["train"], split["test"], ds["test"]
    if args.mode == "quick":
        train_data = train_data.shuffle(seed=42).select(range(10000))
        val_data = val_data.shuffle(seed=42).select(range(2000))
        test_data = test_data.shuffle(seed=42).select(range(2000))

    class Images(Dataset):
        def __init__(self, data):
            self.data = data
        def __len__(self):
            return len(self.data)
        def __getitem__(self, i):
            row = self.data[int(i)]
            x = np.asarray(row["img"].convert("RGB"), dtype=np.float32)/255.0
            return torch.from_numpy(((x-0.5)/0.5).transpose(2,0,1).copy()), row["label"]

    loaders = [DataLoader(Images(d), batch_size=128, shuffle=(i==0), num_workers=0,
                          generator=torch.Generator().manual_seed(42))
               for i,d in enumerate([train_data,val_data,test_data])]
    model = nn.Sequential(nn.Conv2d(3,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Flatten(), nn.Linear(64*8*8,128), nn.ReLU(),
                          nn.Linear(128,10)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    def epoch(loader, training=False):
        model.train(training)
        loss_sum = correct = total = 0
        targets, predictions = [], []
        with torch.set_grad_enabled(training):
            for x,y in loader:
                x,y = x.to(device), y.to(device)
                if training:
                    optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits,y)
                if training:
                    loss.backward()
                    optimizer.step()
                pred = logits.argmax(1)
                total += len(y)
                loss_sum += loss.item()*len(y)
                correct += (pred==y).sum().item()
                targets.extend(y.cpu().tolist())
                predictions.extend(pred.cpu().tolist())
        return loss_sum/total, correct/total, targets, predictions

    history = []
    best_loss = float("inf")
    for e in range(args.epochs or (5 if args.mode=="quick" else 15)):
        tl,ta,_,_ = epoch(loaders[0], True)
        vl,va,_,_ = epoch(loaders[1])
        history.append([e+1,tl,ta,vl,va])
        print(f"Epoch {e+1}: train acc={ta:.4f}, val acc={va:.4f}", flush=True)
        if vl < best_loss:
            best_loss = vl
            best_epoch = e+1
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    loss, acc, y, pred = epoch(loaders[2])
    with (OUT/"training_history.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["epoch","train_loss","train_accuracy","val_loss","val_accuracy"]); w.writerows(history)
    metrics = {"mode":args.mode,"seed":42,"device":str(device),"best_epoch":best_epoch,
               "train_size":len(train_data),"validation_size":len(val_data),"test_size":len(test_data),
               "test_loss":loss,"test_accuracy":acc,"parameters":sum(p.numel() for p in model.parameters()),
               "classification_report":classification_report(y,pred,labels=list(range(10)),target_names=classes,output_dict=True,zero_division=0)}
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2))
    h=np.asarray(history)
    fig, axes=plt.subplots(1,2,figsize=(10,4))
    for ax, a,b,title in [(axes[0],1,3,"Loss"),(axes[1],2,4,"Accuracy")]:
        ax.plot(h[:,0],h[:,a],label="Train"); ax.plot(h[:,0],h[:,b],label="Validation")
        ax.set(xlabel="Epoch",title=title); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT/"training_curves.png",dpi=150); plt.close(fig)
    cm=confusion_matrix(y,pred,labels=list(range(10)))
    fig,ax=plt.subplots(figsize=(8,7))
    im=ax.imshow(cm,cmap="Blues"); fig.colorbar(im,ax=ax)
    ax.set(xticks=range(10),yticks=range(10),xticklabels=classes,yticklabels=classes,
           xlabel="Predicted",ylabel="Actual",title="CIFAR-10 test confusion matrix")
    plt.setp(ax.get_xticklabels(),rotation=45,ha="right")
    for i in range(10):
        for j in range(10):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    fig.tight_layout(); fig.savefig(OUT/"confusion_matrix.png",dpi=150); plt.close(fig)
    fig,axes=plt.subplots(3,4,figsize=(10,8))
    x,_=next(iter(loaders[2]))
    for i,ax in enumerate(axes.flat):
        ax.imshow((x[i].permute(1,2,0).numpy()+1)/2)
        ax.set_title(f"True: {classes[y[i]]}\nPred: {classes[pred[i]]}",fontsize=9)
        ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT/"predictions.png",dpi=150); plt.close(fig)
    torch.save(best_state,OUT/"cnn.pt")
    (OUT/"MODEL_CARD.md").write_text(f"""---
library_name: pytorch
tags:
- image-classification
datasets:
- uoft-cs/cifar10
---
# CIFAR-10 teaching CNN
Two convolution/pooling blocks, trained from scratch for a college lab.
Input: 32x32 RGB normalized to [-1,1]. Output: ten CIFAR-10 class logits.
Mode: {args.mode}; training/validation/test: {len(train_data)}/{len(val_data)}/{len(test_data)}.
Seed: 42. Best validation-loss epoch: {best_epoch}.
Held-out test accuracy: {acc:.4f}; test loss: {loss:.4f}.
Limitations: small low-resolution dataset; not validated on real-world images or safety-critical tasks.
""")
    print(f"Test accuracy: {acc:.2%}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--part",choices=["all","spatial","hub"],default="all")
    parser.add_argument("--mode",choices=["quick","full"],default="quick")
    parser.add_argument("--epochs",type=int)
    args=parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.part in ("all","spatial"):
        self_test()
        spatial_demo()
    if args.part in ("all","hub"):
        ds=hub_demo()
        if args.part=="all":
            train(args,ds)
