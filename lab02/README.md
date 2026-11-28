# Self Learning Lab Program 2 — 1BF24AI147

## Aim
Explore Hugging Face Hub and model cards, implement convolution and max-pooling in NumPy, study kernel size, stride and padding, and train a CNN for CIFAR-10.

## Run from repository root
```bash
python -m pip install -r lab02/requirements.txt
python -m lab02.run --part spatial
python -m lab02.run --part hub
python -m lab02.run --mode quick
python -m lab02.run --mode full
```

The Hub is a repository for models, datasets and associated documentation. The [CIFAR-10 dataset](https://huggingface.co/datasets/uoft-cs/cifar10) contains 50,000 training and 10,000 test images, 32×32 RGB, in ten classes. The [ViT model card](https://huggingface.co/google/vit-base-patch16-224) demonstrates intended uses, training information and limitations; its weights are not used in this experiment.

## NumPy operations
CNN convolution uses cross-correlation: Y[i,j] = sum(Xpad[iS+u,jS+v] * K[u,v]).
Output dimension: floor((N+2P-K)/S)+1.
Max pooling takes the maximum in each sliding window. Negative infinity is used for pooling padding.

For an input matrix containing 1 through 16 in row-major order, a 2×2 all-ones kernel gives [[14,18,22],[30,34,38],[46,50,54]]. A 2×2 max pool with stride 2 gives [[6,8],[14,16]].

## CNN
32×32×3 → Conv(32,3×3) → ReLU → MaxPool → Conv(64,3×3) → ReLU → MaxPool → Flatten(4096) → Dense(128) → ReLU → Dense(10).
Adam, cross-entropy, batch size 128, seed 42. Validation loss selects the checkpoint; the independent test set evaluates it. Quick mode: 10,000/2,000/2,000 examples and five epochs. Full mode: 45,000/5,000/10,000 and 15 epochs.

## Results gallery
Images below appear after the workflow completes successfully.

![Convolution and pooling](outputs/convolution_pooling.png)
![Kernel stride padding](outputs/kernel_stride_padding.png)
![Training curves](outputs/training_curves.png)
![Confusion matrix](outputs/confusion_matrix.png)
![Predictions](outputs/predictions.png)

[Measured metrics](outputs/metrics.json) · [Training history](outputs/training_history.csv) · [Spatial results](outputs/spatial_results.csv) · [Model card](outputs/MODEL_CARD.md)

Run the **Generate Lab 2 results** workflow in GitHub Actions if results are absent. No accuracy value is claimed until the experiment runs. The checkpoint is generated locally but is not committed by the workflow.
