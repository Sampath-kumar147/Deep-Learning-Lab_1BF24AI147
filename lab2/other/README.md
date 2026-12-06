# Lab 2 - Convolution and CNN

USN: 1BF24AI147

## Aim
Explore Hugging Face Hub, datasets and model cards. Implement convolution and max-pooling with NumPy, compare kernel sizes, strides and padding, and train a CNN on CIFAR-10.

## Run
From the repository root:

```bash
python -m pip install -r lab2/requirements.txt
python -m lab2.run --part spatial
python -m lab2.run --part hub
python -m lab2.run --mode quick
```

Dataset: [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10). Example [model card](https://huggingface.co/google/vit-base-patch16-224).

## CNN
Conv(32) → ReLU → MaxPool → Conv(64) → ReLU → MaxPool → Dense(128) → Dense(10).

## Result
The quick run used 10,000 training, 2,000 validation and 2,000 test images for five epochs. Test accuracy: **56.1%**.

![Convolution and max-pooling](outputs/convolution_pooling.png)
![Kernel, stride and padding](outputs/kernel_stride_padding.png)
![Training accuracy and loss](outputs/training_curves.png)
![Confusion matrix](outputs/confusion_matrix.png)
![Predictions](outputs/predictions.png)

[Metrics](outputs/metrics.json) | [Training history](outputs/training_history.csv) | [Model card](outputs/MODEL_CARD.md)
