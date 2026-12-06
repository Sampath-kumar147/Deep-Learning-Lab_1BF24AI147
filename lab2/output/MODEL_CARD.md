---
library_name: pytorch
tags:
- image-classification
datasets:
- uoft-cs/cifar10
---
# CIFAR-10 teaching CNN
Two convolution/pooling blocks, trained from scratch for a college lab.
Input: 32x32 RGB normalized to [-1,1]. Output: ten CIFAR-10 class logits.
Mode: quick; training/validation/test: 10000/2000/2000.
Seed: 42. Best validation-loss epoch: 5.
Held-out test accuracy: 0.5610; test loss: 1.2113.
Limitations: small low-resolution dataset; not validated on real-world images or safety-critical tasks.
