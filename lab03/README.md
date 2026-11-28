# Self Learning Lab Program 3 — 1BF24AI147

## Aim
Compare plain and residual CNNs, examine data augmentation and batch normalization, compare frozen feature extraction with partial fine-tuning, and visualize learned features and Grad-CAM on CIFAR-10.

## Run (from repository root)
```bash
python -m pip install -r lab03/requirements.txt
python -m lab03.run --smoke
python -m lab03.run --mode quick
python -m lab03.run --mode full
```
Use --device cpu when needed. First run downloads CIFAR-10 and ImageNet-pretrained MobileNetV3-Small weights. Quick mode uses a stratified 2,000/500/500 train/validation/test split and 3 epochs per model; full mode uses 10,000/2,000/2,000 and 10 epochs. Both are subsets, with seed 42. Training and validation are disjoint samples of the official training data; test samples come only from the official test data.

## Experiment design

| Model | Skip connections | Augmentation | Batch normalization | Pretrained |
|---|---|---|---|---|
| plain | No | No | No | No |
| residual | Yes | No | No | No |
| residual_aug | Yes | Yes | No | No |
| residual_bn | Yes | No | Yes | No |
| residual_aug_bn | Yes | Yes | Yes | No |
| frozen | MobileNetV3 | Yes | Existing BN | ImageNet |
| partial | MobileNetV3 | Yes | Existing BN | ImageNet |

Plain and residual CNNs have equal learned layer sizes and parameter counts. Residual blocks compute ReLU(F(x)+x), while plain blocks compute ReLU(F(x)). Random cropping and horizontal flipping are applied only to training examples. BN normalizes channels using batch statistics during training and running statistics at evaluation.

Both transfer models use 96x96 inputs, identical pretrained initialization, classifier initialization and augmentation. The frozen trial trains only the classifier and keeps the feature extractor in evaluation mode. Partial fine-tuning also unfreezes the last three feature modules and uses a lower backbone learning rate (0.0001 vs 0.001 for the classifier). Scratch models use 32x32 inputs. The scratch-vs-transfer comparison is descriptive, not a controlled test of pretraining alone.

Each trial uses Adam, cross-entropy, batch size 64, and its best validation-loss checkpoint. Independent test metrics are reported for all trials, not used for selection. The quick run is exploratory and not a claim of statistical significance.

## Visualization
Early feature maps show channel activations. Grad-CAM takes gradients of a predicted-class logit with respect to the final convolutional feature tensor, averages gradients spatially to obtain channel weights, sums the weighted activations, applies ReLU, then resizes and normalizes the heatmap. It is a qualitative explanation, not proof of causal reasoning.

## Results gallery
Images appear once the GitHub Actions run succeeds.

### Plain vs residual
![Plain vs residual](outputs/plain_vs_residual.png)
### Augmentation and batch normalization
![Augmentation and BN](outputs/augmentation_batchnorm.png)
### Frozen vs partial fine-tuning
![Transfer learning](outputs/transfer_learning.png)
![Trainable parameters](outputs/trainable_parameters.png)
### Test comparison
![Test accuracy](outputs/test_accuracy.png)
![Confusion matrix](outputs/confusion_partial.png)
### Feature maps
![Residual CNN feature maps](outputs/feature_maps_residual_aug_bn.png)
![Frozen feature maps](outputs/feature_maps_frozen.png)
![Fine-tuned feature maps](outputs/feature_maps_partial.png)
### Grad-CAM
![Residual CNN Grad-CAM](outputs/gradcam_residual_aug_bn.png)
![Frozen Grad-CAM](outputs/gradcam_frozen.png)
![Fine-tuned Grad-CAM](outputs/gradcam_partial.png)

[Measured metrics](outputs/metrics.json) · [Comparison table](outputs/comparison.csv) · [Epoch history](outputs/history.csv)

No measured accuracy is asserted until execution. The workflow runs smoke checks before training and commits actual plots and metrics on success. Choose quick or full from Actions → Generate Lab 3 results.
