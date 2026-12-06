# Lab 3 - Residual CNN and Transfer Learning

USN: 1BF24AI147

## Aim
Compare plain and residual CNNs. Study augmentation and batch normalization. Compare frozen feature extraction and partial fine-tuning using MobileNetV3-Small. Visualize feature maps and Grad-CAM.

## Run
From the repository root:

```bash
python -m pip install -r lab3/other/requirements.txt
python -m lab3.code.run --smoke
python -m lab3.code.run --mode quick
python -m lab3.code.run --mode full
```

## Experiments
- Plain CNN and residual CNN use the same layer sizes.
- Random cropping and horizontal flipping are used for data augmentation.
- Batch normalization is tested separately and with augmentation.
- MobileNetV3-Small uses ImageNet pretrained weights. The frozen model trains only the classifier, while partial fine-tuning also trains the last three feature modules.
- Grad-CAM highlights regions that contribute to the predicted class.

Quick mode uses 2,000 training, 500 validation and 500 test images from CIFAR-10, with three epochs per model. The best validation-loss checkpoint is evaluated on the test set.

## Results

Quick run: 500 held-out test images, three epochs per model.

| Model | Test accuracy |
|---|---:|
| Plain CNN | 22.8% |
| Residual CNN | 25.2% |
| Residual + augmentation | 24.2% |
| Residual + batch normalization | 41.2% |
| Residual + augmentation + batch normalization | 32.8% |
| Frozen MobileNetV3 | 70.6% |
| Partially fine-tuned MobileNetV3 | 73.0% |

![Plain vs residual](../output/plain_vs_residual.png)
![Augmentation and batch normalization](../output/augmentation_batchnorm.png)
![Transfer learning](../output/transfer_learning.png)
![Feature maps](../output/feature_maps_partial.png)
![Grad-CAM](../output/gradcam_partial.png)

[All output files](../output/) | [Metrics](../output/metrics.json) | [Comparison](../output/comparison.csv)
