# Lab 3 - Residual CNN and Transfer Learning

USN: 1BF24AI147

## Aim
Compare plain and residual CNNs. Study augmentation and batch normalization. Compare frozen feature extraction and partial fine-tuning using MobileNetV3-Small. Visualize feature maps and Grad-CAM.

## Run
From the repository root:

```bash
python -m pip install -r lab3/requirements.txt
python -m lab3.run --smoke
python -m lab3.run --mode quick
python -m lab3.run --mode full
```

## Experiments
- Plain CNN and residual CNN use the same layer sizes.
- Random cropping and horizontal flipping are used for data augmentation.
- Batch normalization is tested separately and with augmentation.
- MobileNetV3-Small uses ImageNet pretrained weights. The frozen model trains only the classifier, while partial fine-tuning also trains the last three feature modules.
- Grad-CAM highlights regions that contribute to the predicted class.

Quick mode uses 2,000 training, 500 validation and 500 test images from CIFAR-10, with three epochs per model. The best validation-loss checkpoint is evaluated on the test set.

## Results
The initial training run was not yet confirmed at the time of organizing the repository. Run the program to generate the results.

[Output folder](outputs/) contains the comparison plots, feature maps, Grad-CAM images and metric tables after training.
