# Lab 1 — Result images

**USN:** 1BF24AI147  
**Dataset:** Fashion-MNIST subset (except the synthetic regression example)  
**Run:** 22 November 2026 — GitHub Actions quick mode

These are automatically generated images from an actual run of the scripts in this repository, not placeholder charts. The quick run used 1,000 Fashion-MNIST training images, 300 validation images and 500 held-out test images. The regularization experiments deliberately used only 400 training images.

## Main observations

| Experiment | Selected configuration | Best validation accuracy | Test accuracy |
| --- | --- | ---: | ---: |
| Optimizers | RMSprop with scheduled learning rate | 71.33% | 67.8% |
| Regularization | No regularization (short quick run) | 60.33% | 63.8% |
| Architecture | Residual MLP | 74.67% | 70.6% |

Selection used lowest validation loss. The plain MLP reached 71.67% validation accuracy versus 74.67% for the residual MLP on this quick run. The unregularized small-data model had training accuracy 70.0% and validation accuracy 60.33%, a 9.67 percentage-point gap. Early stopping was included but did not stop early within the seven-epoch quick run.

**Important:** These results are from the quick setting, so they are useful as an initial demonstration, not a conclusive full training study. Run `python -m lab1.code.run --mode full` from the repository root for the longer experiment.

## Gradient descent

### Batch, stochastic and mini-batch gradient descent

![Batch, stochastic and mini-batch gradient descent](../output/gradient_descent.png)

## Optimizer comparison

### Optimizer validation accuracy

![Optimizer validation accuracy](../output/optimizer_validation_accuracy.png)

### Optimizer validation loss

![Optimizer validation loss](../output/optimizer_validation_loss.png)

### Constant versus scheduled learning rates

![Constant versus scheduled learning rates](../output/learning_rate_schedules.png)

## Overfitting and regularization

### Training versus validation loss

![Training versus validation loss](../output/overfitting_train_vs_val_loss.png)

### Regularization validation accuracy

![Regularization validation accuracy](../output/regularization_validation_accuracy.png)

### Regularization validation loss

![Regularization validation loss](../output/regularization_validation_loss.png)

## Plain and residual MLP

### Plain versus residual MLP: accuracy

![Plain versus residual MLP: accuracy](../output/architecture_validation_accuracy.png)

### Plain versus residual MLP: loss

![Plain versus residual MLP: loss](../output/architecture_validation_loss.png)

## Confusion matrices

### Confusion matrix of selected optimizer

![Confusion matrix of selected optimizer](../output/confusion_matrix_optimizers.png)

### Confusion matrix of selected regularization

![Confusion matrix of selected regularization](../output/confusion_matrix_regularization.png)

### Confusion matrix of selected architecture

![Confusion matrix of selected architecture](../output/confusion_matrix_architecture.png)

## Tables

- [Validation results for all 18 configurations](../output/validation_results.csv)
- [Best models and held-out test accuracy](../output/selected_test_results.csv)
- [Per-epoch metrics](../output/epoch_histories.csv)
- [Classification metrics](../output/class_metrics_architecture.csv)
