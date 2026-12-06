# Lab 4 output

AG News run on CPU using the supplied train and test Parquet files. Stratified subsets: 6,000 train, 1,000 validation, 2,000 official test; seed 42, 3 epochs, Adam 0.001, batch size 128. Vocabulary fitted on training data only. Best validation-loss checkpoint selected before testing.

| Model | Accuracy | Macro F1 | Test loss | Parameters |
|---|---:|---:|---:|---:|
| mean | 60.00% | 0.5960 | 1.2328 | 1280388 |
| cnn | 68.85% | 0.6864 | 0.8815 | 1326932 |
| gated | 71.25% | 0.7093 | 0.7966 | 1373156 |

Gating improved test accuracy by 2.40 percentage points relative to the ungated CNN in this run. It adds parameters; no statistical significance is claimed.

![Test accuracy](ablation.svg)
![Validation accuracy](validation_accuracy.svg)
![Training and validation loss](loss_curves.svg)
![Baseline confusion matrix](confusion_mean.svg)
![CNN confusion matrix](confusion_cnn.svg)
![Gated CNN confusion matrix](confusion_gated.svg)

[Comparison](comparison.csv) | [History](history.csv) | [Metrics](metrics.json) | [Ablation](ablation.txt)

Reproduce with `python -m lab4.code.run --train-file /path/to/train.parquet --test-file /path/to/test.parquet` after installing requirements. The uploaded results use the same model logic with the local stratified split.
