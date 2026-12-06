# Lab 4 - Text Classification with 1D CNN

USN: 1BF24AI147

## Aim
Classify AG News articles using a mean-pooled embedding baseline, a multi-kernel CNN and a gated CNN extension.

## Run
From the repository root:
```bash
python -m pip install -r lab4/other/requirements.txt
python -m lab4.code.run --smoke
python -m lab4.code.run
python -m lab4.code.run --full
```

## Method
The CNN uses 1D kernels of sizes 3, 5 and 7, with masked global max pooling. The extension multiplies each convolution activation by a learned sigmoid gate. The ungated CNN is the ablation: both CNNs share the initial embedding, feature convolution and classifier weights. Gating adds parameters, so the comparison is not parameter matched. All models use the same data split, vocabulary fitted on training text, optimizer and training budget.

The quick run uses 12,000 training, 2,000 validation and 2,000 test articles, 5 epochs. Full mode uses 108,000/12,000/7,600 and 10 epochs. Lowest validation loss selects each checkpoint. Dataset: [AG News](https://huggingface.co/datasets/fancyzhx/ag_news).

## Output
[Measured AG News results and graphs](../output/README.md). The local run used 6,000/1,000/2,000 examples and three epochs; run with `--train-file` and `--test-file` to reproduce the stratified subset.
