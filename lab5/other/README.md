# Lab 5 - RNN and BPTT using NumPy

USN: 1BF24AI147

## Aim
Implement a basic recurrent neural network and backpropagation through time without an automatic differentiation library. Verify gradients and classify spoken digits from prepared MFCC sequences.

## Run
From the repository root:
```bash
python -m pip install -r lab5/other/requirements.txt
python -m lab5.code.run --smoke
python -m lab5.code.prepare_mfcc --archive /path/to/free-spoken-digit-dataset-master.zip
python -m lab5.code.run
```

The preparation script downloads the [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset), extracts 13 MFCC coefficients at 8 kHz and saves padded sequences with true lengths and speaker labels. Alternatively, pass a prepared NPZ file using --mfcc path/to/file.npz (X: N x T x F, lengths: N, y: N with digits 0-9, speakers: N with string IDs).

## Method
h(t) = tanh(x(t)Wx + h(t-1)Wh + bh). The final valid hidden state predicts one of ten digits using softmax. BPTT accumulates gradients across all valid time steps. Masking keeps padding from changing hidden states. Central finite differences verify every parameter of a small test network. Training uses NumPy Adam and global gradient clipping.

Training, validation and test use different speakers; normalization uses only training frames. The checkpoint with lowest validation loss is used for the test set.

## Output
Numerical gradient errors, loss/accuracy curves, hidden-state and MFCC heatmaps, speaker split, test accuracy and confusion matrix are saved in output/. [Measured spoken-digit results](../output/README.md).
