# Lab 6 - SimpleRNN, LSTM and GRU

USN: 1BF24AI147

## Aim
Compare recurrent architectures on a memory task, investigate gradients and clipping, and compare stacked and bidirectional recurrent layers for sentiment classification.

## Run
From the repository root:
```bash
python -m pip install -r lab6/other/requirements.txt
python -m lab6.code.run --smoke
python -m lab6.code.run --part memory
python -m lab6.code.run --part sentiment
python -m lab6.code.run --full
```

## Memory task
The first input contains a binary target and a marker. Later inputs contain random distractors. Predict the first bit after 10, 40 or 80 time steps. SimpleRNN, LSTM and GRU use the same hidden width, data, optimizer and epoch budget. Quick mode uses 1,024/256/256 examples and six epochs per model; full mode uses 4,096/1,024/1,024 and 15 epochs.

## Gradients
Measure gradients with respect to hidden states at each time step. A controlled linear recurrent chain shows vanishing and exploding gradients for gains 0.7 and 1.2, versus gain 1. The same exploding example is compared with and without clipping at norm 1. A separate paired SimpleRNN training comparison records gradient norms and clipped batches.

## Sentiment classification
Use [IMDb reviews](https://huggingface.co/datasets/stanfordnlp/imdb). Compare single-layer SimpleRNN, LSTM and GRU with two-layer LSTM and bidirectional LSTM. Packed padded sequences mask padding, including the backward direction. The vocabulary is fitted only on training reviews. Reviews are truncated to 128 words. Quick mode uses 4,000/1,000/1,000 examples and four epochs; full mode uses 20,000/5,000/25,000 and eight epochs.

Each experiment uses the lowest validation-loss checkpoint for held-out testing. Training times are measured on CPU and include validation but exclude data preparation. Widths are matched, not parameter counts.

## Output
Memory accuracy, hidden-state gradient plots, clipping comparisons, sentiment accuracy, parameter counts, training time and loss history are written to output/. Run the experiments to obtain actual measurements.

## Measured local IMDb run

Use `python -m lab6.code.run --part sentiment --train-file /path/to/train.parquet --test-file /path/to/test.parquet`. The local short-run option uses 2,000/500/1,000 reviews and three epochs per model. The unlabeled split is not used. [See measured output](../output/README.md).
