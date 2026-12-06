# Lab 6 output

Measured local CPU run of the same synthetic memory training logic (2 threads, seed 42, six epochs per model, 256 test examples per length). All three architectures reached 100% at length 10; at lengths 40 and 80 they remained near chance. This is a short training run, not evidence that gated models cannot learn long-range dependencies.

![Memory task](memory_accuracy.svg)
![Gradient propagation](gradient_gain.svg)

[Memory results](memory_comparison.csv) | [Clipping training comparison](clipping_comparison.csv) | [Clipping stress test](clipping_stress.csv) | [Analytical recurrent gain values](gradient_gain.csv)

The exploding-gradient stress test measured an unclipped gradient norm of 48992.39 and a clipped norm of approximately 1. The paired SimpleRNN memory run did not activate clipping, so its accuracy is identical.

## IMDb sentiment classification

Measured CPU run using the supplied labeled Parquet files, stratified split (2,000 train, 500 validation, 1,000 test), seed 42, three epochs, 128 tokens, Adam 0.002, batch size 64, clipping threshold 1. The vocabulary uses training reviews only. The best validation-loss checkpoint was used for the held-out test set. Padding-invariance checks passed for all five models.

| Model | Test accuracy | Parameters | Training time (s) |
|---|---:|---:|---:|
| SimpleRNN | 50.1% | 965698 | 8.46 |
| LSTM | 51.1% | 982114 | 12.65 |
| GRU | 49.6% | 976642 | 11.09 |
| Stacked LSTM | 51.6% | 1000930 | 23.40 |
| Bidirectional LSTM | 52.8% | 1004098 | 24.67 |

Bidirectional LSTM obtained the highest test accuracy (52.8%), but all models were close to chance. This is a short exploratory run, not a claim of a meaningful improvement. Timings include validation and reflect this CPU run.

![Sentiment comparison](sentiment_comparison.svg)
![Validation curves](sentiment_curves.svg)
![Confusion matrices](sentiment_confusion.svg)

[Comparison](sentiment_comparison.csv) | [Epoch history](sentiment_history.csv) | [Metrics and confusion matrices](sentiment_metrics.json)
