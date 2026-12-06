# Lab 6 output

Measured local CPU run of the same synthetic memory training logic (2 threads, seed 42, six epochs per model, 256 test examples per length). All three architectures reached 100% at length 10; at lengths 40 and 80 they remained near chance. This is a short training run, not evidence that gated models cannot learn long-range dependencies.

![Memory task](memory_accuracy.svg)
![Gradient propagation](gradient_gain.svg)

[Memory results](memory_comparison.csv) | [Clipping training comparison](clipping_comparison.csv) | [Clipping stress test](clipping_stress.csv) | [Analytical recurrent gain values](gradient_gain.csv)

The exploding-gradient stress test measured an unclipped gradient norm of 48992.39 and a clipped norm of approximately 1. The paired SimpleRNN memory run did not activate clipping, so its accuracy is identical. IMDb sentiment classification has not been run: dataset download was unavailable. Generate sentiment results with `python -m lab6.code.run --part sentiment` after installing dependencies.
