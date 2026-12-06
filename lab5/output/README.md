# Lab 5 output

The local NumPy test of the RNN/BPTT implementation checked all 42 parameters by finite differences. Maximum relative error: 8.05e-10 (threshold 1e-4). Padding invariance also passed.

![Gradient check](gradient_check.svg)
![Synthetic hidden-state evolution](hidden_states_smoke.svg)

[Gradient measurements](gradient_check.csv) | [Hidden-state values](hidden_states_smoke.csv)

The hidden-state figure uses the synthetic gradient-check input, not speech. Spoken-digit classification is still unmeasured because the recording dataset could not be downloaded. Run `python -m lab5.code.prepare_mfcc` then `python -m lab5.code.run` from the repository root after installing dependencies.
