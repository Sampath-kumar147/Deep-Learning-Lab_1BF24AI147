# Lab 5 output

Measured on the supplied Free Spoken Digit Dataset ZIP: 3,000 recordings, 13 MFCCs, 48 hidden units, 20 epochs, seed 42. Train/validation/test speakers are disjoint (2,000/500/500 examples). Best validation-loss checkpoint: epoch 8. Test accuracy: **40.8%**, loss 1.7169. Final training accuracy 88.85%; unseen-speaker generalization remains difficult.

![Training curves](training.svg)
![Confusion matrix](confusion_matrix.svg)
![Real spoken-digit hidden states](hidden_states.svg)

[Metrics](metrics.csv) | [History](history.csv) | [Speaker split](speaker_split.csv) | [Confusion data](confusion_matrix.csv)

## Numerical BPTT verification

All 42 parameters passed finite differences; maximum relative error 8.05e-10. The prior synthetic gradient-check visualization is separate from the spoken-digit results above.

![Gradient verification](gradient_check.svg)
[Gradient check data](gradient_check.csv)
