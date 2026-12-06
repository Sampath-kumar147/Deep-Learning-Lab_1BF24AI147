# Lab 1 - Gradient Descent and MLP

USN: 1BF24AI147

## Aim
Compare batch, stochastic and mini-batch gradient descent. Use Fashion-MNIST to study optimizers, learning rates, overfitting, regularization, early stopping and residual MLPs.

## Run
From the repository root:

```bash
python -m pip install -r lab1/other/requirements.txt
python -m lab1.code.run --group gd
python -m lab1.code.run --mode quick
python -m lab1.code.run --mode full
python -m pytest -c lab1/other/pytest.ini lab1/code/tests
```

## Observations
| Method | MSE |
|---|---:|
| Batch GD | 0.0712 |
| Stochastic GD | 0.0688 |
| Mini-batch GD | 0.0636 |

The residual MLP achieved 70.6% test accuracy in the quick Fashion-MNIST experiment. The results are based on small subsets and short training runs.

## Output

![Gradient descent](../output/gradient_descent.png)
![Optimizer comparison](../output/optimizer_validation_accuracy.png)
![Regularization](../output/regularization_validation_loss.png)
![Plain vs residual MLP](../output/architecture_validation_accuracy.png)

[All graphs and results](RESULTS.md) | [Lab record](LAB_RECORD.md)
