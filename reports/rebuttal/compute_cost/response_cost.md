**Computational cost.** Red-LGCP is the most expensive method, but its cost is small in absolute terms. We timed every method on the same test week, on one CPU thread of a laptop; each run trains on all previous days and predicts the week:

| Method | LAP | GCMP | Poisson GLM | GNN | ConvLSTM | Red-LGCP |
|---|---|---|---|---|---|---|
| Time per week | 1.6 s | 1.6 s | 1.8 s | 31 s | 47 s | 5.4 min |

Almost all of Red-LGCP's time is training (5,000 steps of 0.063 s). Predicting the week with its uncertainty (300 posterior samples, 100 dropout passes) takes 0.03 s. Thanks to the sparse variational approximation, each training step costs O(BM² + M³), with minibatch B = 1024 and M = 300 inducing points. This does not depend on the number of training cell-days (33,516 here), whereas an exact GP would cost O(N³). For a weekly forecast, retraining in a few minutes on a single core is negligible.
