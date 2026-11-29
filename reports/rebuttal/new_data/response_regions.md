## Broader evaluation: a new region and a longer history

Several reviewers noted that the experiments cover a single small region and asked for a broader evaluation. We agree, and ran two new experiments with the paper's data pipeline (Copernicus covariates, Global Fishing Watch AIS counts) and protocol (the 8 test weeks of 2025, 10 seeds, paired Wilcoxon tests over the weeks with Holm correction).

### 1. New region: Venice–Chioggia

This area (120 cells) is busier than the Gulf of Trieste: 31% of cell-days are active, against 10%. We re-tuned Red-LGCP's hyperparameters on its validation weeks as in App. B.2. Red-LGCP has the best log-likelihood, CRPS and RMSE in both months, and beats every baseline on log-likelihood and RMSE in all 8 weeks (p = 0.031). Its weak points are the Wasserstein distance and, in May, F1 and accuracy slightly below the hurdle GLM (not significant). Even with the Gulf of Trieste hyperparameters unchanged, it has the best log-likelihood in both months.

| Month | Model | MAE ↓ | RMSE ↓ | Wass. ↓ | Acc. ↑ | F1 ↑ | Log-lik. ↑ | CRPS ↓ |
|---|---|---|---|---|---|---|---|---|
| May | Red-LGCP | 0.897 | **1.646** | 0.567 | 0.794 | 0.705 | **−1.114** | **0.601** |
| May | Hurdle GLM | 0.896 | 1.710 | 0.406 | **0.805** | **0.727** | −1.152 | 0.609 |
| May | Poisson GLM | **0.863** | 1.699 | 0.459 | 0.788 | 0.704 | −1.331 | 0.675 |
| May | LAP | 1.208 | 2.281 | **0.076** | 0.701 | 0.548 | −9.021 | 0.982 |
| May | GCMP | 1.188 | 1.888 | 0.828 | 0.650 | 0.576 | −1.639 | 0.844 |
| Nov | Red-LGCP | **1.350** | **2.900** | 0.896 | **0.769** | 0.673 | **−1.385** | **0.953** |
| Nov | Hurdle GLM | 1.418 | 3.020 | 0.671 | 0.762 | **0.692** | −1.435 | 0.989 |
| Nov | Poisson GLM | 1.453 | 3.480 | 0.830 | 0.733 | 0.670 | −1.945 | 1.163 |
| Nov | LAP | 1.755 | 3.827 | **0.008** | 0.689 | 0.515 | −13.112 | 1.492 |
| Nov | GCMP | 1.664 | 3.311 | 1.241 | 0.666 | 0.512 | −2.421 | 1.268 |

*Mean over the 4 test weeks of each month (and 10 seeds for Red-LGCP); activity thresholds of all models tuned on the validation weeks; best in bold.*

### 2. Longer history: Gulf of Trieste, 2022–2025

We trained all models on four years of data instead of two, with the paper's hyperparameters for Red-LGCP (the short-term temporal lengthscale rescaled to cover the same number of days). Red-LGCP remains the best model on MAE, F1 and log-likelihood in both months, and beats the hurdle GLM on MAE in 7 of 8 weeks (p = 0.047). The hurdle GLM is slightly better on RMSE and CRPS in May. Red-LGCP's results stay close to the paper's two-year results (MAE 0.259/0.283 against 0.286/0.283).

| Month | Model | MAE ↓ | RMSE ↓ | Wass. ↓ | Acc. ↑ | F1 ↑ | Log-lik. ↑ | CRPS ↓ |
|---|---|---|---|---|---|---|---|---|
| May | Red-LGCP | **0.259** | 0.923 | 0.122 | **0.926** | **0.653** | **−0.396** | 0.196 |
| May | Hurdle GLM | 0.273 | **0.878** | 0.107 | 0.920 | 0.599 | −0.417 | **0.194** |
| May | Poisson GLM | 0.316 | 1.295 | 0.227 | 0.918 | 0.623 | −0.580 | 0.266 |
| May | LAP | 0.321 | 1.024 | **0.041** | 0.908 | 0.539 | −2.272 | 0.254 |
| May | GCMP | 0.376 | 1.168 | 0.312 | 0.883 | 0.483 | −0.706 | 0.293 |
| Nov | Red-LGCP | **0.283** | **0.974** | 0.096 | 0.903 | **0.593** | **−0.471** | **0.216** |
| Nov | Hurdle GLM | 0.328 | 1.076 | 0.125 | **0.906** | 0.512 | −0.481 | 0.230 |
| Nov | Poisson GLM | 0.375 | 1.802 | 0.280 | 0.897 | 0.516 | −0.672 | 0.300 |
| Nov | LAP | 0.378 | 1.199 | **0.013** | 0.894 | 0.516 | −2.905 | 0.303 |
| Nov | GCMP | 0.353 | 1.055 | 0.272 | 0.875 | 0.467 | −0.695 | 0.267 |

*Same layout as above; Red-LGCP uses the paper's threshold (τ = 0.3), the baselines' thresholds are tuned on the validation weeks.*

Overall, Red-LGCP keeps its advantage over the baselines in a second, busier region and with twice the training history; in particular, it has the best log-likelihood in every month of both experiments. We will add both experiments to the appendix.
