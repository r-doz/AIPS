# Venice–Chioggia: Red-LGCP tuned on the Venice validation weeks

Selected setting: learning rate 0.001, long spatial RBF lengthscale 6.4, short-term temporal RBF lengthscale 0.02 (paper: 0.001, 0.2, 0.01); gate thresholds τ_acc = 0.45, τ_F1 = 0.21 (paper: 0.3).

- Stage A (lr in [0.01, 0.001, 0.0001]): selected 0.001
- Stage B (space_ls in [0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4]): selected 6.4
- Stage C (time_ls in [0.005, 0.01, 0.02, 0.04]): selected 0.02

Mean over 4 test weeks × 10 seeds (Red-LGCP) or 4 test weeks (deterministic baselines); thresholds of all models tuned on the validation weeks (accuracy at τ_acc, the other point metrics at τ_F1); best in bold.

| Model | Month | MAE ↓ | RMSE ↓ | Wass. ↓ | Acc. ↑ | F1 ↑ | Log-lik. ↑ | CRPS ↓ |
|---|---|---|---|---|---|---|---|---|
| Red-LGCP (tuned) | May | 0.897 | **1.646** | 0.567 | 0.794 | 0.705 | **-1.114** | **0.601** |
| Red-LGCP (tuned, τ = 0.3) | May | 0.889 | 1.665 | 0.518 | 0.771 | 0.719 | **-1.114** | **0.601** |
| Red-LGCP (paper settings) | May | 0.953 | 1.725 | 0.536 | 0.772 | 0.719 | -1.131 | 0.622 |
| LAP | May | 1.208 | 2.281 | **0.076** | 0.701 | 0.548 | -9.021 | 0.982 |
| GCMP | May | 1.188 | 1.888 | 0.828 | 0.650 | 0.576 | -1.639 | 0.844 |
| GLM | May | **0.863** | 1.699 | 0.459 | 0.788 | 0.704 | -1.331 | 0.675 |
| Hurdle GLM | May | 0.896 | 1.710 | 0.406 | **0.805** | **0.727** | -1.152 | 0.609 |
| Red-LGCP (tuned) | Nov | 1.350 | **2.900** | 0.896 | **0.769** | 0.673 | **-1.385** | **0.953** |
| Red-LGCP (tuned, τ = 0.3) | Nov | **1.349** | 2.930 | 0.844 | 0.738 | 0.688 | **-1.385** | **0.953** |
| Red-LGCP (paper settings) | Nov | 1.383 | 2.978 | 0.847 | 0.742 | **0.692** | **-1.385** | 0.969 |
| LAP | Nov | 1.755 | 3.827 | **0.008** | 0.689 | 0.515 | -13.112 | 1.492 |
| GCMP | Nov | 1.664 | 3.311 | 1.241 | 0.666 | 0.512 | -2.421 | 1.268 |
| GLM | Nov | 1.453 | 3.480 | 0.830 | 0.733 | 0.670 | -1.945 | 1.163 |
| Hurdle GLM | Nov | 1.418 | 3.020 | 0.671 | 0.762 | **0.692** | -1.435 | 0.989 |

Red-LGCP (tuned) vs each baseline: weeks out of 8 where Red-LGCP is better; exact Wilcoxon p, Holm-corrected over the 4 baselines

| vs | MAE ↓ | RMSE ↓ | Wass. ↓ | Acc. ↑ | F1 ↑ | Log-lik. ↑ | CRPS ↓ |
|---|---|---|---|---|---|---|---|
| LAP | 8/8 (p=0.031) | 8/8 (p=0.031) | 0/8 (p=0.031) | 8/8 (p=0.031) | 8/8 (p=0.031) | 8/8 (p=0.031) | 8/8 (p=0.031) |
| GCMP | 8/8 (p=0.031) | 8/8 (p=0.031) | 8/8 (p=0.031) | 8/8 (p=0.031) | 8/8 (p=0.031) | 8/8 (p=0.031) | 8/8 (p=0.031) |
| GLM | 4/8 (p=0.844) | 8/8 (p=0.031) | 0/8 (p=0.031) | 7/8 (p=0.047) | 5/8 (p=0.844) | 8/8 (p=0.031) | 8/8 (p=0.031) |
| Hurdle GLM | 6/8 (p=0.156) | 8/8 (p=0.031) | 0/8 (p=0.031) | 5/8 (p=0.945) | 2/8 (p=0.156) | 8/8 (p=0.031) | 6/8 (p=0.055) |

Red-LGCP (tuned) vs Red-LGCP (paper settings): weeks out of 8 where the tuned model is better; exact Wilcoxon p

| vs | MAE ↓ | RMSE ↓ | Wass. ↓ | Acc. ↑ | F1 ↑ | Log-lik. ↑ | CRPS ↓ |
|---|---|---|---|---|---|---|---|
| Red-LGCP (paper settings) | 7/8 (p=0.016) | 8/8 (p=0.008) | 1/8 (p=0.023) | 6/8 (p=0.055) | 1/8 (p=0.055) | 7/8 (p=0.195) | 8/8 (p=0.008) |

