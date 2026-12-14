# Part B — Stage 3: PyTorch Neural-Network Challenger

## Data and preprocessing

The challenger reuses `data/train.csv`, `data/test.csv`, the saved Stage 2 `build_features` transformer and its fitted preprocessing pipeline. The same transformed dense feature arrays feed the MLP. A stratified 80/20 split of the Part A training rows (seed 42) supplies the fit and validation subsets; the Part A test split is held out until the final comparison.

| Subset | Orders | Cancelled | Cancellation rate |
| --- | --- | --- | --- |
| Fit subset | 7654 | 501 | 0.065456 |
| Validation subset | 1914 | 125 | 0.065308 |
| Held-out test | 2392 | 157 | 0.065635 |

The positive-class weight used in `BCEWithLogitsLoss` is negative/positive in the fit subset = **14.2774**. The network outputs a raw logit; no sigmoid or batch-normalisation layer follows the output unit.

## Architecture and parameter count

Architecture: input 30 → Linear(64) → BatchNorm(64) → ReLU → Linear(32) → BatchNorm(32) → ReLU → Linear(1 logit). All linear layers use Kaiming initialization (ReLU gain for hidden layers, linear gain for the output); biases are zero. BatchNorm trainable scale/shift parameters are included in the count.

Formula count: `input_dim×64 + 64 + 2×64 + 64×32 + 32 + 2×32 + 32×1 + 1 = 30×64 + 2,369 = 4289`. PyTorch `sum(p.numel() for p in model.parameters())` = **4289**. The two counts match (assertion passed).

## Training protocol

Training uses `DataLoader(batch_size=256, shuffle=True)` and Adam (initial learning rate 0.001). Each batch executes zero-grad → forward pass → weighted BCE loss → backward pass → optimizer step. Validation runs with gradient tracking disabled. ReduceLROnPlateau monitors validation PR-AUC (factor 0.5, patience 3); early stopping monitors validation PR-AUC with patience 8 and a 60-epoch cap. The checkpoint stores the best validation PR-AUC state.

| Epoch | Training BCE loss | Validation PR-AUC | Learning rate |
| --- | --- | --- | --- |
| 1 | 1.308652 | 0.119459 | 0.001000 |
| 2 | 1.188161 | 0.193037 | 0.001000 |
| 3 | 1.125638 | 0.221710 | 0.001000 |
| 4 | 1.087367 | 0.248025 | 0.001000 |
| 5 | 1.054975 | 0.257699 | 0.001000 |
| 6 | 1.030988 | 0.271719 | 0.001000 |
| 7 | 1.012953 | 0.274234 | 0.001000 |
| 8 | 0.991966 | 0.274264 | 0.001000 |
| 9 | 0.975016 | 0.275499 | 0.001000 |
| 10 | 0.964107 | 0.275924 | 0.001000 |
| 11 | 0.956348 | 0.277555 | 0.001000 |
| 12 | 0.939700 | 0.274813 | 0.001000 |
| 13 | 0.924886 | 0.275516 | 0.001000 |
| 14 | 0.919793 | 0.276227 | 0.001000 |
| 15 | 0.901499 | 0.278219 | 0.001000 |
| 16 | 0.894849 | 0.268353 | 0.001000 |
| 17 | 0.877952 | 0.265085 | 0.001000 |
| 18 | 0.867493 | 0.268989 | 0.001000 |
| 19 | 0.856573 | 0.268164 | 0.000500 |
| 20 | 0.838243 | 0.260337 | 0.000500 |
| 21 | 0.834538 | 0.252743 | 0.000500 |
| 22 | 0.823749 | 0.256725 | 0.000500 |
| 23 | 0.816826 | 0.256831 | 0.000250 |

Best validation PR-AUC was 0.2782 at epoch **15**. Training stopped early after the patience limit at epoch 23. The learning-rate column reflects the scheduler after each validation step; it moved from 0.0010 to 0.00025.

Saved `models/cancel_mlp.pt`, loaded it into a freshly constructed network, and compared validation logits: maximum absolute difference **0.000e+00** (assertion threshold 1e-6).

## Same-threshold test comparison

The Stage 2 threshold of **0.10** was chosen from training out-of-fold probabilities and reused unchanged for both models. Test data did not select a threshold or trigger early stopping.

| Model | Test PR-AUC | Recall | Precision | Cost (INR/1,000) |
| --- | --- | --- | --- | --- |
| Stage 2 selected classifier (logistic regression) | 0.337409 | 0.605096 | 0.219400 | 5229.933110 |
| PyTorch neural challenger | 0.297398 | 0.980892 | 0.075012 | 12058.946488 |

**Recommendation (under 150 words):** Recommend keeping the Stage 2 logistic model in service: at the same training-OOF threshold (0.10), its test PR-AUC/cost are 0.337/INR 5230 per 1,000, versus 0.297/INR 12059 for the neural challenger. The neural network adds complexity without improving both ranking quality and operating cost; it remains a useful challenger if future data changes that result.

## Reproduction

From the repository root, run `PYTHONPATH=. python scripts/partB_neural.py` after installing the pinned dependencies. The script rewrites the epoch table/report and `models/cancel_mlp.pt`.
