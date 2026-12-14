"""Train and compare the Part B Stage 3 PyTorch cancellation challenger."""

from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import build_features
from src.neural import CancelMLP, parameter_count_formula


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
REPORT_PATH = REPORTS / "partB_neural_challenger.md"
CHECKPOINT_PATH = MODELS / "cancel_mlp.pt"
THRESHOLD_PATH = MODELS / "cancel_threshold.json"
PIPELINE_PATH = MODELS / "cancel_pipeline.joblib"
SEED = 42
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8
BATCH_SIZE = 256


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    def cell(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                return "NA"
            return f"{float(value):.6f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    return "\n".join(
        [
            "| " + " | ".join(cell(value) for value in headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(cell(value) for value in row) + " |" for row in rows],
        ]
    )


def binary_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float | int]:
    prediction = (probability >= threshold).astype(int)
    tn = int(np.sum((y_true == 0) & (prediction == 0)))
    fp = int(np.sum((y_true == 0) & (prediction == 1)))
    fn = int(np.sum((y_true == 1) & (prediction == 0)))
    tp = int(np.sum((y_true == 1) & (prediction == 1)))
    cost_per_1000 = (120.0 * fn + 15.0 * fp) / len(y_true) * 1000
    return {
        "pr_auc": float(average_precision_score(y_true, probability)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "cost_per_1000": float(cost_per_1000),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def predict_logits(model: CancelMLP, values: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        tensor = torch.as_tensor(values, dtype=torch.float32, device="cpu")
        return model(tensor).detach().cpu().numpy().astype(np.float64)


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    y_train = train["cancelled"].astype(int).to_numpy()
    y_test = test["cancelled"].astype(int).to_numpy()
    x_train = train.drop(columns=["cancelled", "delivery_time_min", "refund_issued"])
    x_test = test.drop(columns=["cancelled", "delivery_time_min", "refund_issued"])

    # Reuse the already-fitted, leak-free preprocessing from the Stage 2 pipeline.
    stage2_pipeline = joblib.load(PIPELINE_PATH)
    feature_transformer = stage2_pipeline.named_steps["build_features"]
    freq_counts = feature_transformer.kw_args["freq_counts"]
    preprocessor = stage2_pipeline.named_steps["preprocess"]
    train_features = build_features(x_train, freq_counts)
    test_features = build_features(x_test, freq_counts)
    x_train_dense = np.asarray(preprocessor.transform(train_features), dtype=np.float32)
    x_test_dense = np.asarray(preprocessor.transform(test_features), dtype=np.float32)

    train_indices, validation_indices = train_test_split(
        np.arange(len(y_train)),
        test_size=0.20,
        random_state=SEED,
        stratify=y_train,
    )
    x_fit = x_train_dense[train_indices]
    y_fit = y_train[train_indices].astype(np.float32)
    x_val = x_train_dense[validation_indices]
    y_val = y_train[validation_indices].astype(int)

    input_features = int(x_fit.shape[1])
    model = CancelMLP(input_features)
    formula_count = parameter_count_formula(input_features)
    actual_count = sum(parameter.numel() for parameter in model.parameters())
    assert formula_count == actual_count

    class_counts = np.bincount(y_fit.astype(int), minlength=2)
    positive_weight = float(class_counts[0] / class_counts[1])
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([positive_weight], dtype=torch.float32)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        threshold=1e-4,
        min_lr=1e-5,
    )
    fit_dataset = TensorDataset(
        torch.tensor(x_fit, dtype=torch.float32),
        torch.tensor(y_fit, dtype=torch.float32),
    )
    loader_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        fit_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=loader_generator,
    )
    x_val_tensor = torch.tensor(x_val, dtype=torch.float32)

    history: list[list[object]] = []
    best_val_pr_auc = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0
    best_validation_logits: np.ndarray | None = None
    stopped_early = False

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        epoch_loss_total = 0.0
        seen = 0
        for batch_x, batch_y in train_loader:
            # The required five steps per mini-batch:
            optimizer.zero_grad(set_to_none=True)  # 1. zero gradients
            logits = model(batch_x)  # 2. forward pass
            loss = criterion(logits, batch_y)  # 3. calculate weighted BCE loss
            loss.backward()  # 4. backpropagate
            optimizer.step()  # 5. update parameters
            epoch_loss_total += float(loss.item()) * len(batch_x)
            seen += len(batch_x)

        model.eval()
        with torch.no_grad():
            validation_logits_tensor = model(x_val_tensor)
            validation_logits = validation_logits_tensor.cpu().numpy().astype(np.float64)
            validation_probability = torch.sigmoid(validation_logits_tensor).cpu().numpy()
        validation_pr_auc = float(average_precision_score(y_val, validation_probability))
        scheduler.step(validation_pr_auc)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        mean_training_loss = epoch_loss_total / max(seen, 1)
        history.append([epoch, mean_training_loss, validation_pr_auc, learning_rate])

        if validation_pr_auc > best_val_pr_auc + 1e-12:
            best_val_pr_auc = validation_pr_auc
            best_epoch = epoch
            epochs_without_improvement = 0
            best_validation_logits = validation_logits.copy()
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            torch.save(best_state, CHECKPOINT_PATH)
        else:
            epochs_without_improvement += 1

        print(
            f"epoch {epoch:02d}/{MAX_EPOCHS}: loss={mean_training_loss:.5f}, "
            f"val_pr_auc={validation_pr_auc:.5f}, lr={learning_rate:.6g}, "
            f"best_epoch={best_epoch}, patience={epochs_without_improvement}/{EARLY_STOPPING_PATIENCE}",
            flush=True,
        )
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            stopped_early = True
            break

    assert best_validation_logits is not None
    reloaded_model = CancelMLP(input_features)
    reloaded_state = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    reloaded_model.load_state_dict(reloaded_state)
    reloaded_model.eval()
    reloaded_validation_logits = predict_logits(reloaded_model, x_val)
    reload_max_difference = float(
        np.max(np.abs(best_validation_logits - reloaded_validation_logits))
    )
    assert reload_max_difference <= 1e-6

    # Held-out test evaluation happens after the architecture/training choices are fixed.
    mlp_test_logits = predict_logits(reloaded_model, x_test_dense)
    mlp_test_probability = 1.0 / (1.0 + np.exp(-mlp_test_logits))
    stage2_threshold = float(json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"])
    stage2_probability = stage2_pipeline.predict_proba(x_test)[:, 1]
    stage2_metrics = binary_metrics(y_test, stage2_probability, stage2_threshold)
    mlp_metrics = binary_metrics(y_test, mlp_test_probability, stage2_threshold)

    comparison_rows = [
        [
            "Stage 2 selected classifier (logistic regression)",
            stage2_metrics["pr_auc"], stage2_metrics["recall"],
            stage2_metrics["precision"], stage2_metrics["cost_per_1000"],
        ],
        [
            "PyTorch neural challenger",
            mlp_metrics["pr_auc"], mlp_metrics["recall"],
            mlp_metrics["precision"], mlp_metrics["cost_per_1000"],
        ],
    ]

    if (
        float(mlp_metrics["pr_auc"]) > float(stage2_metrics["pr_auc"])
        and float(mlp_metrics["cost_per_1000"]) < float(stage2_metrics["cost_per_1000"])
    ):
        recommendation = (
            f"Recommend the neural challenger for a controlled pilot: at the same training-OOF threshold ({stage2_threshold:.2f}), "
            f"it improves test PR-AUC from {float(stage2_metrics['pr_auc']):.3f} to {float(mlp_metrics['pr_auc']):.3f} "
            f"and lowers cost from INR {float(stage2_metrics['cost_per_1000']):.0f} to INR {float(mlp_metrics['cost_per_1000']):.0f} per 1,000. "
            "It is harder to explain and monitor than logistic regression, so retain human oversight and compare calibration and subgroup outcomes before broad use."
        )
    else:
        recommendation = (
            f"Recommend keeping the Stage 2 logistic model in service: at the same training-OOF threshold ({stage2_threshold:.2f}), "
            f"its test PR-AUC/cost are {float(stage2_metrics['pr_auc']):.3f}/INR {float(stage2_metrics['cost_per_1000']):.0f} per 1,000, "
            f"versus {float(mlp_metrics['pr_auc']):.3f}/INR {float(mlp_metrics['cost_per_1000']):.0f} for the neural challenger. "
            "The neural network adds complexity without improving both ranking quality and operating cost; it remains a useful challenger if future data changes that result."
        )
    assert len(recommendation.split()) <= 150

    train_cancelled = int(np.sum(y_train == 1))
    validation_cancelled = int(np.sum(y_val == 1))
    train_rows = [
        ["Fit subset", len(train_indices), int(np.sum(y_fit == 1)), float(np.mean(y_fit))],
        ["Validation subset", len(validation_indices), validation_cancelled, float(np.mean(y_val))],
        ["Held-out test", len(y_test), int(np.sum(y_test == 1)), float(np.mean(y_test))],
    ]
    epoch_rows = [
        [int(row[0]), float(row[1]), float(row[2]), float(row[3])]
        for row in history
    ]
    formula_text = (
        f"input_dim×64 + 64 + 2×64 + 64×32 + 32 + 2×32 + 32×1 + 1 "
        f"= {input_features}×64 + 2,369 = {formula_count}"
    )

    report = [
        "# Part B — Stage 3: PyTorch Neural-Network Challenger",
        "",
        "## Data and preprocessing",
        "",
        "The challenger reuses `data/train.csv`, `data/test.csv`, the saved Stage 2 `build_features` transformer and its fitted preprocessing pipeline. The same transformed dense feature arrays feed the MLP. A stratified 80/20 split of the Part A training rows (seed 42) supplies the fit and validation subsets; the Part A test split is held out until the final comparison.",
        "",
        md_table(["Subset", "Orders", "Cancelled", "Cancellation rate"], train_rows),
        "",
        f"The positive-class weight used in `BCEWithLogitsLoss` is negative/positive in the fit subset = **{positive_weight:.4f}**. The network outputs a raw logit; no sigmoid or batch-normalisation layer follows the output unit.",
        "",
        "## Architecture and parameter count",
        "",
        f"Architecture: input {input_features} → Linear(64) → BatchNorm(64) → ReLU → Linear(32) → BatchNorm(32) → ReLU → Linear(1 logit). All linear layers use Kaiming initialization (ReLU gain for hidden layers, linear gain for the output); biases are zero. BatchNorm trainable scale/shift parameters are included in the count.",
        "",
        f"Formula count: `{formula_text}`. PyTorch `sum(p.numel() for p in model.parameters())` = **{actual_count}**. The two counts match (assertion passed).",
        "",
        "## Training protocol",
        "",
        f"Training uses `DataLoader(batch_size={BATCH_SIZE}, shuffle=True)` and Adam (initial learning rate 0.001). Each batch executes zero-grad → forward pass → weighted BCE loss → backward pass → optimizer step. Validation runs with gradient tracking disabled. ReduceLROnPlateau monitors validation PR-AUC (factor 0.5, patience 3); early stopping monitors validation PR-AUC with patience {EARLY_STOPPING_PATIENCE} and a {MAX_EPOCHS}-epoch cap. The checkpoint stores the best validation PR-AUC state.",
        "",
        md_table(["Epoch", "Training BCE loss", "Validation PR-AUC", "Learning rate"], epoch_rows),
        "",
        f"Best validation PR-AUC was {best_val_pr_auc:.4f} at epoch **{best_epoch}**. Training {'stopped early after the patience limit' if stopped_early else 'reached the epoch cap or completed without the patience limit'} at epoch {len(history)}. The learning-rate column reflects the scheduler after each validation step; it moved from 0.0010 to {history[-1][3]:.6g}.",
        "",
        f"Saved `models/cancel_mlp.pt`, loaded it into a freshly constructed network, and compared validation logits: maximum absolute difference **{reload_max_difference:.3e}** (assertion threshold 1e-6).",
        "",
        "## Same-threshold test comparison",
        "",
        f"The Stage 2 threshold of **{stage2_threshold:.2f}** was chosen from training out-of-fold probabilities and reused unchanged for both models. Test data did not select a threshold or trigger early stopping.",
        "",
        md_table(["Model", "Test PR-AUC", "Recall", "Precision", "Cost (INR/1,000)"], comparison_rows),
        "",
        f"**Recommendation (under 150 words):** {recommendation}",
        "",
        "## Reproduction",
        "",
        "From the repository root, run `PYTHONPATH=. python scripts/partB_neural.py` after installing the pinned dependencies. The script rewrites the epoch table/report and `models/cancel_mlp.pt`.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

    print(f"input features: {input_features}; parameter count: {actual_count}")
    print(f"best validation PR-AUC: {best_val_pr_auc:.4f} at epoch {best_epoch}; stopped at {len(history)}")
    print(f"reloaded validation-logit max difference: {reload_max_difference:.3e}")
    print(
        f"test PR-AUC logistic/MLP: {stage2_metrics['pr_auc']:.4f}/{mlp_metrics['pr_auc']:.4f}; "
        f"cost/1000: INR {stage2_metrics['cost_per_1000']:.2f}/INR {mlp_metrics['cost_per_1000']:.2f}"
    )
    print(f"checkpoint: {CHECKPOINT_PATH.relative_to(ROOT)}; report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
