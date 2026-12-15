"""C：MLP 模型。

架構：每個類別欄位做 embedding，全部串接後接 256 → 128 → 1。
超參數（依 validation RMSE 挑選）：
    embedding_dim ∈ {32, 64} × dropout ∈ {0.1, 0.3}

執行：
    python src/mlp.py

輸出：
    outputs/predictions/mlp_random.csv
    outputs/predictions/mlp_unseen_cell.csv
    outputs/figures/mlp_training_curves.png
    outputs/figures/mlp_pred_vs_actual.png
"""

import numpy as np
import torch
import torch.nn as nn

from metrics import evaluate
from prepare_data import FEATURE_COLS, SCENARIOS, TARGET_COL, load_data
from train_utils import (
    FIG_DIR,
    SEED,
    CategoryEncoder,
    get_device,
    plot_pred_vs_actual,
    plot_training_curves,
    predict,
    set_seed,
    train_model,
)

EMBEDDING_DIMS = [32, 64]
DROPOUTS = [0.1, 0.3]
MLP_COLOR = "#00b894"


class TabularMLP(nn.Module):
    """每個欄位各有獨立 Embedding，串接後接 256 → 128 → 1。"""

    def __init__(self, vocab_sizes: list[int], embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(vocab_size, embedding_dim) for vocab_size in vocab_sizes]
        )
        in_dim = len(vocab_sizes) * embedding_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = [emb(x[:, i]) for i, emb in enumerate(self.embeddings)]
        hidden = torch.cat(embedded, dim=1)
        return self.net(hidden).squeeze(-1)


def run_scenario(scenario: str, device: torch.device) -> dict:
    """在指定情境上做超參數搜尋，並評估 test 結果。"""
    print(f"\n=== Scenario: {scenario} ===")
    train, val, test = load_data(scenario)

    # 詞彙對照表嚴格只用 train 建立；未見過的類別一律映射為 UNK=0
    encoder = CategoryEncoder().fit(train, FEATURE_COLS)
    X_train = encoder.transform(train)
    X_val = encoder.transform(val)
    X_test = encoder.transform(test)

    y_train = train[TARGET_COL].to_numpy(dtype=np.float64)
    y_val = val[TARGET_COL].to_numpy(dtype=np.float64)
    vocab_sizes = encoder.get_vocab_sizes()

    best_run = None
    best_config = None

    for embedding_dim in EMBEDDING_DIMS:
        for dropout in DROPOUTS:
            print(f"\n[MLP] Config: embedding_dim={embedding_dim}, dropout={dropout}")
            set_seed(SEED)
            model = TabularMLP(
                vocab_sizes=vocab_sizes,
                embedding_dim=embedding_dim,
                dropout=dropout,
            )
            run = train_model(
                model=model,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                cosmic_col_idx=encoder.cosmic_col_idx,
                seed=SEED,
                device=device,
            )
            print(
                f"-> val RMSE = {run['best_val_rmse']:.4f} "
                f"(best epoch {run['best_epoch']})"
            )

            if best_run is None or run["best_val_rmse"] < best_run["best_val_rmse"]:
                best_run = run
                best_config = {"embedding_dim": embedding_dim, "dropout": dropout}

    print(
        f"\n[MLP / {scenario}] Best config: "
        f"embedding_dim={best_config['embedding_dim']}, "
        f"dropout={best_config['dropout']} "
        f"(val RMSE = {best_run['best_val_rmse']:.4f} @ epoch {best_run['best_epoch']})"
    )

    y_pred = predict(
        model=best_run["model"],
        X=X_test,
        scaler=best_run["scaler"],
        device=device,
    )
    scores = evaluate("mlp", scenario, test, y_pred)

    return {
        "best_config": best_config,
        "best_val_rmse": best_run["best_val_rmse"],
        "best_epoch": best_run["best_epoch"],
        "history": best_run["history"],
        "y_true": test[TARGET_COL].to_numpy(dtype=np.float64),
        "y_pred": y_pred,
        "scores": scores,
    }


def main() -> None:
    device = get_device()
    print(f"Using device: {device}")

    results = {}
    histories = {}
    for scenario in SCENARIOS:
        res = run_scenario(scenario, device=device)
        results[scenario] = res
        histories[scenario] = res["history"]

    curve_path = plot_training_curves(
        histories=histories,
        model_label="MLP",
        save_path=FIG_DIR / "mlp_training_curves.png",
        color=MLP_COLOR,
    )
    scatter_path = plot_pred_vs_actual(
        results=results,
        model_label="MLP",
        save_path=FIG_DIR / "mlp_pred_vs_actual.png",
        color=MLP_COLOR,
    )

    print(f"\nSaved training curves: {curve_path}")
    print(f"Saved pred vs actual scatter: {scatter_path}")
    print("\n=== MLP Summary ===")
    for scenario, res in results.items():
        cfg = res["best_config"]
        s = res["scores"]
        print(
            f"{scenario:12s} | emb={cfg['embedding_dim']:2d}, dropout={cfg['dropout']:.1f} | "
            f"val_RMSE={res['best_val_rmse']:.4f} (ep {res['best_epoch']:2d}) | "
            f"test_RMSE={s['rmse']:.4f}, R²={s['r2']:.4f}, "
            f"per-drug Pearson={s['per_drug_pearson']:.4f}"
        )


if __name__ == "__main__":
    main()
