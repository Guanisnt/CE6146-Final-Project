"""D：Two-Tower 模型。

架構：細胞株欄位和藥物欄位分開編碼成向量 c、d，
輸出 = MLP([c, d, c×d]) + bias(c) + bias(d)。
超參數：embedding 維度 {32, 64} × dropout {0.1, 0.3}。
訓練迴圈沿用 train_utils.py。

兩種情境（random、unseen_cell）都要跑。
要畫自己模型的訓練曲線和「預測值 vs 實際值」散佈圖。
細節見 README 第 3 到 6 節。
"""

import torch
import torch.nn as nn
from sklearn.metrics import r2_score

from metrics import evaluate, rmse
from prepare_data import FEATURE_COLS, TARGET_COL, load_data
from train_utils import (
    FIG_DIR,
    SEED,
    CategoryEncoder,
    plot_pred_vs_actual,
    plot_training_curves,
    predict,
    set_seed,
    train_model,
)

DRUG_COLS = ["DRUG_ID", "PUTATIVE_TARGET", "PATHWAY_NAME"]
CELL_COLS = [c for c in FEATURE_COLS if c not in DRUG_COLS]


class Tower(nn.Module):
    """一座塔：每個欄位做 embedding，串接後過 MLP，輸出一個向量。"""

    def __init__(self, vocab_sizes, emb_dim, hidden_dim, dropout):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(v, emb_dim) for v in vocab_sizes])
        self.mlp = nn.Sequential(
            nn.Linear(len(vocab_sizes) * emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        h = torch.cat([emb(x[:, i]) for i, emb in enumerate(self.embs)], dim=1)
        return self.mlp(h)


class TwoTower(nn.Module):
    def __init__(self, cell_vocab_sizes, drug_vocab_sizes, cell_idx, drug_idx,
                 emb_dim=32, dropout=0.1, hidden_dim=128):
        super().__init__()
        # 用 buffer 存欄位索引，model.to(device) 時會一起搬到 GPU
        self.register_buffer("cell_idx", torch.tensor(cell_idx, dtype=torch.long))
        self.register_buffer("drug_idx", torch.tensor(drug_idx, dtype=torch.long))

        self.cell_tower = Tower(cell_vocab_sizes, emb_dim, hidden_dim, dropout)
        self.drug_tower = Tower(drug_vocab_sizes, emb_dim, hidden_dim, dropout)

        # MLP([c, d, c×d])
        self.interaction = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        # bias(c)、bias(d)
        self.cell_bias = nn.Linear(hidden_dim, 1)
        self.drug_bias = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        c = self.cell_tower(x[:, self.cell_idx])
        d = self.drug_tower(x[:, self.drug_idx])
        z = torch.cat([c, d, c * d], dim=1)
        out = self.interaction(z) + self.cell_bias(c) + self.drug_bias(d)
        return out.squeeze(-1)


EMB_DIMS = [32, 64]
DROPOUTS = [0.1, 0.3]
QUICK = False  # True：每組只訓練 2 個 epoch，用來快速檢查程式會不會跑


def run_scenario(scenario):
    train, val, test = load_data(scenario)

    # 對照表只用 train 建立；val / test 沒看過的值會對應到 UNK
    enc = CategoryEncoder().fit(train)
    X_train, X_val, X_test = (enc.transform(d) for d in (train, val, test))
    y_train = train[TARGET_COL].to_numpy()
    y_val = val[TARGET_COL].to_numpy()
    y_test = test[TARGET_COL].to_numpy()

    best = None
    for emb_dim in EMB_DIMS:
        for dropout in DROPOUTS:
            set_seed(SEED)  # 讓模型初始化也可重現
            model = TwoTower(
                enc.get_vocab_sizes(CELL_COLS), enc.get_vocab_sizes(DRUG_COLS),
                enc.get_col_indices(CELL_COLS), enc.get_col_indices(DRUG_COLS),
                emb_dim=emb_dim, dropout=dropout,
            )
            print(f"[{scenario}] emb_dim={emb_dim}, dropout={dropout}")
            res = train_model(
                model, X_train, y_train, X_val, y_val,
                cosmic_col_idx=enc.cosmic_col_idx,
                max_epochs=2 if QUICK else 100,
            )
            print(f"  -> best val RMSE = {res['best_val_rmse']:.4f}\n")
            if best is None or res["best_val_rmse"] < best["best_val_rmse"]:
                best = {**res, "emb_dim": emb_dim, "dropout": dropout}

    print(f"[{scenario}] 選中: emb_dim={best['emb_dim']}, dropout={best['dropout']}, "
          f"val RMSE={best['best_val_rmse']:.4f}")

    # 只用 validation 選出的模型，對 test 評估一次
    y_pred = predict(best["model"], X_test, best["scaler"])
    evaluate("two_tower", scenario, test, y_pred)  # 印指標並存預測檔

    result = {
        "y_true": y_test,
        "y_pred": y_pred,
        "scores": {"rmse": rmse(y_test, y_pred), "r2": r2_score(y_test, y_pred)},
    }
    return best["history"], result


if __name__ == "__main__":
    histories, results = {}, {}
    for scenario in ["random", "unseen_cell"]:
        histories[scenario], results[scenario] = run_scenario(scenario)

    plot_training_curves(histories, "Two-Tower", FIG_DIR / "two_tower_training_curves.png")
    plot_pred_vs_actual(results, "Two-Tower", FIG_DIR / "two_tower_pred_vs_actual.png")
    print("圖已存到", FIG_DIR)
