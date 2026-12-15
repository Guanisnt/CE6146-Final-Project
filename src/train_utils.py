"""C：MLP 和 Two-Tower 共用的訓練程式。

提供：
- 類別特徵編碼 CategoryEncoder（只用訓練集建立對照表，沒看過的值映射為 UNK=0）
- 目標標準化 TargetScaler（只用訓練集的平均與標準差，算指標前還原）
- 訓練迴圈 train_model（含 ID dropout、AdamW、validation RMSE early stopping）
- 推論函式 predict（eval 模式、自動還原回原始 LN_IC50 尺度）
- 英文標籤繪圖函式 plot_training_curves 與 plot_pred_vs_actual

D 的 two_tower.py 可透過 encoder.get_vocab_sizes(CELL_COLS) / get_col_indices(CELL_COLS)
分別取得細胞株與藥物欄位的詞彙大小和欄位索引。
"""

import random

import matplotlib

matplotlib.use("Agg")  # 不開視窗，直接存檔

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from metrics import rmse
from prepare_data import FEATURE_COLS, ROOT

# README 第 4 節統一訓練設定
SEED = 11
BATCH_SIZE = 1024
LR = 1e-3
MAX_EPOCHS = 100
PATIENCE = 10
ID_DROPOUT_RATE = 0.1
UNK_IDX = 0

FIG_DIR = ROOT / "outputs" / "figures"

SCENARIO_LABELS = {"random": "Random split", "unseen_cell": "Unseen cell line"}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def set_seed(seed: int = SEED) -> None:
    """固定隨機亂數種子，確保實驗可重現。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """優先使用 CUDA GPU，否則退回 CPU。"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CategoryEncoder:
    """類別欄位整數編碼器，0 保留給未見過的值（UNK）。"""

    def __init__(self) -> None:
        self.cols: list[str] = []
        self.col_to_idx: dict[str, int] = {}
        self.vocabs: dict[str, dict[str, int]] = {}
        self.vocab_sizes: dict[str, int] = {}
        self.cosmic_col_idx: int | None = None

    def fit(self, df: pd.DataFrame, cols: list[str] | tuple[str, ...] = FEATURE_COLS) -> "CategoryEncoder":
        """只用訓練集建立每個欄位的詞彙對照表。"""
        self.cols = list(cols)
        self.col_to_idx = {col: idx for idx, col in enumerate(self.cols)}
        self.vocabs = {}
        self.vocab_sizes = {}

        for col in self.cols:
            # COSMIC_ID、DRUG_ID 是整數，其餘是字串，統一轉成 str 避免型別不一致
            unique_vals = sorted(df[col].astype(str).unique().tolist())
            vocab = {val: idx for idx, val in enumerate(unique_vals, start=1)}
            self.vocabs[col] = vocab
            self.vocab_sizes[col] = len(unique_vals) + 1  # +1 是 UNK_IDX=0

        self.cosmic_col_idx = self.col_to_idx.get("COSMIC_ID")
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """將資料表轉成 (N, num_cols) int64 索引陣列，未見過的值映射為 UNK_IDX=0。"""
        if not self.cols:
            raise RuntimeError("CategoryEncoder 尚未 fit，請先用訓練集呼叫 fit()。")

        encoded = np.empty((len(df), len(self.cols)), dtype=np.int64)
        for idx, col in enumerate(self.cols):
            vocab = self.vocabs[col]
            encoded[:, idx] = (
                df[col].astype(str).map(vocab).fillna(UNK_IDX).astype(np.int64).to_numpy()
            )
        return encoded

    def fit_transform(
        self, df: pd.DataFrame, cols: list[str] | tuple[str, ...] = FEATURE_COLS
    ) -> np.ndarray:
        return self.fit(df, cols=cols).transform(df)

    def get_vocab_sizes(self, cols: list[str] | tuple[str, ...] | None = None) -> list[int]:
        """回傳指定欄位（預設全部）的詞彙大小（含 UNK），方便 MLP 與 Two-Tower 使用。"""
        if not self.cols:
            raise RuntimeError("CategoryEncoder 尚未 fit。")
        target_cols = self.cols if cols is None else list(cols)
        return [self.vocab_sizes[col] for col in target_cols]

    def get_col_indices(self, cols: list[str] | tuple[str, ...]) -> list[int]:
        """回傳指定欄位在編碼矩陣中的行索引，方便 Two-Tower 拆分 cell / drug。"""
        if not self.cols:
            raise RuntimeError("CategoryEncoder 尚未 fit。")
        return [self.col_to_idx[col] for col in cols]


class TargetScaler:
    """目標值標準化器，只用訓練集統計量。"""

    def __init__(self) -> None:
        self.mean: float = 0.0
        self.std: float = 1.0

    def fit(self, y_train: np.ndarray | pd.Series) -> "TargetScaler":
        arr = np.asarray(y_train, dtype=np.float64)
        self.mean = float(np.mean(arr))
        std = float(np.std(arr))
        self.std = std if std > 0.0 else 1.0
        return self

    def transform(self, y: np.ndarray | pd.Series) -> np.ndarray:
        arr = np.asarray(y, dtype=np.float64)
        return ((arr - self.mean) / self.std).astype(np.float32)

    def inverse_transform(self, y_scaled: np.ndarray | pd.Series) -> np.ndarray:
        arr = np.asarray(y_scaled, dtype=np.float64)
        return arr * self.std + self.mean


class TabularDataset(Dataset):
    """表格索引資料集。"""

    def __init__(self, X: np.ndarray, y: np.ndarray | None = None) -> None:
        self.X = torch.as_tensor(X, dtype=torch.long)
        self.y = None if y is None else torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]


def train_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray | pd.Series,
    X_val: np.ndarray,
    y_val: np.ndarray | pd.Series,
    cosmic_col_idx: int | None = 0,
    lr: float = LR,
    batch_size: int = BATCH_SIZE,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    id_dropout: float = ID_DROPOUT_RATE,
    seed: int = SEED,
    device: torch.device | None = None,
    verbose: bool = True,
) -> dict:
    """訓練迴圈（標準化 MSE、訓練時 ID dropout、以驗證集 RMSE 做 early stopping）。"""
    if device is None:
        device = get_device()

    set_seed(seed)
    model = model.to(device)

    scaler = TargetScaler().fit(y_train)
    y_train_scaled = scaler.transform(y_train)
    y_val_scaled = scaler.transform(y_val)
    y_val_true = np.asarray(y_val, dtype=np.float64)

    X_train_t = torch.as_tensor(X_train, dtype=torch.long, device=device)
    y_train_t = torch.as_tensor(y_train_scaled, dtype=torch.float32, device=device)
    X_val_t = torch.as_tensor(X_val, dtype=torch.long, device=device)
    y_val_t = torch.as_tensor(y_val_scaled, dtype=torch.float32, device=device)
    n_train = len(X_train_t)
    n_val = len(X_val_t)

    generator = torch.Generator(device=device).manual_seed(seed)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val_rmse = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_rmse": [],
    }

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        perm = torch.randperm(n_train, generator=generator, device=device)

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            x_batch = X_train_t[idx]
            y_batch = y_train_t[idx]

            # 只在訓練時對 COSMIC_ID 做 ID dropout，讓 UNK embedding 學到未知細胞株的表徵
            if id_dropout > 0.0 and cosmic_col_idx is not None:
                x_batch = x_batch.clone()
                mask = torch.rand(x_batch.size(0), device=device) < id_dropout
                x_batch[mask, cosmic_col_idx] = UNK_IDX

            optimizer.zero_grad()
            preds = model(x_batch).reshape(-1)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()

            bs = y_batch.size(0)
            train_loss_sum += float(loss.item()) * bs
            train_count += bs

        train_loss = train_loss_sum / max(train_count, 1)

        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        val_preds_scaled = []
        with torch.no_grad():
            for start in range(0, n_val, batch_size):
                x_batch = X_val_t[start : start + batch_size]
                y_batch = y_val_t[start : start + batch_size]
                preds = model(x_batch).reshape(-1)
                loss = criterion(preds, y_batch)

                bs = y_batch.size(0)
                val_loss_sum += float(loss.item()) * bs
                val_count += bs
                val_preds_scaled.append(preds.cpu().numpy())

        val_loss = val_loss_sum / max(val_count, 1)
        val_preds = scaler.inverse_transform(np.concatenate(val_preds_scaled))
        val_rmse = rmse(y_val_true, val_preds)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_rmse"].append(val_rmse)

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or epochs_no_improve >= patience):
            print(
                f"  Epoch {epoch:3d}/{max_epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_rmse={val_rmse:.4f}"
            )

        if epochs_no_improve >= patience:
            if verbose:
                print(
                    f"  Early stopping at epoch {epoch} "
                    f"(best epoch {best_epoch}, best val RMSE = {best_val_rmse:.4f})"
                )
            break

    if best_state_dict is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})

    return {
        "model": model,
        "scaler": scaler,
        "best_val_rmse": float(best_val_rmse),
        "best_epoch": int(best_epoch),
        "history": history,
    }


def predict(
    model: nn.Module,
    X: np.ndarray,
    scaler: TargetScaler,
    batch_size: int = BATCH_SIZE,
    device: torch.device | None = None,
) -> np.ndarray:
    """以 eval 模式推論並還原回原始 LN_IC50 尺度。"""
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    X_t = torch.as_tensor(X, dtype=torch.long, device=device)
    preds_scaled = []
    with torch.no_grad():
        for start in range(0, len(X_t), batch_size):
            x_batch = X_t[start : start + batch_size]
            preds_scaled.append(model(x_batch).reshape(-1).cpu().numpy())

    return scaler.inverse_transform(np.concatenate(preds_scaled))


def _style_axis(ax: plt.Axes) -> None:
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["bottom", "left"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT_2)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_training_curves(
    histories: dict[str, dict[str, list[float]]],
    model_label: str,
    save_path,
    color: str = "#00b894",
):
    """繪製 train / validation loss 隨 epoch 變化的訓練曲線（英文標籤）。"""
    scenarios = list(histories.keys())
    fig, axes = plt.subplots(1, len(scenarios), figsize=(5.5 * len(scenarios), 4.2), squeeze=False)

    for ax, scenario in zip(axes[0], scenarios):
        hist = histories[scenario]
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        best_epoch = int(np.argmin(hist["val_rmse"])) + 1

        ax.plot(epochs, hist["train_loss"], color="#636e72", linewidth=1.8, label="Train loss")
        ax.plot(epochs, hist["val_loss"], color=color, linewidth=2.0, label="Validation loss")
        ax.axvline(
            best_epoch,
            color="#b2bec3",
            linestyle="--",
            linewidth=1.2,
            label=f"Best epoch ({best_epoch})",
        )

        ax.set_title(f"{model_label}: {SCENARIO_LABELS.get(scenario, scenario)}", color=TEXT, loc="left")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Standardized MSE loss")
        ax.legend(frameon=False, labelcolor=TEXT_2)
        _style_axis(ax)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_pred_vs_actual(
    results: dict[str, dict],
    model_label: str,
    save_path,
    color: str = "#00b894",
):
    """繪製預測值 vs 實際值散佈圖（英文標籤）。"""
    scenarios = list(results.keys())
    fig, axes = plt.subplots(1, len(scenarios), figsize=(5.5 * len(scenarios), 4.6), squeeze=False)

    for ax, scenario in zip(axes[0], scenarios):
        res = results[scenario]
        y_true = np.asarray(res["y_true"], dtype=np.float64)
        y_pred = np.asarray(res["y_pred"], dtype=np.float64)
        scores = res["scores"]

        low = float(min(y_true.min(), y_pred.min()))
        high = float(max(y_true.max(), y_pred.max()))
        pad = 0.04 * (high - low) if high > low else 1.0
        lims = (low - pad, high + pad)

        ax.scatter(
            y_true,
            y_pred,
            s=4,
            alpha=0.15,
            color=color,
            edgecolors="none",
            rasterized=True,
        )
        ax.plot(lims, lims, color=TEXT, linestyle="--", linewidth=1.2, label="y = x")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")

        ax.set_title(f"{model_label}: {SCENARIO_LABELS.get(scenario, scenario)}", color=TEXT, loc="left")
        ax.set_xlabel("Actual LN_IC50")
        ax.set_ylabel("Predicted LN_IC50")
        ax.text(
            0.04,
            0.95,
            f"RMSE = {scores['rmse']:.4f}\nR² = {scores['r2']:.4f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9.5,
            color=TEXT,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": AXIS, "alpha": 0.9},
        )
        ax.legend(frameon=False, loc="lower right", labelcolor=TEXT_2)
        _style_axis(ax)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path
